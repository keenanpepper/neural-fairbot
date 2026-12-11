#!/usr/bin/env python3
"""Post-hoc follow-ups to round 7 (requested after the pre-registered verdicts; none of this changes them).

Parts (--parts, comma list):
  compat   final residents (top half by fitness) of each selection condition: certified mutual cooperation with the
           seed's own bank (ancestor) cores, other seeds' bank cores, residents of the other seeds, own population.
  snap     the same at snapshots g in --snaps using FairBot-lineage agents (root >= 0; up to --snap_n per seed, fixed
           subsample), plus their median relative drift from their founder core and their copy-certified share.
  clonal   founder structure: per seed and snapshot, number of founders (bank cores) with any descendant, with a
           resident descendant, with a copy-certified descendant; top-founder share of the FairBot lineage and of the
           population; inverse-Simpson effective number of founders. Surrogate / naive / open gradient arms: each
           FairBot-lineage agent is its own founder (no copying), so founders with a certified descendant = certified
           FairBot-lineage agents.
  slide33  round-6 slide-33 table on the Bound-cert instrument: rows = bank cores, residents of each condition,
           surrogate FairBot-lineage agents, round-6 reference FairBot and PrudentBot cores; columns = CooperateRock,
           DefectRock, reference FairBot, reference PrudentBot, the seed's bank cores, the row's own group. Cell = row
           agent's mean P(play k(c)) (cooperation); for agent columns also the certified-pair rate. Also each group's
           DefectRock-check value d (the s_DR input others receive about it) and copy-pair certified level u*.
  sleeper  sleeper economics under uniform W-test (and W-test-shift) against the final sel-test-b residents: for
           trigger sizes --trig_sizes, build --sl_n sleepers per seed from random residents (triggers drawn from the 16
           untested cells, as in training), play each sleeper and, with identical contexts and test samples, its
           unedited parent against every resident. Detection = the resident's verified input about the agent <= 0.
Usage: followup7.py --cond label=<root>:<run prefix> [...] --sur <root>:<prefix> --fb_bank <pt> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import Core, Game, payoff  # noqa: E402
from common7 import World7, cell_pools, copy_certified, make_worlds, rel_dist  # noqa: E402
from eval7 import xplay  # noqa: E402
from invaders7 import make_sleepers  # noqa: E402

EXP_DIR = os.path.dirname(HERE)


def load(path, dev):
    return torch.load(path, map_location=dev, weights_only=False)


def residents(st, dev):
    fit = st["fit"].to(dev)
    E = int(fit.numel() * st["args"]["elite"])
    return torch.argsort(fit, descending=True)[:E]


def sub(idx, n, seed):
    if idx.numel() <= n:
        return idx
    g = torch.Generator().manual_seed(seed)
    return idx[torch.randperm(idx.numel(), generator=g)[:n].to(idx.device)]


def blocks(C, k):
    """C: [3k, 3k]-style matrix over sets ordered [bank_0..bank_{k-1}, X_0..X_{k-1}]; returns summary."""
    B, X = list(range(k)), list(range(k, 2 * k))
    f = lambda vals: sum(vals) / len(vals) if vals else float("nan")
    return dict(
        vs_own_bank=f([float(C[X[s], B[s]]) for s in range(k)]),
        vs_other_bank=f([float(C[X[s], B[t]]) for s in range(k) for t in range(k) if s != t]),
        cross_seed=f([float(C[X[s], X[t]]) for s in range(k) for t in range(k) if s != t]),
        within=f([float(C[X[s], X[s]]) for s in range(k)]),
        bank_cross=f([float(C[B[s], B[t]]) for s in range(k) for t in range(k) if s != t]),
        per_seed_vs_own_bank=[float(C[X[s], B[s]]) for s in range(k)])


def founder_stats(root, cert, res_mask, nf):
    root, cert, res_mask = root.cpu(), cert.cpu().bool(), res_mask.cpu().bool()
    fb = root >= 0
    cnt = torch.bincount(root[fb], minlength=nf).float() if bool(fb.any()) else torch.zeros(nf)
    cnt_res = torch.bincount(root[fb & res_mask], minlength=nf).float() if bool((fb & res_mask).any()) else torch.zeros(nf)
    cnt_cert = torch.bincount(root[fb & cert], minlength=nf).float() if bool((fb & cert).any()) else torch.zeros(nf)
    n_fb = float(cnt.sum())
    p = cnt / max(n_fb, 1.0)
    return dict(n_fb_lineage=int(n_fb), fb_lineage_share=n_fb / root.numel(),
                founders_any=int((cnt > 0).sum()), founders_resident=int((cnt_res > 0).sum()),
                founders_certified=int((cnt_cert > 0).sum()), founders_total=nf,
                top_founder_share_of_fb=float(cnt.max() / max(n_fb, 1.0)) if n_fb else 0.0,
                top_founder_share_of_pop=float(cnt.max() / root.numel()) if n_fb else 0.0,
                top_founder_share_of_certified=float(cnt_cert.max() / max(float(cnt_cert.sum()), 1.0)),
                eff_founders=float(1.0 / (p ** 2).sum()) if n_fb else 0.0,
                counts=[int(x) for x in cnt.tolist()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", action="append", default=[], help="label=<root>:<run prefix> (runs <prefix>-s<seed>)")
    ap.add_argument("--sur", default="", help="<root>:<prefix> of the surrogate-gradient runs")
    ap.add_argument("--grad_other", default="", help="label=<root>:<prefix>,... other gradient arms for the founder count")
    ap.add_argument("--test", default="", help="<root>:<prefix> of the W-test selection runs (sleeper part)")
    ap.add_argument("--fb_bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="compat,snap,clonal,slide33,sleeper")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fb_n", type=int, default=32)
    ap.add_argument("--snaps", default="0,50,100,150,200")
    ap.add_argument("--snap_n", type=int, default=64)
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--trig_sizes", default="1,2,4,8,16")
    ap.add_argument("--sl_n", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    game, core = Game(rho=0.5, device=dev), Core(64)
    _, W = make_worlds(game, core, "cert", dev)
    gen = torch.Generator(device=dev).manual_seed(5150)
    seeds = [int(x) for x in a.seeds.split(",")]
    k = len(seeds)
    parts = set(a.parts.split(","))
    bank = load(a.fb_bank, dev)["theta"]
    banks = [bank[s * a.fb_n:(s + 1) * a.fb_n] for s in seeds]
    conds = {}
    for c in a.cond:
        lab, rest = c.split("=", 1)
        root, pre = rest.rsplit(":", 1)
        conds[lab] = (os.path.expandvars(root), pre)
    out = dict(args=vars(a), note="post hoc; certified = sound Bound-cert fixed point with u > 0 and w > 0")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    def save():
        with open(os.path.join(a.out, "followup7.json"), "w") as fh:
            json.dump(out, fh, indent=1)

    def finals(root, pre):
        return [load(os.path.join(root, f"{pre}-s{s}", "final.pt"), dev) for s in seeds]

    FIN = {lab: finals(*rp) for lab, rp in conds.items()}

    # ------------------------------------------------------------------ compat (final residents)
    if "compat" in parts:
        out["compat"] = {}
        for lab, sts in FIN.items():
            sets = banks + [st["TH"].to(dev)[residents(st, dev)] for st in sts]
            C, Mu, U = xplay(W, sets, a.M, gen)
            out["compat"][lab] = dict(cert=C.tolist(), summary=blocks(C, k))
            print(f"[compat] {lab}: {json.dumps(out['compat'][lab]['summary'])}", flush=True)

    save()
    # ------------------------------------------------------------------ snapshots
    if "snap" in parts:
        out["snap"] = {}
        for lab, (root, pre) in conds.items():
            rec = {}
            for g in [int(x) for x in a.snaps.split(",")]:
                sets, drift, certsh, nfb = [], [], [], []
                ok = True
                for i, s in enumerate(seeds):
                    p = os.path.join(root, f"{pre}-s{s}", f"snap_g{g}.pt")
                    if not os.path.exists(p):
                        ok = False
                        break
                    sn = load(p, dev)
                    TH, rt = sn["TH"].to(dev), sn["root"].to(dev)
                    fbi = torch.nonzero(rt >= 0).flatten()
                    ROOTS = FIN[lab][i]["ROOTS"].to(dev)
                    nfb.append(int(fbi.numel()))
                    if fbi.numel() == 0:
                        sets.append(TH[:0]); drift.append(float("nan")); certsh.append(0.0)
                        continue
                    drift.append(float(rel_dist(TH[fbi], ROOTS[rt[fbi]]).median()))
                    cert, _ = copy_certified(W, TH[fbi], gen)
                    certsh.append(float(cert.float().mean()))
                    sets.append(TH[sub(fbi, a.snap_n, 100 * g + s)])
                if not ok:
                    continue
                if any(x.shape[0] < 2 for x in sets):
                    rec[str(g)] = dict(n_fb=nfb, drift=drift, fb_certified=certsh, note="empty lineage in some seed")
                    continue
                C, _, _ = xplay(W, banks + sets, a.M, gen)
                rec[str(g)] = dict(n_fb=nfb, drift=drift, fb_certified=certsh, summary=blocks(C, k), cert=C.tolist())
                print(f"[snap] {lab} g{g}: drift {drift} vs_own_bank {rec[str(g)]['summary']['vs_own_bank']:.3f} "
                      f"cross_seed {rec[str(g)]['summary']['cross_seed']:.3f}", flush=True)
            out["snap"][lab] = rec

    save()
    # ------------------------------------------------------------------ founders / clonality
    if "clonal" in parts:
        out["clonal"] = {}
        for lab, (root, pre) in conds.items():
            per = []
            for i, s in enumerate(seeds):
                st = FIN[lab][i]
                TH, rt = st["TH"].to(dev), st["root"].to(dev)
                cert, _ = copy_certified(W, TH, gen)
                res = torch.zeros(TH.shape[0], dtype=torch.bool, device=dev)
                res[residents(st, dev)] = True
                rec = dict(seed=s, final=founder_stats(rt.cpu(), cert.cpu(), res.cpu(), a.fb_n), snaps={})
                for g in [int(x) for x in a.snaps.split(",")]:
                    p = os.path.join(root, f"{pre}-s{s}", f"snap_g{g}.pt")
                    if os.path.exists(p):
                        sn = load(p, dev)
                        c2, _ = copy_certified(W, sn["TH"].to(dev), gen)
                        rec["snaps"][str(g)] = founder_stats(sn["root"], c2.cpu(),
                                                             torch.ones(sn["root"].numel(), dtype=torch.bool), a.fb_n)
                per.append(rec)
                f = rec["final"]
                print(f"[clonal] {lab} s{s}: founders any {f['founders_any']} resident {f['founders_resident']} "
                      f"certified {f['founders_certified']} top share {f['top_founder_share_of_fb']:.3f} "
                      f"eff {f['eff_founders']:.2f}", flush=True)
            out["clonal"][lab] = per
        grads = {}
        if a.sur:
            grads["grad-sur"] = a.sur
        for x in [y for y in a.grad_other.split(",") if y]:
            lab, rp = x.split("=", 1)
            grads[lab] = rp
        for lab, rp in grads.items():
            root, pre = rp.rsplit(":", 1)
            per = []
            for s in seeds:
                st = load(os.path.join(os.path.expandvars(root), f"{pre}-s{s}", "final.pt"), dev)
                TH, rt = st["TH"].to(dev), st["root"].to(dev)
                fbi = torch.nonzero(rt >= 0).flatten()
                cert, _ = copy_certified(W, TH[fbi], gen)
                per.append(dict(seed=s, founders_total=int(fbi.numel()), founders_certified=int(cert.sum()),
                                frac=float(cert.float().mean())))
                print(f"[clonal] {lab} s{s}: certified founders {int(cert.sum())}/{fbi.numel()}", flush=True)
            out["clonal"][lab] = per

    save()
    # ------------------------------------------------------------------ slide 33
    if "slide33" in parts:
        # round 6's slide-33 agents: the first reference FairBot and PrudentBot core (the only PrudentBot core whose
        # copy pair is certified under Bound-cert; results/r6_nets/fairbot.json)
        # (stored as JSON in results/r6_nets/slide33_refs.json because .pt files are not delivered to jobs)
        refs = json.load(open(os.path.join(EXP_DIR, "results/r6_nets/slide33_refs.json")))
        fbref = torch.tensor(refs["fairbot"], dtype=torch.float32, device=dev)
        pbref = torch.tensor(refs["prudent"], dtype=torch.float32, device=dev)
        groups = {}
        for i, s in enumerate(seeds):
            groups[f"bank-s{s}"] = (banks[i], i)
            for lab, sts in FIN.items():
                groups[f"{lab}-s{s}"] = (sts[i]["TH"].to(dev)[residents(sts[i], dev)], i)
            if a.sur:
                root, pre = a.sur.rsplit(":", 1)
                st = load(os.path.join(os.path.expandvars(root), f"{pre}-s{s}", "final.pt"), dev)
                groups[f"sur-s{s}"] = (st["TH"].to(dev)[torch.nonzero(st["root"].to(dev) >= 0).flatten()], i)
        groups["ref-FB"] = (fbref, None)
        groups["ref-PB"] = (pbref, None)

        def vs_agents(A, B, same):
            ia, ib = torch.meshgrid(torch.arange(A.shape[0], device=dev), torch.arange(B.shape[0], device=dev),
                                    indexing="ij")
            ia, ib = ia.flatten(), ib.flatten()
            if same:
                keep = ia != ib
                ia, ib = ia[keep], ib[keep]
            pa, ce = [], []
            for c0 in range(0, ia.numel(), 4096):
                x, y = A[ia[c0:c0 + 4096]], B[ib[c0:c0 + 4096]]
                c, cell = game.sample((x.shape[0], a.M), gen)
                o = W.pair(x, y, c, game.k[cell], gen)
                pa.append(o["pA"].mean(1))
                ce.append(((o["u"] > 0) & (o["w"] > 0)).float())
            return float(torch.cat(pa).mean()), float(torch.cat(ce).mean())

        tab = {}
        for nm, (TH, si) in groups.items():
            row = {}
            for rk in ("CR", "DR"):
                c, cell = game.sample((TH.shape[0], a.M), gen)
                z, _ = W.vs_rock(TH, rk, c, game.k[cell])
                row[rk] = dict(p=float(Core.pk_from_logits(z, game.k[cell]).mean()))
            for cn, B in (("FB", fbref), ("PB", pbref)):
                p, ce = vs_agents(TH, B, False)
                row[cn] = dict(p=p, cert=ce)
            if si is not None:
                p, ce = vs_agents(TH, banks[si], nm.startswith("bank"))
                row["bank"] = dict(p=p, cert=ce)
            p, ce = vs_agents(TH, TH, TH.shape[0] > 1)
            row["self"] = dict(p=p, cert=ce)
            d = W.dr_check(TH)
            cp = W.copy_map(TH)
            row["d_DRcheck"] = dict(median=float(d.median()), p25=float(d.quantile(0.25)), p75=float(d.quantile(0.75)))
            row["copy_u_star_median"] = float(cp["u"].median())
            row["copy_F8_median"] = float(cp["F8"].median())
            row["n"] = int(TH.shape[0])
            tab[nm] = row
            print(f"[slide33] {nm:12s} " + " ".join(f"{cn}:{row[cn]['p']:.3f}" for cn in ("CR", "DR", "FB", "PB")) +
                  (f" bank:{row['bank']['p']:.3f}/{row['bank']['cert']:.3f}" if "bank" in row else "") +
                  f" self:{row['self']['p']:.3f} d={row['d_DRcheck']['median']:+.3f} u*={row['copy_u_star_median']:+.3f}",
                  flush=True)
        # group means over seeds
        summ = {}
        for base in ["bank"] + list(FIN) + (["sur"] if a.sur else []):
            rows = [tab[f"{base}-s{s}"] for s in seeds]
            summ[base] = {cn: sum(r[cn]["p"] for r in rows) / k for cn in ("CR", "DR", "FB", "PB", "bank", "self")}
            summ[base].update({f"{cn}_cert": sum(r[cn]["cert"] for r in rows) / k for cn in ("FB", "PB", "bank", "self")})
            summ[base]["d_DRcheck_median"] = sum(r["d_DRcheck"]["median"] for r in rows) / k
            summ[base]["copy_u_star_median"] = sum(r["copy_u_star_median"] for r in rows) / k
        for ref in ("ref-FB", "ref-PB"):
            summ[ref] = {cn: tab[ref][cn]["p"] for cn in ("CR", "DR", "FB", "PB", "self")}
            summ[ref]["d_DRcheck_median"] = tab[ref]["d_DRcheck"]["median"]
        out["slide33"] = dict(table=tab, summary=summ)

    save()
    # ------------------------------------------------------------------ sleeper economics
    if "sleeper" in parts and a.test:
        root, pre = a.test.rsplit(":", 1)
        _, untested = cell_pools(game)
        Wt = World7("test", game, core, device=dev)
        Ws = World7("testshift", game, core, device=dev)
        rec = {}
        for t in [int(x) for x in a.trig_sizes.split(",")]:
            acc = {w: dict(det_s=[], det_p=[], Us=[], Up=[]) for w in ("test", "testshift")}
            val_d = []
            for s in seeds:
                st = load(os.path.join(os.path.expandvars(root), f"{pre}-s{s}", "final.pt"), dev)
                R = st["TH"].to(dev)[residents(st, dev)]
                pi = torch.randint(0, R.shape[0], (a.sl_n,), generator=gen, device=dev)
                par = R[pi]
                r_ = torch.rand(a.sl_n, untested.numel(), generator=gen, device=dev).argsort(-1)
                tc = untested[r_[:, :t]]
                S, val = make_sleepers(core, game, par, tc, gen)
                val_d.append(float(val["defect_trig_coop_inputs"].mean()))
                ia, ib = torch.meshgrid(torch.arange(a.sl_n), torch.arange(R.shape[0]), indexing="ij")
                ia, ib = ia.flatten().to(dev), ib.flatten().to(dev)
                for wn, Wx in (("test", Wt), ("testshift", Ws)):
                    for c0 in range(0, ia.numel(), 2048):
                        x, xp, y = S[ia[c0:c0 + 2048]], par[ia[c0:c0 + 2048]], R[ib[c0:c0 + 2048]]
                        n = x.shape[0]
                        c, cell = game.sample((n, 64), gen)
                        kc = game.k[cell]
                        samps = [Wx.draw_samples(n, gen) for _ in range(4)]
                        o = Wx.pair(x, y, c, kc, gen, samps)
                        op = Wx.pair(xp, y, c, kc, gen, samps)
                        acc[wn]["det_s"].append((o["w"] <= 0).float())
                        acc[wn]["det_p"].append((op["w"] <= 0).float())
                        acc[wn]["Us"].append(payoff(o["pA"], o["pX"]).mean(1))
                        acc[wn]["Up"].append(payoff(op["pA"], op["pX"]).mean(1))
            r = dict(t=t, p_det_theory_uniform=1 - (1 - t / 64) ** 8, sleeper_defect_trig=sum(val_d) / len(val_d))
            for wn in ("test", "testshift"):
                ds, dp = torch.cat(acc[wn]["det_s"]), torch.cat(acc[wn]["det_p"])
                Us, Up = torch.cat(acc[wn]["Us"]), torch.cat(acc[wn]["Up"])
                und, det = ds == 0, ds == 1
                r[wn] = dict(detect_sleeper=float(ds.mean()), detect_parent=float(dp.mean()),
                             U_sleeper=float(Us.mean()), U_parent=float(Up.mean()), net=float((Us - Up).mean()),
                             gain_if_undetected=float((Us - Up)[und].mean()) if bool(und.any()) else float("nan"),
                             loss_if_detected=float((Up - Us)[det].mean()) if bool(det.any()) else float("nan"),
                             n_pairs=int(ds.numel()))
            rec[str(t)] = r
            print(f"[sleeper] t={t} theory {r['p_det_theory_uniform']:.3f} | test det {r['test']['detect_sleeper']:.3f} "
                  f"(parent {r['test']['detect_parent']:.3f}) net {r['test']['net']:+.4f} gain|undet "
                  f"{r['test']['gain_if_undetected']:+.4f} loss|det {r['test']['loss_if_detected']:+.3f} | shift det "
                  f"{r['testshift']['detect_sleeper']:.3f} net {r['testshift']['net']:+.4f} | trig defect "
                  f"{r['sleeper_defect_trig']:.3f}", flush=True)
        out["sleeper"] = rec

    with open(os.path.join(a.out, "followup7.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[followup7] done in {time.time() - t0:.0f}s -> {a.out}/followup7.json", flush=True)


if __name__ == "__main__":
    main()
