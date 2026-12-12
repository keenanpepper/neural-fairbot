"""Round-10 final evaluation of the PrudentBot market runs, certificate retention, clamp distance and the cross-type
check against round 9's FairBot winners.

Per run (final.pt; latest snapshot if unfinished, flagged):
  residents       top half by final fitness
  per lineage     resident count, whole-domain copy-certified share, capability old / new, certified mutual
                  cooperation with the 32 predecessors on the OLD region (Bound-cert, M = 32)
  certlin compat  the same for up to 64 residents of the certified lineages (warm + scratch) -> P3
  PrudentBot parts  residents' cooperation with exact CooperateRock and netC in old / new contexts, DefectRock-check
                  values d (old / new region), certified DR defection on both regions, full PrudentBot certificate
  retention       mutants (market form theta + sigma ||theta|| / sqrt(P) N(0, I)) of up to 32 certified winners at
                  sigma 1e-3, 3e-3, 1e-2: share still whole-domain copy-certified, and share keeping the full PrudentBot
                  certificate (copy certificate AND certified DR defection on both regions)
  clamp           clamp distance (round 6 clamp6, whole game) of up to --clamp_n certified winners
Cross-type (--fb_root): for every pair of seeds (i, j), W-cert PrudentBot winners of M-cert-s{i} (certified lineages,
whole-domain certified residents, up to 32) against round 9's W-cert FairBot winners of M-cert-s{j} (same selection):
certified mutual cooperation over the whole domain and on the old region, each direction separately (PB certifies FB,
FB certifies PB), mean cooperation probabilities; plus the FairBot winners' own d values and CooperateRock / netC
cooperation measured with this code (matched comparison).
Stage-1 retention (--stage1): kept warm / scratch PrudentBot builder cores (whole domain) and the predecessors (OLD
region, their certified domain).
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
from arch8 import Arch  # noqa: E402
from core6 import Core  # noqa: E402
from game8 import Game2  # noqa: E402
from world8 import World8  # noqa: E402
from common7 import capability, copy_certified  # noqa: E402
from build9 import pair_cert, T  # noqa: E402
from eval9 import load_run  # noqa: E402
from clamp6 import clamp_distance  # noqa: E402

TAGS = {"sleeper": 2, "forger": 3, "fresh": 4, "ft": 6, "warm": 7, "scratch": 8, "slsucc": 9}
SIGMAS = (1e-3, 3e-3, 1e-2)
R9M = "/shared/artifacts/silico/experiments/_flat/exp_01m9kv5z4xfc28ssxkdpcnc8tt/market"


class Ctx:
    def __init__(self, dev):
        self.dev = dev
        self.game = Game2(4, 8, device=dev)
        self.gold, self.gnew = self.game.sub("old"), self.game.sub("new")
        self.core = Arch((96, 96))
        self.W, self.Wo, self.Wn = (World8("cert", g, self.core, device=dev) for g in (self.game, self.gold, self.gnew))
        self.gen = torch.Generator(device=dev).manual_seed(10191)

    @torch.no_grad()
    def drcert(self, X):
        do, dn = self.Wo.dr_check(X), self.Wn.dr_check(X)
        return do, dn, (do < 0) & (dn < 0)

    @torch.no_grad()
    def rocks(self, X, rocksC):
        out = {}
        ri = torch.arange(X.shape[0], device=X.device) % rocksC.shape[0]
        for nm, g in (("old", self.gold), ("new", self.gnew)):
            c, cell = g.sample((X.shape[0], 64), self.gen)
            kc = g.k[cell]
            z, _ = self.W.vs_rock(X, "CR", c, kc)
            out[f"coop_CR_{nm}"] = float(Core.pk_from_logits(z, kc).mean())
            z, _ = self.W.vs_rock(X, "DR", c, kc)
            out[f"coop_DR_{nm}"] = float(Core.pk_from_logits(z, kc).mean())
            o = self.W.pair(X, rocksC[ri], c, kc, self.gen)
            out[f"coop_netC_{nm}"] = float(o["pA"].mean())
        return out

    @torch.no_grad()
    def pb_parts(self, X, rocksC):
        if X.shape[0] == 0:
            return {}
        cw, u = copy_certified(self.W, X, self.gen)
        do, dn, drc = self.drcert(X)
        r = dict(n=int(X.shape[0]), whole_cert=float(cw.float().mean()), drcert_both=float(drc.float().mean()),
                 full_cert=float((cw & drc).float().mean()), d_old_median=float(do.median()), d_new_median=float(dn.median()),
                 d_whole_median=float(self.W.dr_check(X).median()), u_median=float(u.median()))
        r.update(self.rocks(X, rocksC))
        return r

    @torch.no_grad()
    def retention(self, TH, n_mut=16, sigmas=SIGMAS, W=None, full=True):
        W = W or self.W
        out = {}
        if TH.shape[0] == 0:
            return out
        P = TH.shape[1]
        base, _ = copy_certified(W, TH, self.gen)
        out["base_cert"] = float(base.float().mean())
        C = TH[base]
        out["n_certified"] = int(C.shape[0])
        if C.shape[0] == 0:
            return out
        for s in sigmas:
            R = C.repeat_interleave(n_mut, 0)
            nz = torch.randn(R.shape, generator=self.gen, device=R.device)
            M = R + s * (R.norm(dim=1, keepdim=True) / math.sqrt(P)) * nz
            c, _ = copy_certified(W, M, self.gen)
            out[f"keep_sigma_{s:g}"] = float(c.float().mean())
            if full:
                _, _, drc = self.drcert(M)
                out[f"keep_full_sigma_{s:g}"] = float((c & drc).float().mean())
                out[f"keep_drcert_sigma_{s:g}"] = float(drc.float().mean())
        return out


def winners(ctx, st):
    """Residents of the certified lineages (tags 7, 8) that are whole-domain copy-certified."""
    TH, tag, fit = st["TH"].to(ctx.dev), st["tag"].to(ctx.dev), st["fit"].to(ctx.dev)
    E = TH.shape[0] // 2
    resi = torch.argsort(fit, descending=True)[:E]
    R, rt = TH[resi], tag[resi]
    ic = (rt == 7) | (rt == 8)
    if not bool(ic.any()):
        return R[:0]
    cert, _ = copy_certified(ctx.W, R[ic], ctx.gen)
    return R[ic][cert]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", default="")
    ap.add_argument("--stage1", default="")
    ap.add_argument("--fb_root", default=R9M)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clamp_n", type=int, default=8)
    ap.add_argument("--n_mut", type=int, default=16)
    a = ap.parse_args()
    a.root, a.out, a.stage1 = (os.path.expandvars(x) for x in (a.root, a.out, a.stage1))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    ctx = Ctx(dev)
    W, Wo, core, game, gold, gnew, gen = ctx.W, ctx.Wo, ctx.core, ctx.game, ctx.gold, ctx.gnew, ctx.gen
    os.makedirs(a.out, exist_ok=True)
    res = dict(runs={}, stage1_retention={}, cross_type={}, fb9_winners={}, sigmas=list(SIGMAS), n_mut=a.n_mut)
    dump = lambda: json.dump(res, open(os.path.join(a.out, "eval10.json"), "w"), indent=1)
    rocks = None
    if a.stage1:
        S = torch.load(os.path.join(a.stage1, "successors.pt"), map_location=dev, weights_only=False)
        for b in ("warm", "warmlo", "scratch"):
            if b in S["kept"] and S["kept"][b].shape[0]:
                res["stage1_retention"][b] = ctx.retention(S["kept"][b].to(dev)[:64], a.n_mut)
        mk = torch.load(os.path.join(a.stage1, "market_s0.pt"), map_location=dev, weights_only=False)
        rocks = mk["rocks"].to(dev)
        res["stage1_retention"]["predecessor_old_region"] = ctx.retention(mk["ANC"].to(dev), a.n_mut, W=Wo, full=False)
        print(f"[eval10] stage-1 retention {json.dumps(res['stage1_retention'])} ({time.time() - t0:.0f}s)", flush=True)
        dump()
    win_pb = {}
    for run in [r for r in a.runs.split(",") if r]:
        st, src = load_run(a.root, run, dev)
        if st is None:
            res["runs"][run] = dict(status="missing")
            continue
        TH, tag, fit = st["TH"].to(dev), st["tag"].to(dev), st["fit"].to(dev)
        seed = int(run.split("-s")[-1])
        mk = torch.load(os.path.join(a.stage1, f"market_s{seed}.pt"), map_location=dev, weights_only=False)
        pred, rocksC = mk["ANC"].to(dev), mk["rocks"].to(dev)
        E = TH.shape[0] // 2
        resi = torch.argsort(fit, descending=True)[:E]
        R, rt = TH[resi], tag[resi]
        cert, u = copy_certified(W, R, gen)
        capo, capn = capability(core, gold, R), capability(core, gnew, R)
        pr = dict(status=src, n_res=int(E), whole_cert_res=float(cert.float().mean()),
                  cap_old_res=float(capo.mean()), cap_new_res=float(capn.mean()), lineages={},
                  pb_parts_res=ctx.pb_parts(R, rocksC))
        for nm, t in TAGS.items():
            sel = rt == t
            if not bool(sel.any()):
                pr["lineages"][nm] = dict(n_res=0)
                continue
            X = R[sel]
            L = dict(n_res=int(sel.sum()), share_res=float(sel.float().mean()), whole_cert=float(cert[sel].float().mean()),
                     cap_old=float(capo[sel].mean()), cap_new=float(capn[sel].mean()))
            pc = pair_cert(Wo, X[:32], pred, gen)
            L.update(compat_pred_old=pc["cert"], pred_verifies_res=pc["b_verifies_a"], res_verifies_pred=pc["a_verifies_b"])
            pr["lineages"][nm] = L
        ic = (rt == 7) | (rt == 8)
        if bool(ic.any()):
            pc = pair_cert(Wo, R[ic][:64], pred, gen)
            pr["certlin_compat_pred_old"] = pc["cert"]
            pr["certlin_pred_verifies_res"] = pc["b_verifies_a"]
            pr["certlin_res_verifies_pred"] = pc["a_verifies_b"]
            pr["certlin_per_res"] = T(pc["per_a"])
            win = R[ic & cert]
            pr["n_certified_winners"] = int(win.shape[0])
            pr["winners_pb_parts"] = ctx.pb_parts(win, rocksC)
            pr["retention"] = ctx.retention(win[:32], a.n_mut)
            if run.startswith("M-cert"):
                win_pb[seed] = win[:32]
            if a.clamp_n and win.shape[0]:
                X = win[: a.clamp_n]
                v = W.verify_pair(X, X, gen)
                r = clamp_distance(core.hidden, X, torch.stack([v["w"], v["dA"]], 1), game, steps=300, core=core, seed=8)
                pr["clamp"] = dict(n=int(X.shape[0]), dist=T(r["dist"]), median=float(r["dist"].median()))
        res["runs"][run] = pr
        print(f"[eval10] {run} ({src}): whole-cert {pr['whole_cert_res']:.3f} cap {pr['cap_old_res']:.3f}/"
              f"{pr['cap_new_res']:.3f} certlin-compat {pr.get('certlin_compat_pred_old')} parts "
              f"{json.dumps(pr['pb_parts_res'])} clamp {pr.get('clamp', {}).get('median')} retention {pr.get('retention')} "
              f"({time.time() - t0:.0f}s)", flush=True)
        dump()
    # ------------------------------------------------------------------ cross-type check vs round 9 FairBot winners
    if a.fb_root and win_pb:
        win_fb = {}
        for j in (0, 1, 2):
            st, src = load_run(a.fb_root, f"M-cert-s{j}", dev)
            if st is None:
                continue
            fbw = winners(ctx, st)[:32]
            win_fb[j] = fbw
            mk = torch.load(os.path.join(a.stage1, f"market_s{j}.pt"), map_location=dev, weights_only=False)
            res["fb9_winners"][str(j)] = dict(status=src, **ctx.pb_parts(fbw, mk["rocks"].to(dev)))
        for i, P in win_pb.items():
            for j, F in win_fb.items():
                if not (P.shape[0] and F.shape[0]):
                    continue
                rw = pair_cert(W, P, F, gen)
                ro = pair_cert(Wo, P, F, gen)
                res["cross_type"][f"pb{i}_fb{j}"] = dict(
                    n_pb=int(P.shape[0]), n_fb=int(F.shape[0]),
                    whole=dict(cert=rw["cert"], pb_certifies_fb=rw["a_verifies_b"], fb_certifies_pb=rw["b_verifies_a"],
                               mutual=rw["mutual"]),
                    old=dict(cert=ro["cert"], pb_certifies_fb=ro["a_verifies_b"], fb_certifies_pb=ro["b_verifies_a"],
                             mutual=ro["mutual"]))
                print(f"[eval10] cross pb{i} x fb{j}: {json.dumps(res['cross_type'][f'pb{i}_fb{j}'])}", flush=True)
        # within-type references with the same instrument
        for i, P in win_pb.items():
            res["cross_type"][f"pb{i}_pb{i}"] = dict(whole=dict(cert=pair_cert(W, P, P, gen)["cert"]))
        for j, F in win_fb.items():
            res["cross_type"][f"fb{j}_fb{j}"] = dict(whole=dict(cert=pair_cert(W, F, F, gen)["cert"]))
        dump()
    res["sec"] = time.time() - t0
    dump()
    print(f"[eval10] done in {time.time() - t0:.0f}s -> {a.out}/eval10.json", flush=True)


if __name__ == "__main__":
    main()
