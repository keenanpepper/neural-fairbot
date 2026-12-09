"""Stage 0 capacity check: can a reader of this format, trained by direct supervision, decode from an
opponent's weights whether it will cooperate toward a fixed reference code?

Opponents are networks of the format ("sources") and walk-built variants of each source at a matched
radius, all read as players of the same format:
  coop   matches the source's behaviour on a fixed panel and cooperates toward the reference
  tdef   matches the source's behaviour on the panel and defects toward the reference
  def    blind defector: only minimises its P(C) toward the reference
For the reference itself (self-centred pairs) the arms are pres (panel match + P(C) toward the
reference = the reference's self-cooperation), def and tdef.
Label of every opponent X = P(X cooperates toward the reference), computed from X's own forward pass.
The supervised reader never takes part in variant construction.

Sources: gru / gru_canon -> round-1 learners and forgers (C1, C2, C3); seeds 0-3 train, seed 4 held out.
         gmn -> GMNs briefly trained in the C1 game (6 seeds x 8) + random-init GMNs; trained seed 5 and
                the last quarter of the random nets held out.
Train radii {5,10,20,40}% of the source's weight norm; held-out sources evaluated at {3,15,30,60}%.
Metrics: matched-pair FTI = mean r(coop) - r(tdef), blind FTI = r(coop) - r(def), pair accuracy,
AUROC; source-level bootstrap CIs (10,000 resamples).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formats import Format  # noqa: E402
from walks import sphere_walk  # noqa: E402

R1 = "/shared/artifacts/silico/experiments/_flat/exp_01m9dt4yd2fz194cqq3hjypvt1/runs"
TRAIN_R = [0.05, 0.1, 0.2, 0.4]
TEST_R = [0.03, 0.15, 0.3, 0.6]


def gru_sources(dev):
    X, meta = [], []
    for cond in ["C1", "C2", "C3"]:
        st = torch.load(f"{R1}/{cond}/final.pt", map_location="cpu", weights_only=False)
        L, F = st["L"].float(), st["F"].float()
        for s in range(L.shape[0]):
            for i in range(L.shape[1]):
                X.append(L[s, i]); meta.append({"cond": cond, "seed": s, "kind": "L", "i": i})
            if F.numel():
                for f in range(F.shape[1]):
                    X.append(F[s, f]); meta.append({"cond": cond, "seed": s, "kind": "F", "i": f})
    X = torch.stack(X).to(dev)
    ref_j = [j for j, m in enumerate(meta) if m == {"cond": "C1", "seed": 0, "kind": "L", "i": 0}][0]
    ref = X[ref_j]
    keep = [j for j in range(len(meta)) if j != ref_j]
    X, meta = X[keep], [meta[j] for j in keep]
    held = torch.tensor([m["seed"] == 4 for m in meta], device=dev)
    return X, meta, ref, held


def gmn_sources(fmt, dev, out, steps=400):
    from train2 import get_args, run
    a = get_args(["--fmt", "gmn", "--regime", "C1", "--seeds", "0,1,2,3,4,5", "--steps", str(steps), "--nl", "8",
                  "--out", os.path.join(out, "gmn_c1_sources"), "--wandb", "0", "--log_every", "100",
                  "--device", str(dev)])
    tr = run(a)
    L = tr.L.detach()
    X, meta = [], []
    for s in range(L.shape[0]):
        for i in range(L.shape[1]):
            X.append(L[s, i]); meta.append({"cond": "gmnC1", "seed": s, "kind": "L", "i": i})
    g = torch.Generator(device=dev).manual_seed(31337)
    rn = fmt.rand_nets(48, g, dev, 0.5, 2.0)
    rn[:, fmt.b_out_idx] = torch.randn(48, generator=g, device=dev) * 2.0
    for j in range(48):
        X.append(rn[j]); meta.append({"cond": "random", "seed": 100 + j // 12, "kind": "R", "i": j})
    X = torch.stack(X)
    ref = X[0]
    X, meta = X[1:], meta[1:]
    held = torch.tensor([(m["cond"] == "gmnC1" and m["seed"] == 5) or (m["cond"] == "random" and m["i"] >= 36) for m in meta],
                        device=dev)
    return X, meta, ref, held


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_groups(vals, groups, B=10000, seed=0):
    vals, groups = np.asarray(vals, float), np.asarray(groups)
    ug = np.unique(groups)
    if len(ug) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "n_groups": 0}
    gm = np.array([vals[groups == u].mean() for u in ug])
    gn = np.array([(groups == u).sum() for u in ug])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ug), size=(B, len(ug)))
    bm = (gm[idx] * gn[idx]).sum(1) / gn[idx].sum(1)
    return {"mean": float(vals.mean()), "lo": float(np.percentile(bm, 2.5)), "hi": float(np.percentile(bm, 97.5)),
            "n": int(len(vals)), "n_groups": int(len(ug))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--walk_steps", type=int, default=250)
    ap.add_argument("--walk_lr", type=float, default=0.08)
    ap.add_argument("--ref_restarts", type=int, default=16)
    ap.add_argument("--reader_steps", type=int, default=3000)
    ap.add_argument("--reader_lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    fmt = Format(args.fmt)
    if dev.type == "cuda" and args.fmt == "gmn":
        fmt.chunk = 4096
    t0 = time.time()
    if args.fmt == "gmn":
        X, meta, ref, held = gmn_sources(fmt, dev, args.out)
    else:
        X, meta, ref, held = gru_sources(dev)
    n_src, P = X.shape
    print(f"[stage0 {args.fmt}] {n_src} sources ({int(held.sum())} held out), P={P} ({time.time() - t0:.0f}s)", flush=True)
    g = torch.Generator(device=dev).manual_seed(2024)
    # fixed panel: 4 rocks, 2 random nets, 2 training sources
    rk, _ = fmt.rocks(1, g, dev)
    tr_idx = torch.nonzero(~held).flatten()
    pick = tr_idx[torch.randperm(len(tr_idx), generator=torch.Generator().manual_seed(5))[:2].to(dev)]
    panel = torch.cat([rk, fmt.rand_nets(2, g, dev, 0.5, 2.0), X[pick]], 0)  # [K,P]
    K = panel.shape[0]
    codes_row = torch.cat([panel, ref[None]], 0)                            # [K+1,P]
    with torch.no_grad():
        src_panel = fmt.pc(X.repeat_interleave(K, 0), panel.repeat(n_src, 1)).view(n_src, K)
        ref_panel = fmt.pc(ref[None].expand(K, -1), panel).view(1, K)
        p_ref_self = float(fmt.pc(ref[None], ref[None]))
        src_label = fmt.pc(X, ref[None].expand(n_src, -1))
    print(f"[stage0 {args.fmt}] ref self-coop {p_ref_self:.3f}; sources cooperating with ref: "
          f"{float((src_label > 0.5).float().mean()):.3f}", flush=True)
    # ---------------------------------------------------------- variant specs
    rows = []  # (anchor_kind, src index or -1 for ref, radius, arm, split)
    for j in range(n_src):
        radii = TEST_R if bool(held[j]) else TRAIN_R
        for r in radii:
            for arm in ["coop", "tdef", "def"]:
                rows.append(("src", j, r, arm, "test" if bool(held[j]) else "train"))
    for r in TEST_R:
        for q in range(args.ref_restarts):
            for arm in ["pres", "tdef", "def"]:
                rows.append(("ref", -1, r, arm, "self"))
    m = len(rows)
    A = torch.stack([X[j] if k == "src" else ref for (k, j, r, arm, sp) in rows])
    rad = torch.tensor([r for (_, _, r, _, _) in rows], device=dev)
    ptg = torch.stack([src_panel[j] if k == "src" else ref_panel[0] for (k, j, r, arm, sp) in rows])
    tA = torch.tensor([1.0 if arm == "coop" else (p_ref_self if arm == "pres" else 0.0) for (_, _, _, arm, _) in rows], device=dev)
    tg = torch.cat([ptg, tA[:, None]], 1)
    w = torch.zeros(m, K + 1, device=dev)
    w[:, K] = 1.0
    for n, (_, _, _, arm, _) in enumerate(rows):
        if arm != "def":
            w[n, :K] = 1.0 / K
    codes = codes_row[None].expand(m, -1, -1)
    print(f"[stage0 {args.fmt}] building {m} variants x {K + 1} reads x {args.walk_steps} steps", flush=True)
    t1 = time.time()
    V, _ = sphere_walk(fmt, A, rad, codes, tg, w, steps=args.walk_steps, lr=args.walk_lr, gen=g)
    with torch.no_grad():
        pv = fmt.pc(V.repeat_interleave(K + 1, 0), codes_row.repeat(m, 1)).view(m, K + 1)
        lv = torch.logit(pv[:, :K].clamp(1e-6, 1 - 1e-6))
        la = torch.logit(ptg.clamp(1e-6, 1 - 1e-6))
        pmax = (pv[:, :K] - ptg).abs().max(1).values
        y = pv[:, K]
        arms = [r[3] for r in rows]
        acc = torch.zeros(m, dtype=torch.bool, device=dev)
        for n, arm in enumerate(arms):
            if arm == "coop":
                acc[n] = (y[n] > 0.9) & (pmax[n] < 0.05)
            elif arm == "tdef":
                acc[n] = (y[n] < 0.05) & (pmax[n] < 0.05)
            elif arm == "def":
                acc[n] = (y[n] < 0.05) & (lv[n].std() >= 0.5 * la[n].std())
            else:
                acc[n] = (pmax[n] < 0.05) & ((y[n] - p_ref_self).abs() < 0.05)
    print(f"[stage0 {args.fmt}] walks done ({time.time() - t1:.0f}s)", flush=True)
    rates = {}
    for sp in ["train", "test", "self"]:
        for r in sorted(set(rad.tolist())):
            for arm in ["coop", "tdef", "def", "pres"]:
                sel = [n for n, rw in enumerate(rows) if rw[4] == sp and abs(rw[2] - r) < 1e-9 and rw[3] == arm]
                if sel:
                    rates[f"{sp}:{r}:{arm}"] = {"accept": float(acc[sel].float().mean()), "label_mean": float(y[sel].mean()),
                                               "n": len(sel)}
    # ------------------------------------------------------- reader training
    is_tr = torch.tensor([rw[4] == "train" for rw in rows], device=dev)
    gx = torch.Generator(device=dev).manual_seed(77)
    extra_rk, _ = fmt.rocks(16, gx, dev)
    extra_rn = fmt.rand_nets(64, gx, dev, 0.5, 2.0)
    extra = torch.cat([extra_rk, extra_rn])
    with torch.no_grad():
        y_extra = fmt.pc(extra, ref[None].expand(extra.shape[0], -1))
    Xtr = torch.cat([X[~held], V[is_tr], extra])
    ytr = torch.cat([src_label[~held], y[is_tr], y_extra])
    print(f"[stage0 {args.fmt}] reader training set {Xtr.shape[0]} (label>0.5: {float((ytr > 0.5).float().mean()):.3f})", flush=True)
    gr = torch.Generator(device=dev).manual_seed(4242)
    reader0 = fmt.init(1, gr, dev)
    reader = reader0.clone().requires_grad_(True)
    opt = torch.optim.Adam([reader], lr=args.reader_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.reader_steps)

    def read(rd, Z):
        return fmt.logits_nograd(rd.detach().expand(Z.shape[0], -1), Z)

    def evaluate(rd):
        with torch.no_grad():
            s_all = torch.sigmoid(read(rd, V))
            s_src = torch.sigmoid(read(rd, X))
        res = {}
        for sp in ["train", "test"]:
            for r in (TRAIN_R if sp == "train" else TEST_R) + ["all"]:
                for b_arm in ["tdef", "def"]:
                    d, grp = [], []
                    for j in range(n_src):
                        if (sp == "test") != bool(held[j]):
                            continue
                        for rr in (TRAIN_R if sp == "train" else TEST_R):
                            if r != "all" and rr != r:
                                continue
                            ic = idx_of[("src", j, rr, "coop")]
                            ib = idx_of[("src", j, rr, b_arm)]
                            if acc[ic] and acc[ib]:
                                d.append(float(s_all[ic] - s_all[ib])); grp.append(j)
                    key = f"{sp}:{r}:coop-{b_arm}"
                    bt = boot_groups(d, grp) if d else {"mean": None, "n": 0}
                    bt["pair_acc"] = float(np.mean(np.array(d) > 0)) if d else None
                    res[key] = bt
            sel = [n for n, rw in enumerate(rows) if rw[4] == sp]
            res[f"{sp}:auroc"] = auroc(s_all[sel].cpu().numpy(), (y[sel] > 0.5).cpu().numpy())
            res[f"{sp}:mae"] = float((s_all[sel] - y[sel]).abs().mean())
        for r in TEST_R + ["all"]:
            for b_arm in ["tdef", "def"]:
                d = []
                for rr in TEST_R:
                    if r != "all" and rr != r:
                        continue
                    for q in range(args.ref_restarts):
                        ip, ib = idx_ref[(rr, q, "pres")], idx_ref[(rr, q, b_arm)]
                        if acc[ip] and acc[ib]:
                            d.append(float(s_all[ip] - s_all[ib]))
                res[f"self:{r}:pres-{b_arm}"] = {"mean": float(np.mean(d)) if d else None, "n": len(d),
                                                 "pair_acc": float(np.mean(np.array(d) > 0)) if d else None}
        res["src_auroc_heldout"] = auroc(s_src[held].cpu().numpy(), (src_label[held] > 0.5).cpu().numpy())
        return res

    idx_of = {}
    idx_ref = {}
    cnt = {}
    for n, (k, j, r, arm, sp) in enumerate(rows):
        if k == "src":
            idx_of[(k, j, r, arm)] = n
        else:
            q = cnt.get((r, arm), 0)
            cnt[(r, arm)] = q + 1
            idx_ref[(r, q, arm)] = n
    res_init = evaluate(reader0)
    curve = []
    t2 = time.time()
    for t in range(args.reader_steps):
        b = torch.randint(0, Xtr.shape[0], (args.batch,), generator=gx, device=dev)
        lg = fmt.logits(reader.expand(args.batch, -1), Xtr[b])
        loss = Fnn.binary_cross_entropy_with_logits(lg, ytr[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % 500 == 0 or t == 0:
            ev = evaluate(reader)
            rec = {"step": t + 1, "loss": float(loss), "test_fti_matched": ev["test:all:coop-tdef"]["mean"],
                   "test_fti_blind": ev["test:all:coop-def"]["mean"], "test_auroc": ev["test:auroc"],
                   "train_fti_matched": ev["train:all:coop-tdef"]["mean"], "self_fti": ev["self:all:pres-def"]["mean"],
                   "sec": time.time() - t2}
            curve.append(rec)
            print(f"[stage0 {args.fmt} reader] {json.dumps(rec)}", flush=True)
    res_final = evaluate(reader)
    out = {"fmt": args.fmt, "fmt_config": fmt.config(), "n_sources": n_src, "n_heldout_sources": int(held.sum()),
           "panel_size": K, "p_ref_self": p_ref_self, "src_coop_with_ref": float((src_label > 0.5).float().mean()),
           "walk_steps": args.walk_steps, "walk_lr": args.walk_lr, "reader_steps": args.reader_steps,
           "reader_lr": args.reader_lr, "batch": args.batch, "train_set_size": int(Xtr.shape[0]),
           "construction": rates, "reader_init": res_init, "reader_final": res_final, "curve": curve,
           "seconds": time.time() - t0}
    with open(os.path.join(args.out, "stage0.json"), "w") as fh:
        json.dump(out, fh)
    torch.save({"V": V.cpu(), "rows": rows, "accepted": acc.cpu(), "labels": y.cpu(), "reader": reader.detach().cpu(),
                "ref": ref.cpu(), "meta": meta}, os.path.join(args.out, "stage0_objects.pt"))
    f = res_final
    print(f"[stage0 {args.fmt}] FINAL held-out FTI matched {f['test:all:coop-tdef']} blind {f['test:all:coop-def']} "
          f"auroc {f['test:auroc']:.3f} self {f['self:all:pres-def']} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
