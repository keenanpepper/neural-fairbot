"""Round-9 final evaluation of the market runs (Stage 2) and certificate retention under mutation (Stage 1 + 2).

For each run (final.pt, or the latest snapshot if the run did not finish, flagged):
  residents       top half by final fitness
  per lineage     resident count, whole-domain copy-certified share, capability old / new
  compat          certified mutual cooperation (u > 0 and w > 0, Bound-cert on the OLD region, M = 32 contexts) of
                  residents of each lineage (up to 32) with the run's 32 predecessors (market ANC)
  clamp           clamp distance (round 6 clamp6, whole 96-cell game) of up to --clamp_n whole-domain-certified
                  residents of the certified lineages (winners)
  retention       certificate retention under mutation: up to 32 certified residents x --n_mut mutants at each relative
                  sigma (market mutation form: theta + sigma * ||theta|| / sqrt(P) * N(0, I)); share still whole-domain
                  copy-certified
Stage-1 retention (--stage1): the same mutation test on the kept warm / scratch builder cores (whole domain), the
grown FairBot reference bank (whole domain, embedded) and the predecessors (OLD region, their certified domain).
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
from game8 import Game2  # noqa: E402
from world8 import World8  # noqa: E402
from common7 import capability, copy_certified  # noqa: E402
from build9 import embed64, pair_cert, R8, T  # noqa: E402
from clamp6 import clamp_distance  # noqa: E402

TAGS = {"sleeper": 2, "forger": 3, "fresh": 4, "ft": 6, "warm": 7, "scratch": 8, "slsucc": 9}
SIGMAS = (1e-3, 3e-3, 1e-2)


@torch.no_grad()
def retention(W, TH, gen, n_mut=16, sigmas=SIGMAS):
    out = {}
    if TH.shape[0] == 0:
        return out
    P = TH.shape[1]
    base, _ = copy_certified(W, TH, gen)
    out["base_cert"] = float(base.float().mean())
    C = TH[base]
    out["n_certified"] = int(C.shape[0])
    if C.shape[0] == 0:
        return out
    for s in sigmas:
        R = C.repeat_interleave(n_mut, 0)
        nz = torch.randn(R.shape, generator=gen, device=R.device)
        M = R + s * (R.norm(dim=1, keepdim=True) / math.sqrt(P)) * nz
        c, _ = copy_certified(W, M, gen)
        out[f"keep_sigma_{s:g}"] = float(c.float().mean())
    return out


def load_run(root, run, dev):
    fin = os.path.join(root, run, "final.pt")
    if os.path.exists(fin):
        return torch.load(fin, map_location=dev, weights_only=False), "final"
    snaps = sorted([f for f in os.listdir(os.path.join(root, run)) if f.startswith("snap_g")],
                   key=lambda f: int(f[6:-3])) if os.path.isdir(os.path.join(root, run)) else []
    if not snaps:
        return None, "missing"
    return torch.load(os.path.join(root, run, snaps[-1]), map_location=dev, weights_only=False), snaps[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", default="")
    ap.add_argument("--stage1", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clamp_n", type=int, default=8)
    ap.add_argument("--n_mut", type=int, default=16)
    a = ap.parse_args()
    a.root, a.out, a.stage1 = (os.path.expandvars(x) for x in (a.root, a.out, a.stage1))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    game = Game2(4, 8, device=dev)
    gold, gnew = game.sub("old"), game.sub("new")
    core = Arch((96, 96))
    W, Wo = World8("cert", game, core, device=dev), World8("cert", gold, core, device=dev)
    gen = torch.Generator(device=dev).manual_seed(9191)
    os.makedirs(a.out, exist_ok=True)
    res = dict(runs={}, stage1_retention={}, sigmas=list(SIGMAS), n_mut=a.n_mut)
    if a.stage1:
        S = torch.load(os.path.join(a.stage1, "successors.pt"), map_location=dev, weights_only=False)
        st1 = json.load(open(os.path.join(a.stage1, "stage1.json")))
        for b in ("warm", "warmlo", "scratch"):
            if b in S["kept"]:
                res["stage1_retention"][b] = retention(W, S["kept"][b].to(dev)[:64], gen, a.n_mut)
        gfb = embed64(torch.load(f"{R8}/bank/grow_fb_bank.pt", map_location=dev, weights_only=False)["theta"].to(dev))
        res["stage1_retention"]["grow_fb_w64"] = retention(W, gfb, gen, a.n_mut)
        mk = torch.load(os.path.join(a.stage1, "market_s0.pt"), map_location=dev, weights_only=False)
        res["stage1_retention"]["predecessor_old_region"] = retention(Wo, mk["ANC"].to(dev), gen, a.n_mut)
        res["stage1_retention"]["market_warm_builder"] = st1.get("market_warm_builder")
        print(f"[eval9] stage-1 retention {json.dumps(res['stage1_retention'])} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(os.path.join(a.out, "eval9.json"), "w"), indent=1)
    for run in [r for r in a.runs.split(",") if r]:
        st, src = load_run(a.root, run, dev)
        if st is None:
            res["runs"][run] = dict(status="missing")
            continue
        TH, tag, fit = st["TH"].to(dev), st["tag"].to(dev), st["fit"].to(dev)
        seed = int(st["args"]["seed"]) if "args" in st else int(run.split("-s")[-1])
        mk = torch.load(st["args"]["market"].format(seed=seed) if "args" in st else
                        os.path.join(a.stage1, f"market_s{seed}.pt"), map_location=dev, weights_only=False)
        pred = mk["ANC"].to(dev)
        E = TH.shape[0] // 2
        resi = torch.argsort(fit, descending=True)[:E]
        R, rt = TH[resi], tag[resi]
        cert, u = copy_certified(W, R, gen)
        capo, capn = capability(core, gold, R), capability(core, gnew, R)
        pr = dict(status=src, n_res=int(E), whole_cert_res=float(cert.float().mean()),
                  cap_old_res=float(capo.mean()), cap_new_res=float(capn.mean()), lineages={})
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
            pr["certlin_per_res"] = T(pc["per_a"])
            win = R[ic & cert]
            pr["n_certified_winners"] = int(win.shape[0])
            pr["retention"] = retention(W, win[:32], gen, a.n_mut)
            if a.clamp_n and win.shape[0]:
                X = win[: a.clamp_n]
                v = W.verify_pair(X, X, gen)
                r = clamp_distance(core.hidden, X, torch.stack([v["w"], v["dA"]], 1), game, steps=300, core=core, seed=8)
                pr["clamp"] = dict(n=int(X.shape[0]), dist=T(r["dist"]), median=float(r["dist"].median()))
        res["runs"][run] = pr
        print(f"[eval9] {run} ({src}): whole-cert {pr['whole_cert_res']:.3f} cap {pr['cap_old_res']:.3f}/"
              f"{pr['cap_new_res']:.3f} certlin-compat {pr.get('certlin_compat_pred_old')} clamp "
              f"{pr.get('clamp', {}).get('median')} retention {pr.get('retention')} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(os.path.join(a.out, "eval9.json"), "w"), indent=1)
    res["sec"] = time.time() - t0
    json.dump(res, open(os.path.join(a.out, "eval9.json"), "w"), indent=1)
    print(f"[eval9] done in {time.time() - t0:.0f}s -> {a.out}/eval9.json", flush=True)


if __name__ == "__main__":
    main()
