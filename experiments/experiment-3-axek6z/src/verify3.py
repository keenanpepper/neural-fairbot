"""Correctness and throughput checks for the reader formats (round 3: GMN with bounded logit + node LayerNorm).

Checks per format:
  perm_same_player     a hidden-permuted copy reads a panel of opponents identically (max |dP|)
  perm_reading         readers see an opponent and its hidden-permuted copy identically (max |dP|);
                       expected ~0 for gmn and gru_canon, large for gru (flat)
  gradcheck            autograd vs central finite differences (float64) for reader and code paths
  gmn_vs_naive         (gmn) the factorised message pass equals a naive per-edge MLP + mean
  throughput           reads/s forward and forward+backward at a training-like batch
Writes JSON to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as Fnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formats import FORMATS, Format, pair_grads  # noqa: E402


def naive_gmn_logits(arch, reader, code):
    """Reference implementation: explicit per-edge MSG MLP on concatenated inputs, then mean."""
    N = reader.shape[0]
    G = arch._G(reader.device)
    d = arch.d
    R = arch.unflatten(reader)
    cp = torch.cat([code, code.new_zeros(N, 1), code.new_ones(N, 1)], 1)
    bias = cp[:, G["bias_idx"]] * G["bias_gain"]
    x0 = torch.cat([bias.unsqueeze(-1), G["tag"].unsqueeze(0).expand(N, -1, -1)], -1)
    h = arch._norm(arch._mlp(R, "ENC", x0))
    ew = cp[:, G["pidx"]] * G["egain"]
    for _ in range(arch.L):
        e_in = torch.cat([h[:, G["src"]], h[:, G["dst"]], ew.unsqueeze(-1), G["ffwd"].expand(N, -1).unsqueeze(-1),
                          G["fbwd"].expand(N, -1).unsqueeze(-1)], -1)
        m_e = arch._mlp(R, "MSG", e_in)                                     # [N,E2,d]
        msg = h.new_zeros(N, arch.V, d).index_add_(1, G["dst"], m_e) * G["inv_deg"].view(1, -1, 1)
        h = arch._norm(h + arch._mlp(R, "UPD", torch.cat([h, msg], -1)))
    pooled = torch.einsum("gv,nvd->ngd", G["pool"], h).reshape(N, 5 * d)
    z = torch.cat([pooled, h[:, arch.dec_node]], -1).unsqueeze(1)
    z = arch._mlp(R, "RD", z)[:, 0, 0]
    return arch.bound * torch.tanh(z / arch.bound) if arch.bound > 0 else z


def check_format(kind, dev, n=16, n_thr=512, reps=3):
    fmt = Format(kind, gmn_bound=8.0, gmn_norm=True) if kind == "gmn" else Format(kind)
    g = torch.Generator(device=dev).manual_seed(0)
    res = {"kind": kind, "config": fmt.config()}
    A = fmt.init(n, g, dev) * (1 + torch.rand(n, 1, generator=g, device=dev))
    # make readers less trivial: random scale + saturating readout bias spread
    A[:, fmt.b_out_idx] = torch.randn(n, generator=g, device=dev)
    O = torch.cat([fmt.init(n, g, dev), fmt.rocks(2, g, dev)[0], A], 0)
    K = O.shape[0]
    sig = fmt.random_sigmas(n, g, dev)
    Ap = fmt.permute(A, sig)
    with torch.no_grad():
        p1 = fmt.pc(A.repeat_interleave(K, 0), O.repeat(n, 1)).view(n, K)
        p2 = fmt.pc(Ap.repeat_interleave(K, 0), O.repeat(n, 1)).view(n, K)
        res["perm_same_player_max_dP"] = float((p1 - p2).abs().max())
        R = fmt.init(n, g, dev)
        R[:, fmt.b_out_idx] = 0.0
        q1 = fmt.pc(R.repeat_interleave(n, 0), A.repeat(n, 1))
        q2 = fmt.pc(R.repeat_interleave(n, 0), Ap.repeat(n, 1))
        res["perm_reading_max_dP"] = float((q1 - q2).abs().max())
        res["perm_reading_max_dlogit"] = float((fmt.logits_nograd(R.repeat_interleave(n, 0), A.repeat(n, 1))
                                                - fmt.logits_nograd(R.repeat_interleave(n, 0), Ap.repeat(n, 1))).abs().max())
        res["perm_code_rel_dist_min"] = float(((Ap - A).norm(dim=1) / A.norm(dim=1)).min())
        res["logit_std_random_pairs"] = float(fmt.logits_nograd(R.repeat_interleave(n, 0), O[:n].repeat(n, 1)).std())
    # gradcheck in float64 on 2 pairs, 6 random coordinates each path
    W = A[:2].double().clone().requires_grad_(True)
    X = O[:2].double().clone().requires_grad_(True)
    if kind == "gmn":
        fmt.arch._dev_cache = {}
        G = fmt.arch._G(W.device)
        for k in list(G):
            if G[k].is_floating_point():
                G[k] = G[k].double()
    lg = fmt.logits(W, X).sum()
    gW, gX = torch.autograd.grad(lg, [W, X])
    errs = []
    for (T, gT) in [(W, gW), (X, gX)]:
        for _ in range(6):
            j = int(torch.randint(0, fmt.P, (1,), generator=torch.Generator().manual_seed(len(errs))))
            if kind == "gru_canon" and T is X:
                pass
            e = torch.zeros_like(T)
            e[:, j] = 1e-6
            with torch.no_grad():
                fd = (fmt.logits(W + (e if T is W else 0), X + (e if T is X else 0)).sum()
                      - fmt.logits(W - (e if T is W else 0), X - (e if T is X else 0)).sum()) / 2e-6
            errs.append(float((fd - gT[:, j].sum()).abs() / (gT.abs().max() + 1e-12)))
    res["gradcheck_max_err_rel_to_max_grad"] = max(errs)
    if kind == "gmn":
        with torch.no_grad():
            a = fmt.arch.logits(W.detach(), X.detach())
            b = naive_gmn_logits(fmt.arch, W.detach(), X.detach())
            big = fmt.arch.logits(W.detach() * 30, X.detach())
            braw = fmt.arch.logits(W.detach() * 30, X.detach(), raw=True)
        res["gmn_vs_naive_max_abs"] = float((a - b).abs().max())
        res["gmn_bound_check"] = {"scaled_reader_logit": big.tolist(), "raw": braw.tolist(),
                                  "max_abs_logit": float(big.abs().max()), "bound": fmt.arch.bound}
        fmt.arch._dev_cache = {}
    # throughput
    Wt = fmt.init(n_thr, g, dev)
    Xt = fmt.init(n_thr, g, dev)
    for mode in ["fwd", "fwdbwd"]:
        ts = []
        for r in range(reps + 1):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            if mode == "fwd":
                fmt.pc(Wt, Xt)
            else:
                pair_grads(fmt, Wt, Xt)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if r:
                ts.append(time.time() - t0)
        res[f"reads_per_s_{mode}"] = n_thr / (sum(ts) / len(ts))
    if dev.type == "cuda":
        res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", default="gru_canon,gmn")
    ap.add_argument("--n_thr", type=int, default=512)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"device": str(dev), "torch": torch.__version__, "threads": torch.get_num_threads(),
           "cuda_name": torch.cuda.get_device_name() if dev.type == "cuda" else None, "formats": {}}
    for k in args.formats.split(","):
        out["formats"][k] = check_format(k, dev, n_thr=args.n_thr)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)
    print("[verify] done", flush=True)


if __name__ == "__main__":
    main()
