"""Package a bank of cores [N, P] as a frozen population file [S, NL, P] usable by train6 --frozen_pop / eval6.

Used for the exploratory successor host made of supervised FairBot cores (build_init.py bank): seed s takes rows
s * nl .. s * nl + nl - 1, so the hosts of different successor seeds are disjoint.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import Core, Game  # noqa: E402
from world6 import World6  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--nl", type=int, default=8)
    ap.add_argument("--mode", default="ibp")
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--rho", type=float, default=0.5)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    B = torch.load(a.bank, map_location="cpu")
    B = B["L"].reshape(-1, B["L"].shape[-1]) if isinstance(B, dict) else B
    n = len(seeds) * a.nl
    assert B.shape[0] >= n, f"bank has {B.shape[0]} cores, need {n}"
    L = B[:n].reshape(len(seeds), a.nl, -1).clone()
    w = World6(a.mode, Game(rho=a.rho), Core(a.H), bound="crown")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(L=L, step=0, args=dict(source_bank=a.bank), world=w.config(), seeds=seeds), a.out)
    print(f"[make_pop] {tuple(L.shape)} from {a.bank} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
