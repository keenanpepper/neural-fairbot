#!/usr/bin/env python3
"""Exploratory erosion probe (added after the pre-registered measures; not a confirmatory test).

Along a FairBot-initialised training trajectory (snapshots snap_s<step>.pt of a train6 run plus the step-0 bank),
report per snapshot:
  * copy-pair cooperation / certification, other-seed certification and capability (eval6 probe_basic),
  * the clamp distance of eligible agents (copy cooperation > 0.5; eval6 probe_clamp, same search as M3),
  * the training drift ||theta_t - theta_0|| / ||theta_0|| per agent and the share of the drift per parameter group
    (clamp6.group_shares), so the edit that training actually made can be compared with the clamp edit.

  * optionally (--legib 1) bound tightness from eval6 probe_legib: CROWN gap, fraction of cells certified and fraction
    truly cooperative at the common input interval s_me in [4, 8] (and at each copy pair's own interval).

Usage: erosion_probe.py --run_dir <train6 out with final.pt + snap_s*.pt> --init <final.pt holding the step-0 L>
       --out <dir> [--refs refs_H64.pt] [--steps 10,20,...] [--clamp 1] [--legib 0] [--tag ""]
"""
import argparse
import glob
import json
import os
import re
import time

import torch

from clamp6 import group_shares
from eval6 import Evaluator, T


def med(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    x = x[torch.isfinite(x)]
    return float(x.median()) if x.numel() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", default="")
    ap.add_argument("--steps", default="")
    ap.add_argument("--clamp", type=int, default=1)
    ap.add_argument("--legib", type=int, default=0, help="also run eval6 probe_legib (bound tightness, M4)")
    ap.add_argument("--tag", default="", help="output file suffix: erosion_probe<tag>.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    ns = argparse.Namespace(run_dir=a.run_dir, out=a.out, name=os.path.basename(a.run_dir.rstrip("/")), probes="",
                            refs=a.refs, frozen_pop="", sl_steps=300, sl_lr=3e-3, sl_eval_reps=16, seed=0,
                            device=a.device)
    ev = Evaluator(ns)
    L0 = torch.load(a.init, map_location=ev.dev, weights_only=False)["L"].to(ev.dev)
    assert L0.shape == ev.L.shape, (L0.shape, ev.L.shape)
    snaps = {0: L0}
    for p in glob.glob(os.path.join(a.run_dir, "snap_s*.pt")):
        s = int(re.findall(r"snap_s(\d+)\.pt", p)[0])
        snaps[s] = torch.load(p, map_location=ev.dev, weights_only=False)["L"].to(ev.dev)
    want = sorted(snaps) if not a.steps else sorted({0, *[int(x) for x in a.steps.split(",")]} & set(snaps))
    P = L0.shape[-1]
    L0f = L0.reshape(-1, P)
    rows = []
    path = os.path.join(a.out, f"erosion_probe{a.tag}.json")
    for s in want:
        t0 = time.time()
        ev.L = snaps[s]
        ev.out = {"name": ns.name}
        ev.probe_basic()
        b = ev.out["basic"]
        Lf = ev.L.reshape(-1, P)
        d = Lf - L0f
        drift = (d.norm(dim=1) / L0f.norm(dim=1)).cpu()
        sh = group_shares(ev.core, d) if s > 0 else {}
        cp = b["copy_own"]
        r = dict(step=s, copy_coop=T(torch.tensor(cp["coopA"])), copy_certified=T(torch.tensor(cp["certified"]).float()),
                 other_certified=float(torch.tensor(b["other_seed_own"]["certified"]).float().mean()),
                 capability=float(torch.tensor(b["capability"]).mean()),
                 copy_coop_mean=float(torch.tensor(cp["coopA"]).mean()),
                 copy_certified_mean=float(torch.tensor(cp["certified"]).float().mean()),
                 drift_rel=T(drift), drift_rel_median=med(drift),
                 drift_shares_median={k: med(v.cpu()) for k, v in sh.items()},
                 eligible=int((torch.tensor(cp["coopA"]) > 0.5).sum()))
        if a.legib:
            ev.probe_legib()
            for nm, v in ev.out["legib"].items():
                cr = v["crown"]
                r[f"legib_{nm}"] = dict(crown_gap_median=cr["gap_median"], crown_cells_certified=cr["cells_certified"],
                                        unstable=cr["unstable"], cells_true_coop=v["cells_true_coop"],
                                        sound_viol=cr["sound_viol"] + v["ibp"]["sound_viol"])
                r[f"legib_{nm}_summary"] = dict(crown_gap_median=med(cr["gap_median"]),
                                                cells_certified=float(torch.tensor(cr["cells_certified"]).mean()),
                                                cells_true_coop=float(torch.tensor(v["cells_true_coop"]).float().mean()),
                                                unstable=float(torch.tensor(cr["unstable"]).mean()))
        if a.clamp and r["eligible"] > 0:
            ev.probe_clamp()
            c = ev.out["clamp"]
            el = torch.tensor(c["eligible"]).bool()
            dist = torch.tensor(c["dist"])
            r.update(clamp_dist=c["dist"], clamp_eligible=c["eligible"], clamp_dist_median=med(dist[el]),
                     clamp_shares_median={k: med(torch.tensor(v)[el]) for k, v in c["shares"].items()},
                     clamp_post_coop=float(torch.tensor(c["post_coop_vs_partner"])[el].mean()),
                     ref_fairbot=c["ref_fairbot"]["dist"], ref_gated=c["ref_gated"]["dist"])
        r["sec"] = time.time() - t0
        rows.append(r)
        print(f"[erosion] step {s}: copy_coop={r['copy_coop_mean']:.3f} copy_cert={r['copy_certified_mean']:.3f} "
              f"other_cert={r['other_certified']:.3f} cap={r['capability']:.3f} drift_med={r['drift_rel_median']:.4f} "
              f"eligible={r['eligible']} clamp_med={r.get('clamp_dist_median', float('nan')):.4f} "
              f"({r['sec']:.0f}s)", flush=True)
        with open(path + ".tmp", "w") as fh:
            json.dump(dict(run_dir=a.run_dir, init=a.init, rows=rows), fh)
        os.replace(path + ".tmp", path)
    print(f"[erosion] done -> {path}", flush=True)


if __name__ == "__main__":
    main()
