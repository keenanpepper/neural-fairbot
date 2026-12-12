#!/usr/bin/env python3
"""(round 8) Bank repair before the Part S runs that need it (decision recorded in checkpoint 'hp recipe replaced'):
  hp2  (replaces hp, which produced 0/160 copy-certified cores) and w48b (+ merge with w48 -> w48all, since w48 kept
  only 47/160 and 3 seeds x 32 founders need 96), trained concurrently; then the generation-0 cross-recipe check
  (xrec8 gen0_banks) over the final Part S banks. Usage: bankfix8.py OUT_BANK_DIR XREC_DIR R7_DIR
Idempotent: bank8 skips banks that already exist, and the merge and the gen-0 check are skipped when their outputs
exist, so the Part S task-1 job can rerun it as a guard in case task 0 hit its time limit before finishing it.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    bank, xdir, r7 = sys.argv[1:4]
    py = sys.executable
    t0 = time.time()
    ps = [subprocess.Popen([py, os.path.join(HERE, "bank8.py"), "--recipe", r, "--out", bank, "--n", n])
          for r, n in (("hp2", "256"), ("w48b", "320"))]
    rcs = [p.wait() for p in ps]
    print(f"[bankfix] hp2/w48b rc={rcs} ({time.time() - t0:.0f}s)", flush=True)
    if os.path.exists(os.path.join(bank, "w48all_bank.json")):
        print("[bankfix] w48all exists", flush=True)
        r = subprocess.CompletedProcess([], 0)
    else:
        r = subprocess.run([py, os.path.join(HERE, "bank8.py"), "--recipe", "w48all", "--merge", "w48,w48b", "--out",
                            bank])
        print(f"[bankfix] merge rc={r.returncode}", flush=True)
    if os.path.exists(os.path.join(xdir, "gen0_banks.json")):
        print(f"[bankfix] {xdir}/gen0_banks.json exists ({time.time() - t0:.0f}s)", flush=True)
        sys.exit(max(rcs + [r.returncode]))
    import torch

    def halves(path, cap):
        # two disjoint row ranges of up to `cap` rows each (hp2 kept only 18 cores -> 9 + 9)
        b = torch.load(path, map_location="cpu", weights_only=False)
        n = (b["theta"] if isinstance(b, dict) else b).shape[0]
        h = min(cap, n // 2)
        return f"0-{h}", f"{h}-{2 * h}"

    sets = [f"base-r7a=64:{r7}/bank/fb_bank.pt:0-32", f"base-r7b=64:{r7}/bank/fb_bank.pt:32-64"]
    for nm, rb, arch in (("w48", "w48all", "48"), ("w96", "w96", "96"), ("d3", "d3", "64x64x64"), ("hp", "hp2", "64"),
                         ("b64x", "b64x", "64"), ("pb", "pb", "64")):
        p = f"{bank}/{rb}_bank.pt"
        ra, rb_ = halves(os.path.expandvars(p), 16 if nm == "pb" else 32)
        sets += [f"{nm}-a={arch}:{p}:{ra}", f"{nm}-b={arch}:{p}:{rb_}"]
    cmd = [py, os.path.join(HERE, "xrec8.py"), "--out", xdir, "--name", "gen0_banks", "--max_n", "32", "--M", "32"]
    for s in sets:
        cmd += ["--set", s]
    r2 = subprocess.run(cmd)
    print(f"[bankfix] xrec gen0 rc={r2.returncode} ({time.time() - t0:.0f}s)", flush=True)
    sys.exit(max(rcs + [r.returncode, r2.returncode]))


if __name__ == "__main__":
    main()
