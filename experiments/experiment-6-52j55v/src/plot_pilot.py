"""Pilot figure data from analyze6 output (results/pilot/*) and raw pilot files (results/pilot_raw/<run>/).

Writes figures/<name>/data.json (plot-ready, incl. labels and colours) and then runs figures/<name>/plot.py, which
rebuilds the render from that data alone:
  pilot_fbinit_trajectories   FairBot-initialised runs: copy-map cooperative fixed point, F(8), certified cooperation
                              in cross pairs and capability against training step (log x).
  pilot_final_by_condition    final-step certified cooperation, copy cooperation and capability for every pilot run.
  pilot_copy_map_init         median copy-pair map F(u) at initialisation, FairBot vs random init.
  pilot_copy_map_erosion      median copy-pair map of the FairBot-initialised IBP-cert run at steps 1/20/40/100.
Run from the experiment dir: uv run python src/plot_pilot.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import statistics
import subprocess
import sys

from plotly.colors import sample_colorscale
from silico_figures import SEQUENTIAL

SRC = "results/pilot"
RAW = "results/pilot_raw"
COL = json.load(open("figures/entity_colors.json"))
COND = {"Bcert": "IBP-cert", "Ncert": "Norm-cert", "Scheck": "Sample-check", "V0": "No verifier"}


def cond_of(run):
    return COND[run.split("-")[0]]


def label_of(run):
    c = cond_of(run)
    if run.endswith("-xonly"):
        return c + ", cross-play only"
    if "-w2500" in run:
        return c + ", optimistic warm-up"
    return c


def color_of(run):
    return COL.get(label_of(run), COL[cond_of(run)])


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def median_cols(F):
    return [statistics.median(col) for col in zip(*F)]


def write_bundle(name, data):
    d = os.path.join("figures", name)
    os.makedirs(d, exist_ok=True)
    json.dump(data, open(os.path.join(d, "data.json"), "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(d, "plot.py")], check=True)


def trajectories():
    rows = list(csv.DictReader(open(os.path.join(SRC, "curves.csv"))))
    fbi = sorted({r["run"] for r in rows if "-fbi" in r["run"]})
    panels = [dict(key="map_coop_fp_frac", title="Coop. fixed point (frac.)", range=[-0.03, 1.03], verifier=True),
              dict(key="map_F8_median", title="F(8), median", range=None, verifier=True),
              dict(key="certified_coop", title="Certified coop.", range=[-0.03, 1.03], verifier=False),
              dict(key="capability", title="Capability", range=[-0.03, 1.03], verifier=False)]
    series = []
    for run in fbi:
        rr = sorted((r for r in rows if r["run"] == run), key=lambda r: int(r["step"]))
        s = dict(run=run, label=label_of(run), color=color_of(run), dash="dash" if run.endswith("-xonly") else "solid",
                 step=[int(r["step"]) for r in rr])
        for p in panels:
            y = [fnum(r.get(p["key"])) for r in rr]
            if p["verifier"] and cond_of(run) == "No verifier":
                y = [None] * len(y)  # no verifier, so the copy map is undefined
            s[p["key"]] = y
        series.append(s)
    write_bundle("pilot_fbinit_trajectories", dict(
        panels=panels, series=series, source="results/pilot/curves.csv",
        alt="Four stacked panels against training step on a log axis for the FairBot-initialised pilot runs: fraction "
            "of copy pairs with a cooperative fixed point, median copy-map value at the cooperative end F(8), "
            "certified cooperation in cross pairs, and capability."))


def final_by_condition():
    tab = json.load(open(os.path.join(SRC, "table.json")))
    by = {t["name"]: t for t in tab}
    order = [r for r in ["Bcert", "Bcert-w2500", "Ncert", "Scheck", "V0", "Bcert-fbi", "Bcert-fbi-xonly", "Ncert-fbi",
                         "Scheck-fbi", "V0-fbi"] if r in by]
    mets = [("m1_copy_certified", "Certified coop., copy pairs"), ("copy_coop", "Cooperation, copy pairs"),
            ("capability", "Capability")]
    metrics = [dict(key=k, title=t, y=[fnum(by[r].get(k)) for r in order],
                    lo=[fnum(by[r].get(k + "_lo")) for r in order],
                    hi=[fnum(by[r].get(k + "_hi")) for r in order]) for k, t in mets]
    write_bundle("pilot_final_by_condition", dict(
        run=order, xlabels=[("FairBot init: " if "-fbi" in r else "Scratch: ") + label_of(r) for r in order],
        colors=[COL[cond_of(r)] for r in order], metrics=metrics, source="results/pilot/table.json",
        alt="Bars of final certified cooperation and cooperation in copy pairs and capability for each pilot run, with "
            "seed-cluster bootstrap intervals where available."))


def copy_map_init():
    rows = []
    for title, runs in (("F(u), FairBot init", ["Bcert-fbi", "Scheck-fbi", "Ncert-fbi"]),
                        ("F(u), random init", ["Bcert", "Scheck", "Ncert"])):
        series = []
        for run in runs:
            m = json.load(open(os.path.join(RAW, run, "map_init.json")))
            series.append(dict(run=run, label=cond_of(run), color=COL[cond_of(run)], u=m["u_grid"],
                               F_median=median_cols(m["map_F"]), F_all=m["map_F"]))
        rows.append(dict(title=title, series=series))
    write_bundle("pilot_copy_map_init", dict(
        rows=rows, source="results/pilot_raw/<run>/map_init.json",
        alt="Median copy-pair verification map F(u) at initialisation for IBP-cert, Sample-check and Norm-cert, with "
            "the diagonal F(u) = u; top panel FairBot-initialised cores, bottom panel randomly initialised cores."))


def copy_map_erosion():
    H = [json.loads(line) for line in open(os.path.join(RAW, "Bcert-fbi", "fp_hist.jsonl"))]
    u = json.load(open(os.path.join(RAW, "Bcert-fbi", "map_init.json")))["u_grid"]
    steps = [1, 20, 40, 100]
    cols = sample_colorscale(SEQUENTIAL, [0.25 + 0.75 * i / (len(steps) - 1) for i in range(len(steps))])
    series = []
    for s, c in zip(steps, cols):
        h = next(x for x in H if x["step"] == s)
        series.append(dict(step=s, color=c, u=u, F_median=median_cols(h["map_F"]),
                           coop_fp_frac=sum(x > 0 for x in h["map_u"]) / len(h["map_u"])))
    write_bundle("pilot_copy_map_erosion", dict(
        series=series, source="results/pilot_raw/Bcert-fbi/fp_hist.jsonl",
        alt="Median copy-pair verification map F(u) of the FairBot-initialised IBP-cert population at training steps "
            "1 to 100, with the diagonal F(u) = u."))


if __name__ == "__main__":
    trajectories()
    final_by_condition()
    copy_map_init()
    copy_map_erosion()
