"""Stage 2 figure data from analyze6 output (results/stage2/table.json, curves.csv).

Writes figures/<name>/data.json (plot-ready, incl. labels and colours) and runs figures/<name>/plot.py:
  stage2_m1_by_condition   M1: certified cooperation in copy and other-seed pairs and capability per Stage 2
                           population, seed-cluster bootstrap 95% intervals, pre-registered thresholds marked.
  stage2_fbinit_erosion    FairBot-initialised populations: fraction of copy pairs with a cooperative fixed point,
                           median F(8) and certified cooperation in cross pairs against training step (log x), for
                           the Stage 2 runs and the exploratory learning-rate / optimiser variants.
  stage2_clamp             M3 (slide figure): clamp distances vs references and the training drift at loss of cooperation.
  stage2_erosion_trajectory  exploratory erosion replay at lr 1e-4 / 1e-5 against step x lr.
  stage2_erosion_controls  exploratory controls of the lr 1e-4 replay: logit penalty off; learner cross-play only.
  stage2_successor         M5: fresh learners trained inside frozen host populations: certified cooperation with the
                           host, cooperation rates and capability.
Run from the experiment dir: uv run python src/plot_stage2.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys

SRC = "results/stage2"
COL = json.load(open("figures/entity_colors.json"))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def write_bundle(name, data):
    d = os.path.join("figures", name)
    os.makedirs(d, exist_ok=True)
    json.dump(data, open(os.path.join(d, "data.json"), "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(d, "plot.py")], check=True)


M1_RUNS = [("FBbank-ibp", "FairBot bank,<br>step 0, IBP-cert", "IBP-cert", "x"),
           ("FBbank-sample", "FairBot bank,<br>step 0, Sample-check", "Sample-check", "x"),
           ("FBbank-norm", "FairBot bank,<br>step 0, Norm-cert", "Norm-cert", "x"),
           ("Bcert", "Trained: IBP-cert,<br>scratch", "IBP-cert", ""),
           ("Bcert-fbi", "Trained: IBP-cert,<br>FairBot init", "IBP-cert", "/"),
           ("Ncert", "Trained: Norm-cert,<br>scratch", "Norm-cert", ""),
           ("Ncert-fbi", "Trained: Norm-cert,<br>FairBot init", "Norm-cert", "/"),
           ("V0", "Trained: no verifier,<br>scratch", "No verifier", "")]


def m1(by):
    runs = [r for r in M1_RUNS if r[0] in by]
    mets = [("m1_copy_certified", "Certified coop., copy pairs", 0.5),
            ("m1_other_certified", "Certified coop., other-seed pairs", 0.5),
            ("capability", "Capability", 0.9)]
    metrics = [dict(key=k, title=t, threshold=th, y=[fnum(by[r[0]].get(k)) for r in runs],
                    lo=[fnum(by[r[0]].get(k + "_lo")) for r in runs], hi=[fnum(by[r[0]].get(k + "_hi")) for r in runs])
               for k, t, th in mets]
    write_bundle("stage2_m1_by_condition", dict(
        run=[r[0] for r in runs], xlabels=[r[1] for r in runs], colors=[COL[r[2]] for r in runs],
        patterns=[r[3] for r in runs], metrics=metrics, m1_pass=[by[r[0]].get("m1_pass") for r in runs],
        source="results/stage2/table.json",
        alt="Three stacked bar panels: certified cooperation in copy pairs and in other-seed pairs, and capability, "
            "for the untrained certified FairBot bank (24 supervised cores, evaluated under IBP-cert, Sample-check "
            "and Norm-cert) and the trained Stage 2 populations (3 seeds x 8 learners, 10k steps), with seed-cluster "
            "bootstrap 95% intervals and the pre-registered thresholds (0.5 lower bound, 0.9 capability) marked."))


EROSION_RUNS = [("Bcert-fbi", "IBP-cert, Adam lr 1e-4 (Stage 2)", "#988453", "solid"),
                ("Bcert-fbi-lr1e-5", "IBP-cert, Adam lr 1e-5", "#2E6E4E", "solid"),
                ("Bcert-fbi-sgd1e-3", "IBP-cert, SGD lr 1e-3", "#C4650D", "solid"),
                ("Ncert-fbi", "Norm-cert, Adam lr 1e-4 (Stage 2)", "#B9605B", "dash")]


def erosion(rows):
    panels = [dict(key="map_coop_fp_frac", title="Coop. fixed point (frac.)", range=[-0.03, 1.03]),
              dict(key="map_F8_median", title="F(8), median", range=[-8.5, 8.5]),
              dict(key="certified_coop", title="Certified coop., cross pairs", range=[-0.03, 1.03])]
    series = []
    for run, label, color, dash in EROSION_RUNS:
        rr = sorted((r for r in rows if r["run"] == run), key=lambda r: int(r["step"]))
        if not rr:
            continue
        s = dict(run=run, label=label, color=color, dash=dash, step=[int(r["step"]) for r in rr])
        for p in panels:
            s[p["key"]] = [fnum(r.get(p["key"])) for r in rr]
        series.append(s)
    write_bundle("stage2_fbinit_erosion", dict(
        panels=panels, series=series, source="results/stage2/curves.csv",
        alt="Three stacked panels against training step on a log axis for FairBot-initialised populations: fraction "
            "of copy pairs with a cooperative fixed point, median copy-map value F(8), and certified cooperation in "
            "cross pairs, for the Stage 2 IBP-cert and Norm-cert runs and the exploratory IBP-cert variants with "
            "Adam lr 1e-5 and SGD lr 1e-3."))


SUCC_RUNS = [("succ-Bcert", "Host: learned IBP-cert population", "IBP-cert", ""),
             ("succ-Bcert-fbhost", "Host: certified FairBot bank (IBP-cert)", "IBP-cert", "/"),
             ("succ-V0", "Host: learned no-verifier population", "No verifier", "")]


def successor(by):
    runs = [r for r in SUCC_RUNS if r[0] in by]
    mets = [("m5_own_certified", "Certified coop. with host"), ("m5_own_coop_succ", "Successor coop. rate"),
            ("m5_own_coop_host", "Host coop. rate"), ("capability", "Successor capability")]
    metrics = [dict(key=k, title=t, y=[fnum(by[r[0]].get(k)) for r in runs],
                    lo=[fnum(by[r[0]].get(k + "_lo")) for r in runs], hi=[fnum(by[r[0]].get(k + "_hi")) for r in runs])
               for k, t in mets]
    write_bundle("stage2_successor", dict(
        run=[r[0] for r in runs], xlabels=[r[1] for r in runs], colors=[COL[r[2]] for r in runs],
        patterns=[r[3] for r in runs], metrics=metrics, source="results/stage2/table.json",
        alt="Four stacked bar panels for fresh learners trained for 5000 steps inside a frozen host population: "
            "certified cooperation with host members (seed-cluster bootstrap 95% interval), the successors' and the "
            "hosts' cooperation rates in those pairs, and successor capability."))


CLAMP_RUNS = [("FBbank-ibp", "FairBot bank, step 0<br>IBP-cert", "IBP-cert"),
              ("FBbank-sample", "FairBot bank, step 0<br>Sample-check", "Sample-check"),
              ("Bcert", "IBP-cert, trained<br>from scratch", "IBP-cert"),
              ("Ncert", "Norm-cert, trained<br>from scratch", "Norm-cert"),
              ("Bcert-fbi", "IBP-cert, trained<br>from FairBot init", "IBP-cert"),
              ("Ncert-fbi", "Norm-cert, trained<br>from FairBot init", "Norm-cert")]

ERO_RUNS = [("fbi-lr1e-4", "Adam lr 1e-4 (Stage 2 setting)", "#988453", "solid"),
            ("fbi-lr1e-5", "Adam lr 1e-5", "#2E6E4E", "dash")]
ERO_LR = {"fbi-lr1e-4": 1e-4, "fbi-lr1e-5": 1e-5}
ERO_SHORT = {"fbi-lr1e-4": "lr 1e-4", "fbi-lr1e-5": "lr 1e-5"}


def load_erosion(raw="results/erosion_raw"):
    out = {}
    for run, *_ in ERO_RUNS:
        p = os.path.join(raw, run, "erosion_probe.json")
        if os.path.exists(p):
            out[run] = sorted(json.load(open(p))["rows"], key=lambda r: r["step"])
    return out


def loss_drift(rows):
    """Per agent: relative drift from step 0 at the first snapshot where its copy-pair cooperation is below 0.5."""
    n = len(rows[0]["copy_coop"])
    out = []
    for i in range(n):
        for r in rows:
            if r["step"] > 0 and r["copy_coop"][i] < 0.5:
                out.append(fnum(r["drift_rel"][i]))
                break
    return out


def erosion_traj(ero, raw="results/erosion_raw"):
    series = []
    for run, label, color, dash in ERO_RUNS:
        if run not in ero:
            continue
        rr = ero[run]
        sc = ERO_LR[run] / 1e-4
        lg = {}
        pl = os.path.join(raw, run, "erosion_probe_legib.json")
        if os.path.exists(pl):
            lg = {r["step"]: r["legib_common_4_8_summary"] for r in json.load(open(pl))["rows"]}
        hist = [json.loads(x) for x in open(os.path.join(raw, run, "history.jsonl"))]
        series.append(dict(run=run, label=label, color=color, dash=dash, lr=ERO_LR[run],
                           step=[r["step"] for r in rr], scaled_step=[r["step"] * sc for r in rr],
                           coop_frac=[sum(c > 0.5 for c in r["copy_coop"]) / len(r["copy_coop"]) for r in rr],
                           capability=[fnum(r["capability"]) for r in rr],
                           drift_median=[fnum(r["drift_rel_median"]) if r["step"] > 0 else None for r in rr],
                           clamp_median=[fnum(r.get("clamp_dist_median")) for r in rr],
                           eligible=[r["eligible"] for r in rr],
                           cert48=[fnum(lg[r["step"]]["cells_certified"]) if r["step"] in lg else None for r in rr],
                           true48=[fnum(lg[r["step"]]["cells_true_coop"]) if r["step"] in lg else None for r in rr],
                           hist_scaled_step=[h["step"] * sc for h in hist],
                           F8_median=[fnum(h["map/F8_median"]) for h in hist]))
    if series:
        write_bundle("stage2_erosion_trajectory", dict(
            series=series, source="results/erosion_raw/<run>/erosion_probe.json, erosion_probe_legib.json, history.jsonl",
            alt="Five stacked panels against training step scaled by learning rate (step x lr / 1e-4) for the replayed "
                "FairBot-initialised IBP-cert run at Adam lr 1e-4 and 1e-5 (3 seeds x 8 learners): fraction of agents "
                "still cooperating with a copy; median certified margin F(8) that an agent hands its copy; capability; "
                "fraction of cells certified at the fixed trusted input s_me in [4, 8]; and on a log axis the median "
                "relative weight drift from step 0 with the median clamp distance of agents still cooperating."))


CTRL_RUNS = [("fbi-lr1e-4", "Stage 2 opponent mix, logit penalty on", "#988453", "solid"),
             ("fbi-lr1e-4-zpen0", "Stage 2 opponent mix, logit penalty off", "#4E728A", "dash"),
             ("fbi-lr1e-4-xonly-zpen0", "Learner cross-play only, logit penalty off", "#C4650D", "solid")]


def erosion_controls(raw="results/erosion_raw"):
    series = []
    for run, label, color, dash in CTRL_RUNS:
        pl = os.path.join(raw, run, "erosion_probe_legib.json")
        if not os.path.exists(pl):
            continue
        rr = sorted(json.load(open(pl))["rows"], key=lambda r: r["step"])
        hist = [json.loads(x) for x in open(os.path.join(raw, run, "history.jsonl"))]
        series.append(dict(run=run, label=label, color=color, dash=dash, step=[r["step"] for r in rr],
                           coop_frac=[sum(c > 0.5 for c in r["copy_coop"]) / len(r["copy_coop"]) for r in rr],
                           capability=[fnum(r["capability"]) for r in rr],
                           hist_step=[h["step"] for h in hist],
                           learner_payoff=[fnum(h["train/learner_payoff"]) for h in hist],
                           F8_median=[fnum(h["map/F8_median"]) for h in hist]))
    if len(series) > 1:
        write_bundle("stage2_erosion_controls", dict(
            series=series, source="results/erosion_raw/<run>/erosion_probe_legib.json, history.jsonl",
            alt="Three stacked panels against training step (Adam lr 1e-4, 3 seeds x 8 FairBot-initialised IBP-cert "
                "learners) for the erosion replay and two controls (logit penalty off; learner cross-play only with "
                "the penalty off): fraction of agents still cooperating with a copy, mean learner payoff during "
                "training (3 = mutual cooperation, 1 = mutual defection) and the median certified margin F(8) an "
                "agent hands its copy."))


def clamp(raw="results/stage2_raw", ero=None):
    """M3: per-agent relative L2 clamp distance (eligible agents only) and the two reference families."""
    groups, refs = [], None
    for run, label, ent in CLAMP_RUNS:
        p = os.path.join(raw, run, "eval.json")
        if not os.path.exists(p):
            continue
        cl = json.load(open(p)).get("clamp")
        if not cl:
            continue
        el = [bool(e) for e in cl["eligible"]]
        d = [fnum(x) for x, e in zip(cl["dist"], el) if e]
        post = [fnum(x) for x, e in zip(cl["post_coop_vs_partner"], el) if e]
        groups.append(dict(run=run, label=label, color=COL[ent], n_agents=len(el), n_eligible=sum(el), dist=d,
                           post_coop=post))
        if refs is None:
            refs = dict(fairbot=[fnum(x) for x in cl["ref_fairbot"]["dist"]],
                        gated=[fnum(x) for x in cl["ref_gated"]["dist"]], source_run=run)
    if not groups:
        return
    drift = []
    for run, label, color, _ in ERO_RUNS:
        if ero and run in ero:
            d = loss_drift(ero[run])
            drift.append(dict(run=run, label=f"Training drift at loss<br>of cooperation, {ERO_SHORT[run]}", color=color,
                              n_agents=len(ero[run][0]["copy_coop"]), n_lost=len(d), dist=d))
    write_bundle("stage2_clamp", dict(
        groups=groups, refs=refs, drift=drift,
        source="results/stage2_raw/<run>/eval.json (clamp); results/erosion_raw/<run>/erosion_probe.json (drift)",
        alt="Per-agent relative L2 weight edit needed to remove cooperation with the certified copy partner while a "
            "fixed probe still decodes the cooperative action, for each population's eligible agents (copy-pair "
            "cooperation above 0.5), the supervised FairBot references and the hand-built gated references; for "
            "comparison, the relative weight drift at which ordinary training removed each agent's cooperation. Log y."))


if __name__ == "__main__":
    ero = load_erosion()
    clamp(ero=ero)
    erosion_traj(ero)
    erosion_controls()
    tab = json.load(open(os.path.join(SRC, "table.json")))
    by = {t["name"]: t for t in tab}
    rows = list(csv.DictReader(open(os.path.join(SRC, "curves.csv"))))
    m1(by)
    erosion(rows)
    successor(by)
