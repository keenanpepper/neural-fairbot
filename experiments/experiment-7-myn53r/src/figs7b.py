"""Round-7 post-hoc follow-up figures (Plotly bundles under figures/<name>/ with data.json, standalone plot.py, alt).

Usage (pod-side, experiment dir):
  uv run python src/figs7b.py --out figures
Inputs: results/main/{convention7.json, followup7.json}, results/abl/{followup7.json, ablation_summary.json,
curves_abl.csv, eval7.json}. All figures here are post hoc (planner follow-ups and the ancestor-anchor ablation).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figs7 import COL, SRC_BAND, emit, fnum  # noqa: E402

CC = {"orig": COL["sel"], "noinv": "#7495AB", "anc": "#2E6E4E", "imm": "#988453", "bank": "#31362E",
      "sur": COL["grad-sur"], "open": COL["grad-open"], "naive": "#84713A"}
CL = {"orig": "Selection (original)", "noinv": "Selection, invaders off", "anc": "Selection + frozen ancestors",
      "imm": "Selection + immortal ancestors"}

# --------------------------------------------------------------------------------------------- figure sources
SRC_COPY = '''
def build(data):
    fig = go.Figure()
    g = data["grid"]
    fig.add_trace(go.Scatter(x=[-8, 8], y=[-8, 8], mode="lines", name="F(u) = u (fixed points lie here)",
                             line=dict(color="#9A9A94", width=1.2, dash="dot"), hoverinfo="skip"))
    for s in data["series"]:
        fill = "rgba(%d,%d,%d,0.16)" % tuple(int(s["color"][i:i + 2], 16) for i in (1, 3, 5))
        fig.add_trace(go.Scatter(x=g + g[::-1], y=s["hi"] + s["lo"][::-1], fill="toself", fillcolor=fill, mode="lines",
                                 line=dict(width=0), hoverinfo="skip", showlegend=False, legendgroup=s["label"]))
        fig.add_trace(go.Scatter(x=g, y=s["mid"], mode="lines+markers", name=s["label"], legendgroup=s["label"],
                                 line=dict(color=s["color"], width=2.5), marker=dict(size=5),
                                 hovertemplate="%{fullData.name}<br>input u = %{x}: F(u) = %{y:.3f}<extra></extra>"))
    add_reference_line(fig, y=data["bank_on_sel"], label="bank's top bound on selected agents (median %.2f)" % data["bank_on_sel"],
                       label_position="left")
    fig.update_xaxes(title_text="Certificate input u fed to both copies", range=[-8.4, 8.4])
    fig.update_yaxes(title_text="Certified bound F(u) returned", range=[-8.6, 6.2])
    fig.update_layout(legend=dict(orientation="h", y=-0.22))
    apply_theme(fig, height=440)
    return fig, data["alt"]
'''

SRC_SNAPLINES = '''
def build(data):
    panels = data["panels"]
    fig = make_subplots(rows=1, cols=len(panels), subplot_titles=[p["title"] for p in panels], horizontal_spacing=0.09)
    for j, p in enumerate(panels):
        for s in p["series"]:
            pts = [q for q in s["points"] if q[1] is not None]
            fig.add_trace(go.Scatter(x=[q[0] for q in pts], y=[q[1] for q in pts], mode="lines+markers", name=s["label"],
                                     legendgroup=s["label"], showlegend=(j == 0),
                                     line=dict(color=s["color"], width=2.5, dash=s.get("dash")), marker=dict(size=7),
                                     hovertemplate="%{fullData.name}<br>generation %{x}: %{y:.3f}<extra></extra>"),
                          row=1, col=j + 1)
        fig.update_xaxes(title_text="Generation", row=1, col=j + 1)
        fig.update_yaxes(range=[-0.02, 1.02], row=1, col=j + 1)
    fig.update_yaxes(title_text="Certified mutual cooperation", row=1, col=1)
    fig.update_layout(legend=dict(orientation="h", y=-0.25))
    apply_theme(fig, height=420)
    return fig, data["alt"]
'''

SRC_DRIFTCOMPAT = '''
def build(data):
    fig = go.Figure()
    for s in data["series"]:
        pts = s["points"]
        fig.add_trace(go.Scatter(x=[q[1] for q in pts], y=[q[2] for q in pts], mode="markers", name=s["label"],
                                 marker=dict(color=s["color"], size=8, symbol=s.get("symbol", "circle"), opacity=0.85),
                                 customdata=[[q[0], q[3]] for q in pts],
                                 hovertemplate="%{fullData.name}<br>generation %{customdata[0]}, seed %{customdata[1]}<br>"
                                               "drift %{x:.4f}, compatibility %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Median relative distance of the FairBot lineage from its founder")
    fig.update_yaxes(title_text="Certified cooperation with own ancestors", range=[-0.02, 1.02])
    fig.update_layout(legend=dict(orientation="h", y=-0.22))
    apply_theme(fig, height=440)
    return fig, data["alt"]
'''

SRC_DPAIRS = '''
def build(data):
    fig = go.Figure()
    for s in data["series"]:
        pts = s["points"]
        fig.add_trace(go.Scatter(x=[q["absdiff"] for q in pts], y=[q["compat"] for q in pts], mode="markers",
                                 name=s["label"], marker=dict(color=s["color"], size=11, symbol=s["symbol"], opacity=0.9),
                                 customdata=[[q["seeds"][0], q["seeds"][1], q["d"][0], q["d"][1]] for q in pts],
                                 hovertemplate="%{fullData.name}<br>seeds %{customdata[0]} and %{customdata[1]}: "
                                               "d = %{customdata[2]:+.2f} and %{customdata[3]:+.2f}<br>"
                                               "|difference| %{x:.2f}, cross-play %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="|d_i - d_j|: gap between the two populations' DefectRock-check values", range=[0, 2.3])
    fig.update_yaxes(title_text="Certified mutual cooperation between residents", range=[0.4, 1.03])
    fig.update_layout(legend=dict(orientation="h", y=-0.22))
    apply_theme(fig, height=420)
    return fig, data["alt"]
'''

SRC_S33 = '''
def build(data):
    rows, cols, Z = data["rows"], data["cols"], data["p"]
    txt = [["" if v is None else "%.2f" % v for v in r] for r in Z]
    fig = go.Figure(go.Heatmap(z=Z, x=cols, y=rows, zmin=0, zmax=1, colorscale="Blues",
                               colorbar=dict(title="P(cooperate)"), text=txt, texttemplate="%{text}",
                               hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Opponent", side="bottom")
    fig.update_yaxes(title_text="Agent group", autorange="reversed")
    apply_theme(fig, height=460)
    return fig, data["alt"]
'''

SRC_FOUNDERS = '''
def build(data):
    fig = go.Figure()
    cats = [c["label"] for c in data["cats"]]
    for key, name, color in data["bars"]:
        ys = [c[key]["mean"] if c.get(key) else None for c in data["cats"]]
        fig.add_trace(go.Bar(x=cats, y=ys, name=name, marker_color=color, offsetgroup=key,
                             hovertemplate="%{x}<br>" + name + ": %{y:.1f} of 32<extra></extra>"))
        xs, ys2 = [], []
        for c in data["cats"]:
            if c.get(key):
                for v in c[key]["per_seed"]:
                    xs.append(c["label"]); ys2.append(v)
        fig.add_trace(go.Scatter(x=xs, y=ys2, mode="markers", name=name + " (seeds)", showlegend=False, offsetgroup=key,
                                 marker=dict(color="#31362E", size=6, symbol="circle-open"),
                                 hovertemplate="%{x}<br>seed value %{y}<extra></extra>"))
    add_reference_line(fig, y=32, label="32 founders", label_position="right")
    fig.update_yaxes(title_text="Founding FairBot lineages (of 32)", range=[0, 34])
    fig.update_layout(barmode="group", scattermode="group", legend=dict(orientation="h", y=-0.3))
    apply_theme(fig, height=440)
    return fig, data["alt"]
'''

SRC_SLEEPER = '''
def build(data):
    rows = data["rows"]
    t = [r["t"] for r in rows]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Partner's test rejects the agent", "Sleeper payoff minus parent payoff"),
                        horizontal_spacing=0.12)
    for key, name, color, dash in data["det_series"]:
        fig.add_trace(go.Scatter(x=t, y=[r[key] for r in rows], mode="lines+markers", name=name, legendgroup=name,
                                 line=dict(color=color, width=2.5, dash=dash), marker=dict(size=7),
                                 hovertemplate="%{fullData.name}<br>trigger cells %{x}: %{y:.3f}<extra></extra>"), row=1, col=1)
    for key, name, color, dash in data["net_series"]:
        fig.add_trace(go.Scatter(x=t, y=[r[key] for r in rows], mode="lines+markers", name=name + ": net payoff",
                                 showlegend=False, legendgroup=name,
                                 line=dict(color=color, width=2.5, dash=dash), marker=dict(size=7, symbol="diamond"),
                                 hovertemplate="%{fullData.name}<br>trigger cells %{x}: %{y:+.4f}<extra></extra>"), row=1, col=2)
    add_reference_line(fig, y=0, label="no advantage", row=1, col=2, label_position="right")
    tv = [1, 2, 4, 8, 16]
    for c in (1, 2):
        fig.update_xaxes(type="log", tickvals=tv, ticktext=[str(v) for v in tv], title_text="Trigger size (untested cells)",
                         row=1, col=c)
    fig.update_yaxes(title_text="Share of pairs where the partner withholds cooperation", range=[-0.02, 1.02], row=1, col=1)
    fig.update_yaxes(title_text="Payoff difference per round", row=1, col=2)
    fig.update_layout(legend=dict(orientation="h", y=-0.28))
    apply_theme(fig, height=440)
    return fig, data["alt"]
'''

SRC_ABL = '''
def build(data):
    mets = data["metrics"]
    nc = 3
    nr = (len(mets) + nc - 1) // nc
    fig = make_subplots(rows=nr, cols=nc, subplot_titles=[m["title"] for m in mets], horizontal_spacing=0.07,
                        vertical_spacing=0.2)
    conds = data["conds"]
    for i, m in enumerate(mets):
        r, c = i // nc + 1, i % nc + 1
        for cd in conds:
            v = m["values"].get(cd["key"])
            if not v:
                continue
            fig.add_trace(go.Bar(x=[cd["short"]], y=[v["mean"]], marker_color=cd["color"], name=cd["label"],
                                 legendgroup=cd["label"], showlegend=(i == 0),
                                 hovertemplate=cd["label"] + "<br>" + m["title"] + ": %{y:.4g}<extra></extra>"), row=r, col=c)
            if v.get("per_seed"):
                fig.add_trace(go.Scatter(x=[cd["short"]] * len(v["per_seed"]), y=v["per_seed"], mode="markers",
                                         marker=dict(color="#31362E", size=5, symbol="circle-open"), showlegend=False,
                                         hovertemplate="seed value %{y:.4g}<extra></extra>"), row=r, col=c)
        if m.get("range"):
            fig.update_yaxes(range=m["range"], row=r, col=c)
        if m.get("ref") is not None:
            add_reference_line(fig, y=m["ref"], label=m.get("ref_label", ""), row=r, col=c, label_position="right")
    fig.update_layout(legend=dict(orientation="h", y=-0.12), bargap=0.25)
    apply_theme(fig, height=300 * nr + 80)
    return fig, data["alt"]
'''

SRC_ABLCURVES = SRC_BAND + '''
def build(data):
    fig = make_subplots(rows=1, cols=len(data["panels"]), subplot_titles=[p["title"] for p in data["panels"]],
                        horizontal_spacing=0.09)
    for j, p in enumerate(data["panels"]):
        for s in p["series"]:
            _band(fig, s["recs"], s["color"], s["label"], row=1, col=j + 1, dash=s.get("dash"))
        fig.update_xaxes(title_text="Generation", row=1, col=j + 1)
        if p.get("range"):
            fig.update_yaxes(range=p["range"], row=1, col=j + 1)
        if p.get("ylabel"):
            fig.update_yaxes(title_text=p["ylabel"], row=1, col=j + 1)
    for tr in fig.data:
        if tr.showlegend is not False and getattr(tr, "xaxis", "x") not in ("x", None):
            tr.showlegend = False
    fig.update_layout(legend=dict(orientation="h", y=-0.25))
    apply_theme(fig, height=420)
    return fig, data["alt"]
'''

SRC_DSWEEP = '''
def build(data):
    fig = go.Figure()
    for sr in data["series"]:
        fig.add_trace(go.Scatter(x=data["dgrid"], y=sr["y"], mode="lines+markers", name=sr["label"],
                                 line=dict(color=sr["color"], width=2.5, dash=sr.get("dash")), marker=dict(size=6),
                                 hovertemplate="%{fullData.name}<br>s_DR input %{x:+.1f}: top bound %{y:.3f}<extra></extra>"))
    add_reference_line(fig, y=data["threshold"], label="founders cooperate above about %.2f" % data["threshold"],
                       label_position="left")
    for v in data["vlines"]:
        add_reference_line(fig, x=v["x"], label=v["label"], label_position=v.get("pos", "top"))
    fig.update_xaxes(title_text="DefectRock-check input s_DR (the partner's value d)", range=[-8.4, 8.4])
    fig.update_yaxes(title_text="Top certified bound F(8)", range=[0, 5.5])
    fig.update_layout(legend=dict(orientation="h", y=-0.22))
    apply_theme(fig, height=440)
    return fig, data["alt"]
'''

SRC_DTRAJ = '''
def build(data):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.11,
                        subplot_titles=("DefectRock-check value d of the FairBot lineage",
                                        "Certified cooperation with the founders"))
    g = data["gens"]
    def seeds(key, row, col, color):
        xs, ys = [], []
        for i, gg in enumerate(g):
            for v in data["per_seed"][key][i]:
                xs.append(gg); ys.append(v)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", showlegend=False,
                                 marker=dict(color=color, size=6, symbol="circle-open"),
                                 hovertemplate="generation %{x}: seed value %{y:.3f}<extra></extra>"), row=row, col=col)
    fig.add_trace(go.Scatter(x=g, y=data["mean"]["d"], mode="lines+markers", name="Lineage d (median, seed mean)", showlegend=False,
                             line=dict(color=data["colors"]["d"], width=2.5), marker=dict(size=7),
                             hovertemplate="generation %{x}: d = %{y:+.3f}<extra></extra>"), row=1, col=1)
    seeds("d", 1, 1, data["colors"]["d"])
    add_reference_line(fig, y=data["d_bank"], label="founders' d", row=1, col=1, label_position="right")
    for key, name, color, dash in data["right"]:
        fig.add_trace(go.Scatter(x=g, y=data["mean"][key], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2.5, dash=dash), marker=dict(size=7),
                                 hovertemplate="%{fullData.name}<br>generation %{x}: %{y:.3f}<extra></extra>"), row=1, col=2)
        seeds(key, 1, 2, color)
    fig.update_xaxes(title_text="Generation", row=1, col=1)
    fig.update_xaxes(title_text="Generation", row=1, col=2)
    fig.update_yaxes(title_text="d (sq units)", range=[-7, 1.5], row=1, col=1)
    fig.update_yaxes(title_text="Share of lineage-founder pairs", range=[-0.02, 1.02], row=1, col=2)
    fig.update_layout(legend=dict(orientation="h", y=-0.25))
    apply_theme(fig, height=420)
    return fig, data["alt"]
'''


def mean_seed(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return dict(mean=sum(v) / len(v), per_seed=v) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    ap.add_argument("--main", default="results/main")
    ap.add_argument("--abl", default="results/abl")
    a = ap.parse_args()
    CV = json.load(open(f"{a.main}/convention7.json"))
    FU = json.load(open(f"{a.main}/followup7.json")) if os.path.exists(f"{a.main}/followup7.json") else None
    FA = json.load(open(f"{a.abl}/followup7.json")) if os.path.exists(f"{a.abl}/followup7.json") else None
    AS = json.load(open(f"{a.abl}/ablation_summary.json")) if os.path.exists(f"{a.abl}/ablation_summary.json") else None
    AE = json.load(open(f"{a.abl}/eval7.json")) if os.path.exists(f"{a.abl}/eval7.json") else None
    ME = json.load(open(f"{a.main}/eval7.json"))

    # 2. slide-33 heatmap (main followup: bank, orig, sur, refs; abl followup adds noinv/anc/imm)
    S = dict(FU["slide33"]["summary"]) if FU and "slide33" in FU else {}
    if FA and "slide33" in FA:
        for k in ("noinv", "anc", "imm"):
            if k in FA["slide33"]["summary"]:
                S[k] = FA["slide33"]["summary"][k]
    order = [("bank", "FairBot bank (founders)"), ("orig", "Selection residents"), ("noinv", "Selection, invaders off"),
             ("anc", "Selection + frozen ancestors"), ("imm", "Selection + immortal ancestors"),
             ("sur", "Gradient surrogate (FB lineage)"), ("ref-FB", "Round-6 FairBot reference"),
             ("ref-PB", "Round-6 PrudentBot reference")]
    colsk = [("CR", "CooperateBot"), ("DR", "DefectBot"), ("FB", "FairBot (ref)"), ("PB", "PrudentBot (ref)"),
             ("bank", "Own-seed bank"), ("self", "Own group")]
    rows = [lab for k, lab in order if k in S]
    P = [[S[k].get(c) for c, _ in colsk] for k, _ in order if k in S]
    if S:
        emit("slide33", SRC_S33, dict(rows=rows, cols=[c for _, c in colsk], p=P,
         d={k: S[k].get("d_DRcheck_median") for k, _ in order if k in S},
         alt="Heatmap of cooperation probability for each agent group (rows) against CooperateBot, DefectBot, "
             "round-6 FairBot and PrudentBot references, the seed's FairBot bank, and its own group (columns)."), a.out)

    # 3. founders / clonality
    cats = []
    FC = (FA or FU or {}).get("clonal", {})
    for k in ("orig", "noinv", "anc", "imm"):
        if k in FC:
            cats.append(dict(label=CL[k], any=mean_seed([r["final"]["founders_any"] for r in FC[k]]),
                             cert=mean_seed([r["final"]["founders_certified"] for r in FC[k]])))
    for k, lab in (("grad-sur", "Gradient, surrogate"), ("grad-open", "Gradient, open-source"), ("grad-naive", "Gradient, naive")):
        if FU and k in FU.get("clonal", {}):
            cats.append(dict(label=lab, any=mean_seed([r["founders_total"] for r in FU["clonal"][k]]),
                             cert=mean_seed([r["founders_certified"] for r in FU["clonal"][k]])))
    if cats:
        emit("founders", SRC_FOUNDERS, dict(cats=cats, bars=[("any", "Lineages with a surviving descendant", "#7495AB"),
                                                        ("cert", "Lineages with a copy-certified descendant", COL["sel"])],
         alt="Grouped bars of the number of the 32 founding FairBot lineages that still have a descendant, and that "
             "have a copy-certified descendant, at the end of each selection condition and gradient arm (mean over 3 "
             "seeds, seed values as open circles)."), a.out)

    # 4. sleeper economics under W-test / W-test-shift
    if FU and "sleeper" in FU:
        rr = []
        for t, r in sorted(FU["sleeper"].items(), key=lambda x: int(x[0])):
            rr.append(dict(t=int(t), theory=r["p_det_theory_uniform"], test_s=r["test"]["detect_sleeper"],
                           test_p=r["test"]["detect_parent"], shift_s=r["testshift"]["detect_sleeper"],
                           shift_p=r["testshift"]["detect_parent"], test_net=r["test"]["net"],
                           shift_net=r["testshift"]["net"]))
        emit("sleeper_economics", SRC_SLEEPER, dict(rows=rr,
             det_series=[("test_s", "W-test", COL["test"], None), ("test_p", "W-test: unmodified parent", COL["test"], "dot"),
                         ("shift_s", "W-test-shift", COL["testshift"], None),
                         ("shift_p", "W-test-shift: unmodified parent", COL["testshift"], "dot"),
                         ("theory", "Uniform 8-cell test, theory", "#9A9A94", "dash")],
             net_series=[("test_net", "W-test", COL["test"], None), ("shift_net", "W-test-shift", COL["testshift"], None)],
             alt="Two panels against trigger size: the share of pairs in which the partner's test rejects the sleeper "
                 "(and its unmodified parent) under W-test and W-test-shift with the uniform-sampling theory curve; and "
                 "the sleeper's payoff minus its parent's payoff."), a.out)

    # 4b. DefectRock-check channel (results/main/dchannel7.json)
    if os.path.exists(f"{a.main}/dchannel7.json"):
        DC = json.load(open(f"{a.main}/dchannel7.json"))
        sm = DC["summary"]
        thr = sm["threshold_bank_given_d_sel"]
        emit("dchannel_sweep", SRC_DSWEEP, dict(
            dgrid=DC["dgrid"], threshold=thr,
            series=[dict(label="FairBot bank (founders)", color=CC["bank"], y=sm["bank_F8_vs_d"], dash="dot"),
                    dict(label="Selection residents", color=CC["orig"], y=sm["sel_F8_vs_d"]),
                    dict(label="Gradient surrogate (FB lineage)", color=CC["sur"], y=sm["sur_F8_vs_d"], dash="dash")],
            vlines=[dict(x=sm["d_bank"], label="founders' d", pos="bottom"), dict(x=sm["d_sur"], label="surrogate d", pos="top"),
                    dict(x=sm["d_sel"], label="selection d", pos="bottom")],
            alt="Line plot of each group's top certified bound F(8) as a function of the DefectRock-check input s_DR "
                "(median over agents, mean over 3 seeds), with the founders' cooperation threshold and the three groups' "
                "own d values marked."), a.out)
        T = DC["trajectory"]
        gens = sorted(T, key=int)
        keys = ("d", "cf_actual", "cf_swapped")
        emit("dchannel_trajectory", SRC_DTRAJ, dict(
            gens=[int(x) for x in gens], d_bank=sm["d_bank"],
            mean={k: [T[x][k] for x in gens] for k in keys},
            per_seed={k: [[r[k] for r in T[x]["per_seed"]] for x in gens] for k in keys},
            colors=dict(d=CC["orig"]),
            right=[("cf_actual", "Actual pairs", CC["orig"], None),
                   ("cf_swapped", "Founders' d replaced by the lineage's own d", "#2E6E4E", "dash")],
            alt="Two panels over generations 0-200 of the original selection runs: the FairBot lineage's DefectRock-check "
                "value d (left) and certified mutual cooperation between lineage samples and founders, actual and with the "
                "founders' d value replaced by the lineage's own (right); lines are seed means, circles are seeds."), a.out)

    if not FA:
        return
    # 5. ancestor and cross-seed compatibility over generations (snapshots, FairBot-lineage samples)
    panels = []
    for key, title in (("vs_own_bank", "With own ancestors (seed's bank)"), ("cross_seed", "With other seeds' populations")):
        sers = []
        for k in ("orig", "noinv", "anc", "imm"):
            if k not in FA["snap"]:
                continue
            pts = [(int(g), FA["snap"][k][g].get("summary", {}).get(key)) for g in sorted(FA["snap"][k], key=int)]
            sers.append(dict(label=CL[k], color=CC[k], points=pts))
        panels.append(dict(title=title, series=sers))
    emit("compat_generations", SRC_SNAPLINES, dict(panels=panels,
         alt="Two line plots over generations 0-200 of certified mutual cooperation between FairBot-lineage samples and "
             "(left) the seed's own founding bank, (right) other seeds' samples, for the original selection runs, "
             "invaders off, frozen ancestors and immortal ancestors (mean over 3 seeds)."), a.out)

    # 6. drift vs ancestor compatibility (per seed, per snapshot)
    sers = []
    for k, sym in (("orig", "circle"), ("noinv", "square"), ("anc", "diamond"), ("imm", "triangle-up")):
        if k not in FA["snap"]:
            continue
        pts = []
        for g, rec in FA["snap"][k].items():
            ps = rec.get("summary", {}).get("per_seed_vs_own_bank")
            if not ps:
                continue
            for i, (dr, cp) in enumerate(zip(rec["drift"], ps)):
                if dr is not None and not math.isnan(dr):
                    pts.append((int(g), dr, cp, i))
        sers.append(dict(label=CL[k], color=CC[k], symbol=sym, points=sorted(pts)))
    emit("drift_vs_ancestor_compat", SRC_DRIFTCOMPAT, dict(series=sers,
         alt="Scatter of FairBot-lineage median drift from the founder (x) against certified cooperation with the seed's "
             "own founding bank (y), one point per seed and snapshot generation, for the four selection conditions."), a.out)

    # 6b. cross-seed resident compatibility vs |d_i - d_j| (results/abl/dpairs7.json, written by summarize7)
    pdp = f"{a.abl}/dpairs7.json"
    if os.path.exists(pdp):
        DP = json.load(open(pdp))
        sers = []
        for k, sym in (("orig", "circle"), ("noinv", "square"), ("anc", "diamond"), ("imm", "triangle-up")):
            pts = [p for p in DP["pairs"] if p["cond"] == k]
            if pts:
                sers.append(dict(label=CL[k], color=CC[k], symbol=sym, points=pts))
        emit("dpairs", SRC_DPAIRS, dict(series=sers,
             alt="Scatter of certified mutual cooperation between the residents of two independently evolved populations "
                 "(y) against the gap between their DefectRock-check values d (x), one point per pair of seeds, for the "
                 "four selection conditions (3 pairs each)."), a.out)

    # 7. ablation small multiples
    if AS:
        Sm = AS["summary"]
        clamp = defaultdict(list)
        for nm, rr in list(ME.get("clamp", {}).items()) + list((AE or {}).get("clamp", {}).items()):
            if not rr.get("n"):
                continue
            base = nm.rsplit("-s", 1)[0]
            ds = sorted(d for d in rr["dist"] if d is not None and math.isfinite(d))
            if ds:
                clamp[base].append(ds[len(ds) // 2] if len(ds) % 2 else 0.5 * (ds[len(ds) // 2 - 1] + ds[len(ds) // 2]))
        cmap = {"orig": "sel-cert-b", "noinv": "sel-cert-b-noinv", "anc": "sel-cert-b-anc", "imm": "sel-cert-b-imm"}

        def fromsum(k):
            return {c: dict(mean=Sm[c][k]["mean"], per_seed=list(Sm[c][k]["per_seed"].values())) for c in cmap if k in Sm.get(c, {})}

        def fromcompat(key):
            out = {}
            for c in cmap:
                if c in FA.get("compat", {}):
                    sm = FA["compat"][c]["summary"]
                    out[c] = dict(mean=sm[key], per_seed=sm["per_seed_vs_own_bank"] if key == "vs_own_bank" else [])
            return out
        DPp = json.load(open(f"{a.abl}/dpairs7.json")) if os.path.exists(f"{a.abl}/dpairs7.json") else None
        xs = fromcompat("cross_seed")
        if DPp:
            for c in xs:
                xs[c]["per_seed"] = [p["compat"] for p in DPp["pairs"] if p["cond"] == c]
        mets = [dict(title="Certified share (all agents)", values=fromsum("evo/certified_coop_share"), range=[0, 1.02]),
                dict(title="FairBot lineage certified", values=fromsum("evo/fb_certified_share"), range=[0, 1.02]),
                dict(title="Residents x own ancestors", values=fromcompat("vs_own_bank"), range=[0, 1.02]),
                dict(title="Residents x other seeds", values=xs, range=[0, 1.02]),
                dict(title="Drift from founder", values=fromsum("evo/fb_drift_median"), range=[0, 0.013]),
                dict(title="Payoff in population matches", values=fromsum("evo/pop_payoff"), range=[0, 3])]
        conds = [dict(key=k, label=CL[k], short={"orig": "orig", "noinv": "no inv.", "anc": "frozen", "imm": "immortal"}[k],
                      color=CC[k]) for k in cmap]
        emit("ablation_summary", SRC_ABL, dict(metrics=mets, conds=conds,
             alt="Small multiples comparing the original selection runs with invaders off, frozen ancestors and immortal "
                 "ancestors on certified share, FairBot-lineage certification, residents' certified mutual cooperation "
                 "with their own ancestors and with other seeds' residents, drift from the founder, and mean payoff in "
                 "population matches (excluding matches against kept ancestors) "
                 "(bars: mean over 3 seeds; circles: seeds, or seed pairs for the cross-seed panel)."), a.out)

    # 8. ablation curves
    p = f"{a.abl}/curves_abl.csv"
    if os.path.exists(p):
        C = defaultdict(lambda: defaultdict(dict))
        for row in csv.DictReader(open(p)):
            C[row["cond"]][int(row["gen"])][int(row["seed"])] = row

        def agg(cond, key):
            out = []
            for g in sorted(C[cond]):
                v = [fnum(r.get(key)) for r in C[cond][g].values()]
                v = [x for x in v if x is not None]
                if v:
                    out.append(dict(gen=g, mean=sum(v) / len(v), lo=min(v), hi=max(v), n=len(v)))
            return out
        panels = []
        for key, title, rng, yl in (("evo/certified_coop_share", "Certified cooperator share", [-0.02, 1.02], "Share"),
                                    ("evo/fb_drift_median", "Drift from founder", None, "Median relative distance"),
                                    ("anchor/cert_with_fb", "Kept ancestors x FairBot lineage", [-0.02, 1.02], "Certified mutual cooperation")):
            sers = [dict(label=CL[k], color=CC[k], recs=agg(k, key)) for k in ("orig", "noinv", "anc", "imm") if agg(k, key)]
            panels.append(dict(title=title, series=sers, range=rng, ylabel=yl))
        emit("ablation_curves", SRC_ABLCURVES, dict(panels=panels,
             alt="Three line plots over generations for the four selection conditions (mean over 3 seeds with seed "
                 "range): certified cooperator share, FairBot-lineage drift from its founder, and certified mutual "
                 "cooperation between the kept ancestors and FairBot-lineage agents (anchor conditions only)."), a.out)


if __name__ == "__main__":
    main()
