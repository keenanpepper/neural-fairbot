"""Cross-type check (post hoc attribution, src/xcheck10.py). Left: share of PrudentBot-FairBot pairs with certified
mutual cooperation over the whole 96-cell domain, for PrudentBots before the market (stage-1 warm-start successors)
and after it (W-cert winners), against three FairBot groups from round 9. Bars = mean over 3 seeds, dots = seeds.
Right: the PrudentBots' nominal cooperation probability (partner proven cooperative, s_me = +8) as a function of the
partner's DefectBot-check value s_DR, with each FairBot group's median DefectBot-check value marked (band = range of
the per-seed medians). Reads the co-located data.json (src/figdata10.py). Rendered with
`uv run python figures/cross_type/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
FBC = "#988453"
fig = make_subplots(rows=1, cols=2, column_widths=[0.5, 0.5], horizontal_spacing=0.12,
                    subplot_titles=("A. Certified mutual cooperation",
                                    "B. Response to partner check"))
cats = [g["label"] for g in data["fb_groups"]]
for i, pg in enumerate(data["pb_groups"]):
    w = data["whole"][pg["key"]]
    ys = [w[g["key"]]["mean"] for g in data["fb_groups"]]
    fig.add_trace(go.Bar(x=cats, y=ys, name=pg["label"], marker_color=pg["color"], offsetgroup=pg["key"],
                         legendgroup=pg["key"], hovertemplate=pg["label"] + "<br>vs %{x}: %{y:.4f}<extra></extra>"),
                  row=1, col=1)
    xs, yv = [], []
    for g in data["fb_groups"]:
        xs += [g["label"]] * len(w[g["key"]]["seeds"])
        yv += w[g["key"]]["seeds"]
    fig.add_trace(go.Scatter(x=xs, y=yv, mode="markers", offsetgroup=pg["key"], legendgroup=pg["key"],
                             showlegend=False, name=pg["label"],
                             marker=dict(color="white", size=7, line=dict(color=pg["color"], width=1.5)),
                             hovertemplate=pg["label"] + "<br>one seed: %{y:.4f}<extra></extra>"), row=1, col=1)
# right panel: FairBot groups' d (median per group; band = range of seed medians), then PrudentBot curves on top
dash = {"FB_stage1_warm": "dot", "FB_stage1_scratch": "dash", "FB_winners": "solid"}
for g in data["fb_groups"]:
    d = data["fb_d"][g["key"]]
    fig.add_vrect(x0=d["min"], x1=d["max"], fillcolor=FBC, opacity=0.18, line_width=0, row=1, col=2)
    fig.add_trace(go.Scatter(x=[d["mean"], d["mean"]], y=[0, 1.02], mode="lines", showlegend=False,
                             line=dict(color=FBC, width=2, dash=dash[g["key"]]), name=f"FairBots: {g['label']}",
                             hovertemplate=f"FairBots, {g['label']}: median DefectBot check " + f"{d['mean']:.2f}"
                             + "<extra></extra>"), row=1, col=2)
    fig.add_annotation(x=d["mean"], y={"FB_stage1_warm": 0.3, "FB_stage1_scratch": 0.72}.get(g["key"], 0.5),
                       text=g["label"].replace("Stage-1 from scratch", "Stage-1 scratch"), showarrow=False, textangle=-90,
                       xanchor="right", xshift=-3, font=dict(size=10), row=1, col=2)
grid = data["sdr_grid"]
for pg in data["pb_groups"]:
    ys = [data["coop_vs_sdr"][pg["key"]][str(v)] for v in grid]
    fig.add_trace(go.Scatter(x=grid, y=ys, mode="lines+markers", name=pg["label"], legendgroup=pg["key"],
                             showlegend=False, line=dict(color=pg["color"], width=2.5), marker=dict(size=6),
                             hovertemplate=pg["label"] + "<br>s_DR %{x}: P(cooperate) %{y:.3f}<extra></extra>"),
                  row=1, col=2)
for ann in fig.layout.annotations[:2]:
    ann.font.size = 13
TK = {"Stage-1 warm-start": "Warm-start<br>Stage 1", "Stage-1 from scratch": "Scratch<br>Stage 1",
      "W-cert winners": "W-cert<br>winners"}
fig.update_layout(barmode="group", scattermode="group", legend=dict(orientation="h", y=-0.25),
                  margin=dict(l=60, r=25, t=55, b=140))
fig.update_yaxes(title_text="Share of pairs", range=[0, 1.05], row=1, col=1)
fig.update_xaxes(title_text="FairBot group (round 9)", tickmode="array", tickvals=list(TK), ticktext=list(TK.values()),
                 tickangle=0, title_standoff=10, row=1, col=1)
# y = P(cooperate) with the partner proven cooperative (s_me = +8); see the report text
fig.update_yaxes(title_text="P(cooperate)", range=[0, 1.12], row=1, col=2)
fig.update_xaxes(title_text="Partner's DefectBot check", title_standoff=10, range=[-8.2, 0.2], row=1, col=2)
apply_theme(fig, height=560)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
