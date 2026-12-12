"""Lineage share among residents over generations under W-test (uniform sampled tests over all cells).

Reads the co-located data.json (written by src/figdata9.py from results/analysis9.json). Each line is the mean over
seeds of one lineage's share of the residents (top half by fitness) at each generation; the band is the range over
seeds. Rendered with `uv run python figures/lineage_wtest/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
regs = list(data["regimes"].values())


def rgba(hex_, a):
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


fig = make_subplots(rows=1, cols=len(regs), shared_yaxes=True, horizontal_spacing=0.04,
                    subplot_titles=[r["title"] for r in regs])
for c, r in enumerate(regs, start=1):
    x = r["gens"]
    for ln in r["lines"]:
        if max(v for v in ln["hi"] if v is not None) < 0.005:
            continue          # lineage never present among residents in this regime: omit (stated in caption)
        lo = [v if v is not None else 0 for v in ln["lo"]]
        hi = [v if v is not None else 0 for v in ln["hi"]]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=hi + lo[::-1], fill="toself", fillcolor=rgba(ln["color"], 0.15),
                                 line=dict(width=0, color=ln["color"]), hoverinfo="skip", showlegend=False, legendgroup=ln["key"],
                                 name=ln["label"]),
                      row=1, col=c)
        fig.add_trace(go.Scatter(x=x, y=ln["mean"], mode="lines", name=ln["label"], legendgroup=ln["key"],
                                 showlegend=True,
                                 line=dict(color=ln["color"], width=2.5),
                                 hovertemplate=ln["label"] + "<br>generation %{x}<br>share %{y:.3f}<extra></extra>"),
                      row=1, col=c)
seen = set()
for tr in fig.data:
    if tr.showlegend and tr.legendgroup in seen:
        tr.showlegend = False
    elif tr.showlegend:
        seen.add(tr.legendgroup)
fig.update_yaxes(title_text=data["y_title"], range=[-0.02, 1.02], row=1, col=1)
for c in range(1, len(regs) + 1):
    fig.update_xaxes(title_text=data["x_title"], row=1, col=c)
fig.update_layout(legend=dict(orientation="h", y=-0.22))
apply_theme(fig, height=460)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data,
                   alt=data["alt"])
