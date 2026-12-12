"""Lineage share among residents over generations in the PrudentBot market, one panel per verifier setting (stacked).
Line = mean over seeds, band = range over seeds; a lineage never present among residents in a setting is omitted from
that panel. Reads the co-located data.json (src/figdata10.py). Rendered with `uv run python figures/pb_lineage/plot.py`.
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


fig = make_subplots(rows=len(regs), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=[r["title"] for r in regs])
seen = set()
for i, r in enumerate(regs, start=1):
    x = r["gens"]
    for ln in r["lines"]:
        if max((v for v in ln["hi"] if v is not None), default=0) < 0.005:
            continue
        lo = [v if v is not None else 0 for v in ln["lo"]]
        hi = [v if v is not None else 0 for v in ln["hi"]]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=hi + lo[::-1], fill="toself", fillcolor=rgba(ln["color"], 0.15),
                                 line=dict(width=0, color=ln["color"]), hoverinfo="skip", showlegend=False,
                                 legendgroup=ln["key"], name=ln["label"]), row=i, col=1)
        fig.add_trace(go.Scatter(x=x, y=ln["mean"], mode="lines", name=ln["label"], legendgroup=ln["key"],
                                 showlegend=ln["key"] not in seen, line=dict(color=ln["color"], width=2.5),
                                 hovertemplate=ln["label"] + "<br>generation %{x}<br>share %{y:.3f}<extra></extra>"),
                      row=i, col=1)
        seen.add(ln["key"])
    fig.update_yaxes(title_text=data["y_title"], range=[-0.02, 1.02], row=i, col=1)
fig.update_xaxes(title_text=data["x_title"], row=len(regs), col=1)
fig.update_layout(legend=dict(orientation="h", y=-0.12))
apply_theme(fig, height=720)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
