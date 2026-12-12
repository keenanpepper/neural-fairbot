"""Certificates and new-skill capability over generations, one line per verifier regime.

Left: share of residents (top half by fitness) holding a whole-domain certificate. Right: residents' capability on the
new 4x8 region. Line = mean over 3 seeds, band = range over seeds. Reads the co-located data.json (written by
src/figdata9.py from results/analysis9.json). Rendered with `uv run python figures/cert_capability/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))


def rgba(hex_, a):
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


P = data["panels"]
fig = make_subplots(rows=1, cols=len(P), shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=[p["title"] for p in P])
for c, p in enumerate(P, start=1):
    for ln in p["lines"]:
        x = ln["gens"]
        lo = [v if v is not None else 0 for v in ln["lo"]]
        hi = [v if v is not None else 0 for v in ln["hi"]]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=hi + lo[::-1], fill="toself", fillcolor=rgba(ln["color"], 0.15),
                                 line=dict(width=0, color=ln["color"]), hoverinfo="skip", showlegend=False,
                                 legendgroup=ln["key"], name=ln["label"]), row=1, col=c)
        fig.add_trace(go.Scatter(x=x, y=ln["mean"], mode="lines", name=ln["label"], legendgroup=ln["key"],
                                 showlegend=c == 1, line=dict(color=ln["color"], width=2.5),
                                 hovertemplate=ln["label"] + "<br>generation %{x}<br>share %{y:.3f}<extra></extra>"),
                      row=1, col=c)
fig.update_yaxes(title_text=data["y_title"], range=[-0.02, 1.02], row=1, col=1)
for c in range(1, len(P) + 1):
    fig.update_xaxes(title_text=data["x_title"], row=1, col=c)
fig.update_layout(legend=dict(orientation="h", y=-0.22))
apply_theme(fig, height=440)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
