"""PrudentBot market over generations, one line per verifier setting, four stacked panels: residents with a
whole-domain proof of cooperation, residents with a proof of defecting against DefectBot (both regions), residents'
cooperation with CooperateBot, and residents' new-skill capability. Line = mean over 3 seeds, band = range.
Reads the co-located data.json (src/figdata10.py). Rendered with `uv run python figures/pb_cert_parts/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
P = data["panels"]


def rgba(hex_, a):
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


fig = make_subplots(rows=len(P), cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=[p["title"] for p in P])
for i, p in enumerate(P, start=1):
    for ln in p["lines"]:
        x = ln["gens"]
        lo = [v if v is not None else 0 for v in ln["lo"]]
        hi = [v if v is not None else 0 for v in ln["hi"]]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=hi + lo[::-1], fill="toself", fillcolor=rgba(ln["color"], 0.15),
                                 line=dict(width=0, color=ln["color"]), hoverinfo="skip", showlegend=False,
                                 legendgroup=ln["key"], name=ln["label"]), row=i, col=1)
        fig.add_trace(go.Scatter(x=x, y=ln["mean"], mode="lines", name=ln["label"], legendgroup=ln["key"],
                                 showlegend=(i == 1), line=dict(color=ln["color"], width=2.2),
                                 hovertemplate=ln["label"] + "<br>generation %{x}<br>%{y:.3f}<extra></extra>"),
                      row=i, col=1)
    fig.update_yaxes(title_text="Share" if i != 3 else "P(cooperate)", range=[-0.02, 1.02], row=i, col=1)
fig.update_xaxes(title_text=data["x_title"], row=len(P), col=1)
fig.update_layout(legend=dict(orientation="h", y=-0.08))
apply_theme(fig, height=820)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
