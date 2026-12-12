"""Rebuild pilot_copy_map_init from its co-located data.json (written by src/plot_pilot.py)."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import GRAPHITE, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"]
fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.08)
for r, row in enumerate(rows, start=1):
    for s in row["series"]:
        fig.add_trace(go.Scatter(x=s["u"], y=s["F_median"], mode="lines+markers", name=s["label"],
                                 legendgroup=s["label"], showlegend=(r == 1), line=dict(color=s["color"], width=2)),
                      row=r, col=1)
    fig.add_trace(go.Scatter(x=[-8, 8], y=[-8, 8], mode="lines", name="F(u) = u", legendgroup="diag",
                             showlegend=(r == 1), line=dict(color=GRAPHITE, width=1, dash="dot")), row=r, col=1)
    fig.update_yaxes(title_text=row["title"], range=[-8.5, 8.5], row=r, col=1)
    fig.update_xaxes(title_text="Own verified value u", row=r, col=1)
apply_theme(fig, height=640)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
