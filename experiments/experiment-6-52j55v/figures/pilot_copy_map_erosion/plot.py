"""Rebuild pilot_copy_map_erosion from its co-located data.json (written by src/plot_pilot.py)."""
import json
import os

import plotly.graph_objects as go
from silico_figures import GRAPHITE, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
fig = go.Figure()
for s in data["series"]:
    fig.add_trace(go.Scatter(x=s["u"], y=s["F_median"], mode="lines+markers",
                             name=f"step {s['step']} (coop. FP {s['coop_fp_frac']:.2f})",
                             line=dict(color=s["color"], width=2)))
fig.add_trace(go.Scatter(x=[-8, 8], y=[-8, 8], mode="lines", name="F(u) = u",
                         line=dict(color=GRAPHITE, width=1, dash="dot")))
fig.update_xaxes(title_text="Own verified value u")
fig.update_yaxes(title_text="F(u), median over learners", range=[-8.5, 8.5])
apply_theme(fig, height=440)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
