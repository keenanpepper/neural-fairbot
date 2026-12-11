"""Rebuild stage2_erosion_controls from its co-located data.json (written by src/plot_stage2.py).

Exploratory controls of the FairBot-initialised IBP-cert erosion replay (Adam lr 1e-4, 3 seeds x 8 learners):
  1 fraction of agents cooperating with a copy (probe snapshots every 5 steps)
  2 mean learner payoff during training (3 = mutual cooperation, 1 = mutual defection)
  3 median certified margin F(8) an agent hands its copy (training history)
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05)
for s in data["series"]:
    ln = dict(color=s["color"], width=2, dash=s["dash"])
    fig.add_trace(go.Scatter(x=s["step"], y=s["coop_frac"], mode="lines+markers", name=s["label"], line=ln,
                             legendgroup=s["run"], marker=dict(size=4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=s["hist_step"], y=s["learner_payoff"], mode="lines", name=s["label"], line=ln,
                             showlegend=False, legendgroup=s["run"]), row=2, col=1)
    fig.add_trace(go.Scatter(x=s["hist_step"], y=s["F8_median"], mode="lines", name=s["label"], line=ln,
                             showlegend=False, legendgroup=s["run"]), row=3, col=1)
titles = ["Agents cooperating<br>with a copy (frac.)", "Learner payoff<br>in training", "Certified margin<br>handed to copy, F(8)"]
ranges = [[-0.03, 1.03], [0.8, 3.2], [-8.5, 5.5]]
for i, (t, r) in enumerate(zip(titles, ranges), start=1):
    fig.update_yaxes(title_text=t, range=r, row=i, col=1)
add_reference_line(fig, y=0.5, label="half", row=1, col=1, label_position="right")
add_reference_line(fig, y=3, label="mutual C", row=2, col=1, label_position="right")
add_reference_line(fig, y=1, label="mutual D", row=2, col=1, label_position="right")
add_reference_line(fig, y=0, label="0", row=3, col=1, label_position="right")
fig.update_xaxes(title_text="Training step (Adam lr 1e-4)", row=3, col=1)
apply_theme(fig, height=720)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
