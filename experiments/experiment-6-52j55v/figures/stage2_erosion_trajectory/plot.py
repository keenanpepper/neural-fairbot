"""Rebuild stage2_erosion_trajectory from its co-located data.json (written by src/plot_stage2.py).

Replayed FairBot-initialised IBP-cert training (exploratory), x = training step x (lr / 1e-4):
  1 fraction of agents cooperating with a copy
  2 median certified margin F(8) an agent hands its copy (training history, every 5 steps)
  3 capability
  4 fraction of cells certified at the fixed trusted input s_me in [4, 8]
  5 (log y) median relative weight drift from step 0 (line) and median clamp distance of agents still cooperating
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.035)
for s in data["series"]:
    ln = dict(color=s["color"], width=2, dash=s["dash"])
    kw = dict(legendgroup=s["run"], marker=dict(size=4))
    fig.add_trace(go.Scatter(x=s["scaled_step"], y=s["coop_frac"], mode="lines+markers", name=s["label"], line=ln,
                             **kw), row=1, col=1)
    fig.add_trace(go.Scatter(x=s["hist_scaled_step"], y=s["F8_median"], mode="lines", name=s["label"], line=ln,
                             showlegend=False, legendgroup=s["run"]), row=2, col=1)
    fig.add_trace(go.Scatter(x=s["scaled_step"], y=s["capability"], mode="lines+markers", name=s["label"], line=ln,
                             showlegend=False, **kw), row=3, col=1)
    fig.add_trace(go.Scatter(x=s["scaled_step"], y=s["cert48"], mode="lines+markers", name=s["label"], line=ln,
                             showlegend=False, **kw), row=4, col=1)
    fig.add_trace(go.Scatter(x=s["scaled_step"], y=s["drift_median"], mode="lines+markers", name="weight drift",
                             line=ln, showlegend=False, legendgroup=s["run"],
                             marker=dict(size=5, symbol="triangle-down")), row=5, col=1)
    fig.add_trace(go.Scatter(x=s["scaled_step"], y=s["clamp_median"], mode="markers", name="clamp distance",
                             showlegend=False, legendgroup=s["run"],
                             marker=dict(size=8, symbol="circle-open", color=s["color"], line=dict(width=2))),
                  row=5, col=1)
titles = ["Agents cooperating<br>with a copy (frac.)", "Certified margin<br>handed to copy, F(8)", "Capability",
          "Cells certified at<br>trusted s_me in [4, 8]", "Drift (line), clamp<br>distance (circles)"]
ranges = [[-0.03, 1.03], [-8.5, 5.5], [0.85, 1.01], [0.6, 1.01], None]
for i, (t, r) in enumerate(zip(titles, ranges), start=1):
    fig.update_yaxes(title_text=t, row=i, col=1, **({"range": r} if r else {}))
fig.update_yaxes(type="log", row=5, col=1)
add_reference_line(fig, y=0.5, label="half", row=1, col=1, label_position="right")
add_reference_line(fig, y=0, label="0", row=2, col=1, label_position="right")
fig.update_xaxes(title_text="Training step × (learning rate / 1e-4)", row=5, col=1)
apply_theme(fig, height=1000)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
