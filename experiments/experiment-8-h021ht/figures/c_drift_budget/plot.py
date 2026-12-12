"""Figure: weight drift at which the old-region certificate is lost vs drift at which new-region skill first rises.

Reads the co-located data.json (written by src/figdata8.py from results/feas/feas8.json) and saves the bundle.
"""
import json
import os

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"]
fig = go.Figure()
labels = [r["label"] for r in rows]
# connector from certificate loss to skill gain (or to the end of training when skill never rose)
cx, cy = [], []
for r in rows:
    x1 = r["drift_skill"] if r["drift_skill"] is not None else r["drift_final"]
    cx += [r["drift_cert_lost"], x1, None]
    cy += [r["label"], r["label"], None]
fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", line=dict(color="#B8B2A7", width=2), showlegend=False,
                         hoverinfo="skip"))
fig.add_trace(go.Scatter(x=[r["drift_cert_lost"] for r in rows], y=labels, mode="markers", name="old-region certificate lost",
                         marker=dict(color="#C4650D", size=11, symbol="x"),
                         hovertemplate="%{y}<br>certificate lost by drift %{x:.2g}<extra></extra>"))
sk = [r for r in rows if r["drift_skill"] is not None]
fig.add_trace(go.Scatter(x=[r["drift_skill"] for r in sk], y=[r["label"] for r in sk], mode="markers",
                         name="new-region skill +0.1", marker=dict(color="#2E6E4E", size=11),
                         hovertemplate="%{y}<br>new-region capability +0.1 at drift %{x:.2g}<extra></extra>"))
ns = [r for r in rows if r["drift_skill"] is None]
fig.add_trace(go.Scatter(x=[r["drift_final"] for r in ns], y=[r["label"] for r in ns], mode="markers",
                         name="skill not +0.1 by end of training",
                         marker=dict(color="#31362E", size=11, symbol="circle-open", line=dict(width=2)),
                         hovertemplate="%{y}<br>end of training at drift %{x:.2g}<extra></extra>"))
fig.update_xaxes(type="log", title_text="Median relative weight drift")
fig.update_yaxes(title_text="Training run (optimizer, lr, loss, start)", autorange="reversed")
fig.update_layout(legend=dict(orientation="h", y=-0.25))
apply_theme(fig, height=520)
save_figure_bundle(fig, "c_drift_budget", root=os.path.dirname(HERE), data=data,
                   alt="Dumbbell chart: for 10 CPU capability-training runs, the old-region certificate is lost at "
                       "relative weight drift 2e-4 to 3e-3 (first measurement for large SGD steps), while new-region "
                       "capability first rises by 0.1 at drift 6e-3 to 2e-1 or not at all.")
