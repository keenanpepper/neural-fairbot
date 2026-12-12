"""Rebuild pilot_final_by_condition from its co-located data.json (written by src/plot_pilot.py)."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
mets = data["metrics"]
fig = make_subplots(rows=len(mets), cols=1, shared_xaxes=True, vertical_spacing=0.06)
for i, m in enumerate(mets, start=1):
    y, lo, hi = m["y"], m["lo"], m["hi"]
    err = None
    if all(v is not None for v in lo + hi + y):
        err = dict(type="data", symmetric=False, array=[h - v for h, v in zip(hi, y)],
                   arrayminus=[v - l for v, l in zip(y, lo)])
    fig.add_trace(go.Bar(x=data["xlabels"], y=y, error_y=err, showlegend=False, marker_color=data["colors"]),
                  row=i, col=1)
    fig.update_yaxes(title_text=m["title"], range=[0, 1.05], row=i, col=1)
fig.update_xaxes(title_text="Pilot run", row=len(mets), col=1)
apply_theme(fig, height=760)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
