"""Rebuild stage2_fbinit_erosion from its co-located data.json (written by src/plot_stage2.py)."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
panels = data["panels"]
fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.05)
for s in data["series"]:
    for i, p in enumerate(panels, start=1):
        fig.add_trace(go.Scatter(x=s["step"], y=s[p["key"]], mode="lines", name=s["label"], legendgroup=s["run"],
                                 showlegend=(i == 1), line=dict(color=s["color"], width=2, dash=s["dash"])),
                      row=i, col=1)
for i, p in enumerate(panels, start=1):
    fig.update_yaxes(title_text=p["title"], range=p["range"], row=i, col=1)
    fig.update_xaxes(type="log", row=i, col=1)
add_reference_line(fig, y=0.5, label="half of copy pairs", row=1, col=1, label_position="right")
add_reference_line(fig, y=0, label="F(8) = 0", row=2, col=1, label_position="right")
fig.update_xaxes(title_text="Training step", row=len(panels), col=1)
apply_theme(fig, height=760)
for i in range(1, len(panels)):  # shared log x axis: keep the scale tag on the bottom panel only
    fig.update_xaxes(title_text=None, row=i, col=1)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
