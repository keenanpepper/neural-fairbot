"""Fine-tuning probe: relative weight drift at which plain task training first broke each core's old-region
certificate, per group (PrudentBot / FairBot residents and banks) and learning rate. Dots = cores, bar = median.
Log y. Reads the co-located data.json (src/figdata10.py). Rendered with `uv run python figures/probe_drift/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
fig = go.Figure()
order = ["PrudentBot residents", "FairBot residents", "PrudentBot bank", "FairBot bank"]
for opt, sym, lab in (("adam1e-3", "circle", "Adam lr 1e-3"), ("adam1e-4", "diamond", "Adam lr 1e-4")):
    for side in ("pb", "fb"):
        t = data["types"][side]
        G = [g for g in data["groups"] if g["opt"] == opt and g["type"] == side]
        xs, ys = [], []
        for g in G:
            xs += [f"{g['group']}<br>{lab}"] * len(g["drift"])
            ys += g["drift"]
        fig.add_trace(go.Box(x=xs, y=ys, name=f"{t['label'].split(' (')[0]}, {lab}", marker_color=t["color"],
                             boxpoints="all", jitter=0.4, pointpos=0, line=dict(width=1.5),
                             fillcolor="rgba(0,0,0,0)", marker=dict(symbol=sym, size=6, opacity=0.8),
                             hovertemplate="%{x}<br>drift %{y:.2e}<extra></extra>"))
cats = [f"{o}<br>{lab}" for lab in ("Adam lr 1e-3", "Adam lr 1e-4") for o in order]
fig.update_xaxes(categoryorder="array", categoryarray=cats, title_text="Group and optimiser")
fig.update_yaxes(type="log", title_text=data["y_title"])
fig.update_layout(showlegend=False)
apply_theme(fig, height=460)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
