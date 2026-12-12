"""Counterfactual delta vs the current proof-demand share, pooled over generations and seeds (frequency dependence)."""
import json
import os

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
SYM = {"C1": "circle", "C2": "circle-open", "C3": "square", "C1sd": "diamond", "C4a": "triangle-up", "C4b": "triangle-down-open"}
fig = go.Figure()
for c in d["conds"]:
    P = d["points"].get(c, [])
    if not P:
        continue
    fig.add_trace(go.Scatter(x=[p[0] for p in P], y=[p[1] for p in P], mode="markers", name=d["labels"][c],
                             marker=dict(color=d["colors"][c], size=7, opacity=0.7, symbol=SYM[c]),
                             customdata=[[p[2], p[3], p[4]] for p in P],
                             hovertemplate=f"{c}<br>proof share %{{x:.2f}}<br>Δ %{{y:.3f}}<br>gen %{{customdata[0]}} "
                                           f"seed %{{customdata[1]}} λ %{{customdata[2]}}<extra></extra>"))
add_reference_line(fig, y=0, label="no incentive", label_position="left")
fig.update_xaxes(title_text="Proof-demand share of all agents", range=[-0.02, 1.02])
fig.update_yaxes(title_text="Δ fitness, proof − test")
apply_theme(fig, height=460)
save_figure_bundle(fig, "delta_p", root=os.path.dirname(HERE), data=d,
                   alt="Scatter of the mean counterfactual gene-flip fitness difference against the population's "
                       "current proof-demand share, one point per condition, seed and evaluated generation, with a "
                       "zero reference.")
