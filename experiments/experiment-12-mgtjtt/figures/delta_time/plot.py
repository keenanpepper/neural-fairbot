"""Counterfactual gene-flip fitness delta (proof minus test, mean over all agents) over generations."""
import json
import os

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

DASH = ["solid", "dash", "dot"]          # seed 0, 1, 2
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
fig = go.Figure()
for c in d["conds"]:
    for i, (s, v) in enumerate(sorted(d["series"].get(c, {}).items())):
        fig.add_trace(go.Scatter(x=v["gen"], y=v["delta_all"], mode="lines+markers", marker=dict(size=4),
                                 line=dict(color=d["colors"][c], width=1.3, dash=DASH[int(s)]), name=(d["labels"][c] if i == 0 else f"{c} seed {s}"), legendgroup=c,
                                 showlegend=(i == 0), customdata=v["p_all"],
                                 hovertemplate=f"{c} seed {s}<br>gen %{{x}}<br>Δ %{{y:.3f}}<br>proof share %{{customdata:.2f}}<extra></extra>"))
fig.add_vrect(x0=d["fade"][0], x1=d["fade"][1], fillcolor="#988453", opacity=0.12, line_width=0)
add_reference_line(fig, y=0, label="no incentive", label_position="right")
fig.update_xaxes(title_text="Generation")
fig.update_yaxes(title_text="Δ fitness, proof − test")
apply_theme(fig, height=460)
save_figure_bundle(fig, "delta_time", root=os.path.dirname(HERE), data=d,
                   alt="Line chart of the counterfactual gene-flip fitness difference (proof minus test, mean over "
                       "all agents) every 10 generations, one line per seed and condition, with a zero reference and "
                       "the fade window shaded.")
