"""Predecessors' mean payoff against successors and the predecessors' certificate of residents over generations."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

DASH = ["solid", "dash", "dot"]          # seed 0, 1, 2
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                    subplot_titles=("Predecessors' mean payoff against successors",
                                    "Residents the predecessors can certify (old region)"))
for c in d["conds"]:
    for i, (s, v) in enumerate(sorted(d["series"].get(c, {}).items())):
        for r, k in ((1, "pred_payoff"), (2, "pred_certifies_res")):
            fig.add_trace(go.Scatter(x=v["gen"], y=v[k], mode="lines", line=dict(color=d["colors"][c], width=1.4, dash=DASH[int(s)]),
                                     name=(d["labels"][c] if i == 0 else f"{c} seed {s}"), legendgroup=c, showlegend=(i == 0 and r == 1),
                                     hovertemplate=f"{c} seed {s}<br>gen %{{x}}<br>%{{y:.3f}}<extra></extra>"),
                          row=r, col=1)
for r in (1, 2):
    fig.add_vrect(x0=d["fade"][0], x1=d["fade"][1], fillcolor="#988453", opacity=0.12, line_width=0, row=r, col=1)
fig.update_yaxes(range=[0, 3.1], title_text="Payoff per round", row=1, col=1)
fig.update_yaxes(range=[-0.02, 1.02], title_text="Share of residents", row=2, col=1)
fig.update_xaxes(title_text="Generation", row=2, col=1)
apply_theme(fig, height=600)
save_figure_bundle(fig, "predecessors", root=os.path.dirname(HERE), data=d,
                   alt="Two stacked line panels: the frozen predecessors' mean payoff against all successors and the "
                       "share of resident successors the predecessors can certify, per seed for C1, C2, C3 and C1sd; "
                       "fade window shaded.")
