"""Demand x supply composition of residents (proof/test gene x certified/uncertified), stacked, per condition and seed."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
conds = [c for c in d["conds"] if d["series"].get(c)]
seeds = ["0", "1", "2"]
titles = [f"{c} seed {s}" for c in conds for s in seeds]
fig = make_subplots(rows=len(conds), cols=3, shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.035,
                    horizontal_spacing=0.03, subplot_titles=titles)
for ri, c in enumerate(conds, 1):
    for ci, s in enumerate(seeds, 1):
        v = d["series"][c].get(s)
        if not v:
            continue
        for g in ("PC", "PU", "TC", "TU"):
            fig.add_trace(go.Scatter(x=v["gen"], y=v[f"{g}_res"], mode="lines", stackgroup=f"{c}{s}",
                                     line=dict(width=0.5, color=d["group_colors"][g]), fillcolor=d["group_colors"][g],
                                     name=d["group_labels"][g], legendgroup=g, showlegend=(ri == 1 and ci == 1),
                                     hovertemplate=f"{c} s{s} {g}<br>gen %{{x}}<br>%{{y:.3f}}<extra></extra>"),
                          row=ri, col=ci)
        fig.update_yaxes(range=[0, 1], row=ri, col=ci)
    fig.update_yaxes(title_text="Share", row=ri, col=1)
for ci in range(1, 4):
    fig.update_xaxes(title_text="Generation", row=len(conds), col=ci)
apply_theme(fig, height=170 * len(conds) + 140)
save_figure_bundle(fig, "composition", root=os.path.dirname(HERE), data=d,
                   alt="Grid of stacked-area panels, one row per condition and one column per seed, showing the "
                       "resident shares of four groups: demands proofs and certified, demands proofs and uncertified, "
                       "accepts tests and certified, accepts tests and uncertified, over 250 generations.")
