#!/usr/bin/env python3
"""POST HOC. Share of residents in each willingness x legibility class, seed mean, for Round 11 states (gens 40, 100,
150, 250) and the final round-11b populations of each arm. Loads the co-located data.json only."""
import json
import os

from plotly.subplots import make_subplots
import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
CONDS = [c for c in ("C1", "C1sd") if c in D["summary"]]
CLS = [("WL", "Willing and legible"), ("WnL", "Willing, not legible"), ("nWL", "Not willing, legible"),
       ("nWnL", "Neither")]

fig = make_subplots(rows=1, cols=len(CONDS), shared_yaxes=True, horizontal_spacing=0.06, subplot_titles=CONDS)
for c, cond in enumerate(CONDS, start=1):
    labs = [lab for lab in D["order"] if lab in D["summary"][cond]]
    names = [D["labels"][lab] for lab in labs]
    for k, name in CLS:
        ys = [D["summary"][cond][lab][k] for lab in labs]
        n = [D["summary"][cond][lab]["n_seeds"] for lab in labs]
        fig.add_trace(go.Bar(x=names, y=ys, name=name, legendgroup=k, showlegend=(c == 1),
                             marker_color=D["colors"][k], customdata=n,
                             hovertemplate=f"{name}<br>%{{x}}<br>%{{y:.3f}} of residents (seed mean, n = %{{customdata}})"
                                           "<extra></extra>"), row=1, col=c)
fig.update_layout(barmode="stack")
fig.update_yaxes(title_text="Share of residents", range=[0, 1.0], row=1, col=1)
for c in range(1, len(CONDS) + 1):
    fig.update_xaxes(title_text="Population state", row=1, col=c)
apply_theme(fig, height=460)
save_figure_bundle(fig, "willing_legible", root=os.path.dirname(HERE), data=D,
                   alt="Stacked shares of residents that are willing (cooperate when given the historical proof inputs) "
                       "and legible (certified by most predecessors), for Round 11 generations 40-250 and the final "
                       "populations of each round-11b arm, in C1 and C1sd.")
