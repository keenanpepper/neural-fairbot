#!/usr/bin/env python3
"""Final 20-generation normalised recovery per seed for each arm (restore, control, restore-early, purged),
for the three predecessor-facing measures. Loads the co-located data.json only."""
import json
import os

from plotly.subplots import make_subplots
import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
MEAS = [("payoff", "Predecessor payoff"), ("mutual", "Mutual cooperation"), ("certifies", "Certified share")]
ARMS = [("K", "Control"), ("R", "Restore"), ("E", "Restore-early"), ("P", "Purged")]
CATS = [(c, a, f"{c} {lab}") for c in ("C1", "C1sd") for a, lab in ARMS
        if any(x["cond"] == c and x["arm"] == a for x in D["rows"])]

fig = make_subplots(rows=len(MEAS), cols=1, shared_xaxes=True, vertical_spacing=0.07)
shown = set()
for r, (m, mlab) in enumerate(MEAS, start=1):
    for arm, name in ARMS:
        pts = [(lab, x) for cond, a, lab in CATS if a == arm for x in D["rows"]
               if x["cond"] == cond and x["arm"] == arm and x["measure"] == m]
        if not pts:
            continue
        show = arm not in shown
        shown.add(arm)
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1]["final_nr"] for p in pts], mode="markers", name=name,
                                 legendgroup=arm, showlegend=show,
                                 marker=dict(color=D["colors"][arm], size=9, opacity=0.85),
                                 customdata=[[p[1]["seed"], p[1]["t_max"]] for p in pts],
                                 hovertemplate="%{x}<br>seed %{customdata[0]}, gens run %{customdata[1]}"
                                               "<br>%{y:.3f}<extra></extra>"), row=r, col=1)
    fig.update_yaxes(title_text=mlab, row=r, col=1)
    add_reference_line(fig, y=1.0, label="C2 level", row=r, col=1, label_position="right")
    add_reference_line(fig, y=0.0, label="collapsed", row=r, col=1, label_position="right")
fig.update_yaxes(range=[-0.15, 1.15])
fig.update_xaxes(title_text="Condition and arm", row=len(MEAS), col=1, categoryorder="array", categoryarray=[c[2] for c in CATS])
apply_theme(fig, height=560)
save_figure_bundle(fig, "final_recovery", root=os.path.dirname(HERE), data=D,
                   alt="Final 20-generation normalised recovery (0 = collapsed start, 1 = C2 maintained level) per seed "
                       "for control, restore, restore-early and purged arms in C1 and C1sd, for predecessor payoff, "
                       "mutual cooperation and certified share.")
