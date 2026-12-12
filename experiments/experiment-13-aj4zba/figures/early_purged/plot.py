#!/usr/bin/env python3
"""Secondary arms on the absolute generation axis: Round 11 history (gens 0-250), restore-early branches (predecessor
weight 1 from gen 150, gens 151-300) and purged-restore branches (C1 only, from gen 250), per seed.
Loads the co-located data.json only."""
import json
import os

from plotly.subplots import make_subplots
import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
MEAS = [("payoff", "Predecessor payoff"), ("certifies", "Residents certified by predecessors")]
CONDS = ["C1", "C1sd"]
SERIES = ["Round 11 history", "Restore-early (λ = 1 from gen 150)", "Purged restore (λ = 1 from gen 250)"]

fig = make_subplots(rows=len(MEAS), cols=2, shared_xaxes=True, horizontal_spacing=0.08, vertical_spacing=0.08,
                    subplot_titles=[f"{c}" if i == 0 else "" for i in range(len(MEAS)) for c in CONDS])
shown = set()
for r, (m, mlab) in enumerate(MEAS, start=1):
    for c, cond in enumerate(CONDS, start=1):
        for ser in SERIES:
            xs, ys = [], []
            for s in (0, 1, 2):
                pts = sorted((x["gen"], x["value"]) for x in D["rows"]
                             if x["cond"] == cond and x["seed"] == s and x["series"] == ser and x["measure"] == m)
                if pts:
                    xs += [p[0] for p in pts] + [None]
                    ys += [p[1] for p in pts] + [None]
            if not xs:
                continue
            show = ser not in shown
            shown.add(ser)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=ser, legendgroup=ser, showlegend=show,
                                     connectgaps=False,
                                     line=dict(color=D["colors"][ser], width=1.2 if ser == SERIES[0] else 1.6),
                                     opacity=0.45 if ser == SERIES[0] else 0.9,
                                     hovertemplate=f"{ser}<br>gen %{{x}}<br>%{{y:.3f}}<extra></extra>"),
                          row=r, col=c)
        fig.update_yaxes(title_text=mlab if c == 1 else None, row=r, col=c)
    add_reference_line(fig, y=D["baseline"][m], label=f"C2 maintained {D['baseline'][m]:.3g}", row=r, col="all",
                       label_position="left")
fig.update_yaxes(range=[0.8, 2.9], row=1)
fig.update_yaxes(range=[-0.03, 1.05], row=2)
for c in (1, 2):
    fig.update_xaxes(title_text="Generation", row=len(MEAS), col=c)
apply_theme(fig, height=560)
save_figure_bundle(fig, "early_purged", root=os.path.dirname(HERE), data=D,
                   alt="Predecessor payoff and certified share for C1 and C1sd: Round 11 history to gen 250, restore-early "
                       "branches (predecessor weight 1 from gen 150) and, for C1, purged-restore branches from gen 250, per "
                       "seed, with the C2 maintained level as a reference line.")
