#!/usr/bin/env python3
"""Compatible residents split by restoration-ancestor class (stacked) and the resident share descended from a
compatible ancestor (line), per restore / purged run. Loads the co-located data.json only."""
import json
import os

from plotly.subplots import make_subplots
import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
RUNS = [r for r in ("R-C1", "R-C1sd", "P-C1") if any(x["run"] == r for x in D["rows"])]
LAB = {"res_compat_canc": "Compatible, from compatible ancestor",
       "res_compat_ianc": "Compatible, from incompatible ancestor",
       "res_compat_ent": "Compatible, from later entrant",
       "res_share_canc": "All residents from compatible ancestors"}
RUNLAB = {"R-C1": "Restore C1", "R-C1sd": "Restore C1sd", "P-C1": "Purged C1"}

titles = [f"{RUNLAB[r]}, seed {s}" for r in RUNS for s in (0, 1, 2)]
fig = make_subplots(rows=len(RUNS), cols=3, shared_xaxes=True, shared_yaxes=True, subplot_titles=titles,
                    horizontal_spacing=0.04, vertical_spacing=0.09)
shown = set()
for i, run in enumerate(RUNS, start=1):
    for s in (0, 1, 2):
        for k in ("res_compat_canc", "res_compat_ianc", "res_compat_ent", "res_share_canc"):
            pts = sorted((x["rel"], x["value"]) for x in D["rows"] if x["run"] == run and x["seed"] == s and x["key"] == k)
            if not pts:
                continue
            show = k not in shown
            shown.add(k)
            if k == "res_share_canc":
                tr = go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines", name=LAB[k], legendgroup=k,
                                showlegend=show, line=dict(color=D["colors"][k], width=1.4, dash="dot"),
                                hovertemplate=f"{LAB[k]}<br>gen +%{{x}}<br>%{{y:.3f}}<extra></extra>")
            else:
                tr = go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines", name=LAB[k], legendgroup=k,
                                showlegend=show, stackgroup=f"{run}{s}", line=dict(color=D["colors"][k], width=0.5),
                                fillcolor=D["colors"][k],
                                hovertemplate=f"{LAB[k]}<br>gen +%{{x}}<br>%{{y:.3f}}<extra></extra>")
            fig.add_trace(tr, row=i, col=s + 1)
    fig.update_yaxes(title_text="Share of residents", row=i, col=1, range=[0, 1.02])
for s in (0, 1, 2):
    fig.update_xaxes(title_text="Generations since restoration", row=len(RUNS), col=s + 1)
apply_theme(fig, height=200 + 190 * len(RUNS))
save_figure_bundle(fig, "ancestry", root=os.path.dirname(HERE), data=D,
                   alt="Per run and seed: share of residents that predecessors certify, stacked by restoration-ancestor "
                       "class, with a dotted line for the share of residents descended from a compatible ancestor.")
