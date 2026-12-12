#!/usr/bin/env python3
"""POST HOC mutant retention: share of 128 one-step mutants of a predecessor-compatible resident that remain
compatible, as a function of the mutation scale, per population state (Round 11 gens 40 / 150 / 250, restore and
restore-early finals). Lines = seed mean at fixed scales; open markers = per seed; diamonds = the state's own
self-adapted scale. Loads the co-located data.json only."""
import json
import os

from plotly.subplots import make_subplots
import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
CONDS = ["C1", "C1sd"]
FIXED = ["0.001", "0.003", "0.01"]

fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06, subplot_titles=CONDS)
shown = set()
for c, cond in enumerate(CONDS, start=1):
    for lab in D["order"]:
        r = D["summary"].get(cond, {}).get(lab)
        if not r:
            continue
        name = D["labels"][lab]
        color = D["colors"][lab]
        xs = [float(k) for k in FIXED if r["retention"].get(k) is not None]
        ys = [r["retention"][k] for k in FIXED if r["retention"].get(k) is not None]
        if not xs:
            continue
        show = name not in shown
        shown.add(name)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=name, legendgroup=name, showlegend=show,
                                 line=dict(color=color, width=1.8), marker=dict(size=7, color=color),
                                 hovertemplate=f"{name}<br>σ %{{x}}<br>retention %{{y:.3f}} (seed mean)<extra></extra>"),
                      row=1, col=c)
        px, py = [], []
        for k in FIXED:
            for v in r["retention_per_seed"].get(k, []):
                if v is not None:
                    px.append(float(k))
                    py.append(v)
        fig.add_trace(go.Scatter(x=px, y=py, mode="markers", legendgroup=name, showlegend=False,
                                 marker=dict(size=6, color=color, symbol="circle-open"),
                                 hovertemplate=f"{name}<br>σ %{{x}}<br>retention %{{y:.3f}} (one seed)<extra></extra>"),
                      row=1, col=c)
        ox, oy = [], []
        for sg, v in zip(r["sigma_own"], r["retention_per_seed"].get("own", [])):
            if v is not None:
                ox.append(sg)
                oy.append(v)
        if ox:
            fig.add_trace(go.Scatter(x=ox, y=oy, mode="markers", legendgroup=name, showlegend=False,
                                     marker=dict(size=10, color=color, symbol="diamond", line=dict(width=1, color="white")),
                                     hovertemplate=f"{name}<br>own σ %{{x:.4f}}<br>retention %{{y:.3f}}<extra></extra>"),
                          row=1, col=c)
    fig.update_xaxes(type="log", title_text="Mutation scale σ (log)", tickvals=[0.001, 0.002, 0.003, 0.005, 0.01, 0.015], ticktext=["0.001", "0.002", "0.003", "0.005", "0.01", "0.015"], range=[-3.1, -1.8], minor=dict(showgrid=False, ticks=""), row=1, col=c)
fig.update_yaxes(title_text="Mutants still compatible", range=[-0.03, 1.05], row=1, col=1)
apply_theme(fig, height=440)
save_figure_bundle(fig, "mutants", root=os.path.dirname(HERE), data=D,
                   alt="Post hoc: share of one-step mutants of predecessor-compatible residents that stay compatible, "
                       "against mutation scale, for Round 11 states and round-11b finals. Retention is high at sigma "
                       "0.001 and near zero at 0.01; diamonds mark each state's own self-adapted sigma.")
