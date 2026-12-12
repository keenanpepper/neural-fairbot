#!/usr/bin/env python3
"""Self-adapted mutation scale (sigma, one-fifth rule) and predecessor-compatible resident share on the absolute
generation axis. Row 1: sigma for the Round 11 history (C1 / C1sd gens 0-250, C2 gens 0-250 as reference) and the
round-11b branches (restore R and control K from gen 250, restore-early E from gen 150). Row 2: share of residents
compatible with the predecessors (round-11b branches only; not logged in Round 11). Loads the co-located data.json only."""
import json
import os

from plotly.subplots import make_subplots
import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
CONDS = ["C1", "C1sd"]
SERIES = ["C2 history (maintained)", "Round 11 history", "Control (λ = 0)", "Restore-early (λ = 1 from gen 150)",
          "Restore (λ = 1)"]
MEAS = [("sigma", "Mutation scale σ (log)"), ("compat_res", "Residents compatible with predecessors")]

fig = make_subplots(rows=2, cols=2, shared_xaxes=True, horizontal_spacing=0.08, vertical_spacing=0.08,
                    subplot_titles=CONDS + ["", ""])
shown = set()
for r, (m, mlab) in enumerate(MEAS, start=1):
    for c, cond in enumerate(CONDS, start=1):
        for ser in SERIES:
            xs, ys = [], []
            for s in (0, 1, 2):
                pts = sorted((x["gen"], x["value"]) for x in D["rows"]
                             if x["cond"] in (cond, "C2") and x["seed"] == s and x["series"] == ser and x["measure"] == m)
                if pts:
                    xs += [p[0] for p in pts] + [None]
                    ys += [p[1] for p in pts] + [None]
            if not xs:
                continue
            show = ser not in shown
            shown.add(ser)
            hist = "history" in ser
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=ser, legendgroup=ser, showlegend=show,
                                     connectgaps=False, line=dict(color=D["colors"][ser], width=1.1 if hist else 1.5),
                                     opacity=0.5 if hist else 0.9,
                                     hovertemplate=f"{ser}<br>gen %{{x}}<br>%{{y:.4g}}<extra></extra>"),
                          row=r, col=c)
        fig.update_yaxes(title_text=mlab if c == 1 else None, row=r, col=c)
fig.update_yaxes(type="log", range=[-3.1, -1.6], tickvals=[0.001, 0.002, 0.005, 0.01, 0.02],
                 ticktext=["0.001", "0.002", "0.005", "0.01", "0.02"], row=1)
fig.update_yaxes(range=[-0.03, 1.05], row=2)
for c in (1, 2):
    fig.update_xaxes(title_text="Generation", row=2, col=c)
apply_theme(fig, height=600)
save_figure_bundle(fig, "sigma_compat", root=os.path.dirname(HERE), data=D,
                   alt="Top: self-adapted mutation scale per seed on a log axis. In Round 11, C1 and C1sd sigma rose from "
                       "about 0.0013 to about 0.01 between gens 100 and 125 while C2 stayed near 0.0015; in round-11b "
                       "branches sigma falls back only in runs that recover. Bottom: share of residents compatible with "
                       "the predecessors in the restore, control and restore-early branches.")
