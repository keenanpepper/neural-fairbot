"""Why predecessors stop certifying successors: resident x predecessor pairs by verification outcome, per seed.
Data: results/legibility11_summary.json via src/legibility_summary11.py (post hoc diagnostic src/legibility11.py)."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
cats = [(c["key"], c["name"], c["color"]) for c in d["categories"]]
order = ["certified", "fixedpoint", "margin_none", "margin_cx_I", "margin_cx_T", "no_trust"]
cats = sorted(cats, key=lambda t: order.index(t[0]))
rows = [("C1", "C1 choice, predecessors fade"), ("C1sd", "C1sd shared DefectRock check (exploratory)")]
seeds = [0, 1, 2]
gens = ["80", "90", "100", "110", "120", "250"]
fig = make_subplots(rows=2, cols=3, shared_yaxes=True, shared_xaxes=True, horizontal_spacing=0.03, vertical_spacing=0.12,
                    subplot_titles=[f"{c} seed {s}" for c, _ in rows for s in seeds])
for i, (cond, _) in enumerate(rows):
    for j, s in enumerate(seeds):
        run = d["per_run"][f"{cond}-s{s}"]
        for key, name, col in cats:
            if key == "no_trust" and all(run[g]["cat"][key] == 0 for g in gens):
                continue
            fig.add_trace(go.Bar(x=gens, y=[run[g]["cat"][key] for g in gens], name=name, marker_color=col,
                                 legendgroup=key, showlegend=(i == 0 and j == 0),
                                 hovertemplate=f"{cond} s{s}, gen %{{x}}<br>{name}: %{{y:.4f}}<extra></extra>"),
                          row=i + 1, col=j + 1)
fig.update_layout(barmode="stack", bargap=0.15, legend=dict(orientation="h", y=-0.18, x=0, traceorder="normal"))
fig.update_xaxes(type="category", categoryorder="array", categoryarray=gens)
for j in range(3):
    fig.update_xaxes(title_text="Generation (snapshot)", row=2, col=j + 1)
fig.update_yaxes(range=[0, 1])
fig.update_yaxes(title_text="Share of pairs", row=1, col=1)
fig.update_yaxes(title_text="Share of pairs", row=2, col=1)
apply_theme(fig, height=560)
save_figure_bundle(fig, "legibility", root=os.path.dirname(HERE), data=d,
                   alt="Stacked bars per seed for C1 (top) and C1sd (bottom) at snapshot generations 80-250: pairs "
                       "are almost all certified at gens 80-90; at gen 100 (predecessor weight just reached 0) about a "
                       "quarter fail with a positive certified margin that is too thin for the mutual fixed point; "
                       "at gens 110-120 counterexamples at the trusting input and no-counterexample failures appear; "
                       "by gen 250 counterexamples at the trusting input make up 0.78-1.00 of pairs.")
