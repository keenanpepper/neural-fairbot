"""Mechanism of the demand collapse: actual fitness gap (proof - test agents), mutual cooperation in mixed
proof x test pairings, and resident proof share over gens 0-80; C1, C2, C1sd, 3 seeds each."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

DASH = ["solid", "dash", "dot"]          # seed 0, 1, 2
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                    subplot_titles=("Fitness gap, proof-demanding minus test-accepting agents",
                                    "Mutual cooperation in proof x test pairings",
                                    "Residents that demand proofs"))
for c in d["conds"]:
    for i, (s, v) in enumerate(sorted(d["series"].get(c, {}).items())):
        for r, k in ((1, "fit_gap"), (2, "mixed_mutual"), (3, "proof_res")):
            fig.add_trace(go.Scatter(x=v["gen"], y=v[k], mode="lines", connectgaps=False,
                                     line=dict(color=d["colors"][c], width=1.4, dash=DASH[int(s)]),
                                     name=(d["labels"][c] if i == 0 else f"{c} seed {s}"), legendgroup=c,
                                     showlegend=(i == 0 and r == 1),
                                     hovertemplate=f"{c} seed {s}<br>gen %{{x}}<br>%{{y:.3f}}<extra></extra>"),
                          row=r, col=1)
add_reference_line(fig, y=0, label="equal fitness", label_position="right", row=1, col=1)
fig.update_yaxes(title_text="Δ payoff", row=1, col=1)
fig.update_yaxes(title_text="Share", range=[-0.02, 1.02], row=2, col=1)
fig.update_yaxes(title_text="Share", range=[-0.02, 1.02], row=3, col=1)
fig.update_xaxes(title_text="Generation", row=3, col=1)
apply_theme(fig, height=720)
save_figure_bundle(fig, "mechanism", root=os.path.dirname(HERE), data=d,
                   alt="Three stacked line panels over generations 0-80 for C1, C2 and C1sd (one line per seed): the "
                       "actual mean fitness of proof-demanding minus test-accepting agents, the mutual cooperation "
                       "rate in mixed proof x test pairings, and the resident proof-demand share.")
