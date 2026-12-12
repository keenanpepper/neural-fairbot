"""C4 shock: sleepers released at gen 150 (C4a) vs the paired no-sleeper branch (C4b)."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
rows = [("proof_res", "Residents that demand proofs"), ("cert_res", "Residents with a whole-domain certificate"),
        ("cert_mutual", "Certified mutual cooperation among residents"), ("sleeper_res", "Sleeper share of residents")]
fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=[t for _, t in rows])
for c in d["conds"]:
    for i, (s, v) in enumerate(sorted(d["series"].get(c, {}).items())):
        for r, (k, _) in enumerate(rows, 1):
            dash = ["solid", "dash", "dot"][int(s)]
            fig.add_trace(go.Scatter(x=v["gen"], y=v[k], mode="lines", line=dict(color=d["colors"][c], width=1.4, dash=dash),
                                     name=(d["labels"][c] if i == 0 else f"{c} seed {s}"), legendgroup=c, showlegend=(i == 0 and r == 1),
                                     hovertemplate=f"{c} seed {s}<br>gen %{{x}}<br>%{{y:.3f}}<extra></extra>"),
                          row=r, col=1)
for r in range(1, 5):
    fig.add_vrect(x0=d["fade"][0], x1=d["fade"][1], fillcolor="#988453", opacity=0.12, line_width=0, row=r, col=1)
    fig.add_vline(x=d["shock"], line=dict(color="#31362E", width=1.5, dash="dot"), row=r, col=1)
    fig.update_yaxes(range=[-0.02, 1.02], title_text="Share", row=r, col=1)
fig.update_xaxes(title_text="Generation", row=4, col=1)
apply_theme(fig, height=860)
save_figure_bundle(fig, "c4_shock", root=os.path.dirname(HERE), data=d,
                   alt="Four stacked line panels for the gameable-test condition: resident proof-demand share, "
                       "certified share, certified mutual cooperation and sleeper share, per seed, with sleepers "
                       "released at generation 150 (C4a, solid) versus not (C4b, dashed).")
