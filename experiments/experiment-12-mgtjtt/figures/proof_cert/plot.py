"""Resident proof-demand share (top row) and certified share (bottom row) over generations, one column per
condition (C1, C2, C3, C4a, C4b, C1sd), one line per seed; predecessor fade window shaded, C4 shock at gen 150."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

DASH = ["solid", "dash", "dot"]          # seed 0, 1, 2
SHORT = {"C1": "C1<br>choice, fade", "C2": "C2<br>choice, kept", "C3": "C3<br>proofs fixed",
         "C4a": "C4a<br>sleepers 150+", "C4b": "C4b<br>no sleepers", "C1sd": "C1sd<br>shared DR"}
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
conds = d["conds"]
fig = make_subplots(rows=2, cols=len(conds), shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.018,
                    vertical_spacing=0.1, column_titles=[SHORT[c] for c in conds],
                    row_titles=["Demand proofs", "Certified"])
for j, c in enumerate(conds, start=1):
    for i, (s, v) in enumerate(sorted(d["series"].get(c, {}).items())):
        for r, k in ((1, "proof_res"), (2, "cert_res")):
            fig.add_trace(go.Scatter(x=v["gen"], y=v[k], mode="lines",
                                     line=dict(color=d["colors"][c], width=1.3, dash=DASH[int(s)]),
                                     name=f"seed {s}", legendgroup=f"seed{s}", showlegend=False,
                                     hovertemplate=f"{c} seed {s}<br>gen %{{x}}<br>%{{y:.3f}}<extra></extra>"),
                          row=r, col=j)
    for r in (1, 2):
        if c != "C2":       # C2 keeps the predecessors at weight 1 throughout
            fig.add_vrect(x0=d["fade"][0], x1=d["fade"][1], fillcolor="#988453", opacity=0.12, line_width=0, row=r, col=j)
        if c in ("C4a", "C4b"):
            fig.add_vline(x=d["shock"], line=dict(color="#31362E", width=1, dash="dot"), row=r, col=j)
for s in range(3):     # neutral legend entries for the seed line styles
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#6B6B6B", width=1.3, dash=DASH[s]),
                             name=f"seed {s}", showlegend=True, hoverinfo="skip"), row=1, col=1)
for r in (1, 2):
    fig.update_yaxes(range=[-0.03, 1.03], row=r, col=1, title_text="Share of residents")
fig.update_xaxes(range=[0, 250], tickvals=[0, 100, 200])
fig.update_xaxes(title_text="Generation", row=2)
apply_theme(fig, height=520)
fig.update_layout(legend=dict(title_text="Line style"))
save_figure_bundle(fig, "proof_cert", root=os.path.dirname(HERE), data=d,
                   alt="Small multiples, two rows by six columns: share of residents demanding proofs (top) and share "
                       "with a whole-domain certificate (bottom) over 250 generations for C1, C2, C3, C4a, C4b and "
                       "C1sd, one line per seed; predecessor fade window (generations 50-100) shaded and the C4 "
                       "sleeper switch at generation 150 marked.")
