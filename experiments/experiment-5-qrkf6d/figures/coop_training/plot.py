"""Training trajectories of the 5k-step pilots (rebuilt from data.json): within-population learner-learner
cooperation, a_me (weight on the 'opponent cooperates with me' input) and Omax (certified opaque bound).
Vertical lines mark where the warm-up runs switch from optimistic to fixed-point grounding. Colors: entity_colors.json."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
RUNS = [("R4Vcert", "#4E728A"), ("FPcert", "#C4650D"), ("FPcert-w1000", "#84713A"), ("FPcert-w2500", "#31362E")]
MET = [("cross_coop", "Learner–learner P(C)"), ("a_me", "a_me"), ("Omax", "Omax")]
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06)
for i, (m, ylab) in enumerate(MET, start=1):
    for run, color in RUNS:
        rs = sorted((r for r in D["rows"] if r["run"] == run and r["metric"] == m), key=lambda r: r["step"])
        fig.add_trace(go.Scatter(x=[r["step"] for r in rs], y=[r["value"] for r in rs], mode="lines",
                                 name=rs[0]["label"], legendgroup=run, showlegend=(i == 1),
                                 line=dict(color=color, width=2.5 if run == "FPcert-w2500" else 2),
                                 hovertemplate=rs[0]["label"] + f"<br>step %{{x}}: {m} %{{y:.4f}}<extra></extra>"),
                      row=i, col=1)
    fig.update_yaxes(title_text=ylab, row=i, col=1)
fig.update_yaxes(range=[0, 1.02], row=1, col=1)
for s, lab in [(1000, "1k warm-up ends"), (2500, "2.5k warm-up ends")]:
    add_reference_line(fig, x=s, label=lab if s == 2500 else None, label_position="top", row="all", col=1)
fig.update_xaxes(title_text="Training step", range=[0, 5000], row=3, col=1)
fig.update_layout(legend=dict(orientation="h", y=-0.12, x=0, xanchor="left"))
apply_theme(fig, height=620)
save_figure_bundle(
    fig, "coop_training", root=os.path.dirname(HERE), data=D,
    alt="Three stacked panels over 5,000 training steps. Round 4 V-cert reaches 0.96 learner-learner cooperation with "
        "a_me rising to 1.29. FP-cert from scratch peaks at 0.51 (step 150) and ends at 0.06 with a_me near 0.44. The "
        "2.5k warm-up run reaches 0.93, collapses to 0.017 one log step after switching to fixed-point grounding, and "
        "recovers to about 0.5 while a_me falls from 1.0 to 0.65.")
