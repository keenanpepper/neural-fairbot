"""Fixed-point diagnosis (rebuilt from data.json): one panel per final pilot population (2 seeds x 8 learners, all 256
ordered learner pairs A, X incl. A == X). x = c_A, y = c_X, where c = a_DR d + T(opponent) - Omax is the part of an
agent's certified logit toward the opponent that does not depend on the recursion. Color marks whether A's certified
bound u on X's cooperation at the fixed point (as played) is positive; diamonds are self pairs (c_A = c_X).
Verified on these data: both constants negative -> u <= 0 for every pair; both positive -> u > 0 for every pair."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
POPS = [("R4Vcert-pilot", "Round 4 V-cert pilot agents (under FP)"), ("FPcert", "FP-cert from scratch"),
        ("FPcert-w1000", "FP-cert, 1k warm-up"), ("FPcert-w2500", "FP-cert, 2.5k warm-up")]
SIGN = [(True, "Certified bound u > 0", "#2E6E4E"), (False, "Certified bound u ≤ 0", "#B9605B")]
fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.06,
                    vertical_spacing=0.12, subplot_titles=[p[1] for p in POPS])
shown = set()
for i, (pop, plab) in enumerate(POPS):
    row, col = i // 2 + 1, i % 2 + 1
    for pos, slab, color in SIGN:
        for is_self, sym in [(False, "circle"), (True, "diamond")]:
            rs = [r for r in D["rows"] if r["pop"] == pop and (r["u"] > 0) == pos and (r["cls"] == "self") == is_self]
            if not rs:
                continue
            leg = slab not in shown and not is_self
            if leg:
                shown.add(slab)
            fig.add_trace(go.Scatter(
                x=[r["c"] for r in rs], y=[r["cX"] for r in rs], mode="markers", name=slab, legendgroup=slab,
                showlegend=leg,
                marker=dict(color=color, symbol=sym, size=10 if is_self else 6, opacity=0.65,
                            line=dict(width=1 if is_self else 0, color="white")),
                customdata=[[r["cls"], r["u"], r["p_fp"], r["p_opt"]] for r in rs],
                hovertemplate=plab + "<br>%{customdata[0]} pair<br>c_A %{x:.3f}, c_X %{y:.3f}<br>u %{customdata[1]:.3f}"
                                     "<br>P(A→X) fixed point %{customdata[2]:.4f}, optimistic %{customdata[3]:.4f}"
                                     "<extra></extra>"), row=row, col=col)
    add_reference_line(fig, x=0, row=row, col=col)
    add_reference_line(fig, y=0, row=row, col=col)
for c in (1, 2):
    fig.update_xaxes(title_text="c_A (verifier)", row=2, col=c)
for r in (1, 2):
    fig.update_yaxes(title_text="c_X (verified)", row=r, col=1)
fig.update_layout(legend=dict(orientation="h", y=-0.16, x=0, xanchor="left"))
apply_theme(fig, height=600)
save_figure_bundle(
    fig, "fp_diagnosis", root=os.path.dirname(HERE), data=D,
    alt="Four scatter panels of 256 learner pairs each, plotted by the two agents' constant terms. Pairs with both "
        "constants negative never have a positive certified bound; pairs with both positive always do. All round-4 "
        "pilot pairs sit in the negative quadrant; positive bounds appear mainly among 2.5k-warm-up self and "
        "same-seed pairs.")
