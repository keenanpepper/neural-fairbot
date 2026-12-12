"""Part C, rule C2: sleeper share among survivors (left) and how often partners verified surviving sleepers (right).

Reads the co-located data.json (src/figdata8.py from results/analysis/analysis8.json). One row per condition; points
are seed means (3 seeds, last 20 generations) with seed-bootstrap 95% intervals.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"][::-1]          # first condition on top
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                    subplot_titles=("Sleeper share among survivors", "Surviving sleepers verified by partners"))
for col, key in ((1, "sleeper_share"), (2, "sleeper_verified_rate")):
    for r in rows:
        v = r[key]
        if not v:
            continue
        fig.add_trace(go.Scatter(
            x=[v["mean"]], y=[r["label"]], mode="markers", showlegend=False,
            marker=dict(size=10, color=r["color"]),
            error_x=dict(type="data", symmetric=False, array=[v["hi"] - v["mean"]], arrayminus=[v["mean"] - v["lo"]],
                         color=r["color"], thickness=1.5, width=4),
            hovertemplate=r["label"] + f"<br>%{{x:.3f}} [{v['lo']:.3f}, {v['hi']:.3f}], n={v['n']} seeds<extra></extra>"),
            row=1, col=col)
add_reference_line(fig, x=0.05, label="C2 threshold 0.05", row=1, col=1, label_position="top")
fig.update_xaxes(range=[-0.02, 1.02], title_text="share of survivors (last 20 gens)", row=1, col=1)
fig.update_xaxes(range=[-0.02, 1.02], title_text="verified rate (last 20 gens)", row=1, col=2)
fig.update_yaxes(title_text="condition", row=1, col=1)
apply_theme(fig, height=120 + 34 * len(rows), legend=False)
save_figure_bundle(fig, "c_sleepers", root=os.path.dirname(HERE), data=data, alt=data["alt"])
