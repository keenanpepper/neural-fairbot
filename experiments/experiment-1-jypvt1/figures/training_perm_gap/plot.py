"""Permutation gap during training (in-training eval every 1000 steps), rebuilt from data.json."""
import json
from pathlib import Path

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE / "data.json").read_text())
colors = json.loads((HERE.parent / "entity_colors.json").read_text())
conds = list(dict.fromkeys(r["cond"] for r in rows))
fig = go.Figure()
for c in conds:
    rs = sorted([r for r in rows if r["cond"] == c], key=lambda r: r["step"])
    fig.add_trace(go.Scatter(x=[r["step"] for r in rs], y=[r["perm_gap"] for r in rs], name=rs[0]["label"],
                             mode="lines+markers", line_color=colors[c], marker_color=colors[c],
                             hovertemplate=rs[0]["label"] + "<br>step %{x}<br>gap %{y:.3f}<extra></extra>"))
fig.update_xaxes(title_text="Training step")
fig.update_yaxes(title_text="Permutation gap", range=[-0.05, 1.05])
fig.update_layout(legend=dict(orientation="h", xref="paper", yref="paper", x=0, y=-0.32, yanchor="top"), margin=dict(b=140))
apply_theme(fig, height=500)
save_figure_bundle(fig, "training_perm_gap", root=str(HERE.parent), data=rows,
                   alt="Permutation gap (cooperation with exact copy minus permuted copy) over training for each condition, mean over 40 learners.")
