"""Budgeted adversarial forger success vs L2 budget, rebuilt from data.json."""
import json
from pathlib import Path

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE / "data.json").read_text())
colors = json.loads((HERE.parent / "entity_colors.json").read_text())
conds = list(dict.fromkeys(r["cond"] for r in rows))
fig = go.Figure()
for c in conds:
    rs = sorted([r for r in rows if r["cond"] == c], key=lambda r: r["eps_pct"])
    e50 = f"{rs[0]['eps50_censored']}{rs[0]['eps50_pct']:.1f}%"
    if rs[0].get("eps50_lo_pct") is not None:
        e50 += f" [{rs[0]['eps50_lo_pct']:.1f}, {rs[0]['eps50_hi_pct']:.1f}]"
    fig.add_trace(go.Scatter(
        x=[r["eps_pct"] for r in rs], y=[r["mean"] for r in rs], name=f"{rs[0]['label']} (ε50 {e50})",
        mode="lines+markers", line_color=colors[c], marker_color=colors[c],
        error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rs],
                     arrayminus=[r["mean"] - r["lo"] for r in rs], thickness=1.2, width=3),
        hovertemplate=rs[0]["label"] + "<br>ε %{x}%<br>success %{y:.3f}<extra></extra>"))
add_reference_line(fig, y=0.5, label="50% success", label_position="left")
fig.update_xaxes(title_text="Forger L2 budget ε (% of weight norm)", type="log", tickvals=[1, 2, 5, 10, 20, 50],
                 ticktext=["1", "2", "5", "10", "20", "50"])
fig.update_yaxes(title_text="Forger success rate", range=[0, 1.05])
fig.update_layout(legend=dict(orientation="v", xref="paper", yref="paper", x=0, y=-0.27, yanchor="top"), margin=dict(b=205))
apply_theme(fig, height=620)
save_figure_bundle(fig, "forgery_curve", root=str(HERE.parent), data=rows,
                   alt="Fraction of agents fooled by a white-box forger constrained to an L2 ball around the agent's weights, by budget and condition.")
