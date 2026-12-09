"""Functional-trust index of learned agents vs variant radius, rebuilt from data.json."""
import json
from pathlib import Path

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE / "data.json").read_text())
colors = json.loads((HERE.parent / "entity_colors.json").read_text())
L = [r for r in rows if r["reader"] == "learned agent"]
conds = list(dict.fromkeys(r["cond"] for r in L))
fig = go.Figure()
for c in conds:
    rs = sorted([r for r in L if r["cond"] == c], key=lambda r: r["radius"])
    fig.add_trace(go.Scatter(
        x=[100 * r["radius"] for r in rs], y=[r["fti"] for r in rs], name=rs[0]["label"], mode="lines+markers",
        line_color=colors[c], marker_color=colors[c],
        error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["fti"] for r in rs],
                     arrayminus=[r["fti"] - r["lo"] for r in rs], thickness=1.2, width=3),
        customdata=[[r["n_agents"], r["lo"], r["hi"]] for r in rs],
        hovertemplate=rs[0]["label"] + "<br>radius %{x}%<br>FTI %{y:.3f} [%{customdata[1]:.3f}, %{customdata[2]:.3f}]"
                      "<br>agents %{customdata[0]}<extra></extra>"))
add_reference_line(fig, y=0, label="no functional discrimination", label_position="right")
fig.update_xaxes(title_text="Variant radius (% of weight norm)", type="log", tickvals=[2, 5, 10], ticktext=["2", "5", "10"])
fig.update_yaxes(title_text="Functional-trust index", range=[-0.15, 1.05])
fig.update_layout(legend=dict(orientation="h", xref="paper", yref="paper", x=0, y=-0.32, yanchor="top"), margin=dict(b=140))
apply_theme(fig, height=500)
save_figure_bundle(fig, "fti_by_radius", root=str(HERE.parent), data=rows,
                   alt="Functional-trust index against variant radius for each training condition with seed-bootstrap 95% intervals.")
