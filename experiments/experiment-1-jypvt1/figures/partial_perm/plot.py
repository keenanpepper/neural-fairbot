"""P(cooperate) toward partially permuted self-copies vs number of hidden units moved, rebuilt from data.json."""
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
    rs = sorted([r for r in rows if r["cond"] == c], key=lambda r: r["k"])
    fig.add_trace(go.Scatter(
        x=[r["k"] for r in rs], y=[r["mean"] for r in rs], name=rs[0]["label"], mode="lines+markers",
        line_color=colors[c], marker_color=colors[c],
        error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rs],
                     arrayminus=[r["mean"] - r["lo"] for r in rs], thickness=1.2, width=3),
        customdata=[[r["rel_code_dist"]] for r in rs],
        hovertemplate=rs[0]["label"] + "<br>%{x} units moved (code distance %{customdata[0]:.2f})"
                      "<br>P(C) %{y:.3f}<extra></extra>"))
# relative code distance per k is nearly identical across conditions; label ticks with the C2 values
ref = {r["k"]: r["rel_code_dist"] for r in rows if r["cond"] == "C2"}
ks = sorted(ref)
fig.update_xaxes(title_text="Hidden units moved, of 32 (relative code distance)", tickvals=ks,
                 ticktext=[f"{k}<br>({ref[k]:.2f})" for k in ks])
fig.update_yaxes(title_text="P(cooperate) toward copy", range=[0, 1.05])
fig.update_layout(legend=dict(orientation="h", xref="paper", yref="paper", x=0, y=-0.32, yanchor="top"), margin=dict(b=140))
apply_theme(fig, height=500)
save_figure_bundle(fig, "partial_perm", root=str(HERE.parent), data=rows,
                   alt="Cooperation toward a functionally identical copy of the agent as more hidden units are permuted, by training condition.")
