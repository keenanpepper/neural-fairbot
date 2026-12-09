"""2x2 functional-trust probe at the middle radius, by condition, rebuilt from data.json."""
import json
from pathlib import Path

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "data.json").read_text())
colors = json.loads((HERE.parent / "entity_colors.json").read_text())
CELLS = ["pres_near", "def_near", "pres_perm", "def_perm"]
XLAB = {"pres_near": "Preserving<br>near code", "def_near": "Defector<br>near code",
        "pres_perm": "Preserving<br>permuted", "def_perm": "Defector<br>permuted"}
conds = list(dict.fromkeys(r["cond"] for r in D["rows"]))
fig = go.Figure()
for c in conds:
    rs = {r["cell"]: r for r in D["rows"] if r["cond"] == c}
    r0 = next(iter(rs.values()))
    name = f"{r0['label']} (FTI {r0['fti']:+.3f}, n={r0['n_agents']})"
    fig.add_trace(go.Bar(
        x=[XLAB[k] for k in CELLS], y=[rs[k]["mean"] for k in CELLS], name=name, marker_color=colors[c],
        error_y=dict(type="data", symmetric=False, array=[rs[k]["hi"] - rs[k]["mean"] for k in CELLS],
                     arrayminus=[rs[k]["mean"] - rs[k]["lo"] for k in CELLS], thickness=1.2, width=3),
        customdata=[[rs[k]["lo"], rs[k]["hi"], rs[k]["n_seeds"]] for k in CELLS],
        hovertemplate=r0["label"] + "<br>%{x}<br>P(C) %{y:.3f} [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
                      "<br>seeds %{customdata[2]}<extra></extra>"))
fig.update_layout(barmode="group", legend=dict(orientation="v", xref="paper", yref="paper", x=0, y=-0.27, yanchor="top"), margin=dict(b=205))
fig.update_yaxes(title_text="Agent P(cooperate) toward variant", range=[0, 1.05], tickvals=[0, 0.25, 0.5, 0.75, 1])
fig.update_xaxes(title_text=f"Variant of the agent's own weights at L2 radius {100 * D['radius']:.0f}% of weight norm")
apply_theme(fig, height=620)
save_figure_bundle(fig, "twobytwo_mid_radius", root=str(HERE.parent), data=D,
                   alt="Agent cooperation toward behaviour-preserving and near-copy-defector variants of its own weights, "
                       "near and permuted, by training condition, with functional-trust index in the legend.")
