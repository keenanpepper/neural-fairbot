"""Forger success vs budget eps for round-4 V-cert and the three FP-cert pilots (rebuilt from data.json).
Seed-bootstrap 95% intervals as bands. Colors: figures/entity_colors.json."""
import json
import os

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
COL = {"R4Vcert": "#4E728A", "FPcert": "#C4650D", "FPcert-w1000": "#84713A", "FPcert-w2500": "#31362E"}
fig = go.Figure()
for key in ["R4Vcert", "FPcert", "FPcert-w1000", "FPcert-w2500"]:
    rs = sorted((r for r in D["rows"] if r["config"] == key), key=lambda r: r["eps"])
    lab = f"{rs[0]['label']} ({rs[0]['n_seeds']} seeds)"
    x = [r["eps"] for r in rs]
    c = COL[key]
    rgb = tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
    fig.add_trace(go.Scatter(x=x + x[::-1], y=[r["hi"] for r in rs] + [r["lo"] for r in rs][::-1], fill="toself",
                             fillcolor=f"rgba{rgb + (0.13,)}", line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=[r["success"] for r in rs], mode="lines+markers", name=lab,
                             line=dict(color=c, width=3 if key == "R4Vcert" else 2.5), marker=dict(size=6),
                             hovertemplate=lab + "<br>ε %{x}: %{y:.4f}<extra></extra>"))
add_reference_line(fig, y=0.10, label="Test 1 threshold 0.10", label_position="left")
fig.update_xaxes(title_text="Forger budget ε (fraction of the agent's weight norm)", type="log",
                 tickvals=[0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
fig.update_yaxes(title_text="Forger success rate", range=[0, 1.02])
fig.update_layout(legend=dict(orientation="h", y=-0.3, x=0, xanchor="left"))
apply_theme(fig, height=440)
save_figure_bundle(
    fig, "forgery_curve", root=os.path.dirname(HERE), data=D,
    alt="Forger success rate against budget on a log axis. Round 4 V-cert rises from 0.125 at 0.1 to 0.75 at 0.2; "
        "the FP-cert pilots reach 0.31, 0.44 and 0.63 at 0.2, all far above the 0.10 threshold.")
