"""Rebuild stage2_clamp from its co-located data.json (written by src/plot_stage2.py).

Per-agent relative L2 clamp distance (smallest edit found that makes the agent defect in every cell while a fixed probe
still decodes k(c)) for each population's eligible agents and for the two reference families, plus the relative
weight drift at which ordinary training removed each FairBot-initialised agent's cooperation (exploratory replay).
Populations with no eligible agents are listed in the x labels with 0 eligible.
"""
import json
import os

import plotly.graph_objects as go
from silico_figures import GRAPHITE, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
fig = go.Figure()
cats = []


def box(x, y, color, symbol="circle", size=6):
    fig.add_trace(go.Box(x=[x] * len(y), y=y, name=x, boxpoints="all", jitter=0.4, pointpos=0,
                         marker=dict(color=color, size=size, symbol=symbol), line=dict(color=color),
                         fillcolor="rgba(0,0,0,0)", showlegend=False))


for key, label, symbol in (("gated", "Hand-built<br>gated agents", "x"),
                           ("fairbot", "Supervised FairBot<br>references", "diamond")):
    x = f"{label}<br>(n={len(data['refs'][key])})"
    cats.append(x)
    box(x, data["refs"][key], GRAPHITE, symbol, 7)
for g in data["groups"]:
    if g["dist"]:
        x = f"{g['label']}<br>({g['n_eligible']}/{g['n_agents']} coop.)"
        cats.append(x)
        box(x, g["dist"], g["color"])
empty = [g for g in data["groups"] if not g["dist"]]
if empty:
    x = (f"Trained Stage 2<br>populations ({len(empty)})<br>"
         f"(0/{sum(g['n_agents'] for g in empty)} coop.)")
    cats.append(x)
    fig.add_trace(go.Scatter(x=[x], y=[0.01], mode="text", text=["no cooperating<br>agent to clamp"],
                             textfont=dict(color=GRAPHITE, size=11), showlegend=False, hoverinfo="skip"))
for g in data.get("drift", []):
    x = f"{g['label']}<br>({g['n_lost']}/{g['n_agents']} agents)"
    cats.append(x)
    box(x, g["dist"], g["color"], "triangle-down", 6)
fig.update_xaxes(categoryorder="array", categoryarray=cats, tickangle=0, tickfont=dict(size=10),
                 title_text="Agent group (one point per agent)")
TV = [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1]
fig.update_yaxes(type="log", title_text="Relative L2 weight change", tickvals=TV,
                 ticktext=["0.0001", "0.0003", "0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "1"])
apply_theme(fig, height=560)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
