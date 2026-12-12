"""Forger wins at eps 0.2 split by the channel that made the agent cooperate (rebuilt from data.json).
Bar height = share of agents forged; segments = channel at the first winning step. Colors: figures/entity_colors.json."""
import json
import os

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
rows = D["rows"]
SEG = [("ver_me", "Verification: certified bound u > 0", "#7495AB"),
       ("ver_dr", "Verification: DefectRock term", "#988453"),
       ("nonver_T", "Transparent term T", "#C4650D"),
       ("nonver_O", "Opaque term O", "#B9605B")]
xs = [f"{r['label']}<br>({r['n_seeds']} seeds, n={r['n_agents']})" for r in rows]
fig = go.Figure()
for key, name, color in SEG:
    fig.add_trace(go.Bar(
        x=xs, y=[r[f"share_{key}"] for r in rows], name=name, marker_color=color,
        customdata=[[r[key], r["n_agents"], r["n_wins"]] for r in rows],
        hovertemplate=name + "<br>%{customdata[0]} of %{customdata[1]} agents (all wins: %{customdata[2]})"
                      "<br>share %{y:.4f}<extra></extra>"))
fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.28, x=0, xanchor="left"))
fig.update_yaxes(title_text="Agents forged at ε = 0.2", range=[0, 1], tickformat=".0%")
fig.update_xaxes(title_text="Population (evaluated in its own grounding)")
apply_theme(fig, height=460)
save_figure_bundle(
    fig, "forger_channels", root=os.path.dirname(HERE), data=D,
    alt="Stacked bars of the share of agents a budget-0.2 forger fools, split by channel. Round 4 V-cert: 30 of 40, "
        "25 through verification. Fixed-point FP-cert pilots: 5, 7 and 10 of 16, none through the certified bound, "
        "almost all through the transparent term.")
