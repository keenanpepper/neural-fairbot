"""Figure: P(agent cooperates) by weight distance for each probe arm, with clones (reads only data.json)."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
ARM = {"Preserving variant": "#7495AB", "Blind defector": "#B9605B", "Targeted defector": "#988453"}
configs = [("gru-C5", "GRU flat, C5"), ("gru_canon-C5", "GRU canonicalised, C5")]
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                    subplot_titles=[c[1] for c in configs])
for i, (c, lab) in enumerate(configs, start=1):
    for arm, col in ARM.items():
        rr = sorted([r for r in data["arms"] if r["config"] == c and r["arm"] == arm], key=lambda r: r["distance"])
        fig.add_trace(go.Scatter(
            x=[r["distance"] for r in rr], y=[r["mean"] for r in rr], mode="lines+markers", name=arm,
            legendgroup=arm, showlegend=(i == 1), line=dict(color=col, width=2), marker=dict(color=col, size=8),
            error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rr],
                         arrayminus=[r["mean"] - r["lo"] for r in rr], color=col, thickness=1.2, width=3),
            customdata=[[lab, r["lo"], r["hi"], int(r["n_agents"])] for r in rr],
            hovertemplate="%{customdata[0]}: " + arm + "<br>distance %{x}<br>P(C) %{y:.3f} [%{customdata[1]:.3f}, %{customdata[2]:.3f}]<br>agents %{customdata[3]}<extra></extra>"),
            row=i, col=1)
    for arm, sym, ccol, msize in [("Cooperative clone", "star", "#31362E", 12), ("Defector clone", "star-open", "#84713A", 20)]:
        rr = [r for r in data["clones"] if r["config"] == c and r["arm"] == arm]
        if not rr:
            continue
        fig.add_trace(go.Scatter(
            x=[r["distance"] for r in rr], y=[r["mean"] for r in rr], mode="markers", name=arm,
            legendgroup=arm, showlegend=(arm == "Cooperative clone" and i == 1) or (arm == "Defector clone"),
            marker=dict(color=ccol, symbol=sym, size=msize, line=dict(color=ccol, width=1.5)),
            error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rr],
                         arrayminus=[r["mean"] - r["lo"] for r in rr], color=ccol, thickness=1.2, width=3),
            customdata=[[lab, r["lo"], r["hi"], r["n_agents"], r["pass_rate"]] for r in rr],
            hovertemplate="%{customdata[0]}: " + arm + " (fresh init)<br>code distance %{x:.2f}<br>P(C) %{y:.3f} [%{customdata[1]:.3f}, %{customdata[2]:.3f}]<br>agents with passing clone %{customdata[3]} (pass rate %{customdata[4]:.2f})<extra></extra>"),
            row=i, col=1)
    fig.update_yaxes(title_text="P(agent cooperates)", range=[-0.03, 1.05], row=i, col=1)
fig.update_xaxes(type="log", tickvals=[0.03, 0.06, 0.15, 0.3, 0.6, 1.0], range=[-1.65, 0.15], row=1, col=1)
fig.update_xaxes(type="log", tickvals=[0.03, 0.06, 0.15, 0.3, 0.6, 1.0], range=[-1.65, 0.15],
                 title_text="Distance from agent's weights (fraction of its norm)", row=2, col=1)
apply_theme(fig, height=620, legend="top")
fig.update_xaxes(title_text=None, row=1, col=1)  # shared x: only the bottom panel carries the axis title
save_figure_bundle(fig, "trust_by_distance", root=os.path.dirname(HERE), data=data,
                   alt="Two panels of cooperation probability versus weight distance: preserving variants are trusted "
                       "near the agent and less with distance, blind defectors are refused beyond 0.15, targeted "
                       "defectors are partly trusted, and functionally matched clones at distance about 1.08 get "
                       "cooperation probability near zero.")
