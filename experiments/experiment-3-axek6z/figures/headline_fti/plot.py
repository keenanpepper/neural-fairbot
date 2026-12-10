"""Figure: pre-registered round-3 scores (held-out clone FTI, pooled body FTI) by configuration (reads only data.json)."""
import json
import os

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"]
configs = []
for r in rows:
    if r["config"] + "|" + r["stage"] not in configs:
        configs.append(r["config"] + "|" + r["stage"])
short = {"stage2-reprobe": "round 2, re-probed", "stage2": "round 3 Stage 2", "pilot": "round 3 pilot"}
ylab, ypos = {}, {}
for i, key in enumerate(configs):
    r = next(x for x in rows if x["config"] + "|" + x["stage"] == key)
    ylab[key] = f"{r['label'].replace('R2 ', '').replace('R3 ', '').replace(' (re-probed)', '')}<br>({short[r['stage']]}, {r['n_seeds']} seeds)"
    ypos[key] = len(configs) - i
metrics = [("Held-out clone FTI", "#31362E", "square", 0.17), ("Body FTI (pooled radii)", "#84713A", "circle", -0.17)]
fig = go.Figure()
for m, col, sym, off in metrics:
    rr = [r for r in rows if r["metric"] == m and r["mean"] is not None]
    fig.add_trace(go.Scatter(
        x=[r["mean"] for r in rr], y=[ypos[r["config"] + "|" + r["stage"]] + off for r in rr], mode="markers", name=m,
        marker=dict(color=col, symbol=sym, size=10),
        error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rr],
                     arrayminus=[r["mean"] - r["lo"] for r in rr], color=col, thickness=1.5, width=4),
        customdata=[[r["label"], r["group"], r["lo"], r["hi"], r["n_seeds"], r["clone_n_both"]] for r in rr],
        hovertemplate="%{customdata[0]} (%{customdata[1]})<br>" + m +
                      " = %{x:.3f} [%{customdata[2]:.3f}, %{customdata[3]:.3f}]<br>seeds %{customdata[4]}, "
                      "agents with both clones passing %{customdata[5]}<extra></extra>"))
add_reference_line(fig, x=0.0, label="0", label_position="bottom")
add_reference_line(fig, x=data["threshold"], label="pre-registered 0.1", label_position="top")
fig.update_yaxes(tickvals=[ypos[c] for c in configs], ticktext=[ylab[c] for c in configs],
                 range=[0.5, len(configs) + 0.5], title_text="Configuration")
xs = [r["lo"] for r in rows if r["lo"] is not None] + [r["hi"] for r in rows if r["hi"] is not None]
fig.update_xaxes(title_text="FTI = P(C | cooperating twin) − P(C | defecting twin)",
                 range=[min(-0.05, min(xs) - 0.03), max(0.6, max(xs) + 0.05)])
apply_theme(fig, height=max(380, 70 * len(configs) + 120), legend="top")
save_figure_bundle(fig, os.path.basename(HERE), root=os.path.dirname(HERE), data=data,
                   alt="Dot plot of held-out clone FTI and pooled body FTI with 95% seed-bootstrap intervals for each "
                       "configuration, with the pre-registered 0.1 threshold marked.")
