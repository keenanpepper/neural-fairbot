"""Figure: budgeted forger success rate versus weight budget (reads only data.json)."""
import json
import os

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"]
colors = {"gmn": "#C4650D", "gru": "#4E728A", "gru_canon": "#2E6E4E"}
configs = []
for r in rows:
    if r["config"] not in configs:
        configs.append(r["config"])
fig = go.Figure()
for c in configs:
    rr = sorted([r for r in rows if r["config"] == c and r["mean"] is not None], key=lambda r: r["eps"])
    r0 = rr[0]
    dash = "dot" if r0["round"] == 2 else ("dash" if c.endswith("nc") else "solid")
    fig.add_trace(go.Scatter(
        x=[r["eps"] for r in rr], y=[r["mean"] for r in rr], mode="lines+markers", name=r0["label"],
        line=dict(color=colors[r0["fmt"]], dash=dash, width=2),
        marker=dict(color=colors[r0["fmt"]], size=7, symbol="circle-open" if r0["round"] == 2 else "circle"),
        error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rr],
                     arrayminus=[r["mean"] - r["lo"] for r in rr], color=colors[r0["fmt"]], thickness=1, width=3),
        customdata=[[r["lo"], r["hi"], r["n_seeds"]] for r in rr],
        hovertemplate=r0["label"] + "<br>budget %{x}<br>success %{y:.3f} [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
                      "<br>seeds %{customdata[2]}<extra></extra>"))
add_reference_line(fig, y=0.5, label="50% success", label_position="right")
eps = sorted({r["eps"] for r in rows})
fig.update_xaxes(type="log", tickvals=eps, ticktext=[f"{e:g}" for e in eps], minor=dict(ticks=""),
                 title_text="Forger budget ‖δ‖ / ‖θ‖")
fig.update_yaxes(range=[0, 1.02], title_text="Forger success rate")
apply_theme(fig, height=440, legend="top")
save_figure_bundle(fig, os.path.basename(HERE), root=os.path.dirname(HERE), data=data,
                   alt="Forger success rate versus relative weight budget on a log axis, one line per configuration "
                       "with 95% seed-bootstrap intervals and a 50% reference line.")
