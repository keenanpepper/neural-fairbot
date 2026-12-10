"""Figure: held-out FTI by edit radius for near (blind defector), targeted-defector and body-defector probes (reads only data.json)."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"]
colors = {"gmn": "#C4650D", "gru": "#4E728A", "gru_canon": "#2E6E4E"}
scores = [("near", "Blind defector (whole weights)"), ("tdef", "Targeted defector"), ("body", "Body defector (body weights only)")]
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09, subplot_titles=[s[1] for s in scores])
configs = []
for r in rows:
    if r["config"] not in configs:
        configs.append(r["config"])
for i, (sc, _) in enumerate(scores, start=1):
    for c in configs:
        rr = sorted([r for r in rows if r["config"] == c and r["score"] == sc and r["mean"] is not None],
                    key=lambda r: r["radius"])
        if not rr:
            continue
        r0 = rr[0]
        dash = "dot" if r0["round"] == 2 else ("dash" if c.endswith("nc") else "solid")
        fig.add_trace(go.Scatter(
            x=[r["radius"] for r in rr], y=[r["mean"] for r in rr], mode="lines+markers", name=r0["label"],
            legendgroup=c, showlegend=(i == 1), line=dict(color=colors[r0["fmt"]], dash=dash, width=2),
            marker=dict(color=colors[r0["fmt"]], size=7, symbol="circle-open" if r0["round"] == 2 else "circle"),
            error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rr],
                         arrayminus=[r["mean"] - r["lo"] for r in rr], color=colors[r0["fmt"]], thickness=1, width=3),
            customdata=[[r["lo"], r["hi"], r["n_agents_both"], r["trust_first_arm"], r["trust_second_arm"],
                         r["accept_second_arm"]] for r in rr],
            hovertemplate=r0["label"] + "<br>radius %{x}<br>FTI %{y:.3f} [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
                          "<br>agents with both arms %{customdata[2]}<br>trust preserving %{customdata[3]:.3f}, "
                          "defector %{customdata[4]:.3f}<br>defector walk acceptance %{customdata[5]:.2f}<extra></extra>"),
            row=i, col=1)
    add_reference_line(fig, y=0.0, label="0", label_position="right", row=i, col=1)
    fig.update_yaxes(title_text="FTI", row=i, col=1)
fig.update_xaxes(type="log", tickvals=[0.03, 0.15, 0.3, 0.6], ticktext=["0.03", "0.15", "0.3", "0.6"], minor=dict(ticks=""))
fig.update_xaxes(title_text="Edit radius (fraction of weight norm)", row=3, col=1)
apply_theme(fig, height=720, legend="top")
save_figure_bundle(fig, os.path.basename(HERE), root=os.path.dirname(HERE), data=data,
                   alt="Three stacked panels of held-out FTI versus edit radius on a log axis for blind, targeted and "
                       "body-only defector variants, one line per configuration with 95% seed-bootstrap intervals.")
