"""Figure: pooled held-out FTIs by reader format and training regime (reads only data.json)."""
import json
import os

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"]
configs = ["gru-C5", "gru_canon-C5", "gmn-C5", "gmn-C2"]
ylab = {}
for r in rows:
    short = "Stage 2" if r["stage"].startswith("Stage 2") else "pilot"
    ylab[r["config"]] = f"{r['label']}<br>({short})"
ypos = {c: len(configs) - i for i, c in enumerate(configs)}
metrics = [("Near FTI (blind defector)", "#B9605B", "circle", 0.22),
           ("Targeted-defector FTI", "#988453", "diamond", 0.0),
           ("Clone FTI", "#31362E", "square", -0.22)]
fig = go.Figure()
for m, col, sym, off in metrics:
    rr = [r for r in rows if r["metric"] == m and r["mean"] is not None]
    fig.add_trace(go.Scatter(
        x=[r["mean"] for r in rr], y=[ypos[r["config"]] + off for r in rr], mode="markers", name=m,
        marker=dict(color=col, symbol=sym, size=10),
        error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rr],
                     arrayminus=[r["mean"] - r["lo"] for r in rr], color=col, thickness=1.5, width=4),
        customdata=[[r["label"], r["stage"], r["lo"], r["hi"], r["n_seeds"], r["n_agents"]] for r in rr],
        hovertemplate="%{customdata[0]} (%{customdata[1]})<br>" + m +
                      " = %{x:.3f} [%{customdata[2]:.3f}, %{customdata[3]:.3f}]<br>seeds %{customdata[4]}, agents %{customdata[5]}<extra></extra>"))
    for r in [r for r in rows if r["metric"] == m and r["mean"] is None]:
        fig.add_annotation(x=0.02, y=ypos[r["config"]] + off, text="clone FTI n/a: no agent had both clones pass",
                           showarrow=False, xanchor="left", font=dict(size=11, color="#31362E"))
add_reference_line(fig, x=0.0, label="0", label_position="bottom")
add_reference_line(fig, x=0.1, label="pre-registered 0.1", label_position="top")
fig.update_yaxes(tickvals=[ypos[c] for c in configs], ticktext=[ylab[c] for c in configs],
                 range=[0.5, len(configs) + 0.5], title_text="Reader format, regime")
fig.update_xaxes(title_text="Held-out FTI (P(C | cooperator) − P(C | defector))", range=[-0.05, 0.75])
apply_theme(fig, height=460, legend="top")
save_figure_bundle(fig, "fti_by_config", root=os.path.dirname(HERE), data=data,
                   alt="Dot plot of pooled near FTI, targeted-defector FTI and clone FTI with 95% CIs for four "
                       "round-2 configurations; GRU readers have near FTI around 0.35 to 0.41, clone FTI is near "
                       "zero or undefined.")
