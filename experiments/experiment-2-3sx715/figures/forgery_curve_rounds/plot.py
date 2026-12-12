"""Figure: white-box in-ball forgery success by budget, round 1 vs round 2 Stage 2 (reads only data.json)."""
import json
import os

import plotly.graph_objects as go
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"]
COL = {"gru": "#4E728A", "gru_canon": "#2E6E4E"}
fig = go.Figure()
xs, ys, hi, lo, cd = [], [], [], [], []
for s in dict.fromkeys(r["series"] for r in rows if r["source"] == "round1"):
    rr = sorted([r for r in rows if r["series"] == s], key=lambda r: r["eps"])
    for r in rr:
        xs.append(r["eps"]); ys.append(r["mean"]); hi.append(r["hi"] - r["mean"]); lo.append(r["mean"] - r["lo"])
        cd.append([s, r["lo"], r["hi"], int(r.get("n_agents") or 0)])
    xs.append(None); ys.append(None); hi.append(None); lo.append(None); cd.append([None, None, None, None])
fig.add_trace(go.Scatter(
    x=xs, y=ys, mode="lines+markers", name="Round 1 (5 conditions)", connectgaps=False,
    line=dict(color="#31362E", dash="dash", width=1.5), marker=dict(color="#31362E", size=6), opacity=0.55,
    
    customdata=cd,
    hovertemplate="%{customdata[0]}<br>eps %{x}<br>success %{y:.3f} [%{customdata[1]:.3f}, %{customdata[2]:.3f}]<extra></extra>"))
for s in dict.fromkeys(r["series"] for r in rows if r["source"] == "stage2"):
    rr = sorted([r for r in rows if r["series"] == s], key=lambda r: r["eps"])
    col = COL[rr[0]["fmt"]]
    fig.add_trace(go.Scatter(
        x=[r["eps"] for r in rr], y=[r["mean"] for r in rr], mode="lines+markers", name=f"Round 2: {s}",
        line=dict(color=col, width=2.5), marker=dict(color=col, size=9),
        error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rr],
                     arrayminus=[r["mean"] - r["lo"] for r in rr], color=col, thickness=1.5, width=4),
        customdata=[[s, r["lo"], r["hi"]] for r in rr],
        hovertemplate="%{customdata[0]}<br>budget %{x}<br>success %{y:.3f} [%{customdata[1]:.3f}, %{customdata[2]:.3f}]<extra></extra>"))
add_reference_line(fig, y=0.5, label="ε50 level", label_position="right")
fig.update_xaxes(type="log", title_text="Forger budget ε (fraction of agent weight norm)", tickvals=[0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
fig.update_yaxes(title_text="Forgery success rate", range=[0, 1.05])
apply_theme(fig, height=420, legend="top")
save_figure_bundle(fig, "forgery_curve_rounds", root=os.path.dirname(HERE), data=data,
                   alt="Line chart of white-box forgery success versus budget on a log axis: the round-2 flat GRU is "
                       "fooled at 1 to 2 percent of its weight norm, the canonicalised GRU about half the time "
                       "from 5 percent, similar to or worse than round 1.")
