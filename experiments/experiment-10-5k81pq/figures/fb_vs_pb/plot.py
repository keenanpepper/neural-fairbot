"""Slide figure: round 9 FairBots vs round 10 PrudentBots on four outcomes (builder yield; certified successors' share
of residents; sleeper share of residents; cooperation with CooperateBot), the last three per verifier setting.
Bars = mean over seeds (yield: pooled), dots = individual seeds. Reads the co-located data.json (src/figdata10.py).
Rendered with `uv run python figures/fb_vs_pb/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
P = data["panels"]
fig = make_subplots(rows=2, cols=2, subplot_titles=[p["title"] for p in P], vertical_spacing=0.2,
                    horizontal_spacing=0.1)
for i, p in enumerate(P):
    r, c = i // 2 + 1, i % 2 + 1
    cats = list(p["cats"].keys())
    for side in ("fb", "pb"):
        t = data["types"][side]
        vals = p[side]
        x = [p["cats"][k] for k in cats if k in vals]
        y = [vals[k]["mean"] for k in cats if k in vals]
        fig.add_trace(go.Bar(x=x, y=y, name=t["label"], marker_color=t["color"], offsetgroup=side, legendgroup=side,
                             showlegend=(i == 0), hovertemplate=t["label"] + "<br>%{x}: %{y:.4f}<extra></extra>"),
                      row=r, col=c)
        xs, ys = [], []
        for k in cats:
            if k in vals:
                for v in vals[k]["per_seed"]:
                    if v is not None:
                        xs.append(p["cats"][k])
                        ys.append(v)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", offsetgroup=side, legendgroup=side, showlegend=False,
                                 name=t["label"], marker=dict(color="white", size=6, line=dict(color=t["color"], width=1.5)),
                                 hovertemplate=t["label"] + "<br>%{x}, one seed: %{y:.4f}<extra></extra>"),
                      row=r, col=c)
    fig.update_yaxes(title_text=p["y_title"], range=[0, 1.05], row=r, col=c)
    fig.update_xaxes(title_text="Builder" if p["key"] == "yield" else "Verifier", row=r, col=c)
# layout for narrow (640 px) report columns: short panel titles, two-line verifier ticks (ported from the report build)
SHORT = ["A. Builder yield", "B. Certified-builder lineages", "C. Sleepers among residents", "D. CooperateBot cooperation"]
for ann, title in zip(fig.layout.annotations, SHORT):
    ann.text = title
    ann.font.size = 13
VT = {"Proofs (W-cert)": "Proofs<br>W-cert", "Spot tests, old cells": "Spot tests<br>old cells",
      "Spot tests, all cells": "Spot tests<br>all cells"}
for ax in ("xaxis2", "xaxis3", "xaxis4"):
    fig.layout[ax].update(tickmode="array", tickvals=list(VT), ticktext=list(VT.values()), tickangle=0)
fig.update_xaxes(title_standoff=10)
fig.update_layout(barmode="group", scattermode="group", legend=dict(orientation="h", y=-0.15),
                  margin=dict(l=60, r=25, t=50, b=105))
apply_theme(fig, height=740)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
