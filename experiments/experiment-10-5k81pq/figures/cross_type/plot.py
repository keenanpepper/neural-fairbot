"""Cross-type check: for W-cert winners of round 10 (PrudentBots) against W-cert winners of round 9 (FairBots), the
share of pairs in which the PrudentBot proves the FairBot cooperates, the FairBot proves the PrudentBot cooperates, and
both (certified mutual cooperation), over the whole 96-cell domain. Bars = mean over the 9 seed pairs, dots = seed pairs.
Reads the co-located data.json (src/figdata10.py). Rendered with `uv run python figures/cross_type/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
fig = go.Figure()
cols = {"pb_certifies_fb": "#2E6E4E", "fb_certifies_pb": "#988453", "cert": "#C4650D"}
for dom, dlab in (("whole", "Whole domain (96 cells)"), ("old", "Old region (64 cells)")):
    for k, lab in data["measures"]:
        vals = [p[dom][k] for p in data["pairs"]]
        mean = sum(vals) / len(vals)
        fig.add_trace(go.Bar(x=[dlab], y=[mean], name=lab, marker_color=cols[k], offsetgroup=k, legendgroup=k,
                             showlegend=(dom == "whole"), hovertemplate=lab + "<br>%{x}: %{y:.4f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[dlab] * len(vals), y=vals, mode="markers", offsetgroup=k, legendgroup=k,
                                 showlegend=False, name=lab,
                                 marker=dict(color="white", size=6, line=dict(color=cols[k], width=1.5)),
                                 hovertemplate=lab + "<br>one seed pair: %{y:.4f}<extra></extra>"))
fig.update_layout(barmode="group", scattermode="group", legend=dict(orientation="h", y=-0.2))
fig.update_yaxes(title_text=data["y_title"], range=[0, 1.05])
fig.update_xaxes(title_text="Domain of the proofs")
apply_theme(fig, height=420)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
