"""Certificate retention under mutation: share of random mutants (relative Gaussian weight noise of size sigma, the
market's mutation operator) that keep their whole-domain certificate, for Stage-1 builders, references and the W-cert
market winners. Bars = mean; dots = per seed (market winners only). Reads the co-located data.json (written by
src/figdata10.py from results/analysis10.json and round 9 eval9.json). Rendered with `uv run python figures/retention/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
cats = [f"σ = {s:g}" for s in data["sigmas"]]
fig = go.Figure()
for g in data["groups"]:
    lab = f"{g['label']} (n = {g['n']})"
    fig.add_trace(go.Bar(x=cats, y=g["keep"], name=lab, marker_color=g["color"], offsetgroup=g["key"],
                         legendgroup=g["key"], marker_pattern=dict(shape=g.get("pattern", ""), fillmode="overlay", fgcolor="white", fgopacity=0.85,
                                             size=7, solidity=0.35) if g.get("pattern") else None,
                         hovertemplate=lab + "<br>%{x}: %{y:.3f}<extra></extra>"))
    if g.get("per_seed"):
        xs, ys = [], []
        for c, vals in zip(cats, g["per_seed"]):
            xs += [c] * len(vals)
            ys += vals
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", offsetgroup=g["key"], legendgroup=g["key"],
                                 showlegend=False, name=lab,
                                 marker=dict(color="white", size=7, line=dict(color=g["color"], width=1.5)),
                                 hovertemplate=lab + "<br>%{x}, one seed: %{y:.3f}<extra></extra>"))
fig.update_layout(barmode="group", scattermode="group", legend=dict(orientation="h", y=-0.2))
fig.update_yaxes(title_text=data["y_title"], range=[0, 1.05])
fig.update_xaxes(title_text=data["x_title"])
apply_theme(fig, height=420)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data, alt=data["alt"])
