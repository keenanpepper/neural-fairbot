"""Builder yield: fraction of trained width-96 cores that are kept (whole-domain certified and capable), old-region
certified and new-region certified, per builder; bars = pooled over seeds, dots = per seed.

Reads the co-located data.json (written by src/figdata9.py from results/stage1/stage1.json).
Rendered with `uv run python figures/builder_yield/plot.py`.
"""
import json
import os

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
data = json.load(open(os.path.join(HERE, "data.json")))
fig = go.Figure()
cats = [m[2] for m in data["metrics"]]
for b in data["builders"]:
    lab = f"{b['label']} (n = {b['trained']})"
    fig.add_trace(go.Bar(x=cats, y=[b[m[0]] for m in data["metrics"]], name=lab, marker_color=b["color"],
                         offsetgroup=b["key"], legendgroup=b["key"],
                         hovertemplate=lab + "<br>%{x}: %{y:.3f}<extra></extra>"))
    xs, ys = [], []
    for m in data["metrics"]:
        for v in b[m[1]]:
            xs.append(m[2])
            ys.append(v)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", offsetgroup=b["key"], legendgroup=b["key"], showlegend=False,
                             name=lab,
                             marker=dict(color="white", size=7, line=dict(color=b["color"], width=1.5)),
                             hovertemplate=lab + "<br>%{x}, one seed: %{y:.3f}<extra></extra>"))
fig.update_layout(barmode="group", scattermode="group", legend=dict(orientation="h", y=-0.18))
fig.update_yaxes(title_text=data["y_title"], range=[0, 1.05])
fig.update_xaxes(title_text="Check passed")
apply_theme(fig, height=420)
save_figure_bundle(fig, NAME, root=os.path.dirname(HERE), data=data,
                   alt=data["alt"])
