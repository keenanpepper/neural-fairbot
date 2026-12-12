"""Part S: certified mutual cooperation between FairBot recipes, before and after evolution.

Reads the co-located data.json (src/figdata8.py from results/analysis/analysis8.json part_S). Cell (row a, column b)
is the mean certified mutual cooperation over pairs (agent of recipe a, agent of recipe b), self-pairs excluded.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import SEQUENTIAL, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
P = data["panels"]
fig = make_subplots(rows=1, cols=len(P), horizontal_spacing=0.12, subplot_titles=[p["title"] for p in P])
for i, p in enumerate(P):
    rs = [f"{r} (n={p['n_per_recipe'][r]})" for r in p["recipes"]]
    z = p["matrix"]
    fig.add_trace(go.Heatmap(z=z, x=p["recipes"], y=rs, zmin=0, zmax=1, colorscale=SEQUENTIAL, showscale=i == len(P) - 1,
                             colorbar=dict(title="certified<br>mutual coop"),
                             text=[[("" if v is None else f"{v:.2f}") for v in row] for row in z],
                             texttemplate="%{text}", hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>"),
                  row=1, col=i + 1)
    fig.update_yaxes(autorange="reversed", row=1, col=i + 1)
fig.update_xaxes(title_text="partner recipe")
fig.update_yaxes(title_text="agent recipe", row=1, col=1)
apply_theme(fig, height=420, legend=False)
save_figure_bundle(fig, "s_heat", root=os.path.dirname(HERE), data=data, alt=data["alt"])
