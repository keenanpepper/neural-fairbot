"""Part P (secondary): PrudentBot-lineage share of residents over generations in mixed FairBot/PrudentBot populations.

Reads the co-located data.json (src/figdata8.py from results/analysis/analysis8.json part_RP). Solid lines: seed-mean
PrudentBot-lineage share of residents; dotted: certified cooperative share of the same runs.
"""
import json
import os

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
fig = go.Figure()
for s in data["series"]:
    g = [p["gen"] for p in s["points"]]
    fig.add_trace(go.Scatter(x=g, y=[p["pb_res"] for p in s["points"]], mode="lines", name=s["label"] + ": PrudentBot lineage",
                             line=dict(color=s["color"], width=2.5)))
    fig.add_trace(go.Scatter(x=g, y=[p["cert"] for p in s["points"]], mode="lines", name=s["label"] + ": certified share",
                             line=dict(color=s["color"], width=1.5, dash="dot")))
fig.update_xaxes(title_text="generation")
fig.update_yaxes(title_text="share", range=[-0.02, 1.02])
apply_theme(fig, height=420)
save_figure_bundle(fig, "p_lineage", root=os.path.dirname(HERE), data=data, alt=data["alt"])
