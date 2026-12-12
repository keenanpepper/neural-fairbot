"""Part R robustness map: round 7's selection-under-certification result under one-factor-at-a-time changes.

Reads the co-located data.json (src/figdata8.py from results/analysis/analysis8.json part_RP). One row per setting;
seed means with seed-bootstrap 95% intervals (3 seeds; 5 for the default). Strangers = cross-seed certified mutual
cooperation between the runs' final residents (population-bootstrap interval).
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"][::-1]
GROUP_COLOR = {"default": "#31362E", "mutation": "#C4650D", "population": "#4E728A", "elite": "#2E6E4E",
               "invaders": "#B9605B", "testing": "#988453", "core recipe": "#7495AB"}
panels = (("certified_share", "Certified cooperative share"), ("sleeper_share", "Sleeper share among survivors"),
          ("strangers_cert", "Strangers: cross-seed certified"))
fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=[t for _, t in panels])
seen = set()
for col, (key, _) in enumerate(panels, start=1):
    for r in rows:
        v = r.get(key)
        if not v or v.get("mean") is None:
            continue
        c = GROUP_COLOR[r["group"]]
        show = r["group"] not in seen
        seen.add(r["group"])
        err = dict(type="data", symmetric=False, array=[v["hi"] - v["mean"]], arrayminus=[v["mean"] - v["lo"]],
                   color=c, thickness=1.5, width=3) if v.get("lo") is not None else None
        fig.add_trace(go.Scatter(x=[v["mean"]], y=[r["label"]], mode="markers", name=r["group"], legendgroup=r["group"],
                                 showlegend=show, marker=dict(size=9, color=c), error_x=err,
                                 hovertemplate=r["label"] + "<br>%{x:.3f}<extra></extra>"), row=1, col=col)
base = next((r for r in data["rows"] if r["setting"] == "R-base"), None)
if base:
    add_reference_line(fig, x=base["certified_share"]["mean"], label="default", row=1, col=1, label_position="top")
for col in (1, 2, 3):
    fig.update_xaxes(range=[-0.02, 1.02], row=1, col=col)
fig.update_yaxes(title_text="setting (one factor changed)", row=1, col=1)
fig.update_xaxes(title_text="share (seed mean, 95% CI)", row=1, col=2)
fig.update_layout(legend=dict(orientation="h", y=-0.08))
apply_theme(fig, height=160 + 30 * len(rows))
save_figure_bundle(fig, "r_map", root=os.path.dirname(HERE), data=data, alt=data["alt"])
