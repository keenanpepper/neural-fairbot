"""Slide figure (Part C): certified share against new-region capability over growth, one line per condition.

Reads the co-located data.json (written by src/figdata8.py from results/analysis/partC_traj.json and
results/bank/grow_fb_bank.json) and saves the bundle. Each line is the seed mean of one condition, one point per logged
generation (every generation below 20, then every 5); top panel whole-domain certified share, bottom panel
old-region certified share among residents.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
for c in data["conditions"]:
    pts = c["points"]
    x = [p["cap_new"] for p in pts]
    hov = [f"gen {p['gen']}" for p in pts]
    style = dict(color=c["color"], width=c.get("width", 2.5), dash=c.get("dash", "solid"))
    for row, key in ((1, "cert_whole"), (2, "cert_old_res")):
        fig.add_trace(go.Scatter(x=x, y=[p[key] for p in pts], mode="lines+markers", name=c["label"],
                                 legendgroup=c["label"], showlegend=row == 1, line=style,
                                 marker=dict(size=4, color=c["color"]), text=hov,
                                 hovertemplate=c["label"] + "<br>%{text}<br>new-region capability %{x:.3f}"
                                                            "<br>certified %{y:.3f}<extra></extra>"),
                      row=row, col=1)
ref = data.get("grow_fb")
if ref:
    for row, key in ((1, "copy_cert_whole"), (2, "copy_cert_old")):
        fig.add_trace(go.Scatter(x=[ref["cap_new"]], y=[ref[key]], mode="markers", name=ref["label"],
                                 legendgroup="ref", showlegend=row == 1,
                                 marker=dict(symbol="star", size=14, color=ref["color"]),
                                 hovertemplate=ref["label"] + "<br>new-region capability %{x:.3f}<br>certified %{y:.3f}"
                                                              "<extra></extra>"), row=row, col=1)
add_reference_line(fig, x=data["start_cap_new"], label="start", row="all", col=1, label_position="top")
fig.update_yaxes(title_text="Whole-domain certified", range=[-0.03, 1.03], row=1, col=1)
fig.update_yaxes(title_text="Old-region certified (residents)", range=[-0.03, 1.03], row=2, col=1)
fig.update_xaxes(title_text="New-region capability (residents)", range=[0, 1.02], row=2, col=1)
fig.update_layout(legend=dict(orientation="h", y=-0.18))
apply_theme(fig, height=640)
save_figure_bundle(fig, "c_slide", root=os.path.dirname(HERE), data=data, alt=data["alt"])
