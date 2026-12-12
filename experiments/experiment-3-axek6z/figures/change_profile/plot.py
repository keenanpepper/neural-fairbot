"""Figure: change-structure profile of the held-out probe arms for R3nc (reads only data.json).

Left: share of the squared weight change that falls on the readout (w_out, b_out). Right: effective rank of the
recurrent-weight (W_hh) change. Body-only arms (dashed) freeze the readout, so the readout share is zero, but the
body-only defector edits stay low-rank compared with the body-only preserving variant.
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows = data["rows"]
style = {
    "pres": ("Preserving variant", "#7495AB", "solid", "circle"),
    "def": ("Blind defector", "#B9605B", "solid", "square"),
    "tdef": ("Targeted defector", "#988453", "solid", "diamond"),
    "bpres": ("Body-only preserving variant", "#7495AB", "dash", "circle-open"),
    "bdef": ("Body-only defector", "#84713A", "dash", "square-open"),
    "btdef": ("Targeted body-only defector", "#C4A35A", "dash", "diamond-open"),
}
panels = [("share_readout", "Readout share of the weight change"), ("eff_rank_W_hh", "Effective rank of the W_hh change")]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=[p[1] for p in panels])
for j, (key, _) in enumerate(panels, start=1):
    for arm, (lab, col, dash, sym) in style.items():
        rr = sorted([r for r in rows if r["arm"] == arm and r[key] is not None], key=lambda r: r["radius"])
        fig.add_trace(go.Scatter(
            x=[r["radius"] for r in rr], y=[r[key] for r in rr], mode="lines+markers", name=lab, legendgroup=arm,
            showlegend=(j == 1), line=dict(color=col, dash=dash, width=2), marker=dict(color=col, size=8, symbol=sym),
            customdata=[[r["trust_eligible_accepted"], r["accept_rate"]] for r in rr],
            hovertemplate=lab + "<br>radius %{x}<br>%{y:.3f}<br>trust %{customdata[0]:.3f}<br>walk acceptance %{customdata[1]:.2f}<extra></extra>"),
            row=1, col=j)
    fig.update_xaxes(title_text="Edit radius (fraction of weight norm)", type="log", tickvals=[0.03, 0.15, 0.3, 0.6],
                     ticktext=["0.03", "0.15", "0.3", "0.6"], row=1, col=j)
fig.update_yaxes(title_text="Share of squared change", range=[0, 1], row=1, col=1)
fig.update_yaxes(title_text="Effective rank (max 32)", range=[0, 33], row=1, col=2)
apply_theme(fig, height=440, legend="top")
save_figure_bundle(fig, os.path.basename(HERE), root=os.path.dirname(HERE), data=data,
                   alt="Two panels for the R3nc canonicalised GRU population: readout share of the weight change and "
                       "effective rank of the recurrent-weight change, versus edit radius, for six probe arms. Body-only "
                       "arms have zero readout share; body-only defectors have W_hh change rank near 5 to 14 versus about "
                       "30 for preserving variants.")
