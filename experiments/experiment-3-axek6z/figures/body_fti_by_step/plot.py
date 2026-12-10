"""Figure: held-out body FTI by training step for the round-3 canonicalised GRU populations (reads only data.json).

Lines: body-only probe on Stage 2 snapshots (same 5-seed populations). Open markers: pilot at 5k (seeds 0-1) and the
Stage 2 full evaluation at 20k. Shaded band: re-probed round-2 canonicalised GRU (C5, 20k steps).
"""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
rows, refs = data["rows"], data["round2_refs"]
labels = {"gru_canon-R3": "R3 (with clones)", "gru_canon-R3nc": "R3nc (no clones)"}
colors = {"gru_canon-R3": "#2E6E4E", "gru_canon-R3nc": "#8DB89D"}
dashes = {"gru_canon-R3": "solid", "gru_canon-R3nc": "dash"}
scores = [("body", "Body defector (pre-registered body FTI)"), ("btdef", "Targeted body defector")]
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06, subplot_titles=[s[1] for s in scores])
for j, (sc, _) in enumerate(scores, start=1):
    ref = next((r for r in refs if r["config"] == "r2-gru_canon-C5" and r["score"] == sc), None)
    if ref:
        fig.add_hrect(y0=ref["lo"], y1=ref["hi"], fillcolor="#7495AB", opacity=0.22, line_width=0, layer="below", row=1, col=j)
        fig.add_trace(go.Scatter(x=[4000, 21000], y=[ref["mean"]] * 2, mode="lines", name="Round 2 canonicalised GRU (re-probed)",
                                 legendgroup="r2", showlegend=(j == 1), line=dict(color="#4E728A", width=1.5, dash="dot"),
                                 hovertemplate=f"Round 2 canonicalised GRU: {ref['mean']:.3f} [{ref['lo']:.3f}, {ref['hi']:.3f}]<extra></extra>"),
                      row=1, col=j)
    for cfg in ["gru_canon-R3", "gru_canon-R3nc"]:
        rr = sorted([r for r in rows if r["config"] == cfg and r["score"] == sc and r["source"].startswith("snapshot")],
                    key=lambda r: r["step"])
        if rr:
            fig.add_trace(go.Scatter(
                x=[r["step"] for r in rr], y=[r["mean"] for r in rr], mode="lines+markers", name=labels[cfg] + ", snapshots",
                legendgroup=cfg, showlegend=(j == 1), line=dict(color=colors[cfg], width=2.2, dash=dashes[cfg]),
                marker=dict(color=colors[cfg], size=8),
                error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in rr],
                             arrayminus=[r["mean"] - r["lo"] for r in rr], color=colors[cfg], thickness=1, width=3),
                customdata=[[r["lo"], r["hi"], r["n_agents"]] for r in rr],
                hovertemplate=labels[cfg] + "<br>step %{x}<br>FTI %{y:.3f} [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
                              "<br>agents %{customdata[2]}<extra></extra>"), row=1, col=j)
        for src, sym, dx in [("Stage 1 pilot", "diamond-open", -350), ("Stage 2 full", "square-open", 350)]:
            pp = [r for r in rows if r["config"] == cfg and r["score"] == sc and r["source"].startswith(src)]
            if pp:
                fig.add_trace(go.Scatter(
                    x=[r["step"] + dx for r in pp], y=[r["mean"] for r in pp], mode="markers",
                    name=f"{labels[cfg]}, {src.lower()} evaluation", legendgroup=cfg + src, showlegend=(j == 1),
                    marker=dict(color=colors[cfg], size=10, symbol=sym, line=dict(width=2)),
                    error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["mean"] for r in pp],
                                 arrayminus=[r["mean"] - r["lo"] for r in pp], color=colors[cfg], thickness=1, width=3),
                    hovertemplate=labels[cfg] + f", {src}<br>step {pp[0]['step']}<br>FTI %{{y:.3f}}<extra></extra>"),
                    row=1, col=j)
    add_reference_line(fig, y=data["threshold"], label="0.1", label_position="right", row=1, col=j)
    add_reference_line(fig, y=0.0, label="0", label_position="right", row=1, col=j)
    fig.update_xaxes(title_text="Training step", tickvals=[5000, 10000, 15000, 20000], ticktext=["5k", "10k", "15k", "20k"], range=[4000, 21000], row=1, col=j)
fig.update_yaxes(title_text="Held-out FTI (pooled radii)", row=1, col=1)
apply_theme(fig, height=460, legend="top")
save_figure_bundle(fig, os.path.basename(HERE), root=os.path.dirname(HERE), data=data,
                   alt="Two panels of held-out body FTI and targeted-body FTI versus training step for the two round-3 "
                       "canonicalised GRU configurations, with pilot and full-evaluation points and the re-probed round-2 "
                       "canonicalised GRU as a shaded reference band; 95% seed-bootstrap intervals.")
