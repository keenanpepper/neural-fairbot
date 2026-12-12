"""Figure: Stage 2 in-training FTI curves (training distribution), per seed and seed mean (reads only data.json)."""
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import add_reference_line, apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "data.json")))
series = data["series"]
metrics = [m for m in data["metrics"] if any(s["metric"] == m[0] for s in series)]
labels = {"gru_canon-R3": "Canonicalised GRU, R3 (with clones)", "gru_canon-R3nc": "Canonicalised GRU, R3nc (no clones)"}
dashes = {"gru_canon-R3": "solid", "gru_canon-R3nc": "dash"}
colors = {"gru_canon-R3": "#2E6E4E", "gru_canon-R3nc": "#8DB89D"}
fig = make_subplots(rows=len(metrics), cols=1, shared_xaxes=True, vertical_spacing=0.07,
                    subplot_titles=[m[1] for m in metrics])
shown = set()
for i, (key, _) in enumerate(metrics, start=1):
    for s in [s for s in series if s["metric"] == key]:
        cfg = s["config"]
        xs, ys = [], []
        for seed_ys in s["per_seed"].values():
            xs += s["step"] + [None]
            ys += seed_ys + [None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=labels.get(cfg, cfg) + " (seeds)", legendgroup=cfg,
                                 line=dict(color=colors.get(cfg, "#2E6E4E"), width=0.8, dash=dashes.get(cfg)),
                                 opacity=0.3, showlegend=False, hoverinfo="skip"), row=i, col=1)
        fig.add_trace(go.Scatter(
            x=s["step"], y=s["mean"], mode="lines", name=labels.get(cfg, cfg), legendgroup=cfg,
            showlegend=cfg not in shown, line=dict(color=colors.get(cfg, "#2E6E4E"), width=2.4, dash=dashes.get(cfg)),
            hovertemplate=labels.get(cfg, cfg) + "<br>step %{x}<br>seed-mean %{y:.3f}<extra></extra>"), row=i, col=1)
        shown.add(cfg)
    add_reference_line(fig, y=0.0, label="0", label_position="right", row=i, col=1)
    fig.update_yaxes(title_text="FTI", row=i, col=1)
fig.update_xaxes(title_text="Training step", row=len(metrics), col=1)
apply_theme(fig, height=200 + 190 * len(metrics), legend="top")
save_figure_bundle(fig, os.path.basename(HERE), root=os.path.dirname(HERE), data=data,
                   alt="Stacked panels of in-training FTI versus training step for the two Stage 2 configurations: "
                       "thin lines are individual seeds, thick lines the seed mean. Measured on the training "
                       "distribution, not held out.")
