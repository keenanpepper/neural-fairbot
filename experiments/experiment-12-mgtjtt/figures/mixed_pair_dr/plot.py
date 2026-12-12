"""Mutual cooperation of certified pairs by gene pairing and DefectRock-check source (pilot diagnostic).
Data: results/pilot/diag_channels11.json via src/figdata11.py."""
import json
import os

import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data.json")))
rows = d["rows"]
xs = list(dict.fromkeys(r["pair"] for r in rows))
ys = list(dict.fromkeys(r["dr_source"] for r in rows))
z = [[next(r["mutual_coop"] for r in rows if r["pair"] == x and r["dr_source"] == y) for x in xs] for y in ys]
fig = go.Figure(go.Heatmap(x=xs, y=ys, z=z, zmin=0, zmax=1, text=[[f"{v:.2f}" for v in row] for row in z],
                           texttemplate="%{text}", hovertemplate="%{y}, %{x}: %{z:.4f}<extra></extra>",
                           colorbar=dict(title=dict(text="Mutual coop."), thickness=10)))
fig.update_xaxes(title_text="Certified pair (P demands proofs, T accepts tests; observer first)")
fig.update_yaxes(title_text="DefectRock check", autorange="reversed")
apply_theme(fig, height=300)
fig.layout.yaxis.scaleanchor = None
save_figure_bundle(fig, "mixed_pair_dr", root=os.path.dirname(HERE), data=d,
                   alt="Heatmap of mutual cooperation between certified agents by gene pairing (columns) and "
                       "DefectRock-check source (rows): mixed P x T and T x P pairs reach about 0.43-0.45 when the "
                       "check follows each observer's gene, 1.00 when the proof check is forced on both, and P x P "
                       "falls to 0.02 when the test check is forced.")
