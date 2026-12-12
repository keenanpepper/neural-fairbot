# Synthesis Report: Can neural networks make verifiable commitments that survive learning?

A plain-language synthesis of all ten Neural FairBot rounds, written for a low-context audience. It has three deliverables: the published Synthesis Report, a figure pack for slides and video, and draft text for a 2-page PDF.

## Outputs

| Output | Location |
|---|---|
| Synthesis Report (single self-contained HTML, Plotly from CDN) | `/srv/silico-state/_shared/silico/experiments/exp_01m9mh4mw2e8j9gp2dkeb44v2g/apps/index.html` |
| Figure pack: 8 figures, 16:9 PNG (3200x1800) and SVG (1600x900) | `figure_pack/` (zip: `artifact://ae-studio/experiments/exp_01m9mh4mw2e8j9gp2dkeb44v2g/figure_pack.zip`) |
| One-line captions for the pack | `figure_pack/CAPTIONS.md` |
| Draft 2-page PDF text (about 900 words) | `draft_2page.md` (also `artifact://ae-studio/experiments/exp_01m9mh4mw2e8j9gp2dkeb44v2g/draft_2page.md`) |
| Claims ledger (125 claims, all grounded) | `claims_ledger.json` |

## Layout

- `src/figdata.py` reads recorded results from the ten read-only source worktrees and writes `figures/<name>/data.json`.
- `src/make_plots.py` writes a standalone `figures/<name>/plot.py` for each figure and runs it. Each script loads only its own `data.json`, saves the interactive bundle, and exports the slide PNG/SVG to `figure_pack/`.
- `src/build_ledger.py` writes `claims_ledger.json`. Values given as key paths are read from the source JSON files at build time.
- `src/build_report.py` assembles `index.html` in `$SILICO_APP_DIR` from the figure scripts and the prose.
- `figures/<name>/` contains the bundles: `four_agents`, `gradient_vs_selection`, `cliff_schematic`, `ancestor_compat`, `drift_budget`, `market_lineage`, `proofs_vs_tests`, `strangers`.

## How to reproduce

From this directory:

```
uv run python src/figdata.py        # plot-ready data from the source rounds
uv run python src/make_plots.py     # bundles + figure_pack PNG/SVG
uv run python src/build_ledger.py   # claims ledger
uv run --with jsonschema python <writeup-runner>/scripts/check_grounding.py \
    --ledger claims_ledger.json --experiments-json "$SILICO_REFERENCED_EXPERIMENTS_JSON"
uv run python src/build_report.py   # index.html into $SILICO_APP_DIR
```

## Figure sources

| Figure | Source data (read-only source worktrees) |
|---|---|
| `four_agents` | round 7 `figures/slide33/data.json` (FairBot founders); round 8 `results/build/banks_summary.json` (PrudentBot bank); round 8 `results/analysis/analysis8.json` part_RP R-base (5 seeds) and P-cr11 (3 seeds) |
| `gradient_vs_selection` | round 7 `figures/fb_retention/data.json` (from `results/main/curves.csv`) |
| `cliff_schematic` | Schematic functions only. The measured round-7 sensitivities are stored alongside, from `results/main/analysis.json` |
| `ancestor_compat` | round 7 `results/abl/followup7.json` compat.*.vs_own_bank |
| `drift_budget` | round 8 `figures/c_drift_budget/data.json` (from `results/feas/feas8.json`) |
| `market_lineage` | rounds 9 and 10 `results/market/hist/M-*.jsonl` |
| `proofs_vs_tests` | round 9 `results/analysis9.json` and round 10 `results/analysis10.json`, regimes |
| `strangers` | round 8 `figures/s_heat/data.json` (analysis8.json part_S); the "before" panel is restricted to the 5 evolved recipes |

## Notes

- The gradient figure shows FairBot-lineage retention instead of the all-agent certified share. Gradient arms cannot copy agents, so their certified share is capped at 0.25; retention is the like-for-like comparison. The all-agent shares (selection 0.7352, exact gradients 0) are given in the prose.
- The cliff figure is labelled as a schematic everywhere it appears.
- The evolved-FairBot row of `four_agents` is a mean over 5 seeds computed from the per-seed values in analysis8.json.
