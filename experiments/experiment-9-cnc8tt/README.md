# Round 9: certified successors in a market that demands proofs

Experiment `exp_01m9kv5z4xfc28ssxkdpcnc8tt` (Neural FairBot thread). Builds four kinds of successor to round 7's certified
FairBot residents on round 8's grown game (96 cells: old 8x8 region + new 4x8 region with its own codebook), then lets
them compete in an evolutionary market under three verifier regimes (whole-domain certification, sampled tests on the old
region only, uniform sampled tests).

## Layout
- `src/build9.py` Stage 1: certified training (warm-start / scratch, width 96), selection of whole-domain certified and
  capable cores, sleeper successors, fine-tuned successors, predecessors, Stage-1 metrics, market files.
- `src/evo9.py` Stage 2 market (round 8's evo8 + market start, successor-type lineages, per-lineage metrics).
- `src/eval9.py` final evaluation of market runs + certificate retention under mutation.
- `src/analyze9.py` pre-registered verdicts M1-M3 and descriptive quantities -> `results/analysis9.json`.
- `src/launch9.py` packs several market runs on one GPU.
- copied unchanged from round 8 (`results/copied_r8_src_sha256.txt`): arch8, clamp6, common7, core6, game8, grads7,
  invaders7, refs6, world6, world8, evo8.
- `configs/` market / pilot specs and their generators; `configs/make_prereg.py` writes `results/preregistration.json`.

## Result (summary)
All three pre-registered rules pass (3 seeds per regime, generations 181-200, seed bootstrap B = 10000):
- M1 PASS: under W-cert the certified-builder lineages hold 0.9219 of all agents (ceiling; 100% of residents), whole-domain
  certified share 0.7232 [0.6953, 0.7371] (0.9849 of residents), capability 1.000 / 0.9999.
- M2 PASS: sleeper share of residents 0 under W-cert, 1.0 under W-test-old (new-region capability fell to 0.1983).
- M3 PASS: W-cert winners' certified mutual cooperation with predecessors on the old region 0.9989 [0.9980, 0.9995].
- Descriptive: W-test keeps sleepers out (0.003125) and capability (0.9873) but every certificate is gone by generation
  13-42; warm-start won all W-cert seeds, scratch all W-test seeds (cause not identified, exploratory).
Full numbers: `report_summary.json`, `claims_manifest.json` (1630 claims), `results/analysis9.json`.

## How to reproduce
Pod paths are relative to this directory; `$ART` = `/shared/artifacts/silico/experiments/_flat/exp_01m9kv5z4xfc28ssxkdpcnc8tt`
(`$SILICO_EXPERIMENT_ARTIFACTS_DIR` inside jobs). GPU steps ran in `job-core` (1 H200).
1. Stage 1 train (job 54506, 13.2 min): `PYTHONPATH=src uv run python src/build9.py train --out $ART/stage1`
2. Stage 1 assemble (session 54583, 36 s): `PYTHONPATH=src uv run python src/build9.py assemble --out $ART/stage1`
   -> `$ART/stage1/{stage1.json, market_s{0,1,2}.pt, successors.pt}`; copy `stage1.json` to `results/stage1/`.
3. Configs: `python3 configs/make_market.py` (market.json, pilot.json); pilot: `uv run python src/launch9.py configs/pilot.json`;
   pilot summary `python3 src/pilot_summary9.py`; pre-registration `python3 configs/make_prereg.py`.
4. Market (managed fan-out, jobs 54592/54593, 35/25 min): `uv run python src/launch9.py configs/market.json <task 0|1>`
   -> `$ART/market/M-{cert,testold,test}-s{0,1,2}/{history.jsonl, final.pt, snap_g*.pt}`; copy each history.jsonl to
   `results/market/hist/<run>.jsonl`.
5. Final evaluation (session 54672, 24 s): `PYTHONPATH=src uv run python src/eval9.py --root $ART/market --runs <9 runs>
   --stage1 $ART/stage1 --out $ART/market` -> `results/market/eval9.json`; post hoc decomposition
   `PYTHONPATH=src uv run python src/decomp9.py --root $ART/market --runs ... --out $ART/market/decomp9.json`.
6. Analysis (CPU, numpy): `python src/analyze9.py` -> `results/analysis9.json` (verdicts M1-M3, events, trajectories).
7. Figures: `python3 src/figdata9.py`, then `uv run python figures/<bundle>/plot.py` for slide_lineage, cert_capability,
   builder_yield, retention, lineage_wtest.
8. Evidence: `python3 src/report_text9.py` (narrative in `results/report_body.json` + 102 checked claims ->
   `results/report_text.json`), `python3 src/build_evidence9.py` -> `claims_manifest.json`, `report_summary.json`.

## Outputs
- Results page: `/srv/silico-state/_shared/silico/experiments/exp_01m9kv5z4xfc28ssxkdpcnc8tt/apps/index.html`
- Small results (here): `results/` (analysis9.json, preregistration.json, stage1/, pilot/, market/{eval9,decomp9}.json,
  market/hist/*.jsonl), `figures/` (5 bundles + entity_colors.json), `report_summary.json`, `claims_manifest.json`.
- Cluster (gfaes): `$ART/stage1/` (trained.pt Stage-1 cores, successors.pt, market_s{0,1,2}.pt, stage1.json, logs),
  `$ART/market/` (9 runs: final.pt with TH [128, P], tag, root, ROOTS, ANC, fit, cert, args; snap_g{0,50,100,150,200}.pt;
  history.jsonl; eval9.json; decomp9.json; logs), `$ART/pilot/` (P-cert-s0, P-testold-s0).
- W&B: https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9kv5z4xfc28ssxkdpcnc8tt (one run per market run).
- Load a final population: `torch.load(".../market/M-cert-s0/final.pt", weights_only=False)`; rebuild with
  `evo9.Pop(args)` (see `src/decomp9.py`) or score with `src/eval9.py`.
