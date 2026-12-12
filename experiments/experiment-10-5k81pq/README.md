# Round 10: do PrudentBots grow new skills the same way FairBots do?

Experiment `exp_01m9m17cmqe4bsaa1shb5k81pq` (Neural FairBot thread). Round 9's pipeline (round 8's grown 96-cell game:
old 8x8 region + new 4x8 region with its own codebook; width-96 cores; Stage 1 successor builders; a 200-generation
evolutionary market under three verifier regimes) rerun with PrudentBots in place of FairBots. A PrudentBot cooperates
only with a partner that cooperates with it AND is certified to defect against DefectRock, so unlike a FairBot it
defects against an unconditional cooperator. Predecessors are round 8's Part P evolved PrudentBot residents
(CooperateRock weight 11). An exploratory CPU probe compares how fast plain fine-tuning breaks PrudentBot and FairBot
certificates.

## Layout
- `src/probe10.py` exploratory fine-tuning probe (CPU): drift at the first broken certificate and which part failed.
- `src/build10.py` Stage 1: PrudentBot certified recipe, builders ft / warm (lr 1e-2) / warmlo (lr 3e-3) / scratch /
  slsucc (sleeper successors), KEEP rule, Stage-1 metrics, market files.
- `src/evo10.py` Stage 2 market (round 9's evo9 with PrudentBot lineages, CooperateRock weight, PB-specific metrics).
- `src/eval10.py` final evaluation of market runs, certificate retention under mutation, cross-type play against round
  9's W-cert FairBot winners.
- `src/pipe10.py` one managed fan-out task: waits for / finishes Stage 1, claims market runs, runs eval10 at the end.
- `src/launch10.py` packs market runs on one GPU (used by pipe10).
- `src/analyze10.py` pre-registered verdicts P1-P3 and descriptive quantities -> `results/analysis10.json`.
- `src/figdata10.py` figure data; `figures/<bundle>/plot.py` figures.
- `src/report_text10.py`, `src/build_evidence10.py` report text, `claims_manifest.json`, `report_summary.json`.
- copied unchanged from round 9 (`results/copied_r9_src_sha256.txt`): arch8, build9, clamp6, common7, core6, eval9,
  evo9, game8, grads7, invaders7, launch9, refs6, world6, world8.
- `configs/` market spec and generator (`make_market10.py`), pre-registration generator (`make_prereg10.py`).

## Result (summary)
All three pre-registered rules pass (3 seeds per regime, generations 181-200, seed bootstrap B = 10000):
- P1 PASS: under W-cert the warm-start PrudentBot lineage holds 100% of residents in every seed (0.9219 of all agents, the
  ceiling), whole-domain certified share of all agents 0.7139 [0.6891, 0.7504] (0.9813 of residents, all of whom are also
  certified to defect against DefectBot), capability 1.0 old / 0.9999 new.
- P2 PASS: sleeper share of residents 0 under W-cert, 1.0 under W-test-old (new-region capability fell to 0.1575).
- P3 PASS: W-cert winners' certified mutual cooperation with the 32 predecessors on the old region 1.0 in every seed.
- Same pattern as round 9's FairBots (M1-M3 pass). Differences: Stage-1 yields reverse (PrudentBot warm-start 188/192, scratch
  202/384; FairBot 126/192 and 367/384); PrudentBot residents cooperate with CooperateBot at ~5e-6 (FairBots 1.0); W-test
  winners differ by seed. PrudentBot and FairBot W-cert winners certify no mutual cooperation (whole domain, 9 seed pairs);
  a post hoc 2x2 check (`src/xcheck10.py`) attributes this mainly to the FairBot winners' weakened DefectBot check.
- Exploratory probe: plain fine-tuning breaks PrudentBot certificates at similar weight drift to FairBots (median 5.078e-4
  vs 6.014e-4 at Adam lr 1e-3), almost always in the cooperation margin; certified defection against DefectBot survived.
Full numbers: `report_summary.json`, `claims_manifest.json`, `results/analysis10.json`.

## How to reproduce
Pod paths are relative to this directory; `$ART` = `/shared/artifacts/silico/experiments/_flat/exp_01m9m17cmqe4bsaa1shb5k81pq`
(`$SILICO_EXPERIMENT_ARTIFACTS_DIR` inside jobs). GPU steps ran in the `job-core` image (1 GPU per task).
1. Probe (CPU, pod): copy the inputs listed in `src/probe10.py` to `scratch/inputs`, then
   `OMP_NUM_THREADS=4 apy src/probe10.py --inputs scratch/inputs --out results/probe/probe10.json`.
2. Pre-registration: `python3 configs/make_market10.py`, `python3 configs/make_prereg10.py` -> `results/preregistration.json`
   (committed before any Stage-1 or market result).
3. Stage 1 (job 54830, train 19.6 min): `PYTHONPATH=src uv run python src/build10.py train --out $ART/stage1`, then
   `PYTHONPATH=src uv run python src/build10.py assemble --out $ART/stage1` (the job's own assemble stopped at the
   successors.pt save; pipe10 re-ran assemble with the fixed code -> `$ART/stage1/assemble_pipe.log`).
4. Market + final evaluation (managed fan-out job 54882, 2 tasks x 1 GPU):
   `uv run python src/pipe10.py configs/market.json <task 0|1>` -> `$ART/market/M-{cert,testold,test}-s{0,1,2}/`
   `{history.jsonl, final.pt, snap_g*.pt}` and `$ART/market/eval10.json`. Copy `stage1.json` to `results/stage1/`,
   `eval10.json` to `results/market/`, each history.jsonl to `results/market/hist/<run>.jsonl`.
5. Analysis (CPU, numpy): `apy src/analyze10.py` -> `results/analysis10.json`.
6. Figures: `python3 src/figdata10.py`, then `uv run python figures/<bundle>/plot.py` for fb_vs_pb, pb_lineage,
   pb_cert_parts, probe_drift, cross_type, retention.
7. Post hoc cross-type attribution (CPU, pod, ~8 min per seed): `OMP_NUM_THREADS=8 apy src/xcheck10.py --seeds <s> --out
   /tmp/xcheck_s<s>.json` for s = 0, 1, 2, then `apy src/xcheck10.py --merge /tmp/xcheck_s0.json,/tmp/xcheck_s1.json,/tmp/xcheck_s2.json
   --out results/market/xcheck10.json`; rerun step 6.
8. Evidence: `python3 src/report_text10.py` (narrative `results/report_body.json` + generated claims ->
   `results/report_text.json`), `python3 src/build_evidence10.py` -> `claims_manifest.json`, `report_summary.json`.

## Outputs
- Results page: `/srv/silico-state/_shared/silico/experiments/exp_01m9m17cmqe4bsaa1shb5k81pq/apps/index.html`
- Small results (here): `results/` (analysis10.json, preregistration.json, stage1/stage1.json, stage1/yields_pb_vs_fb.json,
  probe/probe10.json, market/eval10.json, market/xcheck10.json, market/hist/*.jsonl), `figures/` (6 bundles +
  entity_colors.json), `report_summary.json`, `claims_manifest.json`.
- Cluster: `$ART/stage1/` (trained.pt all Stage-1 cores, train_state.pt, successors.pt kept cores per builder,
  market_s{0,1,2}.pt market start files with types ft/warm/scratch/slsucc + ANC predecessors + rocks + sleeper triggers,
  stage1.json, train.log, assemble.log (job's own run, stopped at the save bug), assemble_pipe.log (final));
  `$ART/market/` (9 runs M-{cert,testold,test}-s{0,1,2}: final.pt with TH [128, P], tag, root, fit, args;
  snap_g{0,50,100,150,200}.pt; ckpt.pt; history.jsonl; per-run logs; eval10.json; eval10.log; .claims/.done markers).
- W&B: https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9m17cmqe4bsaa1shb5k81pq (one run per market run).
- Load a final population: `torch.load(".../market/M-cert-s0/final.pt", weights_only=False)`; W-cert winners as in
  `src/eval10.py winners()`; score with `src/eval10.py`. Post hoc cross-type check: fetch the inputs listed in
  `src/xcheck10.py` to `scratch/xinputs`, run one seed per process, then `--merge` (see the docstring).
