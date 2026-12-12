# Neural FairBot round 7: does selection keep legible commitments that gradient descent can't?

Experiment `exp_01m9jp40mzejsrypyv5jmyn53r`. Builds on round 6 (`exp_01m9jf6zhhfs9a4rzazk52j55v`): same codebook PD
game (8×8 context grid, 4 actions, cooperate = play k(c), T5/R3/P1/S0), same width-64 MLP core, same Bound-cert
verifier (CROWN+IBP over every cell, sound interval fixed point), Sample-check tester and rocks. Round 7 replaces
per-agent gradient training with population selection and compares it with three gradient-only learners.

Status: complete; report published (Results of this experiment). Main runs: 12 groups × 3 seeds (0-2), 200 generations/updates each, 128 agents per population.
Pre-registration: `results/preregistration.json` (written before the main runs; pilot seed 3 used for tuning only).

## Results in one paragraph
Selection under W-cert keeps certified cooperators (R1 PASS: certified share 0.7352, seed range 0.7297-0.7453; naive,
open-source and hybrid gradient 0; surrogate gradient 0.2448 against a 0.25 ceiling because gradient arms cannot copy
agents). On the like-for-like FairBot-lineage measure the surrogate gradient keeps 0.9792 against selection's 0.7975.
The naive and open-source gradient learners lose half of their FairBots within 8-14 updates after moving only about
3.3e-4 to 3.6e-4 relative distance, where a random displacement of that size keeps about 0.98. Selection's sleeper result fails as pre-registered
(R2 FAIL: W-test sleeper share 0.0081, because uniformly sampled testing already deters sleepers); the secondary
W-test-shift contrast passes (1.0 vs 0). Residents of independently evolved W-cert populations cooperate across
populations (R3 PASS: 0.9786, 95% bootstrap [0.9678, 0.9871]). A post-hoc control shows that the unevolved cores of all
three seeds were already fully compatible (1.0), and that the evolved residents became largely incompatible with their
own ancestor cores (about 0.11), while the surrogate-gradient agents stayed compatible with them (0.963). Evolved
cooperators are as clampable as supervised FairBots (R4 clamp median 0.0716), not like round 6's gated cores (0.005341).
No regime evolved certified cooperation from random initialisation (R5: 0 in all four regimes).

Post hoc (after the verdicts): the ancestor incompatibility runs through the DefectRock-check input s_DR. The founders put
zero weight on it, mutation filled it, and selection kept each agent's certificate tight only at its own population's
value d of that input (about 0 versus the founders' -6.04). Zeroing those 64 weights (a 0.11% edit) restores certified
cooperation with the founders (0.1315 -> 1.0). In an ablation, keeping the 32 founders as fixed opponents kept residents
compatible with them (0.9977 frozen, 0.9987 immortal) at the same drift (about 0.01); turning invaders off did not
(0.0898), and one invaders-off seed diverged in d so cross-seed cooperation fell to 0.7207. Each selection population is a
single founder's clone by generation 50-100.
See `report_summary.json`, `claims_manifest.json` (1296 claims) and the published report.

## Layout
- `src/core6.py`, `src/world6.py`, `src/refs6.py`, `src/clamp6.py`: copied unchanged from round 6
  (hashes in `results/r6_nets/copied_src_sha256.txt`).
- `src/common7.py`: regimes (W-cert, W-test, W-test-shift, W-none), offset-capable verification, batched match play,
  rocks, metrics (certified-copy share, capability, trigger activity).
- `src/evo7.py`: population runs: `--arm sel` (truncation selection + mutation + invaders), `--arm grad --grad
  naive|open|sur` (gradient only), `--arm hybrid` (selection + open-source gradient steps).
- `src/invaders7.py`: sleepers (behavioural edits that defect in 4 trigger cells) and white-box forgers.
- `src/grads7.py`: the three gradient arms and influence-path diagnostics.
- `src/bank7.py`: certified FairBot bank (round 6 recipe, disjoint seeds) and rocks.
- `src/eval7.py`: stranger cross-play matrix, clamp distance, capability of final populations.
- `src/analyze7.py`: curves, final-window summaries, pre-registered verdicts with seed bootstrap.
- `src/mutscan7.py`: random-displacement scan of bank cores (certified share, capability, probe).
- `src/xbank7.py` (post hoc): 9×9 certified cross-play among unevolved bank cores, evolved residents and
  surrogate-gradient FairBot-lineage agents of each seed.
- `src/convention7.py` (post hoc): which side's certificate fails in evolved-vs-ancestor pairs, and the copy maps.
- `src/dchannel7.py` (post hoc, CPU): copy-map bound as a function of the s_DR input, d-swap counterfactual, snapshot
  trajectory -> `results/main/dchannel7.json`.
- `src/dcause7.py` (post hoc, CPU): s_DR weight norms, zeroing the s_DR column, random displacement of bank cores ->
  `results/main/dcause7.json`.
- `src/followup7.py` (post hoc, GPU): residents vs own/other founders and across seeds, snapshot trajectory, clonality,
  slide-33 table with round-6 references (`results/r6_nets/slide33_refs.json`), sleeper economics.
- `src/ablation7.py` (post hoc): final-window summaries and paired differences for the ablation runs ->
  `results/abl/{ablation_summary.json, curves_abl.csv}`.
- `src/figs7b.py`: post-hoc figure bundles (slide33, founders, sleeper_economics, dchannel_*, compat_generations,
  drift_vs_ancestor_compat, dpairs, ablation_summary, ablation_curves).
- `src/summarize7.py`: derived numbers (`results/main/derived.json`) and `claims_manifest.json`.
- `src/figs7.py`: figure bundles under `figures/` (`data.json` + `plot.py` + html per figure).
- `src/launch7.py`: runs many populations concurrently on one GPU from a JSON spec (`configs/*.json`).
- `src/buildcheck7.py`: CPU build checks -> `results/build/buildcheck.json`.
- `report_build/`: report assembly (`build_report.py`, writes `$SILICO_APP_DIR/index.html` from report_summary.json,
  claims_manifest.json and figure bundles; then embed the theme and run the house-style lint), `validate_report.py`.
- `results/r6_nets/`: round 6 FairBot / PrudentBot / codebook cores and reference clamp numbers used for CPU tests.

## How to reproduce
All GPU commands run inside the `job-core` image from this directory (`uv run python ...`); `$ART` is the experiment
artifacts directory `/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r`.
1. `uv run python src/buildcheck7.py` (CPU build checks).
2. Pilot: `uv run python src/launch7.py configs/pilot.json` (FairBot bank + 9-run pilot, seed 3) and
   `configs/pilot_hybrid.json` (hybrid rerun after an out-of-memory failure; `--gchunk 64`).
3. Main runs: `configs/main.json` (generated by `configs/make_main.py`; 36 runs, two jobs of about 1 h on one GPU).
4. Evaluation and analysis: `configs/main_post.json` (eval7 then analyze7) -> `$ART/main/eval/eval7.json`,
   `$ART/main/analysis/analysis.json`.
5. Post-hoc controls: `src/xbank7.py --root $ART/main --fb_bank $ART/bank/fb_bank.pt --out $ART/main/xbank`;
   `src/mutscan7.py` on bank rows 0-95 at 15 sizes 1e-4..1e-2 -> `$ART/main/mutscan_fine/mutscan.json`;
   `src/convention7.py --root $ART/main --fb_bank $ART/bank/fb_bank.pt --out $ART/main/convention`.
6. Follow-ups: `uv run python src/followup7.py --cond orig=$ART/main:sel-cert-b --sur $ART/main:grad-sur-cert-b
   --fb_bank $ART/bank/fb_bank.pt --out $ART/main/followup` (GPU job; full argument list in the script header and in
   `configs/ablation_post.json`); CPU on local copies of the final.pt / snap_g*.pt files:
   `python src/dchannel7.py --sel ... --sur ... --bank fb_bank.pt --snaps ... --out results/main/dchannel7.json` and
   `python src/dcause7.py --sel '<dir>/sel-cert-b-s{s}_final.pt' --bank fb_bank.pt --out results/main/dcause7.json`.
7. Ablation: `uv run python src/launch7.py configs/ablation.json` (9 runs: sel-cert-b-{noinv,anc,imm}-s{0,1,2}) then
   `configs/ablation_post.json` (followup7 on orig/noinv/anc/imm and eval7 clamp) -> `$ART/abl/followup/followup7.json`,
   `$ART/abl/eval/eval7.json`; copy `$ART/abl/<run>/history.jsonl` to `<dir>/<run>.jsonl` and run
   `python src/ablation7.py --hist_dir <dir>`.
8. Local: copy the JSON outputs to `results/main/`, then `python src/summarize7.py` and
   `python src/figs7.py --curves results/main/curves.csv --analysis results/main/analysis.json --eval
   results/main/eval7.json --mutscan results/pilot/mutscan.json --mutscan_fine results/main/mutscan_fine.json --xbank
   results/main/xbank7.json --out figures` and `python src/figs7b.py --out figures`.

## Outputs
- Cluster artifacts under `/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r/`:
  `bank/` (fb_bank.pt: 192 certified FairBot cores, code_rocks.pt), `pilot/` (seed-3 runs), `main/<run>/`
  (final.pt with TH/root/ROOTS/tag/fitness, history.jsonl, checkpoints) for the 36 main runs, `main/eval/`,
  `main/analysis/`, `main/xbank/`, `main/mutscan_fine/`, `main/convention/`, `main/followup/`; ablation runs
  `abl/sel-cert-b-{noinv,anc,imm}-s{0,1,2}/` (final.pt, snap_g*.pt, history.jsonl), `abl/followup/`, `abl/eval/`.
- Local copies of small results: `results/main/{analysis.json, eval7.json, curves.csv, derived.json, xbank7.json,
  mutscan_fine.json, convention7.json, followup7.json, dchannel7.json, dcause7.json}`, `results/abl/{followup7.json,
  eval7.json, ablation_summary.json, curves_abl.csv, dpairs7.json, derived_abl.json}`, `results/pilot/`.
- Figures: `figures/<name>/` bundles; entity colours in `figures/entity_colors.json`.
