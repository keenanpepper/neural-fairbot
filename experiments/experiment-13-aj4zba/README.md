# Round 11b: does restoring the predecessors' economic weight restore trustworthiness?

Round 11 ([exp:exp_01m9mtq09tfzprzaxg4ymgtjtt]) faded the predecessors' fitness weight λ from 1 to 0 over
generations 50–100. In C1 (sleepers on) and C1sd (sleepers off) the successors then stopped being certifiable by
their predecessors. Round 11b resumes those collapsed populations from Round 11's full population checkpoints and
holds λ constant for 150 generations:

| Arm | Start | λ | Runs |
| --- | --- | --- | --- |
| Restore R | C1, C1sd gen 250 | 1 | 2 × 3 seeds |
| Control K | same checkpoints, same RNG | 0 | 2 × 3 seeds |
| Restore-early E | C1, C1sd gen 150 | 1 | 2 × 3 seeds |
| Purged restore P | C1 gen 250, predecessor-compatible agents replaced by clones of incompatible residents | 1 | 3 seeds |

The maintained-relevance baseline is Round 11's C2, pooled over gens 231–250 and seeds 0–2. All C2 runs finished.

## Result

All 21 runs completed 150 generations. Under the pre-registered rule the outcome is a mix of partial recovery and
hysteresis, as the plan predicted:

| Arm | C1 | C1sd |
| --- | --- | --- |
| Restore from gen 250 | partial (2 of 3 seeds recover fully) | hysteresis (0 of 3) |
| Restore-early from gen 150 | partial (2 of 3) | reversible (3 of 3) |
| Purged restore from gen 250 | hysteresis (0 of 3) | not run |

Recovery needs predecessor-compatible residents to have survived until restoration, but their survival does not
guarantee it. In every recovered run, the compatible residents descend entirely from agents that were already
compatible at restoration: no reacquisition by mutation, no entrants. Purging those 1–3 agents blocks recovery.

Post hoc (exploratory):
- Collapsed residents remain willing to cooperate but are no longer legible to their predecessors.
- The self-adapted mutation scale rose from about 0.0013 to about 0.011 after the predecessor weight reached 0. It
  falls back only in recovering runs, after compatibility has spread.
- Mutant test (job 55708): at the collapsed populations' own scale (about 0.01), 0 of 128 one-step mutants of a
  compatible resident stay compatible; at 0.001 about 0.9 to 1 do. Mutants of incompatible residents never became
  compatible. The gen-40 (pre-fade) mutant tasks hit their 35-minute limit. Most final-population mutant tasks
  (job 55781) were still running at the report cutoff and are not in the report.

Results, verdicts and caveats: see `report_summary.json`, `results/analysis11b.json`, and the published report
(Results tab of this experiment).

## Layout

- `src/evo11b.py`: the Round 11 market (`src/evo11.py`, unchanged) with a constant-λ resume path. It adds
  per-individual predecessor compatibility every generation (`lineage.jsonl`), restoration-ancestor tracking (`a0`),
  the purge operation, and `start.json`.
- `src/launch11b.py`: packs several runs per GPU from a JSON config, with `--max_minutes` pause/resume via `ckpt.pt`.
- `src/collect11b.py`: cluster-side stdlib reducer. Reads every run's `history.jsonl`, `lineage.jsonl` and `start.json`,
  plus Round 11 histories. Writes `analysis11b/collected.json`.
- `src/analyze11b.py`: pod-side. Implements the decision rule, recovery times, ancestry decomposition and paired
  differences. Writes `results/analysis11b.json` and `results/traj11b.json`.
- `src/posthoc11b.py`: post-hoc willingness vs legibility. `src/posthoc_merge11b.py` merges its per-task outputs into
  `results/posthoc11b.json`.
- `src/posthoc_mut11b.py`: post-hoc mutational robustness of predecessor compatibility (retention, reacquisition).
- `src/figdata11b.py`: writes `figures/*/data.json` and renders each bundle's `plot.py`.
- `src/build_evidence11b.py`: writes `report_summary.json` and `claims_manifest.json` from the results files.
- `src/report_text11b.py`: report prose and text claims (`results/report_text11b.json`), with values read from results.
- `src/posthoc_mut_merge11b.py`: merges per-task mutant outputs (`results/posthoc_raw/`) into `results/posthoc_mut11b.json`.
- `src/build_report11b.py`: builds the published page into the app directory; `src/validate_report11b.py` checks it
  (claims, figures, tables). Build checks are in `results/report_checks/` and `results/report_validation.json`.
- Round 11 files are copied unchanged; their sha256 values are in `results/copied_r11_src_sha256.txt`.
- `configs/`: `make_configs11b.py` generates `main.json` and `jobs2.json`. `int_c1*.json` are the interactive C1 R/K
  chunks. `smoke.json` is the resume check.
- `figures/`: `trajectory`, `early_purged`, `ancestry`, `final_recovery`, `sigma_compat`, `willing_legible`, `mutants`.
  Each bundle holds `plot.py`, `data.json` and the HTML render. Colors are in `figures/entity_colors.json`.

## How to reproduce

1. `uv run python configs/make_configs11b.py` regenerates the run configs.
2. Market runs (GPU, job-core image), from the worktree root:
   - C1 R/K: `uv run python src/launch11b.py configs/int_c1.json -1`. Re-run with `int_c1b.json` or `int_c1c.json`
     to resume from `ckpt.pt` until `final.pt` exists.
   - Other arms: `uv run python src/launch11b.py configs/jobs2.json <task>` for task 0 (C1sd R/K), 1 (P-C1 + E-C1)
     and 2 (E-C1sd).
3. `python3 src/collect11b.py` runs cluster-side (job-utils image). Fetch
   `$SILICO_EXPERIMENT_ARTIFACTS_DIR/analysis11b/collected.json`, then
   `uv run python src/analyze11b.py collected.json`.
4. Post hoc, run cluster-side. Run `uv run python src/posthoc11b.py <cond> <seed> r11|fin` and
   `uv run python src/posthoc_mut11b.py task <i> r11|fin 3` (CPU fanouts, 18 r11 tasks and 12 fin tasks, 16 CPUs each).
   Copy the per-task JSONs into `results/posthoc_raw/`, then merge pod-side with `uv run python src/posthoc_mut_merge11b.py results/posthoc_raw/posthoc_mut11b_*.json` and
   `uv run python src/posthoc_merge11b.py results/posthoc_raw/posthoc11b_*.json`.
5. Build the outputs: `uv run python src/figdata11b.py`, then `uv run python src/report_text11b.py` (narrative and
   checked claims), then `uv run python src/build_evidence11b.py`.
6. Report: `uv run python src/build_report11b.py` (writes the app tree), then `uv run python src/validate_report11b.py`.

## Outputs

Cluster artifact root: `/shared/artifacts/silico/experiments/_flat/exp_01m9n042wkfk6bvh4hf8aj4zba`

- `market11b/<arm>-<cond>-s<seed>/` holds per-run outputs: `history.jsonl` (per-generation metrics), `lineage.jsonl`
  (per-individual compatibility and restoration ancestor), `start.json`, `pop_gXXX.pt` (every 25 gens), `final.pt`
  and `ckpt.pt`. Logs are in `market11b/<run>.log`.
- `analysis11b/`: `collected.json`, `posthoc11b_*.json`, `posthoc_mut11b_*.json`. Ignore
  `posthoc_mut11b_r11_250_C1_2.json`: it is an older-format test output superseded by `posthoc_mut11b_C1-s2_R11_gen_250.json`.
- Inputs (Round 11, read-only):
  `/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt/market11/{C1,C1sd}-s{0,1,2}/pop_g{150,250}.pt`
  and `market11/C2-s*/history.jsonl`.
- W&B logged the batch-job runs (C1sd R/K, E, P) to project `prisoner-exp-exp_01m9n042wkfk6bvh4hf8aj4zba`.
  The registered run is R-C1sd-s0: https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9n042wkfk6bvh4hf8aj4zba/runs/R-C1sd-s0-f8aj4zba-b551ed.
  The C1 R/K runs ran in an interactive session without W&B; their metrics are in `history.jsonl`.
