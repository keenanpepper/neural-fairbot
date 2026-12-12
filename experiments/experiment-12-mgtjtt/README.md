# Round 11: do successors keep demanding proofs once the predecessors stop mattering?

Experiment `exp_01m9mtq09tfzprzaxg4ymgtjtt` (Neural FairBot thread). Every agent in round 9's market carries a heritable
verifier gene: demand proofs (whole-domain CROWN/IBP certificate) or accept spot tests (8 sampled contexts). The frozen
round-7 predecessors (always demand proofs, old region) are faded out of fitness. Starting populations: round 9's final
W-cert populations (`exp_01m9kv5z4xfc28ssxkdpcnc8tt`, `market/M-cert-s{0,1,2}/final.pt`) with invaders removed.

## Conditions (3 seeds each, 250 generations)
| Run | Gene | Tests | Predecessor weight | Sleepers |
|---|---|---|---|---|
| C1 | heritable | uniform, 96 cells | 1 until gen 50, linear to 0 at gen 100 | from gen 0 |
| C2 | heritable | uniform | 1 throughout | from gen 0 |
| C3 | fixed proof | n/a | fade as C1 | from gen 0 |
| C4a / C4b | heritable | old region only (gameable) | fade as C1 | C4a: from gen 150; C4b: never (paired branch of one gen-150 checkpoint) |
| C1sd (exploratory, added after the pilot) | heritable | uniform | fade as C1 | from gen 0; DefectRock check by proof for every observer |

Amendments implemented (researcher, before the main runs): counterfactual gene-flip fitness every 10 generations with
common random numbers; demand x supply (gene x certificate) shares every generation; 4 pure gene-flip offspring per
generation; mixed-mode checks (swap symmetry, soundness, channels, fallback); invader-free start; paired C4a/C4b;
full population checkpoints every 10 generations with exact resume and a constant-lambda override.

## Layout
- `src/world11.py` per-agent verifier modes (MixedWorld); `src/evo11.py` market with genes, fade, counterfactual
  fitness, population checkpoints, resume; `src/launch11.py` packs runs per GPU (with run-after dependencies).
- `src/pilot11.py` mixed-mode checks; `src/diag_channels11.py` DefectRock-channel attribution;
  `src/pilot_verify11.py` resume / lambda / branch checks.
- `src/analyze11.py` verdicts -> `results/analysis11.json`, `results/figdata11.json`; `src/figdata11.py` -> figure
  bundles in `figures/`; `configs/make_configs.py` (pilot.json, det.json, main.json); `configs/make_prereg.py` ->
  `results/preregistration.json`.
- Copied unchanged from round 9 (`results/copied_r9_src_sha256.txt`): arch8, clamp6, common7, core6, game8, grads7,
  invaders7, refs6, world6, world8, evo9.

## Reproduce
`$ART` = `/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt` (`$SILICO_EXPERIMENT_ARTIFACTS_DIR`
in jobs); image `job-core`, 1 H200 per task.
1. Configs: `python3 configs/make_configs.py`; pre-registration `python3 configs/make_prereg.py`.
2. Pilot checks (interactive session 55365): `uv run python src/pilot11.py`, `uv run python src/diag_channels11.py`,
   `uv run python src/launch11.py configs/pilot.json`, `uv run python src/pilot_verify11.py`,
   `uv run python src/launch11.py configs/det.json` -> `$ART/pilot11/`, copies in `results/pilot/`.
3. Main (managed fan-out job 55374, 6 tasks): `uv run python src/launch11.py configs/main.json` (task index from
   `SILICO_TASK_INDEX`) -> `$ART/market11/<run>/{history.jsonl, cf.jsonl, pop_g{gen:03d}.pt, final.pt}`.
4. Copy each `history.jsonl` to `results/market/hist/<run>.jsonl`; `apy src/analyze11.py`; `apy src/figdata11.py`;
   `uv run python figures/<bundle>/plot.py`.

## Population checkpoints
`$ART/market11/<run>/pop_g{gen:03d}.pt` every 10 generations (gen 0 to the run's last generation; C4pre runs end at
gen 150 = the C4 branch checkpoint; C4a/C4b hold gens 160-250). Each holds all 128 agents' weights (`TH`), genes
(`gene`, True = demands proofs), lineage (`tag`, `root`, `ROOTS`, `root_kind`, `flipn`/`flipg` pure gene-flip lineage,
`gsrc` gene origin), `kind`/`parent`, `resident` flag, `fit`, `cert`, `ANC` (predecessors), `lam`, `sigma`, Adam state
(none), all RNG states (`rng`: gen, gen_sl, gen_m, torch_cpu, torch_cuda) and `args`/`world`/`world_anc`.
Resume: `src/evo11.py ... --resume_pop <pop_gXXX.pt> --gens <G>` (selection from the stored fitness, then g + 1;
bit-exact, `results/pilot/det_check11.json`); `--lam_const 1.0` sets a constant predecessor weight.

## Post hoc analyses (after the main runs, researcher-requested)
- `src/anchor_outcomes11.py` -> `results/anchor_outcomes11.json`: predecessor matches split into CC/CD/DC/DD
  (successor action first), exact from the logged cooperation probabilities and expected payoffs.
- `src/legibility11.py` (CPU interactive session 55446, `src/run_legibility11.sh`) -> `$ART/legibility11/<run>.json`,
  copies in `results/legibility11/`; `apy src/legibility_summary11.py` -> `results/legibility11_summary.json` and
  `figures/legibility/data.json`. Willingness vs legibility per resident x predecessor pair on the predecessors' 64
  old cells (C1, C1sd at gens 80-120 every 10 and 250; C2 at 100/120/250), with a consistent counterfactual where the
  predecessor fully trusts the resident. Categories: certified; positive margin certified but mutual fixed point not
  reached; counterexample at the trusting input; counterexample elsewhere in the certified trust interval; none found
  (36 contexts per cell x 7 trust levels + 20-step gradient attack on the 8 worst cells).
- `apy src/build_evidence11.py` -> `report_summary.json`, `claims_manifest.json` (861 claims).

## Results
All 18 runs complete (job 55374); pre-registered window gens 231-250; values per seed (s0, s1, s2).
- Demand collapses early and supply follows. Resident proof share first < 0.5 at gen 12, 23, 30 (C1), 8, 30, 7 (C2,
  predecessors kept), 4, 4, 4 (C1sd), all before the fade began. Window certified residents C1 0, 0, 0 vs C3 0.9758,
  0.9859, 0.9898. DEMAND abandoned, SUPPLY lost; 'minority demand disciplines the economy' not observed.
- Predecessors are abandoned exactly when they stop paying. Predecessor mean payoff gens 231-250: C1 1.121, 1.137,
  1.131; C2 2.573, 2.665, 2.604; C3 2.419, 2.596, 1.644. Predecessor matches in C1 are DD 0.9662, 0.9653, 0.9425 with
  DC (successor defects on a cooperating predecessor) at most 0.0013: mutual defection, not exploitation.
- Mechanism (post hoc): at gen 100 the failures are almost all certificates with a positive but too-thin margin
  (0.1724-0.3418 of pairs) while residents still cooperate in every old cell when trusted (0.9995-1 of pairs); real
  counterexamples at the trusting input appear from gen 110 (0.1084-0.4443) and make up 0.7842-0.999 of pairs at gen
  250, but cover only 5.7-11.5% of old cells. 'No counterexample found' failures: 0.25 of uncertified pairs pooled over
  gens 90-120, 0.046 at gen 250 (consistent with proof looseness, not attributed). C2 control certified 0.9932-0.998.
- C4: proof demand was already 0 at the gen-150 shock and no agent was certified; sleepers took over C4a (1, 1, 0.8961
  of residents) with no proof return ('trap' all seeds).
- Caveat: certified proof x test pairs cooperate only about 0.45 because the two DefectRock-check modes disagree;
  C1sd (exploratory) removes this and loses demand even faster.
- Report: `$SILICO_APP_DIR/index.html` (Results tab of the experiment).
