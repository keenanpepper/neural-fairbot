#!/bin/bash
# Pre-registered top-up: V-cert's held-out clone FTI 95% CI included 0.1 at 3 seeds -> add seeds 3,4 (same recipe),
# then the same held-out probes, then the exploratory legible-clone add-on (same lambdas as seeds 0-2).
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR" 2>/dev/null || true
SEEDS=3,4 EVAL=1 TRAIN_EXTRA='--keep_every 2500' bash src/run4.sh stage2_top 10000 'cert:opt'
STAGE=stage2_top bash src/run_lclone.sh Vcert 0.02,0.1,0.5
