CPU diagnostics (pod, 1 seed x 4 learners initialised from the 4 build FairBot cores results/build/nets/fairbot_H64.pt,
IBP-cert (CROWN), z0 64, Adam). Runs: full opponent mix at lr 3e-3 / 3e-4 / 1e-4; lr 1e-4 with cross-play only
(--w_rock 0 --w_fb 0 --w_sl 0), without rocks (--w_rock 0), cross-play + rocks (--w_fb 0 --w_sl 0).
History step 1 is after the first update. Map metrics (coop_fp_frac, F8_median) are on copy pairs.
erosion.csv collects the key columns. Produced by train6.py with the command lines in each history's config.
