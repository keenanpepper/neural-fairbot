# Figure pack: one-line captions

All figures are 16:9 (PNG at 3200x1800, SVG at 1600x900), rebuilt from recorded results. Each figure's data and script are in `figures/<name>/` (`data.json`, `plot.py`).

| File | One-line caption |
|---|---|
| `four_agents` | Certified networks reproduce the textbook FairBot and PrudentBot pattern; after 200 generations PrudentBots keep it, while FairBots lose trust with the reference bots (0.11 and below 0.001). |
| `gradient_vs_selection` | Exact-gradient training loses every certified FairBot within 17 to 58 updates; selection keeps 80% and a smoothed gradient 98% (round 7, 3 seeds). |
| `cliff_schematic` | Schematic: certified trust is a cliff, so the exact gradient is flat where a FairBot sits; smoothing the verifier turns the cliff into a slope the gradient can follow. |
| `ancestor_compat` | Evolved agents stay provable to their founders only when the founders stay in play: 0.998 with founders kept, against 0.11 without (round 7). |
| `drift_budget` | Fine-tuning breaks the old proof at weight changes of 0.00018 to 0.0033, usually less than a tenth of what the new skill needs (round 8, 10 runs). |
| `market_lineage` | When the market pays only for proofs, certified successors win and keep their proofs; spot tests on old skills let sleepers take over; spot tests everywhere keep behaviour but lose every proof (rounds 9 and 10). |
| `proofs_vs_tests` | Only the proof-paying market ends with proofs (0.98), full new-task skill and no sleepers, for both FairBots and PrudentBots (rounds 9 and 10, generations 181 to 200). |
| `strangers` | FairBots built by five different recipes still prove cooperation with each other after 200 generations of selection (0.93 on average, from 1.00 before; round 8). |

Notes for use:
- `cliff_schematic` is an illustration, not data. If you show it, say so. The measured numbers behind it are an exact sensitivity of 10⁻¹⁰ to 10⁻⁸ and a smoothed sensitivity of about 0.21.
- In `gradient_vs_selection`, "gradient through the partner's exact verifier" is the open-source gradient proposed for round 7. The smoothed version was added by the experiment.
- In `market_lineage`, "descendants of certified rebuilds" counts lineage, not proofs. In the right-hand column these descendants hold every resident slot but no longer hold proofs.
