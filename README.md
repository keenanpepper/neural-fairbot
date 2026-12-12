# Neural FairBot

Can small neural networks make **white-box-verifiable commitments** in a one-shot, open-source Prisoner's Dilemma, keep them while they learn new skills, and keep them for their successors?

This is a hackathon project by Keenan Pepper (AE Studio), run with Silico (Goodfire). It is a research log of 11 rounds plus a synthesis. Each round lives in its own directory with its code, configs, result JSON/CSV, figures and a README. Model weights and population checkpoints stayed on the compute cluster and are not included.

## Rounds

| Dir | Round | Question | Outcome |
|---|---|---|---|
| `experiments/experiment-1-jypvt1` | 1 | Do weight-reading agents trust a permuted copy of themselves? | null: they learned to judge code similarity |
| `experiments/experiment-2-3sx715` | 2 | Equivariant readers and in-ball forgers | partial: discriminate near copies; forged at 1–5% weight norm |
| `experiments/experiment-3-axek6z` | 3 | Can trust extend to distant clones? | partial: no transferable trust |
| `experiments/experiment-4-bk0r2r` | 4 | Designed verification (simulation vs certified bounds) | partial: legibility emerges; optimistic grounding forgeable |
| `experiments/experiment-5-qrkf6d` | 5 | Sound fixed-point grounding | partial (pilots): exploit closed, cooperation collapsed |
| `experiments/experiment-6-52j55v` | 6 | Certified commitments inside a capable core | null for payoff training; certified cores exist |
| `experiments/experiment-7-myn53r` | 7 | Selection vs gradient under certification | signal: selection keeps certified cooperation, exact gradients lose it |
| `experiments/experiment-8-h021ht` | 8 | Does the commitment survive capability growth? | partial: fine-tuning breaks it; built-certified successors exist |
| `experiments/experiment-9-cnc8tt` | 9 | Certified successors in a proof-demanding market | signal |
| `experiments/experiment-10-5k81pq` | 10 | Same with PrudentBots | signal |
| `experiments/experiment-11-b44v2g` | — | Synthesis report (rounds 1–10), figure pack, 2-page draft | — |
| `experiments/experiment-12-mgtjtt` | 11 | Successors choose proofs vs spot tests; predecessors fade out | signal: proof-demand abandoned |
| `experiments/experiment-13-aj4zba` | 11b | Does restoring predecessor relevance restore trust? | signal: only via surviving compatible lineages |

## Main takeaways

- Networks that *learned* to read weights trusted look-alikes and could be forged with tiny edits.
- A designed, sound verifier (interval-bound certification plus a greatest-fixed-point treatment of mutual verification) lets a FairBot or PrudentBot commitment live inside a capable network. It also rejects hidden-trigger "sleepers" that spot tests let through.
- Exact payoff gradients erase certified commitments; selection that pays for proofs keeps them. The point concerns whether the training signal can see the all-or-nothing verification cliff, not that evolution beats gradient descent.
- Selection maintains exactly the legibility someone in the environment checks; anything unchecked decays.
- Given the choice, successors stop demanding proofs. Legibility to predecessors lasts only while predecessors matter economically. Restoring their relevance brings trust back only if a few still-compatible successors survived.

## Attribution notes

- The "open-source gradient" (differentiating through the opponent's internals) was Keenan's idea.
- The Gaussian-smoothed surrogate gradient in round 7 was added by the Silico agents.
- The round 11 question came from an outside critique of the round 9 design.

## Caveats

These are tiny networks on a codebook task. We designed both the verifiers and the successor builders, and most conditions have 3 seeds. Paths like `<lab-experiments>` and `<platform>` mark locations in the original compute environment. Scripts were run on an H200 Slurm cluster and are not packaged for standalone reuse.
