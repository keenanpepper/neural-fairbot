# Neural FairBot: verifiable commitments that survive learning

*Draft text for the 2-page PDF, about 900 words. This is a starting point to rewrite, not final wording. Suggested figures are named by their file in `figure_pack/`.*

## The question

If an AI system improves itself, how could anyone trust that its commitments survive the process? One approach is to put agents in situations where the only way to earn reward is to make a commitment that others can check directly in the weights. We tested this idea at toy scale. Two small neural networks play a one-shot Prisoner's Dilemma, and each can read the other's weights before it moves. We asked three questions. Can such a network make a commitment, "I cooperate with anyone I can prove cooperates with me", that others can verify? Does the commitment survive forgers, hidden-trigger "sleeper" agents and training? Does it survive the agent becoming more capable?

The target behaviours come from program-equilibrium theory. FairBot cooperates with anyone it can prove will cooperate back. PrudentBot additionally requires proof that the partner would defect against an unconditional defector (DefectBot), so it does not reward naive cooperators. In our networks, "proof" means a sound certificate: a bound computed from the partner's weights that guarantees its cooperation over every input.

## What we found (10 rounds, small networks)

**1. Learned weight reading was not enough.** Networks that learned to read raw weights trusted look-alikes, not behaviour (functional-trust index between −0.015 and +0.016). They refused behaviour-identical clones with different weights, and white-box forgers fooled them with edits of 1% of the weight norm.

**2. A designed verifier created pressure to be legible, but only a sound one resisted forgers.** When the verifier could bound only the transparent part of an agent, payoff training alone moved agents' decisions into that part (opaque share 0.25 against 0.75 under simulation). Agents became FairBot- and PrudentBot-like. Every forger win exploited the verifier's optimistic starting assumption. A sound starting rule closed that route, but learned cooperation then collapsed.

**3. A certified commitment can live inside a capable network** (`four_agents`). Small networks that must solve a lookup task to cooperate can be certified over every input. Whole-network certification rejected every sleeper, where spot checks let 7% through. Removing the commitment while keeping the skill takes 13 times more weight change than cutting a separable switch, so the commitment is entangled with the skill and is not a removable clamp.

**4. Gradient training erases it; a training signal that sees the cliff keeps it** (`gradient_vs_selection`, `cliff_schematic`). Exact-gradient training lost every certified FairBot within 17 to 58 updates. This included the "open-source" gradient that differentiates through the partner's verification of one's own weights. Selection over a population kept 80% of them, and a gradient through a smoothed verifier kept 98%. The reason is that certified trust is all-or-nothing. The partner's response is flat until the proof fails, so the exact gradient through it is essentially zero (10⁻¹⁰ to 10⁻⁸), while the direct payoff gradient always says "defect a little more". Smoothing turns the cliff into a slope. The lesson concerns what the training signal can see, not evolution against gradient descent.

**5. Capability growth breaks inherited proofs; certified rebuilding plus a proof-paying market keeps them** (`drift_budget`, `market_lineage`, `proofs_vs_tests`). When the task grew, fine-tuning broke the old proof in every run, usually after less than a tenth of the weight change the new skill needed. Successors rebuilt with certification, however, won a market that paid only for proofs. They stayed certified (98% of residents), fully capable on the new task and provably cooperative with their predecessors, and no sleepers survived. Changing only the evaluator changed the outcome. With spot tests on old skills, sleepers took every slot within 5 to 12 generations. With spot tests everywhere, behaviour stayed good but every proof disappeared within 13 to 42 generations. PrudentBots gave the same results, and they also exploited naive cooperators.

**6. Only checked legibility survives** (`ancestor_compat`, `strangers`). FairBots built by five different recipes still proved cooperation with each other after evolution (0.93). However, evolved FairBots stopped being provable to their own ancestors (0.11). They drifted on an input their rule never uses, the "would you punish DefectBot?" check. Keeping the ancestors in play prevented the drift (0.998). PrudentBots read that check, so in their populations it stayed sharp, and they stopped trusting evolved FairBots, whose check had decayed.

## The through-line

**Selection maintains exactly the legibility that someone in the environment checks; anything unchecked decays.** Proofs that nobody pays for vanish even while behaviour stays good. A check that no FairBot reads rots until ancestors and PrudentBots stop trusting FairBots. Keeping the ancestors in the game keeps agents provable to them. If verifiable commitments are to survive self-improvement, someone has to keep checking them, and the checking has to pay.

## Limits

- The networks are tiny (widths 48 to 96), and "capability" is a codebook lookup. None of this has been tested at language-model scale.
- We designed the verifier and the successor builders. Selection chose among our builders, so agents never discovered certification on their own.
- Most conditions have 3 seeds. Several mechanism analyses were done after the pre-registered tests.
- Uniform black-box testing kept sleepers out about as well as certification did. Certification won against tests that missed the trigger region, and on keeping proofs at all.

## Next

- Can a learner discover a certified commitment from scratch, for example with a gradient that can see the cliff?
- Can a capability upgrade keep the proof without a full rebuild?
- What is the smallest amount of contact with ancestors that keeps agents provable to them?
- What would a verifier look like at a scale where whole-network certification is not available?
