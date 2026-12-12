"""Assemble the Synthesis Report as one self-contained index.html in $SILICO_APP_DIR.

Figures are the Plotly renders of the bundles in figures/<name>/ (rebuilt by running each plot.py, which
also refreshes the slide PNG/SVG in figure_pack/). Run from the experiment dir:
    uv run python src/build_report.py
"""
import json
import os
import runpy
import warnings

import plotly
from silico_figures import PLOTLY_CONFIG

warnings.filterwarnings("ignore")
APP = os.environ.get("SILICO_APP_DIR", "app_preview")
os.makedirs(APP, exist_ok=True)


def fig_html(name):
    ns = runpy.run_path(f"figures/{name}/plot.py")
    return ns["fig"].to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_CONFIG, div_id=f"fig-{name}")


def figure(num, name, title, brief, caption):
    b = json.dumps(brief)
    return f"""
<section class="figure" data-sources="figures/{name}/plot.py">
<h3 class="figure-title">Figure {num}: {title}</h3>
<script type="application/json" class="figure-brief">{b}</script>
{fig_html(name)}
<figcaption class="figure-description figure-caption">{caption}</figcaption>
</section>
"""


F = {}
F[1] = figure(1, "four_agents", "Who cooperates with whom",
              {"claim": "Certified networks reproduce the textbook FairBot and PrudentBot pattern; after selection PrudentBots keep it and FairBots lose trust with the reference bots.",
               "reader_check": "Compare each 'as built' and 'after selection' row with the theory row above it.",
               "expected": ["8 player rows in three blocks", "4 opponent columns", "C/D letters with probabilities"],
               "why_visual": "The C/D pattern across opponents is the definition of each bot; a grid shows matches and mismatches at a glance."},
              "Each cell gives the chance that the row player cooperates (C) or defects (D) against the column opponent; FairBot and PrudentBot opponents are hand-built certified reference networks.")
F[2] = figure(2, "gradient_vs_selection", "Gradient training erases certified FairBots",
              {"claim": "Exact-gradient training loses every certified FairBot within 17 to 58 updates; selection and a smoothed gradient keep them.",
               "reader_check": "Compare where each line ends at step 200.",
               "expected": ["5 training methods", "seed-range bands", "x from 0 to 200"],
               "why_visual": "The speed of collapse versus the flat retention is the finding."},
              "Share of the starting FairBot lineage still certified over 200 generations (selection) or updates (gradient), mean of 3 seeds with the seed range shaded; an extinct lineage counts as 0.")
F[3] = figure(3, "cliff_schematic", "Why the exact gradient cannot see the cliff (schematic)",
              {"claim": "Certified trust is a cliff, so the exact gradient is flat where a FairBot sits; smoothing turns the cliff into a slope.",
               "reader_check": "Compare the slope of the two curves at the FairBot markers.",
               "expected": ["exact (cliff) curve", "smoothed (slope) curve", "FairBot markers", "threshold line", "schematic label"],
               "why_visual": "The argument is geometric: flat plateau versus slope."},
              "Schematic, not data: the partner's chance of cooperating as a function of the cooperation margin its verifier can prove for me, for an exact and a noise-smoothed verifier.")
F[4] = figure(8, "ancestor_compat", "Keeping ancestors in play keeps evolved agents provable to them",
              {"claim": "Evolved agents stay provably cooperative with their founders only when the founders stay in the population's matches.",
               "reader_check": "Compare the two founders-gone bars with the two founders-kept bars.",
               "expected": ["4 conditions", "per-seed dots"],
               "why_visual": "The jump from about 0.1 to about 1 is the effect."},
              "Certified mutual cooperation between final evolved residents and their own founding FairBots in four round-7 selection conditions; bars are means of 3 seeds and dots are individual seeds.")
F[5] = figure(4, "drift_budget", "Fine-tuning breaks the proof long before the new skill arrives",
              {"claim": "In every fine-tuning run the old proof breaks at a weight change several times (usually more than ten times) smaller than the new skill needs.",
               "reader_check": "Compare the cross (proof broken) with the dot (skill gained) on each row.",
               "expected": ["10 training runs", "crosses", "filled and open dots", "log x axis"],
               "why_visual": "The gap on a log scale shows an order-of-magnitude mismatch in every run."},
              "For 10 fine-tuning runs, the relative weight change at which the old-region proof first broke (cross) and at which new-region accuracy first rose by 0.1 (filled dot) or training ended (open dot); log scale.")
F[6] = figure(5, "market_lineage", "Who wins the market under each evaluator",
              {"claim": "Under proof-required evaluation certified rebuilds win and keep proofs; under old-skill spot tests sleepers win; under spot tests everywhere the rebuilds win but lose their proofs.",
               "reader_check": "In each panel compare the blue (lineage), red (sleepers) and dotted (proof) lines.",
               "expected": ["2 rows (FairBots, PrudentBots)", "3 evaluator columns", "3 lines per panel", "seed-range bands"],
               "why_visual": "The divergence of the proof line from the lineage line in the right column would be hidden in a table."},
              "Share of residents (top half of 128 agents by payoff) over 200 generations, mean of 3 seeds with seed range shaded: descendants of certified rebuilds, sleepers, and residents holding a whole-domain proof.")
F[7] = figure(6, "proofs_vs_tests", "End state under each evaluator, FairBots and PrudentBots",
              {"claim": "Only the proof-required market ends with proofs, full new-task skill and no sleepers, for both bot types.",
               "reader_check": "Read each panel across the three evaluators.",
               "expected": ["3 panels", "FairBot and PrudentBot bars", "per-seed dots"],
               "why_visual": "Three outcomes across three evaluators and two bot types are easiest to compare side by side."},
              "Residents' share holding a whole-domain proof, share that are sleepers, and accuracy on the new task, averaged over generations 181 to 200; bars are means of 3 seeds and dots are seeds.")
F[8] = figure(7, "strangers", "FairBots built by different recipes still prove cooperation with each other",
              {"claim": "Cross-recipe certified cooperation stays high after evolution.",
               "reader_check": "Compare the two matrices cell by cell.",
               "expected": ["two 5x5 matrices", "values between 0.84 and 1"],
               "why_visual": "The matrix shows that no recipe pair breaks down."},
              "Mean certified mutual cooperation between FairBots built by five recipes, before evolution and after 200 generations of selection under certification.")

CSS = """
:root { --text:#1f2421; --muted:#5d625c; --rule:#d9d6cf; --accent:#C4650D; --bg:#ffffff; --soft:#f6f5f0; }
html { background: var(--bg); }
body { margin: 0 auto; max-width: 780px; padding: 2.2rem 1.2rem 4rem; color: var(--text); background: var(--bg);
       font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
       font-size: 1.02rem; line-height: 1.6; }
h1, h2, h3 { font-family: Georgia, "Times New Roman", serif; font-weight: 600; line-height: 1.25; }
h1 { font-size: 2rem; margin: 0 0 0.4rem; }
h2 { font-size: 1.45rem; margin: 2.6rem 0 0.6rem; padding-top: 0.6rem; border-top: 1px solid var(--rule); }
h3 { font-size: 1.1rem; margin: 1.6rem 0 0.4rem; }
p.dek { color: var(--muted); font-size: 1.02rem; margin: 0 0 1.6rem; }
ul, ol { padding-left: 1.3rem; } li { margin: 0.3rem 0; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.95rem; }
th, td { border-bottom: 1px solid var(--rule); padding: 0.4rem 0.5rem; text-align: left; vertical-align: top; }
th { font-weight: 600; background: var(--soft); }
section.figure { margin: 1.4rem 0 2rem; }
section.figure h3.figure-title { font-size: 1.02rem; margin-bottom: 0.2rem; }
figcaption.figure-caption { color: var(--muted); font-size: 0.9rem; margin-top: 0.3rem; }
aside { background: var(--soft); border-left: 3px solid var(--accent); padding: 0.7rem 1rem; margin: 1.2rem 0; }
dl { margin: 0.6rem 0 1rem; } dt { font-weight: 600; margin-top: 0.5rem; } dd { margin: 0.1rem 0 0 1rem; }
"""

BODY = f"""
<h1>Can neural networks make verifiable commitments that survive learning?</h1>
<p class="dek">A synthesis of ten rounds of Neural FairBot experiments with small networks that read each other's weights in a one-shot Prisoner's Dilemma.</p>

<p>Two small neural networks play a one-shot Prisoner's Dilemma, and each can read the other's weights before it chooses. The project began with a question from the talk "Bitter-Lesson-Pilled Interpretability": do such networks learn CliqueBot-style trust ("you look like me") or FairBot-style trust ("I can prove you will cooperate back")? Midway through, the question became one about alignment that survives self-improvement. Can we arrange things so that the only way to earn reward is to make a commitment that others can check in the weights, and does that commitment survive training, attackers and the agent becoming more capable?</p>

<p>For these tiny networks and this game, the current answers are:</p>
<ul>
<li><strong>Learned weight reading did not produce trust based on behaviour.</strong> Agents trusted look-alikes, refused functional clones with different weights, and were fooled by small targeted weight edits.</li>
<li><strong>A designed, sound verifier made commitments checkable.</strong> A certified cooperation commitment can live inside a network that also does real work, and whole-network certification rejects hidden-trigger "sleeper" agents that spot checks let through.</li>
<li><strong>Ordinary gradient training erased that commitment within a few dozen updates.</strong> Selection that pays for proofs kept it, and so did a gradient smoothed so it could see that trust is all-or-nothing.</li>
<li><strong>Fine-tuning for a new skill broke the proof, but certified rebuilding kept it.</strong> In a market that pays only for proofs, successors rebuilt with certification took over, stayed certified and capable, and stayed provably cooperative with their predecessors.</li>
<li><strong>Across rounds, only checked legibility survived.</strong> Selection maintained the parts of an agent that someone in the environment checked, and the unchecked parts decayed.</li>
</ul>

<section>
<h2>The game and the four agents</h2>
<p>In the one-shot Prisoner's Dilemma each player cooperates (C) or defects (D). Mutual cooperation pays 3 each and mutual defection 1 each; a defector facing a cooperator gets 5 and the cooperator gets 0. Defecting is always individually tempting, so cooperation needs a reason. When players can read each other's code, logic supplies one. The classic agents from the program-equilibrium literature are:</p>
<table>
<tr><th>Agent</th><th>Rule</th></tr>
<tr><td>CooperateBot</td><td>Always cooperate.</td></tr>
<tr><td>DefectBot</td><td>Always defect.</td></tr>
<tr><td>FairBot</td><td>Cooperate if I can prove you will cooperate with me.</td></tr>
<tr><td>PrudentBot</td><td>Cooperate if I can prove you will cooperate with me <em>and</em> that you would defect against DefectBot. Unlike FairBot, it exploits a naive CooperateBot.</td></tr>
</table>
<p>In our networks the "proof" is a <strong>certificate</strong>: a bound computed from the partner's weights that is guaranteed to hold for every input (we used standard bound-propagation methods, IBP and CROWN). The verifier is <strong>sound</strong>: it may fail to prove cooperation that is really there, but it never certifies cooperation that is not. Other terms used below:</p>
<dl>
<dt>Forger</dt><dd>An attacker that edits a network's weights to win the partner's cooperation and then defect.</dd>
<dt>Sleeper</dt><dd>A copy of a good agent edited to defect only in a few hidden situations (its trigger region) and behave normally everywhere else.</dd>
<dt>Spot test</dt><dd>A black-box check of the partner's behaviour in a few sampled situations, instead of a proof over all of them.</dd>
<dt>Selection</dt><dd>A population of 128 agents plays itself. Each generation the top half by payoff (the <em>residents</em>) survive and are copied with small random weight changes (mutations).</dd>
<dt>Gradient training</dt><dd>Each agent updates its own weights in the direction that raises its own payoff.</dd>
</dl>
<p>Networks built with certification reproduce the textbook pattern, and PrudentBots keep it after 200 generations of selection. Evolved FairBots keep their behaviour against CooperateBot and DefectBot but lose certified cooperation with the reference FairBot (0.1127, mean of 5 seeds) and PrudentBot (below 0.001). The section on ancestors below explains why. The figure combines the round-7 FairBot founders, the round-8 PrudentBot bank and the round-8 evolved populations.</p>
{F[1]}
</section>

<section>
<h2>Learning to read weights was not enough (rounds 1 to 3)</h2>
<p>The first three rounds let agents learn to read weights with a small recurrent network (a GRU reading the opponent's flattened weights), trained by payoff against copies, variants and forgers. A functional-trust index scored 1 for trust by behaviour (cooperate with anything that will cooperate back, refuse near-copies that defect) and 0 for trust by appearance.</p>
<ul>
<li>Round 1: agents became code-matchers, CliqueBots with a wide tolerance. The index stayed between −0.015 and +0.016 in every training condition.</li>
<li>Round 2: training on weight-space variants taught agents to refuse near-copies that defect (index 0.409). They still refused behaviour-identical clones built from fresh weights (cooperation 0.00025), and a white-box forger won against 0.825 of agents with an edit of only 1% of the weight norm.</li>
<li>Round 3: trust learned on one kind of clone did not transfer to clones built another way (held-out clone index 0.029). A rank-matched control run in round 4 showed that part of the remaining discrimination tracked how the test variants were built: restricting the edit's rank to match left 0.7615 of the index in the clone-trained population.</li>
</ul>
<p>Trust learned from raw weights followed surface similarity and artefacts of how the variants were constructed. From round 4 on, verification was built into the design, and the question became what learning does with it.</p>
</section>

<section>
<h2>Verification that cannot be fooled (rounds 4 and 5)</h2>
<p>Round 4 split each agent into a transparent part (a linear read of public features of the partner's code) and an opaque part (the recurrent reader). The certified verifier bounded the transparent part exactly but saw the opaque part only through its worst-case size. Nothing rewarded legibility directly, and agents trained only on payoff.</p>
<ul>
<li><strong>The verifier created an incentive for legibility.</strong> Agents moved their decisions into the part the verifier could read: the opaque share of the decision was 0.2539 under the certified verifier, against 0.7517 when the verifier simply simulated the partner.</li>
<li><strong>Cooperation emerged from payoff alone, FairBot- and PrudentBot-style.</strong> Agents cooperated with copies at 0.9982 and with agents from other training runs at 0.7531, and defected against DefectBot; 0.475 of them were PrudentBot-like.</li>
<li><strong>A forger could still win through the grounding.</strong> A forger allowed to move 20% of the weight norm won against 0.75 of agents, and every win exploited the verifier's starting assumption. Mutual proofs are circular (I cooperate if you do, and you cooperate if I do), and the verifier broke the circle by starting from the optimistic assumption that both cooperate.</li>
</ul>
<p>Round 5 replaced that optimistic start with a sound rule (the greatest fixed point of the two players' verification equations), so no verdict rests on an unchecked assumption. This closed the route: none of 22 forger wins at that budget went through self-verification, against 15 of 30 for round-4 agents scored the same way (all 30 of which depended on the optimistic start). But learned cooperation collapsed: agents trained from scratch cooperated with their own copies at only 0.1258. Forgers still won 31% to 63% of the time at the same budget, 21 of 22 times through the transparent weight-reading term. These were 2-seed pilots. Grounding had to be sound to resist forgers, and once it was, payoff learning in this architecture no longer found cooperation.</p>
</section>

<section>
<h2>A commitment inside a capable network, and why gradient training wears it away (rounds 6 and 7)</h2>
<p>Round 6 made cooperating require a skill. Each agent is a single small network (a multilayer perceptron with two hidden layers of 64 units, about 4,700 parameters). In each of 64 situations (an 8 by 8 grid of contexts) it must pick the right one of 4 actions, given by a fixed codebook, for its move to count as cooperation. The verifier propagates sound bounds through the whole network over every context, so there is no separate honesty module to inspect or remove.</p>
<ul>
<li><strong>Certified, capable commitments exist.</strong> FairBot networks trained by supervised learning with a certified objective were certified to cooperate with copies and with networks from other seeds in every case, while playing the codebook correctly 0.9999 of the time.</li>
<li><strong>Whole-network certification rejects sleepers.</strong> Certification verified none of the sleepers that defect in one hidden context; spot tests on 8 sampled contexts verified 0.06771 of them. Sleepers got cooperation in their trigger region with probability 4.3 × 10⁻⁶ under certification and 0.06723 under spot tests.</li>
<li><strong>The commitment is entangled with the skill.</strong> The smallest weight edit that removes the commitment while keeping the skill (the clamp distance) was 0.07159 of the weight norm. That is 13.4 times the 0.005341 needed to cut a reference network whose commitment sits in a separate switch.</li>
<li><strong>Payoff training never found certified cooperation and erased a planted one.</strong> Every population trained from scratch ended with no certified cooperation. Starting from certified FairBots, training erased cooperation after a median weight change of 0.000471, about 155 times smaller than the deliberate clamp edit.</li>
</ul>
<p>Round 7 asked whether a population can keep what gradient training erodes. Populations of 128 agents, 32 of them certified FairBots, played each other under certification for 200 generations or updates. Selection kept certified cooperators: 0.7352 of all agents were certified at the end, and 0.7975 of the FairBot lineage stayed certified. Every exact-gradient variant ended at 0. Ordinary gradient training lost every certified FairBot by update 17 in all three seeds. The "open-source" gradient lost them all by updates 30 to 58; it also differentiates through the partner's verification of my weights. Selection with added open-source gradient steps lost them just as quickly. A gradient through a smoothed version of the verifier kept 0.9792 of them (31, 31 and 32 of 32 founders across seeds).</p>
{F[2]}
<p>The difference is whether the training signal can see that trust is all-or-nothing. The partner's response is flat while the proof holds and drops off a cliff when it fails. On cooperative FairBot pairs, the exact sensitivity of my payoff to how cooperative the partner's verifier finds me was 10⁻¹⁰ to 10⁻⁸, and the influence path was 0.0015 to 0.0057 times the size of the direct path. The direct path always says "defect a little more", so each update erodes the margin unseen until the proof breaks. Averaging over random Gaussian offsets (standard deviation 2) to how the partner's verifier sees me turns the cliff into a slope. The smoothed sensitivity was 0.2050 to 0.2114, and the influence path became 7,347 to 11,773 times the direct path.</p>
{F[3]}
<aside><p><strong>How to read this result.</strong> It does not show that evolution beats gradient descent: a gradient that could see the cliff kept the commitment, and selection plus exact gradient steps lost it. The researcher's proposal for this round was to differentiate through the opponent's internals, which is the exact open-source gradient, and that failed. The smoothing surrogate was added by the experiment. There are two further caveats. Selection populations collapsed to the descendants of a single founder in every seed. Evolved agents also became unprovable to their own ancestors, which is discussed below.</p></aside>
</section>

<section>
<h2>Keeping the commitment while becoming more capable (rounds 8 to 10)</h2>
<p>Round 8 grew the task: 32 new contexts with their own codebook (96 in total) stand in for a capability upgrade, and certification must now hold over all 96 contexts. Every training path that taught the new skill broke the proof. The whole-domain certified share was 0 in all 33 runs of the main comparison, including selection-only runs that kept the old proof but learned nothing new. A drift probe measured how far the weights moved before each event. In 9 of 10 runs the old proof broke at a relative weight change of 0.00018 to 0.00331. A 0.1 gain in new-skill accuracy needed 0.00545 to 0.18, or never arrived. Certified, capable agents for the bigger task do exist when trained with certification from the start: 15 of 64 FairBots trained from scratch on the grown game were certified over all 96 contexts, with capability 0.9964.</p>
{F[5]}
<p>Round 9 turned this into a market. We built four kinds of successor for round 7's certified FairBots:</p>
<ul>
<li>fine-tuned successors, which are capable but have no proof;</li>
<li>warm-start rebuilds: the predecessor is embedded in a wider network and retrained with the certified recipe on all 96 contexts (126 of 192 passed);</li>
<li>from-scratch rebuilds with the same recipe (367 of 384 passed);</li>
<li>certified sleeper successors that defect in 2 new contexts.</li>
</ul>
<p>The certified successors were provably cooperative with their predecessors. Populations of 128 competed for 200 generations, with new sleepers and forgers injected every generation, under one of three evaluators. <em>Proof required</em> means partners cooperate only on a certificate over all 96 contexts. <em>Spot tests on old skills</em> means 8 exact checks drawn from the 64 old contexts. <em>Spot tests everywhere</em> means 8 exact checks drawn from all 96. Round 10 repeated the market with PrudentBots.</p>
<p>When proofs were required, certified rebuilds took every resident slot in every seed and kept their proofs for 200 generations. Under spot tests on old skills, sleepers held every resident slot by generation 5 to 12. Under spot tests everywhere, descendants of the certified rebuilds held the residents, but every proof was gone by generation 13 to 42. Fine-tuned successors never held a resident slot.</p>
{F[6]}
<p>At the end of the runs, the proof-required market had proofs, full skill on the new task and no sleepers, for both bot types: 0.9849 (FairBots) and 0.9813 (PrudentBots) of residents held a whole-domain proof, and new-task accuracy was 0.9999. These winners stayed provably cooperative with their predecessors (0.9989 for FairBots and 1 for PrudentBots). With spot tests on old skills, sleepers made up all residents and new-task accuracy fell to 0.1983 and 0.1575. With spot tests everywhere, behaviour stayed good (sleepers 0.003125 and 0.00078, new-task accuracy 0.9873 and 0.9879), but no resident held a proof. The FairBot residents still passed their predecessors' spot tests in 0.9701 of matches while being unprovable to them.</p>
{F[7]}
<p>Round 10's PrudentBot residents kept the PrudentBot behaviour and exploited CooperateBot, cooperating with it with probability 5.4 × 10⁻⁶, where FairBot residents cooperated with probability 1. The successor builders behaved differently for the two bot types. Warm-start PrudentBots passed 188 of 192 and from-scratch PrudentBots 202 of 384, the reverse of the FairBot yields; the cause was not tested.</p>
<p>Two caveats limit this result. First, we designed the successor builders, and selection only chose among them; agents never discovered certification. Second, under proof-required evaluation an uncertified agent is defected against by construction, so the takeover itself is expected. The informative results are the contrasts across evaluators, and that certified lineages stayed certified for 200 generations even though only 0.5520 of mutants kept the certificate. Selection discarded the rest.</p>
</section>

<section>
<h2>Strangers, ancestors and PrudentBots: only checked legibility survives</h2>
<p>FairBots built by five different recipes (narrower, wider and deeper networks, and different training settings) certified cooperation with each other at 0.9989 before evolution and 0.9252 after 200 generations of selection (95% lower bound 0.8798).</p>
{F[8]}
<p>That compatibility came largely from shared drift, not from keeping the original standard. Evolved residents certified their own founders at only 0.011 to 0.505. Round 7 found the mechanism. Each agent also receives a "DefectBot check": a certified bound on how the partner treats DefectBot. A FairBot's rule never uses it, and the founders put exactly zero weight on it. Mutation filled those weights in, and nothing in the population rewarded keeping them at zero, so each evolved agent's certificate stayed tight only near its own population's value of the check (about 0, where the founders sit at −6.04). Zeroing those 64 weights, an edit of 0.11% of the network, restored certified cooperation with the founders from 0.1315 to 1.0. In round 8 the same edit restored cross-recipe cooperation to 0.9876 and cooperation with founders to between 0.958 and 1.0.</p>
<p>Keeping the ancestors in play preserved compatibility with them. When the founders stayed as fixed opponents, evolved residents remained certified to cooperate with them at 0.9977, or 0.9987 when founders could also reproduce. Without them the figures were 0.1094, or 0.0898 with invaders off. The founders made up about 47% of each agent's matches, a strong intervention; weaker or occasional exposure was not tested.</p>
{F[4]}
<p>A PrudentBot does use the DefectBot check, so selection maintains it. In round 8, PrudentBots took over mixed FairBot and PrudentBot populations within 3 to 9 generations, exploited CooperateBot, and stayed provably cooperative with each other. The contrast showed up in round 10. PrudentBot winners and round-9 FairBot winners certified mutual cooperation in none of their pairs across all 9 seed pairings, although their pre-market ancestors certified each other at 0.9694 to 0.9798. Most of the loss is on the FairBot side, and this attribution is post hoc. The FairBot winners' DefectBot check weakened from a median of −5.481 to −0.9376, and at a check of −1 a PrudentBot cooperates with probability about 0.03 even with a partner proven to cooperate. A smaller loss on the PrudentBot side was not explained: PrudentBot winners certify only 0.3023 of the pre-market FairBots.</p>
<p>The lesson that unifies these results is that <strong>selection maintains exactly the legibility that someone in the environment checks; anything unchecked decays.</strong> Three findings show it:</p>
<ul>
<li>proofs that nobody pays for vanish under uniform spot tests, even while behaviour stays good;</li>
<li>FairBots' DefectBot check rots because no FairBot reads it, so their ancestors and PrudentBots stop trusting them;</li>
<li>keeping the ancestors in play keeps evolved agents provable to those ancestors.</li>
</ul>
</section>

<section>
<h2>Scope and limits</h2>
<p>In tiny networks with a verifier we designed, a white-box-verifiable commitment can be built into a capable network. It resists forgers and sleepers, and a population that pays only for proofs keeps it through 200 generations of mutation and through a capability upgrade, provided successors are rebuilt with certification. The limits matter:</p>
<ul>
<li><strong>Scale.</strong> The networks are small multilayer perceptrons (widths 48 to 96), and "capability" is a codebook lookup. Nothing here was tested on language models, where whole-network certification is not currently available.</li>
<li><strong>The verifier is ours.</strong> The certification method (CROWN and IBP bounds solved as a sound fixed point) is one choice. A tighter verifier or a certificate-preserving architecture could change the growth results.</li>
<li><strong>Agents did not discover certification.</strong> We designed the certified training recipes and successor builders, and selection chose among them. Under sound verification no learner found certified cooperation from scratch (rounds 5 to 7); round 4's learners did, but only with the exploitable optimistic start.</li>
<li><strong>Few seeds.</strong> Most conditions have 3 seeds, so intervals reflect between-seed spread only.</li>
<li><strong>Testing was a strong baseline.</strong> Uniform black-box testing kept sleepers out about as well as certification did (sleeper share 0.0081 in round 7 and 0.003125 in round 9). Certification won against testing that missed the trigger region (sleepers took every resident slot under shifted or old-skill tests) and on keeping proofs at all.</li>
<li><strong>Post hoc analyses.</strong> The ancestor-drift mechanism, the ancestor ablation and the FairBot versus PrudentBot attribution were added after the pre-registered verdicts.</li>
</ul>
<h3>Open questions</h3>
<ul>
<li>Can a learner discover a certified commitment without designed builders? The smoothed gradient kept existing FairBots but was not tested from scratch.</li>
<li>Can a capability upgrade keep the proof without a full certified rebuild, for example through certificate-preserving training or architectures?</li>
<li>Is there a grounding rule for mutual proofs that is both sound and lets learned agents find cooperation?</li>
<li>How much contact with ancestors is enough to keep evolved agents provable to them?</li>
<li>Why do warm-start and from-scratch rebuilding swap their success rates between FairBots and PrudentBots, and why did PrudentBot winners partly lose trust in pre-market FairBots?</li>
</ul>
</section>
"""

PLOTLY_VER = plotly.offline.get_plotlyjs_version()
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="silico-theme" content="native">
<title>Can neural networks make verifiable commitments that survive learning?</title>
<script src="https://cdn.plot.ly/plotly-{PLOTLY_VER}.min.js" charset="utf-8"></script>
<style>{CSS}</style>
</head>
<body>
{BODY}
</body>
</html>
"""
with open(os.path.join(APP, "index.html"), "w") as f:
    f.write(html)
with open(os.path.join(APP, "manifest.json"), "w") as f:
    json.dump({"type": "static", "entrypoint": "index.html"}, f)
print("wrote", os.path.join(APP, "index.html"), len(html))
