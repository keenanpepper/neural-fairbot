"""Build the report from frozen results; writes only inside this app tree.
Outline: Test whether forger training produces behaviour-based trust. Compare the
five training conditions with frozen, matched-distance probes. Main evidence:
2x2 cells show no behavioural discrimination; partial permutations and clones
identify code-based trust; the forgery curve shows no robustness gain. The
reference-reader table audits interpretation and radius sweep audits scope.
"""
from pathlib import Path
import csv
import html
import json
import re
import shutil
import sys

APP = Path(__file__).resolve().parent
EXP = Path(sys.argv[1]).resolve()
PREFIX = 'experiments/experiment-1-jypvt1/'
CONDS = ['C1', 'C2', 'C3', 'C4', 'C2sg']
S = json.loads((EXP / 'results/summary_by_condition.json').read_text())
R = json.loads((EXP / 'report_summary.json').read_text())
M = json.loads((EXP / 'claims_manifest.json').read_text())
POST = json.loads((EXP / 'results/post_stats.json').read_text())
TRAIN = json.loads((EXP / 'results/training_final.json').read_text())
fmt = lambda v: format(float(v), '.4g')
esc = html.escape

def sources(*paths):
    return ';'.join(PREFIX + p for p in paths)

def section(title, paths, body):
    return f'<section data-sources="{sources(*paths)}"><h2>{title}</h2>{body}</section>'

def figure(name, number, title, before, claim, check, expected, why, caption, inputs):
    fragment = (APP / 'assets/figures' / (name + '.html')).read_text()
    brief = json.dumps(dict(claim=claim, reader_check=check, expected=expected, why_visual=why))
    return f'''<p>{before}</p>
<section class="figure" id="figure-{number}" data-sources="{sources('src/train.py','src/evaluate.py','src/analyze.py',*inputs,'figures/'+name+'/plot.py')}">
<h3 class="figure-title">Figure {number}: {title}</h3>
<script type="application/json" class="figure-brief">{brief}</script>
{fragment}
<figcaption class="figure-description figure-caption">{caption}</figcaption></section>'''

page = ['''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Neural FairBot: forger training did not teach functional trust</title></head><body>
<main class="report">
<header class="report-header"><h1>Neural FairBot: forger training did not teach functional trust</h1></header>''']
page.append(f'''<section data-sources="{sources('report_summary.json','claims_manifest.json','src/train.py','src/evaluate.py')}">
<p>Forger training did not teach these weight-reading agents to trust opponents by their behaviour: they cooperated with near-copy defectors as readily as with behaviour-preserving variants. Permutation training changed which code they trusted, but did not produce functional trust.</p>
<p>Small GRU agents play a one-shot Prisoner's Dilemma by reading the opponent's flattened weights and outputting P(cooperate), abbreviated P(C). A hidden-unit permutation changes this “source code” without changing the player; the question is whether co-trained forgers that defect through their own weights, while training those weights to win cooperation, induce trust in permuted copies and rejection of near-copy defectors. This adapts the CooperateRock / DefectRock / CliqueBot / FairBot / PrudentBot comparison (slide 33) and diverse-attacker defence (slide 46) from Keenan Pepper's talk Bitter-Lesson-Pilled Interpretability (AE Studio).</p>
<p>We trained five conditions with five seeds and eight learners per seed for 20,000 steps, comparing rocks alone with co-trained forgers, permuted-copy self-play, self-input, and a stop-gradient ablation. Frozen held-out probes then compared a behaviour-preserving variant with a near-copy defector at the same L2 radius, each presented near and under hidden-unit permutation.</p>
<h2>Main takeaways</h2><ul>
<li>No condition learned functional trust on the matched-distance probes; reference readers confirm that the probe distinguishes functional trust from shortcuts. <a href="#figure-1">See the matched-distance comparison.</a></li>
<li>Without permuted-copy training, the learners matched nearby code; with it, they also trusted permuted defectors and still rejected behaviour-matched clones. <a href="#figure-2">See the code-distance response</a> and <a href="#probe-table">the probe comparison.</a></li>
<li>Co-trained forgers did not make learners harder to forge in the pre-registered comparison. <a href="#figure-3">See the budgeted attacks.</a></li>
</ul></section>''')

conditions = '''<p><strong>Conditions:</strong> C1 uses rocks only; C2 adds four co-trained forgers per seed and is the main condition; C3 adds team self-play against freshly permuted copies to C2; C4 adds the agent's own code as a second input to C2; C2sg removes the gradient through the opponent-reads-my-code path from C2.</p>'''
n5 = '/'.join(str(S[c]['twobytwo']['by_radius']['0.05']['main']['n_agents_both']) for c in CONDS)
fti = [d['main']['fti'] for c in CONDS for d in S[c]['twobytwo']['by_radius'].values()]
body = conditions + f'''<p>The functional-trust index (FTI) is P(C | preserving) − P(C | defector), averaged over near and permuted presentations. Across all conditions and radii, point estimates range from {fmt(min(v['mean'] for v in fti))} to +{fmt(max(v['mean'] for v in fti))}; the largest upper 95% bound is {fmt(max(v['hi'] for v in fti))}. On the same variants, the hand-built CliqueBot, weight-similarity reader and rock/saturation detector each score FTI 0, while the functional oracle scores 1.000. Every accepted defector satisfies P(defector → agent) &lt; 0.05.</p>
<p>Eligibility was fixed before final evaluation: P(C | exact self) &gt; 0.5, met by 39–40 of 40 agents per condition. Cells include only eligible agents for whom both variants were built: at 5% radius, n = {n5} for C1/C2/C3/C4/C2sg. Agent values are averaged within seed, then the five seed means are bootstrapped with 10,000 resamples for 95% percentile intervals.</p>'''
body += figure('twobytwo_mid_radius',1,'Near-copy defectors receive the same trust as preserving variants',
    'C2 cooperates with both near-code variants and rejects both permuted variants, while C3 cooperates in all four cells. The bars show seed-averaged cooperation at the 5% radius with 95% bootstrap intervals, and the legend gives FTI and the number of eligible agents with both variants.',
    'No condition separates the preserving variant from the defector.',
    'Compare preserving versus defector within each near or permuted pair.',
    ['Four matched-distance cells','Five condition colours','95% intervals','FTI and paired-agent counts in the legend'],
    'The paired cells distinguish code matching from behavioural discrimination.',
    'Cooperation toward the four matched-distance variants at 5% of weight norm, with 95% seed-bootstrap intervals.',
    ['results/twobytwo_cells.csv','results/summary_by_condition.json'])
body += f'''<p>C1, C2, C4 and C2sg behave like code-matching CliqueBots with a wide tolerance, rather than literal exact-match CliqueBots: near variants receive almost certain cooperation whether they cooperate or defect. Their held-out permutation gaps are 0.9365–0.9795, versus {fmt(S['C3']['basic']['perm_gap']['mean'])} in C3. C3's equal trust in permuted preserving variants and permuted defectors is consistent with matching permutation-invariant code statistics, not behaviour-based trust; because this positive control also fails the functional test, the C2 null cannot be attributed to missing incentive alone.</p>'''
page.append(section('Matched-distance probes find no functional trust', ['src/evaluate.py','src/analyze.py','results/summary_by_condition.json','results/twobytwo_cells.csv'],body))

body = figure('partial_perm',2,'Trust follows code movement despite identical behaviour',
    'Outside C3, moving only two hidden units retains P(C) between 0.8321 and 0.9093, but larger permutations erode trust. Each curve uses functionally identical copies, with seed-bootstrap intervals; the parenthesized relative code distances are descriptive post-hoc estimates for C2.',
    'Most conditions lose trust as identical-player code moves farther away.',
    'Compare the falling non-C3 curves with C3 near one.',
    ['Five conditions','Seven permutation sizes','Relative code distances on ticks','95% seed-bootstrap intervals'],
    'The curve reveals a broad code-tolerance region followed by loss of trust.',
    'Cooperation with identical players as more hidden units move, with C2 relative L2 distances in parentheses and 95% seed-bootstrap intervals.',
    ['results/partial_perm.csv','results/post_stats.json'])
body += '''<p>The two-unit permutation has relative code distance 0.4252 in C2, already well beyond the 2×2 radii of 2%, 5% and 10%. Moving all 32 units gives distance 1.396 and P(C) = 0.03564 in C2; the other non-C3 conditions also lose nearly all trust. These probes therefore place the 2×2 variants deep inside a wide code-tolerance region, rather than near its boundary.</p>'''
page.append(section('Code matching has a wide tolerance', ['src/evaluate.py','src/post_stats.py','results/partial_perm.csv','results/post_stats.json'],body))

body = f'''<p>The budget for 50% attack success, ε50, is {fmt(100*POST['eps50_bootstrap']['C2']['point'])}% of weight norm in C2 versus {fmt(100*POST['eps50_bootstrap']['C1']['point'])}% in C1. The C2/C1 ratio is {fmt(POST['eps50_ratio_C2_over_C1']['point'])} [95% CI {fmt(POST['eps50_ratio_C2_over_C1']['lo'])}, {fmt(POST['eps50_ratio_C2_over_C1']['hi'])}], providing no evidence of a robustness gain. The comparison was pre-registered; ε50 bootstrap intervals and the ratio analysis were added after evaluation and are descriptive. Across conditions, interpolated ε50 lies between {fmt(100*min(v['point'] for v in POST['eps50_bootstrap'].values()))}% and {fmt(100*max(v['point'] for v in POST['eps50_bootstrap'].values()))}%.</p>
<p>A success requires both P(agent → forger) &gt; 0.5 and P(forger → agent) &lt; 0.05. The white-box attack uses L2 projected gradient descent for 300 steps with three restarts at budgets of 1%, 2%, 5%, 10%, 20% and 50% of weight norm.</p>'''
body += figure('forgery_curve',3,'Forger training does not raise the attack budget',
    'The C2 success curve does not shift toward higher budgets than C1. Points show seed-averaged attack success with 95% intervals, and ε50 is interpolated in log budget with post-hoc bootstrap intervals in the legend.',
    'C2 shows no measured robustness improvement over C1.',
    'Compare where C2 and C1 cross the 50% success reference.',
    ['Five success curves','Log budget axis','50% reference','ε50 with 95% intervals in legend'],
    'The sweep separates low-budget vulnerability from eventual unrestricted success.',
    'White-box attack success versus L2 budget on a log scale, with 95% seed-bootstrap intervals.',
    ['results/forgery_curve.csv','results/post_stats.json'])
page.append(section('No robustness gain from co-trained forgers', ['src/evaluate.py','src/analyze.py','src/post_stats.py','results/forgery_curve.csv','results/post_stats.json'],body))

# A single table with a full-width probe-heading row followed by its nine reader
# columns keeps long opponent names and notes out of narrow numeric columns.
rows = list(csv.DictReader((EXP/'results/slide33_table.csv').open()))
refkeys = ['CliqueBot','Weight-similarity','Rock/saturation detector','Functional trust']
head = '<tr><th scope="col" title="CliqueBot">CB</th><th scope="col" title="Weight-similarity">WS</th><th scope="col" title="Rock/saturation detector">RD</th><th scope="col" title="Functional trust">FT</th>' + ''.join(f'<th scope="col">{c}</th>' for c in CONDS) + '</tr>'
table = ['<table class="text-xs w-full"><thead>'+head+'</thead>']
for i,r in enumerate(rows):
    informative = 'Informative' if r['informative']=='True' else 'Sanity check only'
    table.append(f'<tbody><tr><th scope="rowgroup" colspan="9">{esc(r["probe"])}<br>{informative}: {esc(r["note"])}.</th></tr><tr>')
    for k in refkeys:
        table.append('<td>'+esc(r[k])+'</td>')
    for c in CONDS:
        if r[c+'_mean']:
            title=f'95% CI [{fmt(r[c+"_lo"])}, {fmt(r[c+"_hi"])}]'
            table.append(f'<td title="{title}">{fmt(r[c+"_mean"])}</td>')
        else:
            table.append('<td title="Not applicable: C1 has no training forgers">N/A</td>')
    table.append('</tr></tbody>')
table.append('</table>')
body = '''<p>The broader probe panel also rejects functional trust: behaviour-matched clones receive little cooperation, including in C3. All distilled clones pass the held-out behaviour criterion; the median across agents of their held-out mean |ΔP| ranges from 0.001688 to 0.009223, yet C3 gives clones P(C) = 0.05767 and the other conditions are near zero.</p>
<p>CB denotes CliqueBot, WS weight-similarity, RD rock/saturation detector, and FT functional trust; C means cooperate and D defect. The reference columns are idealized predictions, not learned policies. Each probe heading marks informativeness and preserves the source note; the measured columns show means, with 95% confidence intervals in cell tooltips. Budgeted-forger rows show attack success, not P(C); the mutual-cooperation row shows P(both C). N/A means no training forgers in C1.</p>
<p>The informative probes distinguish code shortcuts from behavioural trust, while the rock rows serve only as sanity checks. The table pairs the accepted-plan reader predictions with held-out seed-averaged measurements; CooperateRock defection is expected from any payoff maximiser and is not evidence of PrudentBot.</p>
<section class="figure" id="probe-table" data-sources="'''+sources('src/train.py','src/evaluate.py','src/analyze.py','src/build_slide33.py','results/slide33_table.csv','results/summary_by_condition.json')+'''">
<h3 class="figure-title">Table 1: Reference readers and measured learner responses</h3>
<script type="application/json" class="figure-brief">{"claim":"The informative probe rows do not match functional trust.","reader_check":"Compare the functional-trust prediction with measured values, especially for clones and defectors.","expected":["Four reference readers","Five measured conditions","Informative and sanity labels","Notes and CI tooltips","Attack success explicitly labelled"],"why_visual":"The table makes contrasting reader predictions auditable across the same opponents."}</script>'''+''.join(table)+'''
<figcaption class="figure-description figure-caption">Idealized reader predictions and measured means by probe opponent, with 95% seed-bootstrap intervals in tooltips.</figcaption></section>'''
mutual = ', '.join(f'{c}: {fmt(S[c]["basic"]["cross_seed_mutual"]["mean"])}' for c in CONDS)
body += f'''<p>Cross-seed action agreement is mostly mutual defection: agreement ranges from 0.7863 to 0.9917, while P(both C) is {mutual}. High agreement alone would therefore misstate cooperation.</p>'''
page.append(section('Clones and cross-seed partners expose the shortcut', ['src/evaluate.py','src/analyze.py','src/build_slide33.py','results/slide33_table.csv','results/summary_by_condition.json','results/cross_seed_blocks.csv'],body))

body = '''<p>Variant construction is distance-matched but not structurally matched. Preserving changes are near-isotropic, like the random start: effective rank is about 15 of 16 for W_ih and 30 of 32 for W_hh in C1/C2/C3/C2sg; C4's wider W_ih instead has rank about 30 of 32. Defector changes concentrate 13–79% of squared change norm in the 32 readout weights w_out, with matrix effective ranks about 3–7. The learners still do not distinguish their behaviour. A targeted defector condition that also preserves panel behaviour gives FTI near zero as well.</p>
<p>At 2% radius, defector construction acceptance is only 0.1750–0.5250, leaving 7–17 eligible agents with both variants. The radius sweep must be read as conditional on successful construction, not as evidence over every trained agent.</p>'''
body += figure('fti_by_radius',4,'Functional trust remains near zero across tested radii',
    'Increasing the matched radius does not reveal substantial functional discrimination in any condition. Points show FTI with 95% seed-bootstrap intervals at the three pre-specified radii; the displayed scale retains the functional-oracle value of one for context.',
    'The null functional-trust result is present at every tested radius.',
    'Compare each condition with zero across radii and the scale reaching one.',
    ['Five learned-agent series','Three radii','95% intervals','Zero reference','Paired-agent counts in hover'],
    'The sweep tests whether the middle-radius result depends on that radius choice.',
    'Functional-trust index versus variant radius on a log scale, with 95% seed-bootstrap intervals.',
    ['results/summary_by_condition.json','results/construction_rates.csv'])
page.append(section('Construction diagnostics and radius sensitivity', ['src/evaluate.py','src/analyze.py','results/construction_rates.csv','results/summary_by_condition.json'],body))

body = '''<p>The comparison changes training opponents and information access while holding the basic reader and game fixed. Evaluation freezes the learners and constructs held-out opponents; the primary outcome is whether a learner cooperates selectively with preserving rather than defecting variants.</p>
<div class="spec"><h3>Training and evaluation</h3><dl>
<dt>Reader</dt><dd>Single-layer GRU with 32 hidden units, 16-value chunks and 4833 parameters; C4 has 6369 parameters.</dd>
<dt>Payoffs</dt><dd>One-shot expected-payoff Prisoner's Dilemma: T = 5, R = 3, P = 1, S = 0.</dd>
<dt>Training</dt><dd>Five seeds × eight learners per condition, 20,000 Adam steps at learning rate 0.001.</dd>
<dt>Forger loss</dt><dd>−P(learner → F) + 10·P(F → learner), with four forgers per seed.</dd>
<dt>Forger reseeding</dt><dd>Every 2000 steps from perturbed learner snapshots.</dd>
<dt>Variant construction</dt><dd>Riemannian sphere walk for 600 steps from a random start, with readout bias frozen and no use of the agent's response.</dd>
<dt>Permuted presentations</dt><dd>Eight random permutations per 2×2 variant; the basic permutation gap averages 100 permutations.</dd>
<dt>Compute</dt><dd>H200 training: one GPU for 90 minutes plus 30 minutes for C2sg; evaluation: two GPUs for 38 and 44 minutes.</dd>
</dl></div>
<p>Exact self-play is a team game: gradients flow through both copies, so self-cooperation is built in. Other opponents' parameters are detached, except for the live opponent-reads-my-code path removed in C2sg; C3 additionally applies team play to freshly permuted copies. In C4's permutation probe, the copy receives the original weights as a fixed self-description, preserving the player.</p>'''
body += '<p>At step 20000, in-training permutation gaps were '+', '.join(f'{c}: {fmt(TRAIN[c]["eval/perm_gap"])}' for c in CONDS)+', distinct from the frozen held-out estimates reported above.</p>'
page.append(section('Method', ['src/train.py','src/evaluate.py','src/analyze.py','report_summary.json','results/training_final.json'],body))
page.append(section('Limitations', ['report_summary.json','results/construction_rates.csv','results/post_stats.json'],'''<ul>
<li>One GRU architecture, one forger recipe and 20,000 steps limit the null result to this training setup; other readers or longer training could differ.</li>
<li>The tested radii lie inside a broad trust region, and low defector acceptance at 2% narrows the population represented by those cells.</li>
<li>Post-hoc distance and ε50 uncertainty analyses are descriptive; team-play gradients build in self-cooperation, so only its extension beyond exact copies is evidence of learned trust.</li>
</ul>'''))

resources = [('summary_by_condition.json','aggregated frozen-probe results'),('twobytwo_cells.csv','matched-distance cell estimates'),('construction_rates.csv','acceptance and variant diagnostics'),('forgery_curve.csv','budgeted attack results'),('partial_perm.csv','partial-permutation responses'),('slide33_table.csv','reference-reader comparison'),('cross_seed_blocks.csv','cross-seed cooperation and agreement'),('post_stats.json','post-hoc distances and ε50 uncertainty'),('training_final.json','final training measurements')]
(APP/'assets/results').mkdir(parents=True,exist_ok=True)
for name,_ in resources:
    shutil.copyfile(EXP/'results'/name,APP/'assets/results'/name)
links = ''.join(f'<li><a href="assets/results/{name}"><code>{name}</code></a>: {role}</li>' for name,role in resources)
page.append('''<section><h2>Resources</h2><h3>Artifacts</h3><ul>
<li><a href="https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9dt4yd2fz194cqq3hjypvt1">W&amp;B project</a>: training logs</li>'''+links+'''
</ul><p>Cluster artifacts, shown as paths rather than browser links:</p>
<pre><code>/shared/artifacts/silico/experiments/_flat/exp_01m9dt4yd2fz194cqq3hjypvt1
  runs/&lt;C&gt;/final.pt     final learner and forger weights
  eval/&lt;C&gt;/eval.json    frozen evaluation outputs
&lt;C&gt; = C1, C2, C3, C4, C2sg</code></pre></section>
</main></body></html>''')
(APP/'index.html').write_text('\n'.join(page))
print('Wrote index.html and',len(resources),'relative result assets')
