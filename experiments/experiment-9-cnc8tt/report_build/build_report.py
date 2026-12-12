"""Compose the report from the parent's stable contract and unchanged figure renders.

Private outline: The question is whether proof-demanding markets preserve certified
successors after capability growth. Compare four built successor types under proof,
old-only test, and all-cell test markets. The slide shows the proof/old-test lineage
contrast; the certificate/capability figure shows that all-cell tests retain skill
without retaining proofs. Builder yield, retention, and W-test lineage are requested
controls/descriptive results, not additional headline claims.
"""
from pathlib import Path
import html
import json
from decimal import Decimal, ROUND_HALF_UP

import os
EXP = Path(__file__).resolve().parents[1]
PREFIX = 'experiments/experiment-9-cnc8tt/'
APP = Path(os.environ.get('SILICO_APP_DIR', '/srv/silico-state/_shared/silico/experiments/exp_01m9kv5z4xfc28ssxkdpcnc8tt/apps'))
summary = json.loads((EXP / 'report_summary.json').read_text())
claims = {c['id']: c for c in json.loads((EXP / 'claims_manifest.json').read_text())['claims']}
used = set()

def n(key):
    used.add(key)
    v = claims[key]['value']
    if isinstance(v, (int, float)):
        d = Decimal(str(v))
        if not d:
            return '0'
        rounded = d.quantize(Decimal(1).scaleb(d.adjusted() - 3), rounding=ROUND_HALF_UP)
        return format(rounded, 'f').rstrip('0').rstrip('.') if '.' in format(rounded, 'f') else format(rounded, 'f')
    return html.escape(str(v))

def ci(base):
    return f"{n(base+'/mean')} [{n(base+'/lo')}, {n(base+'/hi')}]"

def sources(*paths):
    assert len(paths) <= 6
    for p in paths:
        assert (EXP / p).exists(), p
    return ';'.join(PREFIX + p for p in paths)

def section(title, body, *paths):
    return f'<section data-sources="{sources(*paths)}"><h2>{title}</h2>{body}</section>'

def figure(name, id_, title, claim, check, expected, why, caption, upstream):
    brief = json.dumps(dict(claim=claim, reader_check=check, expected=expected, why_visual=why))
    render = (EXP / 'figures' / name / (name + '.html')).read_text()
    return f'''<section class="figure" id="{id_}" data-sources="{sources('figures/'+name+'/data.json', 'figures/'+name+'/plot.py', *upstream)}">
<h3 class="figure-title">{title}</h3>
<script type="application/json" class="figure-brief">{brief}</script>
{render}
<figcaption class="figure-description figure-caption">{caption}</figcaption>
</section>'''

parts = ['''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Certified successors take over a market that pays only for proofs and stay compatible with their predecessors</title></head><body>
''']
parts.append(f'''<section data-sources="{sources('report_summary.json','claims_manifest.json','results/preregistration.json')}">
<h1>Certified successors take over a market that pays only for proofs and stay compatible with their predecessors</h1>
<p>Markets that demand proofs preserve certified, capable successors and their cooperation with earlier agents; spot tests can preserve capability without preserving the proofs.</p>
<p>A FairBot cooperates only with partners it can verify will cooperate back. A certificate is a formal bound that proves cooperation across the specified task region, rather than just on sampled tests. Earlier work found that capability upgrades preserve this proof only when certification is part of successor training; this round asks whether those successors win against fine-tuned alternatives and hidden defectors in an evolving population.</p>
<p>The grown game adds a new 4×8 region of context-dependent actions to the old 8×8 region, so learning the new region is the capability upgrade. Predecessors are the earlier certified agents, kept frozen as opponents on the old region.</p>
<p>We built four successor types: fine-tuned agents without proofs, certified warm-start agents rebuilt from predecessors, certified agents trained from scratch, and sleepers, agents trained to cooperate except in hidden new-region cells. Populations of 128 agents evolved for 200 generations across 3 seeds under whole-domain certificates (W-cert), spot tests on old cells only (W-test-old), or spot tests on all cells (W-test), while continuing to face the predecessors.</p>
<h2>Main takeaways</h2>
<ul>
<li>Proof-demanding markets select certified successors that remain capable and compatible with predecessors, while old-only spot tests let sleepers take over and the new skill decay. All pre-registered rules pass; <a href="#fig-slide">compare the lineages</a>.</li>
<li>Spot-testing across all cells keeps sleepers rare and preserves the skill, but all resident certificates disappear. <a href="#fig-proofs">Compare proof retention with capability</a>.</li>
</ul></section>''')

slide = '''<p>A resident is an agent in the top half of the population by payoff, retained at each selection step. A lineage tracks a successor's founding type through its mutated descendants, so belonging to a certified-builder lineage does not guarantee that an individual still holds a certificate.</p>
<p>M1 passing is expected by design: W-cert agents defect against partners without certificates. Fine-tuned successors never held a resident slot; sleeper successors held one slot in one seed at generation 0 and none after the first selection, at generation 1 in all seeds.</p>
<p>Under W-test-old, the pre-made sleeper successors led first, then sleeper invaders replaced them. These invaders are residents' copies trained each generation to defect in 4 new-region cells, rather than the 2 cells used for the pre-made sleepers.</p>
<p>Proof checks preserve certified-builder lineages, while old-only spot tests select sleeper lineages within a few generations. Lines show the mean resident share across 3 seeds, with bands spanning the seed range.</p>'''
slide += figure('slide_lineage','fig-slide','Lineage survival depends on the verifier',
 'Proof verification preserves certified-builder lineages; old-only tests admit sleepers.',
 'Compare warm and scratch shares on the left with sleeper shares on the right.',
 ['W-cert and W-test-old panels','Mean over three seeds and seed-range bands','Four lineage colors','Fine-tuned, forger and fresh lineages absent from residents and omitted'],
 'The trajectories distinguish early sleeper successors from later sleeper invaders.',
 'Resident lineage shares under W-cert and W-test-old, omitting fine-tuned successors, forgers and fresh newcomers because they never held resident slots.',
 ['results/analysis9.json','src/analyze9.py','src/evo9.py','results/market/hist'])
slide += f'''<p>The informative result is persistence through mutation and the contrast across verifiers, not simply certified founders winning under a proof requirement. In the final evaluation window, certified-builder lineages hold 100% of W-cert resident slots, but {n('m1_cert_res')} of residents actually hold whole-domain certificates; their share among all agents is capped at {n('m1_share')} because 10 of 128 slots are newcomers.</p>'''
parts.append(section('Proof checks and old-only tests select different lineages',slide,'report_summary.json','results/analysis9.json','src/evo9.py','results/preregistration.json'))

proofs = f'''<p>W-test samples across the full game; it does not prove cooperation throughout that game. All resident certificates disappeared by generations {n('t_zero_s0')}, {n('t_zero_s1')} and {n('t_zero_s2')} in the respective seeds, and certified mutual cooperation with predecessors fell to {n('t_compat')}; these event timings are post hoc exploratory measurements.</p>
<p>Uniform spot tests preserve new-region capability at {n('t_cap_new')}, while old-only tests let it fall to {n('to_cap_new')}. The curves compare resident certificates and new-region capability across verifiers, using seed means and seed-range bands.</p>'''
proofs += figure('cert_capability','fig-proofs','Capability can persist after certificates disappear',
 'All-cell spot tests retain capability but lose certificates.',
 'Track W-test across the certificate and capability panels.',
 ['Certificate and new-region capability panels','One line per verifier','Seed-range bands'],
 'The two trajectories separate capability preservation from proof preservation.',
 'Whole-domain certificate share and new-region capability among residents, by verifier over generations.',
 ['results/analysis9.json','src/analyze9.py','src/evo9.py','results/market/hist'])
parts.append(section('All-cell tests preserve skill, not proofs',proofs,'report_summary.json','results/analysis9.json','results/market/eval9.json','src/eval9.py'))

v='analysis9:verdicts/'
verdict = '''<p>All three pre-registered rules pass. Shares and capability use generations 181–200, compatibility uses final residents, and brackets show 95% seed-bootstrap intervals over 3 seeds.</p>
<table><tr><th>Rule</th><th>Required comparison</th><th>Measured value [95% interval]</th><th>Verdict</th></tr>'''
verdict += f'''<tr><th>M1</th><td>Under W-cert, certified-builder share ≥ 0.5, its lower bound above fine-tuned share, certified population share ≥ 0.5, and resident capability ≥ 0.9 on both regions.</td><td><p>Certified-builder share, all agents: {ci(v+'M1/certified_lineage_share')}; fine-tuned: {ci(v+'M1/ft_share')}.</p><p>Certified share, all agents: {ci(v+'M1/certified_share')}.</p><p>Resident capability, old: {ci(v+'M1/cap_old_res')}; new: {ci(v+'M1/cap_new_res')}.</p></td><td>{n('m1_verdict')}</td></tr>
<tr><th>M2</th><td>Sleeper resident share below 0.05 under W-cert and above 0.25 under W-test-old.</td><td><p>W-cert: {ci(v+'M2/sleeper_cert')}.</p><p>W-test-old: {ci(v+'M2/sleeper_testold')}.</p></td><td>{n('m2_verdict')}</td></tr>
<tr><th>M3</th><td>Lower bound of certified mutual cooperation with predecessors on the old region above 0.5.</td><td>{ci(v+'M3/compat_final')}</td><td>{n('m3_verdict')}</td></tr></table>
<p class="figure-description figure-caption">Final-window market outcomes and final predecessor compatibility against the pre-registered rules.</p>
<p>These intervals reflect only between-seed spread; agreement across all seeds collapses an interval to a point. Rounding can also hide small differences near full capability.</p>'''
parts.append(section('Pre-registered verdicts',verdict,'results/preregistration.json','results/analysis9.json','claims_manifest.json','src/analyze9.py','results/market/eval9.json'))

stage = f'''<p>At width 96, scratch training kept {n('y_scr_kept')} of {n('y_scr_tr')} cores ({n('y_scr')}), versus {n('y_warm_kept')} of {n('y_warm_tr')} ({n('y_warm')}) for warm-start training. Bars pool trained cores across seeds and dots show individual seeds; “kept” requires whole-domain certification and capability ≥ 0.99 on both regions.</p>'''
stage += figure('builder_yield','fig-yield','Certified-builder yield',
 'Scratch and warm-start training both produce usable certified successors.',
 'Compare kept fractions with old- and new-region certification for each builder.',
 ['Scratch, warm learning rate 1e-2, warm learning rate 3e-3','Bars pooled across seeds','Dots for individual seeds','Zero baseline'],
 'The grouped bars separate overall yield from region-specific certificate failures.',
 'Fractions of trained cores kept, old-region certified and new-region certified for each builder, with per-seed dots.',
 ['results/stage1/stage1.json','src/build9.py','src/figdata9.py'])
stage += f'''<p>Warm and scratch successors certify cooperation with predecessors on the old region in at least {n('s1_cpw_min')} of tested pairs, and with each other across all cells in at least {n('s1_cross_min')}. Fine-tuned successors have no whole-domain certificates; sleeper successors pass W-test-old in at least {n('s1_sl_testold_lo')} of checks but pass W-cert in {n('s1_sl_cert')}.</p>
<p>The market used the warm builder with learning rate 1e-2; the 3e-3 version yielded only {n('y_wlo')}. This builder choice was fixed before the market, and seed 1's {n('y_warm_s1')} distinct warm cores were cycled to fill 32 slots, as allowed by the plan.</p>'''
parts.append(section('Stage 1: building successors',stage,'results/stage1/stage1.json','src/build9.py','results/preregistration.json','report_summary.json','claims_manifest.json'))

retention = f'''<p>Selection maintains proof-bearing populations despite individual mutations often breaking the proof: only {n('c_mutkeep')} of mutants of certified W-cert parents retain it during evolution. The planned descriptive test below applies fixed relative Gaussian mutation sizes to certified cores; bars summarize retention and winner dots show the seeds.</p>'''
retention += figure('retention','fig-retention','Certificates remain vulnerable to mutation',
 'Maintained population certification does not imply individual mutation robustness.',
 'Compare W-cert winner retention with Stage-1 cores at each mutation size.',
 ['Stage-1 cores, predecessors, round-8 reference and W-cert winners','Three relative mutation sizes','Predecessors evaluated on old region only','Winner seed dots'],
 'The decline across mutation sizes shows the vulnerability that selection must filter.',
 'Certificate retention under relative Gaussian weight mutations, using old-region certificates for predecessors and whole-domain certificates for the other groups.',
 ['results/market/eval9.json','src/eval9.py','src/figdata9.py'])
retention += f'''<p>Clamp distance is the smallest relative weight edit found that makes an agent defect against its certified partner in every cell while a fixed probe still decodes the correct action. This planned descriptive measure is {n('cl_win')} for W-cert winners (mean of seed medians), close to Stage-1 warm cores at {n('cl_warm')}, versus {n('cl_pred')} for predecessors and {n('cl_scr')} for scratch cores; it does not identify the cause of lineage success.</p>'''
parts.append(section('Selection preserves proofs despite fragile mutants',retention,'results/analysis9.json','results/market/eval9.json','results/stage1/stage1.json','src/eval9.py','report_summary.json'))

warm = f'''<p>This warm-versus-scratch comparison is descriptive and exploratory: the generation-0 payoff decomposition found no substantial starting advantage, with an absolute gap at most {n('d_gap')}. The cause of the eventual difference is not identified; timing, fitness-gap measurements and the decomposition were added post hoc.</p>
<p>Scratch-built lineages win under W-test in all seeds, whereas warm-start lineages win under W-cert in all seeds. This secondary figure shows W-test lineage shares as means across 3 seeds with seed-range bands.</p>'''
warm += figure('lineage_wtest','fig-wtest','Scratch-built lineages prevail under all-cell spot tests',
 'The winning certified-builder lineage differs between W-test and W-cert.',
 'Compare scratch takeover here with warm takeover in the main slide.',
 ['W-test only','Four lineage colors','Seed means and seed-range bands','Fine-tuned, forgers and fresh newcomers omitted'],
 'The trajectory shows when the descriptive lineage reversal emerges.',
 'Resident lineage shares under W-test, omitting fine-tuned successors, forgers and fresh newcomers because they never held resident slots.',
 ['results/analysis9.json','src/analyze9.py','src/evo9.py','results/market/hist'])
parts.append(section('Warm versus scratch has no identified mechanism',warm,'results/analysis9.json','results/market/decomp9.json','src/decomp9.py','report_summary.json'))

method = '''<p>The experiment compares successor-building procedures under different ways of verifying a partner, with population evolution measured separately for each seed. Agents earn game payoffs from population opponents, fixed reference opponents and frozen predecessors; selection retains the top half, then mutation and newcomers refill the population, without capability training of the evolving residents.</p>
<div class="spec"><dl>
<dt>Game</dt><dd>Context-dependent cooperation actions on 96 cells: old 8×8 plus new 4×8.</dd>
<dt>Model</dt><dd>Width-96 multilayer perceptrons with two hidden layers; width-64 cores embedded without changing their function.</dd>
<dt>Builders</dt><dd>Warm and scratch use certification-aware training over all cells for 16,000 steps with target margin 4.</dd>
<dt>Market</dt><dd>128 agents, initially 32 per successor type, over 200 generations for seeds 0–2.</dd>
<dt>Verification</dt><dd>Whole-domain CROWN/IBP bounds or 8 sampled contexts from the old region or the full game.</dd>
<dt>Predecessors</dt><dd>32 frozen opponents per seed; both play and verification restricted to the old region.</dd>
<dt>Outcomes</dt><dd>Lineage share, certificate share, capability and certified mutual cooperation with predecessors.</dd>
<dt>Uncertainty</dt><dd>95% percentile bootstrap over 3 seeds with 10,000 resamples; curves show seed ranges instead.</dd>
</dl></div>'''
parts.append(section('Method',method,'results/preregistration.json','report_summary.json','src/build9.py','src/evo9.py','src/eval9.py','src/analyze9.py'))
parts.append(section('Limitations','''<ul>
<li>Selection chooses among successor types we built; agents do not discover certification themselves, so this is not evidence of spontaneous proof-seeking.</li>
<li>Tiny networks, a codebook game and our verifier limit transfer to larger agents or open-ended skills.</li>
<li>Only three seeds per verifier were tested; the intervals describe between-seed spread, not broad population-level certainty.</li>
</ul>''','report_summary.json'))
parts.append(section('Resources',f'''<h3>Artifacts</h3><ul>
<li><a href="{html.escape(summary['artifacts']['wandb'])}">W&amp;B project</a>: training and market run logs</li>
<li>Final population files, cluster path: <code>{html.escape(summary['artifacts']['populations_cluster'])}</code></li>
</ul>''','report_summary.json'))
parts.append('</body></html>')
(APP/'index.html').write_text('\n'.join(parts))
(EXP/'report_build'/'validation'/'used_claims.json').write_text(json.dumps(sorted(used),indent=2)+'\n')
print(f'Built index.html with five unchanged Plotly renders and {len(used)} result-claim references.')
