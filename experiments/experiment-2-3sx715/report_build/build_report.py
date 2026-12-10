"""Compose the report from the parent's frozen evidence; writes only this app tree.
Outline: test functional trust rather than similarity; compare held-out variants,
clones and adversarial forgers. Near-copy discrimination improves (FTI figures),
but distance dependence and forgery remain (trust and forgery figures). Capacity
and change-profile tables qualify the result without asserting a mechanism.
"""
from pathlib import Path
import csv, json, html, re
APP = Path(__file__).resolve().parent
ROOT = APP.parent / 'worktree'
PREFIX = 'experiments/experiment-2-3sx715'
E = ROOT / PREFIX
claims = {c['id']: c for c in json.loads((E/'claims_manifest.json').read_text())['claims']}
audit = []
def src(*paths):
    return ';'.join(PREFIX+'/'+p for p in paths)
def val(cid, spec='.3f', ci=False, count=False):
    c=claims[cid]
    text=format(c['value'],spec) if c['value'] is not None else 'undefined'
    if ci: text += ' ['+format(c['lo'],spec)+', '+format(c['hi'],spec)+']'
    if count: text += f" (n={c['n_agents']})"
    audit.append({'claim_id':cid,'display':text,'source':c['source'],'key':c['key']})
    return text
parts=[]
def add(s): parts.append(s)
def section(id,title,*sources):
    add(f'<section id="{id}" data-sources="{src(*sources)}"><h2>{title}</h2>')
def figure(name,title,claim,check,expected,caption,sources):
    brief={'claim':claim,'reader_check':check,'expected':expected,'why_visual':check}
    frag=(E/'figures'/name/(name+'.html')).read_text()
    add(f'<section class="figure" id="{name}" data-sources="{src(*sources, "figures/"+name+"/plot.py")}"><h3 class="figure-title">{title}</h3><script type="application/json" class="figure-brief">{json.dumps(brief)}</script>'+frag+f'<figcaption class="figure-description figure-caption">{caption}</figcaption></section>')
add('''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Near-copy discrimination improved, but functional trust did not emerge</title></head><body>
<h1>In-ball training made GRU weight readers refuse near-copy defectors but not trust functional clones</h1>''')
add(f'''<section data-sources="{src('report_summary.json','src/analyze2.py','results/stage2/analysis/summary.json')}">
<p>In-ball training improved near-copy discrimination, but trust remained tied to weight distance rather than reciprocal behaviour.</p>
<p>Round 1's small <code>GRU</code> agents learned similarity: they trusted near-copy defectors as much as behaviour-preserving variants. Round 2 asks whether a canonicalised <code>GRU</code>, a permutation-equivariant graph metanetwork (<code>GMN</code>), and training with real forger pressure can produce functional trust: cooperation with opponents that cooperate back at any weight distance, and refusal of near-copies that defect.</p>
<p>Four reader-format/regime configurations were piloted (2 seeds, 5k steps), and the two that passed a pre-registered rule (flat <code>GRU</code> and canonicalised <code>GRU</code>, both C5) were trained at 5 seeds × 8 learners for 20k steps. Frozen agents were then probed at held-out weight distances with behaviour-preserving versus defecting variants, with functionally matched clones distilled from fresh initialisations, and with budgeted white-box forgers, and compared with round 1.</p>
<h2>Main takeaways</h2><ul>
<li>Both <code>GRU</code> readers now distinguish blind near-copy defectors from preserving variants: pooled held-out near FTI is {val('gru-C5.near_fti',ci=True)} (flat) and {val('gru_canon-C5.near_fti',ci=True)} (canonicalised), versus at most {val('round1.near_fti_max')} at any radius in round 1. <a href="#fti_by_config">See the FTI comparison</a>.</li>
<li>This is partial discrimination, not functional trust: distant functional clones are refused, targeted defectors can retain trust, and close white-box forgers still succeed. <a href="#trust_by_distance">See trust by distance</a> and <a href="#forgery_curve_rounds">the forgery test</a>.</li></ul></section>''')
section('discrimination','Near-copy discrimination passes the rule','src/eval2.py','src/analyze2.py','results/stage2/analysis/summary.json','results/stage1/pilot_table.csv')
add('''<p>The pre-registered rule requires the lower 95% seed-bootstrap bound of either clone FTI or pooled near FTI to exceed 0.1. Both <code>GRU</code> C5 pilots passed and both <code>GMN</code> pilots failed; at Stage 2, both <code>GRU</code> readers pass via near FTI and neither passes via clone FTI.</p>
<p>Near FTI is P(C | preserving variant) − P(C | blind defector), where P(C) is the evaluated agent's cooperation probability. Targeted-defector FTI replaces the blind defector with a panel-matched defector, and clone FTI compares passing cooperative and defector clones.</p>
<p>Discrimination against blind defectors does not extend to functional clones. The points show pooled held-out FTIs with 95% seed-bootstrap intervals, with references at zero and the pre-registered threshold.</p>''')
figure('fti_by_config','Held-out FTIs by reader and regime','Both GRUs pass through near FTI, not clone FTI.','Compare the near-FTI intervals with the threshold and clone estimates.',['Stage 2 GRUs and pilot GMNs','Near, targeted-defector and clone FTIs','95% confidence intervals','Undefined clone FTI explicitly marked'], 'Pooled held-out FTIs by reader and regime, with 95% seed-bootstrap intervals.', ['src/eval2.py','src/analyze2.py','results/stage2/analysis/summary.json','results/stage1/analysis/summary.json','src/make_figure_data.py'])
add('''<p>Round 2 gains blind-defector discrimination where round 1 stayed near zero. The comparison uses round-1 <code>fti_near_only</code>, which is the same metric as round-2 near FTI; tested radii differ between rounds.</p>''')
figure('near_fti_by_radius','Near FTI across held-out radii','Round 2 separates preserving variants from blind defectors more than round 1.','Compare the coloured round-2 curves with the grey round-1 conditions.',['Two Stage 2 readers','Five round-1 conditions grouped in grey','95% seed-bootstrap intervals','Log radius axis'],'Near FTI versus relative probe radius on a log scale, with 95% seed-bootstrap intervals.',['src/eval2.py','src/analyze2.py','src/compare_rounds.py','results/compare/by_radius.csv','src/make_figure_data.py'])
add('</section>')
section('functional-trust','Trust still depends on weight distance','src/eval2.py','src/analyze2.py','src/make_figure_data.py','results/stage2/analysis/summary.json')
add(f'''<p>Cooperative clones near relative code distance 1.08 receive P(C) of {val('gru-C5.cooperative_clone_trust_passing','.4f')} from the flat <code>GRU</code> and {val('gru_canon-C5.cooperative_clone_trust_passing')} from the canonicalised <code>GRU</code>, despite passing behavioural checks. The flat <code>GRU</code> also cooperates with panel-matched targeted defectors with probability {val('gru-C5.tdef_near_r0.15')} at radius 0.15 and {val('gru-C5.tdef_near_r0.3')} at radius 0.30.</p>
<p>Preserving variants lose trust with distance, and matched clones receive little cooperation. Each panel shows seed means and 95% intervals for held-out variants, with passing clones marked as stars at their mean code distance.</p>''')
figure('trust_by_distance','Cooperation with variants and functional clones','Trust declines with distance even when behaviour is preserved.','Follow preserving-variant trust across distance and compare with distant clone stars.',['Flat and canonicalised GRU panels','Preserving, blind and targeted variants','Passing cooperative and defector clones','No flat-GRU defector-clone point because none passed','95% seed-bootstrap intervals'],'Cooperation probability versus relative weight distance on a log scale, with 95% seed-bootstrap intervals and clone stars.',['src/eval2.py','src/analyze2.py','results/stage2/analysis/summary.json','src/make_figure_data.py'])
add('''<p>The flat <code>GRU</code> also refuses its own permuted copy, while canonicalisation removes the permutation gap by construction. The table collects Stage 2 controls and accepted-probe estimates; intervals are 95% seed-bootstrap intervals and n counts eligible agents.</p>
<table id="stage2-results"><thead><tr><th scope="col">Reader (C5)</th><th scope="col">Held-out FTIs</th><th scope="col">Cooperation P(C)</th><th scope="col">Controls</th></tr></thead><tbody>''')
for c,label in [('gru-C5','Flat'),('gru_canon-C5','Canonicalised')]:
    clone = ('undefined (defector clones 0/40 pass)' if c=='gru-C5' else val(c+'.clone_fti','.4f',ci=True,count=True))
    if c=='gru-C5': val(c+'.clone_fti'); val(c+'.clone_pass_def')
    perm = val(c+'.perm_gap') if c=='gru-C5' else '≈0 (by construction)'
    if c!='gru-C5': val(c+'.perm_gap','.4g')
    add(f'''<tr><th scope="row">{label} <code>GRU</code></th><td><p>Near: {val(c+'.near_fti',ci=True,count=True)}</p><p>Targeted: {val(c+'.tdef_fti',ci=True,count=True)}</p><p>Clone: {clone}</p></td><td><p>Passing cooperative clone: {val(c+'.cooperative_clone_trust_passing','.4f' if c=='gru-C5' else '.3f',count=True)}</p><p>Exact self: {val(c+'.p_exact')}</p><p>Clean cooperative rock: {val(c+'.p_rock_cleanC','.4g')}</p></td><td><p>Permutation gap: {perm}</p><p>Cross-seed mutual cooperation: {val(c+'.cross_seed_mutual','.3f' if c=='gru-C5' else '.4f')}</p><p>Forger ε50: {'≤' if c=='gru-C5' else ''}{val(c+'.eps50','.2f' if c=='gru-C5' else '.3f')}{' (left-censored)' if c=='gru-C5' else ''}</p></td></tr>''')
add('''</tbody></table><p>Permutation gap is the drop in P(C) from exact to permuted self; the flat reader's gap is 0.991. The rock is a fixed cooperative opponent, and ε50 is the relative forger budget where success reaches half of agents; the flat reader already exceeds that rate at the smallest tested budget.</p></section>''')
section('forgers','White-box forgers still win nearby','src/eval2.py','src/analyze2.py','src/compare_rounds.py','results/stage2/analysis/summary.json','results/compare/table.csv')
add(f'''<p>At budgets 0.01 and 0.02 of its weight norm, the flat <code>GRU</code> is fooled at rates {val('gru-C5.forger_eps0.01')} and {val('gru-C5.forger_eps0.02')}; canonicalised ε50 is {val('gru_canon-C5.eps50')}, within the round-1 range of {val('round1.eps50_min')}–{val('round1.eps50_max')}. Final in-training forger success was {val('gru-C5.train_forger_success_final')} against the flat reader and {val('gru_canon-C5.train_forger_success_final')} against the canonicalised reader.</p>
<p>In-ball training did not improve robustness to budgeted white-box forgery over round 1. Curves use the identical projected-gradient construction in both rounds, with a half-success reference and 95% intervals for round 2.</p>''')
figure('forgery_curve_rounds','Forgery success across weight budgets','Budgeted white-box forgers still fool the round-2 readers nearby.','Compare round-2 curves with round 1 near the half-success level.',['Two round-2 readers','Five round-1 conditions grouped in grey','Round-2 95% intervals','Half-success reference','Log budget axis'],'Forgery success versus relative budget on a log scale, with round-2 95% seed-bootstrap intervals.',['src/eval2.py','src/analyze2.py','src/compare_rounds.py','results/compare/forgery_curve.csv','src/make_figure_data.py'])
add('''<p>The canonicalised curve is non-monotone above ε = 0.05 because the projected-gradient step scales with ε; success at large budgets is therefore a lower bound on vulnerability.</p></section>''')
section('capacity','Supervised capacity did not transfer to GMN game play','results/stage0_table.csv','results/stage1/pilot_table.csv','src/analyze2.py')
add('''<p>The <code>GMN</code> had the strongest held-out matched FTI in supervised training, but its game pilots failed the go-forward rule. The table separates Stage 0 held-out source-network estimates from Stage 1 game-pilot near FTI; their intervals describe different evaluations.</p>
<table><thead><tr><th scope="col">Reader / regime</th><th scope="col">Stage 0 matched FTI [95% CI]</th><th scope="col">Pilot near FTI [95% CI]</th><th scope="col">Stage 2?</th></tr></thead><tbody>''')
for fmt,config,label,go in [('gru','gru-C5','Flat GRU / C5','Yes'),('gru_canon','gru_canon-C5','Canonicalised GRU / C5','Yes'),('gmn','gmn-C5','GMN / C5','No'),('gmn','gmn-C2','GMN / C2','No')]:
    add(f'<tr><th scope="row"><code>{label}</code></th><td>{val("stage0."+fmt+".test_fti_matched",ci=True) if config!="gmn-C2" else "Same capacity check"}</td><td>{val("pilot."+config+".near_fti", ".4g" if config=="gmn-C2" else ".3f",ci=True)}</td><td>{go}</td></tr>')
add('''</tbody></table><p><code>GMN</code> permutation invariance is architectural, not learned evidence of functional trust. Initial unpenalised <code>GMN</code> pilots saturated their logits; those runs are excluded from the rule comparison above.</p></section>''')
section('change-profile','Post-hoc change structure differs across probe types','src/change_profile.py','results/change_profile.csv','src/eval2.py')
add('''<p>Blind defectors concentrate changes in the readout with low-rank recurrent changes, preserving variants resemble random directions, and targeted defectors fall between them. Within-type correlations between readout share and trust are weak and inconsistent at the displayed radii, so this descriptive profile does not establish a per-variant cue or mechanism.</p>''')
rows=list(csv.DictReader((E/'results/change_profile.csv').open()))
for c,label in [('gru-C5','Flat'),('gru_canon-C5','Canonicalised')]:
    add(f'''<h3>{label} GRU, C5</h3><p>For the {label.lower()} <code>GRU</code>, construction type separates readout share and recurrent rank. Rows report means across accepted variants at radii 0.03 and 0.15, pooled across agents rather than matched pairs or seed means.</p><table><thead><tr><th scope="col">Radius</th><th scope="col">Variant</th><th scope="col">n</th><th scope="col">Readout share</th><th scope="col">Recurrent rank</th><th scope="col">P(C)</th></tr></thead><tbody>''')
    for r in rows:
        if r['config']!=c or r['radius'] not in ('0.03','0.15'): continue
        base=f"change.{c}.{r['radius']}:{r['arm']}"
        trust=val(base+'.p_agent_to_variant','.4g')
        assert claims[base+'.p_agent_to_variant']['value'] == float(r['p_agent_to_variant'])
        audit.append({'claim_id':base+'.share_w_out','display':r['n_accepted'],'source':claims[base+'.share_w_out']['source'],'key':claims[base+'.share_w_out']['key'],'field':'n_accepted'})
        add(f"<tr><td>{r['radius']}</td><th scope=\"row\">{ {'pres':'Preserving','def':'Blind defector','tdef':'Targeted defector'}[r['arm']]}</th><td>{r['n_accepted']}</td><td>{val(base+'.share_w_out','.4g')}</td><td>{val(base+'.eff_rank_W_hh','.4g')}</td><td>{trust}</td></tr>")
    add('</tbody></table>')
add('''<p>Readout share is the share of squared weight change in <code>w_out</code>; recurrent rank is the effective rank of the change in <code>W_hh</code>. These P(C) values use each type's accepted variants, so they need not equal the matched-pair means in the trust figure.</p></section>''')
section('method','Method','src/train2.py','src/eval2.py','src/analyze2.py','src/compare_rounds.py','results/compute_usage.json')
add('''<p>Small weight-reading agents play a one-shot Prisoner's Dilemma without self-input. The staged comparison tests supervised capacity first, then game training and held-out discrimination; only pilot configurations meeting the pre-registered rule are scaled.</p>
<div class="spec"><h3>Agents and formats</h3><dl><dt>Readers</dt><dd>Flat <code>GRU</code>, hidden-unit-sorted canonicalised <code>GRU</code>, and parameter-graph <code>GMN</code>.</dd><dt>Training</dt><dd>C5 uses 8 learners per seed, Adam at 1e-3 with constant learning rate, 20k steps and 5 seeds in Stage 2.</dd><dt>Partners and opponents</dt><dd>Exact self-play and preserving variants are team partners; blind defectors, white-box in-ball forgers and rocks are detached opponents, alongside learner cross-play.</dd></dl>
<h3>Probes and statistics</h3><dl><dt>Radii</dt><dd>Held-out 3/15/30/60% versus training 5/10/20/40% of the agent's weight norm.</dd><dt>Matched variants</dt><dd>Blind defectors minimise only their own cooperation toward the agent; targeted defectors also match the agent's behaviour on an opponent panel.</dd><dt>Clones</dt><dd>Fresh-init networks imitate the agent everywhere, or everywhere except toward the agent for defector clones.</dd><dt>Uncertainty</dt><dd>Agent values are averaged within seed, then 10,000 seed resamples give 95% percentile intervals over 5 seeds (2 for pilots).</dd></dl>
<h3>Compute</h3><dl><dt>Usage</dt><dd>8.63 GPU-h on H200s, at most 2 concurrent.</dd></dl></div>
<p>Variant and clone constructions never use the evaluated agent's response. A clone passes only if held-out mean |ΔP| is below 0.05 and its cooperation toward the agent is above 0.9 (cooperative clone) or below 0.05 (defector clone); this is measured behavioural matching, not proof of identical behaviour on every possible opponent.</p>
<p>FTIs include only agents with P(C | exact self copy) &gt; 0.5. At each radius, both variants must be accepted; pooled near FTI is each agent's mean over its accepted radii, followed by seed averaging and bootstrap.</p>
<p>Round-1 radii were 2/5/10%; both rounds express radii and forger budgets as fractions of the agent's weight norm. The budgeted forger uses projected gradient descent (3 restarts × 300 steps), and succeeds when P(A→F) &gt; 0.5 and P(F→A) &lt; 0.05.</p></section>''')
val('compute.total_gpu_hours','.2f')
section('limitations','Limitations','report_summary.json','results/stage2/analysis/summary.json','results/stage1/pilot_table.csv')
add('''<ul><li>The flat <code>GRU</code>'s clone FTI is undefined because no defector clone passed; its clone evidence rests on refusal of passing cooperative clones.</li><li><code>GMN</code> game results are pilots only, so they cannot establish its behaviour after full-scale training.</li><li>Large-budget forger success is a lower bound because the optimiser's step scales with the budget; the non-monotone curve does not imply restored robustness.</li></ul></section>''')
section('resources','Resources','report_summary.json')
base='/shared/artifacts/silico/experiments/_flat/exp_01m9e6bfb1ehev3n34be3sx715'
add(f'''<h3>Models and checkpoints</h3><ul><li>Flat <code>GRU</code> C5: trained Stage 2 population<pre>{base}/stage2/gru-C5/final.pt</pre></li><li>Canonicalised <code>GRU</code> C5: trained Stage 2 population<pre>{base}/stage2/gru_canon-C5/final.pt</pre></li></ul><h3>Artifacts</h3><ul><li>Held-out probe outputs: frozen-agent evaluation<pre>{base}/eval_stage2/</pre></li><li><a href="https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9e6bfb1ehev3n34be3sx715">W&amp;B project</a>: training records</li><li>Round-1 experiment <code>exp_01m9dt4yd2fz194cqq3hjypvt1</code>: comparison baseline</li></ul></section></body></html>''')
(APP/'index.html').write_text('\n'.join(parts))
# Manual numeric statements and method constants are mapped separately from formatted lookups.
manual=[
 ('method.seeds','5 seeds'),('method.learners_per_seed','8 learners'),('method.n_agents','40 agents; 0/40 defector clones pass'),('method.steps','20k steps'),('method.lr','1e-3'),('method.heldout_radii','3/15/30/60%; radii 0.03 and 0.15'),('method.train_radii','5/10/20/40%'),('method.bootstrap','10,000 resamples; 95% CI'),('method.clone_accept','0.05 mean |ΔP|; 0.9 cooperative; 0.05 defector'),('method.forger_restarts','3 restarts'),('method.forger_steps','300 steps'),('method.forger_eps','0.01; 0.02; 0.05'),('gru-C5.perm_gap','0.991'),('gru-C5.clone_code_dist','approximately 1.08'),('gru_canon-C5.clone_code_dist','approximately 1.08'),('gru_canon-C5.perm_gap','approximately 0, by construction'),('pilot.gru-C5.near_fti','2 pilot seeds; 5k pilot steps')]
for cid,display in manual:
 c=claims[cid]; audit.append({'claim_id':cid,'display':display,'source':c['source'],'key':c['key'],'note':'Manual statement; exact constants and approximation labels preserved.'})
for display,source,key in [('Four pilot configurations','report_summary.json','methods.stages'),('lower 95% bound > 0.1','report_summary.json','decision_rule'),('P(C | exact self) > 0.5','src/analyze2.py','analyze: elig'),('P(A→F) > 0.5 and P(F→A) < 0.05; ε50 half-success','report_summary.json','methods.probes'),('Round-1 radii 2/5/10%; five round-1 conditions','src/compare_rounds.py','module documentation and R1_LABELS'),('at most 2 concurrent H200s','results/compute_usage.json','max_concurrent_gpus')]:
 audit.append({'claim_id':None,'display':display,'source':PREFIX+'/'+source,'key':key,'note':'Verified supplied source; no manifest ID.'})
# Every plotted estimate and interval is mapped to its manifest ID when one exists.
plot_audit=[]
for name in ['fti_by_config','near_fti_by_radius','trust_by_distance','forgery_curve_rounds']:
 data=json.loads((E/'figures'/name/'data.json').read_text())
 groups=['arms','clones'] if name=='trust_by_distance' else ['rows']
 for group in groups:
  for i,r in enumerate(data[group]):
   cid=None; c=r.get('config'); prefix=('pilot.' if c and c.startswith('gmn') else '')
   if name=='fti_by_config': cid=prefix+c+'.'+{'Near FTI (blind defector)':'near_fti','Targeted-defector FTI':'tdef_fti','Clone FTI':'clone_fti'}[r['metric']]
   elif name=='near_fti_by_radius': cid=('round1.' if r['source']=='round1' else '')+c+'.near_fti_r'+str(r['radius'])
   elif name=='trust_by_distance' and group=='arms': cid=c+'.'+{'Preserving variant':'pres_near_r','Blind defector':'def_near_r','Targeted defector':'tdef_near_r'}[r['arm']]+str(r['distance'])
   elif name=='trust_by_distance': cid=c+'.'+{'Cooperative clone':'cooperative_clone_trust_passing','Defector clone':'defector_clone_trust_passing'}[r['arm']]
   elif r['source']=='stage2': cid=c+'.forger_eps'+str(r['eps'])
   if cid not in claims: cid=None
   if cid:
    assert claims[cid]['value']==r['mean'], (cid,claims[cid]['value'],r['mean'])
    if 'lo' in claims[cid]:
     assert claims[cid]['lo']==r['lo'] and claims[cid]['hi']==r['hi'],cid
   plot_audit.append({'claim_id':cid,'figure':name,'source':PREFIX+'/figures/'+name+'/data.json','key':group+'.'+str(i),'values':r,'note':'Full source precision retained; chart hover rounds values. Layout ticks and reference lines are encodings, not new measured claims.'})
(APP/'numeric_claims.json').write_text(json.dumps({'note':'Complete numeric-result inventory for prose/tables and plotted rows; identifiers/stage labels and layout coordinates are not empirical claims. Null IDs identify evidence-contract coverage gaps, not invented values.','claims':audit,'plotted_claims':plot_audit},indent=2))
print(f'Wrote index.html and numeric_claims.json ({len(audit)} numeric result entries)')
