"""Report-only assembly from the parent's stable evidence and figure bundles.
Outline: selection vs gradients tests commitment retention; testers test sleepers;
cross-play tests strangers. Then post-hoc channel interventions explain inherited
compatibility and ancestor drift. Curves show retention and invasion, matrices
show seed transfer, the channel sweep and ablation show the mechanistic caveat.
"""
import importlib.util
import json
from pathlib import Path
import sys
import warnings
from html import escape

sys.dont_write_bytecode = True
import os
APP = Path(os.environ.get('SILICO_APP_DIR', Path(__file__).resolve().parent))
E = APP.parent / 'worktree/experiments/experiment-7-myn53r'
P = 'experiments/experiment-7-myn53r/'
summary = json.loads((E/'report_summary.json').read_text())
claims = {r['id']: r for r in json.loads((E/'claims_manifest.json').read_text())['claims']}
colors = json.loads((E/'figures/entity_colors.json').read_text())
used = set()
def v(key):
    used.add(key)
    return format(claims[key]['value'], '.4g')
def sources(*paths):
    return ';'.join(P+p for p in paths)
def section(id, title, body, paths):
    return f'<section id="{id}" data-sources="{sources(*paths)}"><h2>{title}</h2>{body}</section>'

from silico_figures import apply_theme, PLOTLY_CONFIG
from plotly.subplots import make_subplots
import plotly.graph_objects as go
figures = {}
checks = []
for name in ['certified_share','sleeper_share','crossplay','dchannel_sweep','compat_generations']:
    folder=E/'figures'/name
    data=json.loads((folder/'data.json').read_text())
    if name == 'crossplay':
        fig=make_subplots(rows=2, cols=1, subplot_titles=['Selection: final residents', 'Surrogate: all agents'], vertical_spacing=.23)
        for i,g in enumerate(data['groups'],1):
            labels=['Seed '+str(s) for s in g['seeds']]
            fig.add_trace(go.Heatmap(z=g['matrix'],x=labels,y=labels,zmin=0,zmax=1,colorscale='Blues',showscale=i==1,
                colorbar=dict(title='Certified<br>mutual coop.',len=.85),texttemplate='%{z:.3f}',hovertemplate='%{y} vs %{x}: %{z:.4g}<extra></extra>'), row=i,col=1)
            fig.update_xaxes(title_text='Opponent population',showgrid=False,zeroline=False,row=i,col=1)
            fig.update_yaxes(title_text='Population',autorange='reversed',showgrid=False,zeroline=False,row=i,col=1)
        alt='Certified mutual cooperation matrices for selection final residents and surrogate all-agent populations; the surrogate denominator includes agents outside the FairBot lineage.'
        fig.update_layout(margin=dict(b=80))
        apply_theme(fig,height=680)
    elif name == 'compat_generations':
        # Separate full-width panels avoid duplicate-series color warnings while
        # preserving the parent's entity mapping in both comparisons.
        panels=[]
        for i,panel in enumerate(data['panels'],1):
            fig=go.Figure()
            for s in panel['series']:
                label=s['label'].replace('Selection (original)','Original').replace('Selection, invaders off','Invaders off').replace('Selection + ','').capitalize()
                fig.add_trace(go.Scatter(x=[p[0] for p in s['points']],y=[p[1] for p in s['points']],mode='lines+markers',name=label,legendgroup=label,line=dict(color=s['color'],width=2.5,dash='solid' if i==1 else 'dot'),hovertemplate='%{fullData.name}<br>generation %{x}: %{y:.4g}<extra></extra>'))
            fig.update_xaxes(title_text='Generation')
            fig.update_yaxes(title_text='Certified mutual cooperation',range=[-.02,1.02])
            fig.update_layout(legend=dict(orientation='h',y=-.25))
            apply_theme(fig,height=420)
            panels.append((fig, 'With own ancestors' if i==1 else 'Across seeds'))
        alt=data['alt'].replace('(left)','(top)').replace('(right)','(bottom)')
    else:
        spec=importlib.util.spec_from_file_location(name,folder/'plot.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        if name=='certified_share':
            data['refs'][1]['label']='Gradient-only ceiling 0.25'
        if name=='dchannel_sweep':
            data['series'][0]['label']='Founders'
            data['series'][2]['label']='Surrogate (FairBot lineage)'
        fig,alt=module.build(data)
        # Report-only layout adjustment for the required split-pane reading width.
        fig.update_layout(legend=dict(orientation='h',y=-.25))
        apply_theme(fig,height=500 if name=='dchannel_sweep' else 480)
    plot_panels=panels if name=='compat_generations' else [(fig,None)]
    figures[name]=''
    for panel_index,(fig,panel_title) in enumerate(plot_panels):
        assert len(fig.data)>0
        for tr in fig.data:
            if tr.type=='heatmap': assert len(tr.z)>0
            else: assert len(tr.x)>0 and len(tr.x)==len(tr.y)
        suffix='-'+str(panel_index) if panel_title else ''
        # Full-precision data stay in Plotly; only display text is rounded.
        fragment=fig.to_html(full_html=False,include_plotlyjs='cdn',config=PLOTLY_CONFIG,div_id='plot-'+name+suffix)
        fragment=fragment.replace('class="plotly-graph-div"',f'class="plotly-graph-div" role="img" aria-label="{escape(alt,quote=True)}"')
        figures[name]+=(f'<h3>{panel_title}</h3>' if panel_title else '')+fragment
        (APP/'inspection').mkdir(exist_ok=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',DeprecationWarning)
            # White background only for the inspection raster, not the embedded chart.
            fig.update_layout(paper_bgcolor='white',plot_bgcolor='white')
            fig.write_image(str(APP/'inspection'/f'{name}{suffix}.png'),width=640,height=fig.layout.height,scale=1)
        checks.append({'figure':name+suffix,'traces':len(fig.data),'nonempty':True,'inspection_width':640,'height':fig.layout.height})

def display(name,title,claim,check,expected,caption,upstream):
    brief={'claim':claim,'reader_check':check,'expected':expected,'why_visual':check}
    return f'''<section class="figure" id="{name}" data-sources="{sources(*upstream, 'figures/'+name+'/data.json','figures/'+name+'/plot.py')}">
<h3 class="figure-title">{title}</h3><script type="application/json" class="figure-brief">{json.dumps(brief)}</script>
{figures[name]}<figcaption class="figure-description figure-caption">{caption}</figcaption></section>'''

opening='''<section data-sources="'''+sources('report_summary.json','claims_manifest.json')+'''">
<h1>Selection keeps certified cooperators that gradient descent erodes, but they drift away from their ancestors’ standard</h1>
<p>Population selection preserved certified commitments that naive and exact open-source gradient descent erased; a smoothed surrogate gradient also preserved them. Cooperation between evolved populations survived, but post-hoc tests show that this compatibility was inherited and did not extend to their own ancestors.</p>
<p>Neural FairBot round 7 asks whether a learner can keep a legible commitment whose reward comes through a partner reading it, as in Parfit’s hitchhiker. It also asks whether white-box certification excludes sleepers that black-box tests admit, and whether independently evolved strangers cooperate.</p>
<p>Populations of 128 width-64 MLP agents play round 6’s codebook prisoner’s dilemma using certified bounds on a partner’s cooperation (<code>W-cert</code>), sampled black-box tests (<code>W-test</code> and <code>W-test-shift</code>), or no verification. Truncation selection with mutation, sleeper invaders and forger invaders is compared with three gradient-only learners and a hybrid over 3 seeds and 200 generations or updates; post-hoc diagnostics and an ancestor-opponent ablation follow the pre-registered evaluation.</p>
<h2>Main takeaways</h2><ul>
<li>Selection keeps certified commitments, but the surrogate shows that gradient learning can keep them too. <a href="#certified_share">Compare retention over updates.</a></li>
<li>The pre-registered white-box advantage over uniform black-box testing failed; only the secondary shifted tester admitted sleepers. <a href="#sleeper_share">Compare sleeper survival.</a></li>
<li>Strangers cooperate under a shared inherited standard, while ancestor compatibility drifts away. <a href="#crossplay">Inspect cross-play</a> and <a href="#dchannel_sweep">the post-hoc mechanism.</a></li>
</ul></section>'''

r1=f'''<p>R1 passes: selection’s certified share is {v('r1_sel_mean')} (95% seed-bootstrap interval 0.7297–0.7453), above the pre-registered 0.5 rule and the naive-gradient mean. Naive learners lost every certified <code>FairBot</code> by update 17; open-source learners did so at updates 30, 34 and 58, and the hybrid also ended at zero.</p>
<p>The surrogate retained {v('fbret_grad-sur_mean')} of its <code>FairBot</code> lineage, compared with {v('fbret_sel_mean')} under selection. Gradient-only learners cannot copy agents, so their all-agent share is capped at 0.25; lineage retention is the like-for-like comparison, not total population share.</p>
<p>Selection expands the certified share while naive and open-source gradients erase it. Lines average the three seeds, bands show their minimum–maximum range, and reference lines mark the decision rule and gradient-only ceiling.</p>'''
r1+=display('certified_share','Certified cooperation over updates','Selection retains certified cooperation; naive and open-source gradients erase it.','Compare trajectories with the threshold and copying ceiling.',['selection','three gradients','hybrid','seed ranges','0.5 rule','0.25 ceiling'],'Certified cooperator share over generations or updates, with seed-range bands.', ['src/evo7.py','src/analyze7.py','results/main/curves.csv'])
r1+='''<p>The exact influence path exists but is tiny relative to the direct path on cooperative <code>FairBot</code> pairs, whereas the surrogate makes that influence large. The table separates update-zero values by seed from the range of seed-level medians over logged updates and the cooperative-pair diagnostic.</p>
<section class="figure" id="influence-ratios" data-sources="'''+sources('src/evo7.py','results/main/analysis.json','report_summary.json')+'''">
<h3 class="figure-title">Influence/direct gradient-norm ratio</h3>
<script type="application/json" class="figure-brief">{"claim":"Surrogate influence is large on cooperative pairs; exact influence is small.","reader_check":"Compare each gradient version on the same diagnostic.","expected":["update-zero values by seed","median ranges","cooperative-pair ranges","naive has no path"],"why_visual":"A small table separates diagnostics with different conditioning."}</script>
<table><tr><th>Gradient version</th><th>Update 0<br>seeds 0 / 1 / 2</th><th>Median over updates<br>range across seeds</th><th>Cooperative<br><code>FairBot</code> pairs</th></tr>
<tr><th>Naive</th><td>No influence path</td><td>No influence path</td><td>No influence path</td></tr>
<tr><th>Open-source</th><td>85.30 / 29.34 / 64.23</td><td>2.346–3.470</td><td>0.0015–0.0057</td></tr>
<tr><th>Surrogate</th><td>894.8 / 1751 / 3803</td><td>925.1–2809</td><td>7347–1.177 × 10⁴</td></tr></table>
<figcaption class="figure-description figure-caption">Influence-path gradient norm divided by direct-path gradient norm, with seed-level values and ranges.</figcaption></section>
<p>The surrogate uses Gaussian smoothing on the partner’s view of the agent while leaving forward play unchanged. This is one smoothing choice; no drift-matched random-direction control was run for it.</p>'''

r2=f'''<p>R2 fails as pre-registered: sleeper share among survivors was {v('r2_test_mean')} under uniform <code>W-test</code>, rather than exceeding 0.25, and {v('r2_cert_mean')} under <code>W-cert</code>, below 0.05. The pilot had already foreseen this failure; the rule was kept unchanged.</p>
<p>The secondary <code>W-test-shift</code> comparison passes: sleepers reach {v('r2_testshift_mean')} of survivors while certification excludes them. Uniform tests sample all 64 cells; shifted tests sample only 48, leaving the 16 possible trigger cells untested even though they occur in play.</p>
<p>Sleepers fail to invade both certification and uniform testing, but take over under shifted testing. The curves show mean survivor shares across three seeds with seed-range bands and the pre-registered thresholds.</p>'''
r2+=display('sleeper_share','Sleeper survival under each verifier','Uniform testing already excludes sleepers.','Compare W-test and W-cert with shifted testing.',['W-cert','W-test','W-test-shift secondary','W-none','seed ranges','decision thresholds'],'Sleeper-lineage share among survivors over generations, with seed-range bands.', ['src/evo7.py','src/analyze7.py','results/main/curves.csv'])

r3=f'''<p>R3 passes: certified mutual cooperation between final residents of different selection populations is {v('r3_offdiag_mean')} (95% population-bootstrap interval 0.9678–0.9871), with its lower bound above 0.5. Within-population cooperation is {v('r3_diag')}.</p>
<p>The surrogate matrix uses all agents, unlike selection’s final-resident matrix, so its values near 0.23 reflect its 0.25 population ceiling. These matrices should not be interpreted as a like-for-like comparison of <code>FairBot</code>-lineage compatibility.</p>
<p>Independently evolved selection populations cooperate across seeds nearly as often as within a seed. The matrices show final certified mutual cooperation, with within-population pairs on the diagonal and the denominator named above each panel.</p>'''
r3+=display('crossplay','Certified cross-play between populations','Selection residents cooperate across independent seeds.','Compare off-diagonal with diagonal cells, keeping denominators distinct.',['selection residents','surrogate all agents','three seeds','shared 0–1 scale'],'Certified mutual cooperation by population pair for selection residents and all surrogate agents.', ['src/eval7.py','src/analyze7.py','results/main/eval7.json'])

secondary=f'''<p>R4 is descriptive: evolved cooperators’ median clamp distance is {v('r4_sel-cert-b_median')}, close to the supervised <code>FairBot</code> bank ({v('r4_bank_median')}) and above round 6’s gated cores ({v('r6_gated_median')}). R5 is a null result: no certified cooperation evolved from random initialization in any regime.</p>'''

post=f'''<p>All analyses and ablation results in this section were added after the pre-registered verdicts. The unevolved founding cores were already fully compatible across seeds ({v('xb_bank_cross_seed')}), whereas evolved residents’ certified cooperation with their own ancestors fell to {v('xb_sel_vs_bank_same_seed')}: the strangers result preserves a shared standard rather than showing its emergence.</p>
<p>The relevant input, <code>s_DR</code>, is a certified bound <em>d</em> on the partner’s cooperation with <code>DefectRock</code>. Founders put zero first-layer weight on this input; mutation filled those weights, and selection kept certificates tight near the residents’ own <em>d</em> (about zero) rather than the founders’ value ({v('dc_d_bank')}).</p>
<p>Evolved residents’ certificates depend on an input that the founders ignore. The sweep plots each group’s median top certified bound, averaged over three seeds, against <code>s_DR</code>, with the founders’ cooperation threshold and each group’s own <em>d</em> marked.</p>'''
post+=display('dchannel_sweep','Post hoc: certification depends on the DefectRock-check input','Evolved residents certify near their own input value but not the founders’ value.','Compare the resident curve with the founder threshold at the two input values.',['founders flat curve','selection residents','surrogate lineage','cooperation threshold','group d values'],'Top certified bound versus the DefectRock-check input, with the founders’ cooperation threshold.', ['src/dchannel7.py','results/main/dchannel7.json'])
post+=f'''<p>Zeroing the 64 first-layer <code>s_DR</code> weights restores certified cooperation with founders from {v('dz_as_evolved_both_with_bank')} to {v('dz_sDR_column_zeroed_both_with_bank')}, a relative weight edit of about 0.11%. Replacing the founders’ input value with the residents’ value also restores cooperation in the counterfactual; these interventions support the channel mechanism, rather than correlation alone.</p>
<p>These intervention estimates use 16 × 32 pairs per seed and differ from the final-resident cross-play sample. Random displacement of bank cores also changes <em>d</em>, supporting mutation as a source of the input drift.</p>
<h3>Keeping ancestors as opponents preserves compatibility</h3>
<p>Final residents’ cooperation with their own founders is {v('fua_compat_anc_vs_own_bank')} with frozen ancestors and {v('fua_compat_imm_vs_own_bank')} with immortal ancestors, compared with {v('fua_compat_orig_vs_own_bank')} in the original runs and {v('fua_compat_noinv_vs_own_bank')} with invaders off. Relative <code>FairBot</code>-lineage weight drift remains similar: 0.0101 originally, 0.0102 with invaders off, 0.0099 with frozen ancestors and 0.0081 with immortal ancestors.</p>
<p>Ancestor opponents preserve compatibility along the trajectory, whereas removing invaders does not. The plotted means use <code>FairBot</code>-lineage samples, including uncertified members, so their endpoints differ from the final-resident estimates above.</p>'''
post+=display('compat_generations','Post hoc: compatibility over generations','Keeping ancestors as opponents preserves more ancestral compatibility.','Compare anchored and unanchored trajectories within each panel.',['own ancestors','cross-seed samples','original','invaders off','frozen ancestors','immortal ancestors','three-seed means'],'Certified mutual cooperation of lineage samples with their own ancestors (solid) and across seeds (dotted) over generations.', ['src/followup7.py','results/main/followup7.json','results/abl/followup7.json'])
post+='''<p>Kept ancestors make up about 47% of each agent’s matches, a strong intervention. “Immortal” ancestors could parent mutants but qualified in only 1–4 generations per seed, so this condition acts mostly as a second frozen replicate; logged fitness includes anchor matches, so payoff comparisons use population-only payoff and mutual cooperation.</p>
<p>In the invaders-off ablation, one seed diverged in <em>d</em> and cross-seed resident cooperation fell to 0.7207. Across 12 seed pairs, every pair with a gap in <em>d</em> below 0.9 had cooperation at least 0.9678; the two large-gap invaders-off pairs fell to 0.7307 and 0.4602, an exploratory association rather than a general transfer guarantee.</p>
<h3>Lineage concentration and reference agents</h3>
<p>By generation 50–100, each original selection population’s <code>FairBot</code> lineage was descended from a single founder, with one certified founding lineage per seed. The surrogate retained certified descendants from 31, 31 and 32 founders.</p>
<p>The round-6 <code>FairBot</code> reference cooperates with original residents only 0.0626 of the time, and <code>PrudentBot</code> only 0.0008. With ancestor-anchored residents, those values are 1.0 and 0.302, respectively.</p>
<h3>Sleeper economics explain the failed primary contrast</h3>
<p>Against <code>W-test</code> residents, sleepers are detected more often than their unmodified parents and lose payoff at every tested trigger size. Under <code>W-test-shift</code>, detection stays at the parent’s rate and the sleeper roughly breaks even; these post-hoc economics were measured against <code>W-test</code> residents only.</p>'''

method='''<p>The unit of replication is an independently seeded population, and certified cooperation is measured with the same sound interval fixed-point verifier in every condition. Pre-registered rules evaluate the final update windows; the pilot seed tuned settings and is excluded from verdicts.</p>
<div class="spec"><h3>Design and evaluation</h3><dl>
<dt>Game</dt><dd>8 × 8 context codebook, 4 actions; prisoner’s dilemma payoffs T = 5, R = 3, P = 1, S = 0.</dd>
<dt>Model and start</dt><dd>Two-hidden-layer width-64 MLPs with 4,900 parameters; 32 bank cores and 96 random cores per seeded population.</dd>
<dt>Matches</dt><dd>Each agent plays 32 random population opponents over 64 fresh contexts per match, plus 4 rocks.</dd>
<dt>Selection</dt><dd>Keep the top half, refill with mutants and entrants including 4 sleepers and 2 forgers.</dd>
<dt>Gradients</dt><dd>Adam learning rate 10⁻⁴; naive detaches verification, open-source differentiates the fixed point, surrogate smooths the influence path.</dd>
<dt>Surrogate and hybrid</dt><dd>Gaussian offset scale 2 with 8 antithetic samples; hybrid adds 2 open-source Adam steps per generation.</dd>
<dt>Outcome windows</dt><dd>Certified share uses the last 10 updates; sleeper survivor share uses the last 20 generations.</dd>
<dt>Uncertainty</dt><dd>Percentile bootstrap over 3 seeds, 10,000 draws; at most 10 distinct resamples make intervals coarse.</dd>
</dl></div>'''
limits='''<ul><li>Three seeds support coarse uncertainty estimates; the mechanism and ancestor ablation are post hoc, so their generality needs independent confirmation.</li><li>The surrogate tests one smoothing without a drift-matched control, limiting conclusions about which gradient methods preserve commitments.</li><li>Stranger compatibility was inherited and tracks agreement in <em>d</em>; transfer to populations with different input conventions is not established.</li></ul>'''
resources='''<h3>Artifacts</h3><ul>
<li><code>report_summary.json</code>: evidence contract</li>
<li><code>claims_manifest.json</code>: 1296 traced claims</li>
<li><code>results/main/analysis.json</code>: pre-registered verdicts</li>
<li><code>results/abl/ablation_summary.json</code>: ablation summaries</li></ul>
<h3>Models and checkpoints</h3>
<p>Cluster locations below are identifiers, not downloadable report links.</p><ul>
<li><code>/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r/main</code>: trained populations; <code>final.pt</code> per run</li>
<li><code>/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r/abl</code>: ablation runs</li>
<li><code>/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r/bank/fb_bank.pt</code>: certified <code>FairBot</code> bank</li></ul>
<p>Prior round: Neural FairBot round 6 supplied the game, core and verifier.</p>'''
html='<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Neural FairBot round 7: selection and inherited cooperation</title></head><body><main>'+opening
html+=section('hitchhiker','Parfit’s hitchhiker: selection passes, and the surrogate retains commitments',r1,['src/evo7.py','src/analyze7.py','results/main/analysis.json','report_summary.json'])
html+=section('sleepers','Black-box versus white-box: the primary contrast fails',r2,['src/evo7.py','results/preregistration.json','results/main/analysis.json'])
html+=section('strangers','Strangers: independently evolved residents cooperate',r3,['src/eval7.py','results/main/analysis.json','results/main/eval7.json'])
html+=section('secondary','Robustness and random initialization',secondary,['results/main/analysis.json','report_summary.json'])
html+=section('post-hoc','Post hoc: cooperators drifted away from their ancestors through an unused input',post,['results/main/xbank7.json','results/main/dcause7.json','results/main/followup7.json','results/abl/followup7.json','results/abl/dpairs7.json','results/abl/ablation_summary.json'])
html+=section('method','Method',method,['results/preregistration.json','report_summary.json'])
html+=section('limitations','Limitations',limits,['report_summary.json'])
html+=section('resources','Resources',resources,['report_summary.json','claims_manifest.json'])
html+='</main></body></html>'
(APP/'index.html').write_text(html)
(APP/'inspection'/'validation.json').write_text(json.dumps({'figures':checks,'resolved_claim_ids':sorted(used),'missing_claim_ids':[]},indent=2))
print('Built index.html; five Plotly figures and influence table; all dynamic claim IDs resolved.')
