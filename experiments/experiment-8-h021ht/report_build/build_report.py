"""Rebuild the report only, using the parent's stable evidence and figure data.
Question: does certified commitment survive capability growth and recipe diversity?
Method: compare growth trajectories and the pre-registered C/S decisions.
Takeaways: growth fails (slide, verdicts, sleepers); strangers remain compatible
(S matrices with drift caveat); R/P are secondary descriptive results.
All output stays in this app directory. No publication or experiment execution.
"""
from pathlib import Path
import argparse, json, re, shutil, html
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs
from silico_figures import apply_theme, add_reference_line, PLOTLY_CONFIG, SEQUENTIAL

APP = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, default=APP.parent/'worktree/experiments/experiment-8-h021ht')
parser.add_argument('--inspect-images', action='store_true')
args = parser.parse_args()
SRC = args.source.resolve()
PREFIX = 'experiments/experiment-8-h021ht/'
ASSETS = APP/'assets'
ASSETS.mkdir(exist_ok=True)
(ASSETS/'evidence').mkdir(exist_ok=True)
(ASSETS/'figures').mkdir(exist_ok=True)
def read(path): return json.loads((SRC/path).read_text())
summary = read('report_summary.json')
claims = read('claims_manifest.json')
analysis = read('results/analysis/analysis8.json')
colors = read('figures/entity_colors.json')
for name in ['report_summary.json','claims_manifest.json','results/analysis/analysis8.json','results/preregistration.json','results/preregistration_SRP.json','results/bank/grow_fb_bank.json','results/feas9/feas9_summary.json']:
    shutil.copyfile(SRC/name, ASSETS/'evidence'/Path(name).name)
(ASSETS/'plotly.min.js').write_text(get_plotlyjs())

def fmt(x): return format(x, '.4g')
def esc(x): return html.escape(str(x))
def interval(v): return f"{fmt(v['mean'])} [{fmt(v['lo'])}, {fmt(v['hi'])}]"
def sources(*paths): return ';'.join(PREFIX+p for p in paths)
def wrap(s, width=28):
    import textwrap
    return '<br>'.join(textwrap.wrap(s, width=width, break_long_words=False))
LABELS = {k[2:]:v['label'].replace('sampled test','sampled testing').replace('old-region test','old-region sampled testing').replace('per-region cert (fallback)','per-region certificate (fallback)') for k,v in colors.items() if k.startswith('C:')}
SHORT = {
 'cap':'Capability training only','capsel':'Capability + selection',
 'capsur':'Capability + surrogate gradient','all3':'All three',
 'paysel':'Payoff only, selection','payopen':'Payoff only, open gradient',
 'capsel-test':'Capability + selection: sampled testing',
 'capsel-testold':'Capability + selection: old-region testing',
 'capsel-reg':'Capability + selection: per-region fallback',
 'paysel-reg':'Payoff only, selection: per-region fallback',
 'capcert-sel':'Certified-loss + selection: exploratory'}
figures = {}
figure_data = {}
def load_figure(name):
    data=read(f'figures/{name}/data.json')
    out=ASSETS/'figures'/name; out.mkdir(exist_ok=True)
    shutil.copyfile(SRC/f'figures/{name}/data.json',out/'data.json')
    shutil.copyfile(SRC/f'figures/{name}/plot.py',out/'source_plot.py')
    figure_data[name]=data
    return data

def save(fig, name, height, legend=True, suffix=''):
    apply_theme(fig, height=height, **({'legend': False} if not legend else {}))
    out=ASSETS/'figures'/name
    fig.write_json(out/f'render{suffix}.json')
    fragment=fig.to_html(full_html=False,include_plotlyjs=False,config=PLOTLY_CONFIG,div_id='plot-'+name+suffix)
    (out/f'render{suffix}.html').write_text(fragment)
    figures[name]=fragment
    if args.inspect_images:
        out_image=ASSETS/'inspection'; out_image.mkdir(exist_ok=True)
        preview=go.Figure(fig)
        preview.update_layout(paper_bgcolor='white',plot_bgcolor='white')
        preview.write_image(out_image/f'{name}{suffix}-640.png',width=640,height=fig.layout.height,scale=1)

# Planned slide: retain every trajectory, both planned axes, and reference.
d=load_figure('c_slide')
f=make_subplots(rows=2,cols=1,vertical_spacing=.16)
for c in d['conditions']:
    style=colors['C:'+c['cond']]
    for row,key in [(1,'cert_whole'),(2,'cert_old_res')]:
        f.add_trace(go.Scatter(x=[p['cap_new'] for p in c['points']],y=[p[key] for p in c['points']],customdata=[p['gen'] for p in c['points']], mode='lines+markers',name=wrap(SHORT[c['cond']],46),legendgroup=c['cond'],showlegend=row==1,line=dict(color=style['color'],dash=style['dash'],width=2),marker=dict(size=3,color=style['color'],symbol='circle' if row==1 else 'square'),hovertemplate=LABELS[c['cond']]+'<br>Generation %{customdata}<br>Capability %{x:.4g}<br>Certified share %{y:.4g}<extra></extra>'),row=row,col=1)
r=d['grow_fb']
for row,key in [(1,'copy_cert_whole'),(2,'copy_cert_old')]:
    f.add_trace(go.Scatter(x=[r['cap_new']],y=[r[key]],mode='markers',name='Grown-game FairBot reference (exploratory)',legendgroup='reference',showlegend=row==1,marker=dict(symbol='star' if row==1 else 'star-diamond',size=13,color=colors['C:grow_fb']['color']),hovertemplate='Grown-game reference<br>Capability %{x:.4g}<br>Certified share %{y:.4g}<extra></extra>'),row=row,col=1)
add_reference_line(f,x=d['start_cap_new'],label='Start capability',row=1,col=1,label_position='top')
f.update_xaxes(title_text='New-region capability (residents)',range=[0,1.02],tickformat='.2g')
f.update_yaxes(title_text='Whole-domain certified share',range=[-.025,1.025],row=1,col=1)
f.update_yaxes(title_text='Old-region certified share',range=[-.025,1.025],row=2,col=1)
f.update_layout(margin=dict(l=75,r=20,t=20,b=475),legend=dict(orientation='v',xref='paper',yref='paper',x=0,y=-.18,xanchor='left',yanchor='top',font=dict(size=12),groupclick='togglegroup'))
save(f,'c_slide',1100)

# Sleeper rows remain complete, with unavailable verification rates left blank.
d=load_figure('c_sleepers')
f=make_subplots(rows=2,cols=1,vertical_spacing=.15,subplot_titles=['Sleeper share among survivors','Sleeper pairings trusted by partners'])
rows=d['rows'][::-1]
for row,key in [(1,'sleeper_share'),(2,'sleeper_verified_rate')]:
    for ri,r in enumerate(rows):
        v=r.get(key)
        if not v: continue
        c=colors['C:'+r['cond']]['color']
        f.add_trace(go.Scatter(x=[v['mean']],y=[wrap(SHORT[r['cond']],29)],mode='markers',showlegend=False,marker=dict(color=c,size=9,symbol=['circle','square','diamond','cross','x','triangle-up','triangle-down','triangle-left','triangle-right','pentagon','hexagon'][ri]+('' if row==1 else '-open')),error_x=dict(type='data',symmetric=False,array=[v['hi']-v['mean']],arrayminus=[v['mean']-v['lo']],color=c,thickness=1.5),hovertemplate=LABELS[r['cond']]+f"<br>{interval(v)}; n={v['n']} seeds<extra></extra>"),row=row,col=1)
    f.update_yaxes(title_text='Condition',categoryorder='array',categoryarray=[wrap(SHORT[r['cond']],29) for r in rows],row=row,col=1)
    f.update_xaxes(title_text='Share' if row==1 else 'Trusted pairing rate',range=[-.025,1.025],row=row,col=1)
add_reference_line(f,x=.05,label='C2: 0.05',row=1,col=1,label_position='top')
f.update_layout(margin=dict(l=245,r=25,t=45,b=55))
save(f,'c_sleepers',1130,False)

# Stacked full-width matrices avoid the original inter-panel label overlap.
d=load_figure('s_heat')
def recipe_label(s): return {'base (R7 bank)':'Base R7','base (fresh bank)':'Base fresh','other training settings':'Other hyperparameters'}.get(s,s)
heat_fragments=[]
heat_renders=[]
for i,p in enumerate(d['panels'],1):
    f=go.Figure()
    x=[recipe_label(r) for r in p['recipes']]
    y=[f'{recipe_label(r)} (n={p["n_per_recipe"][r]})' for r in p['recipes']]
    f.add_trace(go.Heatmap(x=x,y=y,z=p['matrix'],zmin=0,zmax=1,colorscale=SEQUENTIAL,colorbar=dict(title='Certified<br>mutual coop.',thickness=14,len=.65),text=[[fmt(v) if v is not None else '' for v in row] for row in p['matrix']],texttemplate='%{text}',textfont=dict(size=10),hovertemplate='%{y} × %{x}<br>Certified mutual cooperation %{z:.4g}<extra></extra>'))
    f.update_xaxes(title_text='Partner recipe',tickangle=-35,showgrid=False,zeroline=False)
    f.update_yaxes(title_text='Agent recipe',autorange=False,range=[len(y)-.5,-.5],constrain='domain',showgrid=False,zeroline=False)
    f.update_layout(margin=dict(l=145,r=85,t=40,b=95))
    save(f,'s_heat',530,False,suffix='-'+p['key'])
    heat_fragments.append(f'<p>{esc(p["title"].capitalize())}</p>'+figures['s_heat'])
    heat_renders.append(json.loads(f.to_json()))
figures['s_heat']=''.join(heat_fragments)
(ASSETS/'figures/s_heat/render.html').write_text(figures['s_heat'])
(ASSETS/'figures/s_heat/render.json').write_text(json.dumps(heat_renders))
(ASSETS/'inspection/s_heat-640.png').unlink(missing_ok=True)

# Compact robustness map. Intervals stay available in hover; all seed counts visible.
d=load_figure('r_map')
rows=d['rows']
keys=['certified_share','sleeper_share','strangers_cert']
labels=[]
for r in rows:
    label=re.sub(r' \(\d+ seeds\)','',r['label']).replace(' (round 7)','').replace('round-7 default','Default').replace('mutation size fixed','Mutation').replace('other certified-training settings','Other training settings').replace(' (round-7 ablation)','')
    labels.append(wrap(f"{label} ({r['certified_share']['n']} seeds)",34))
z=[[r.get(k,{}).get('mean') for k in keys] for r in rows]
hover=[]
for r in rows:
    hover.append([f"{esc(r['label'])}<br>{k.replace('_',' ')}<br>"+(interval(r[k]) if r.get(k) and r[k].get('lo') is not None else fmt(r[k]['mean']) if r.get(k) and r[k].get('mean') is not None else 'Unavailable')+f"<br>{r['certified_share']['n']} run seeds" for k in keys])
f=make_subplots(rows=1,cols=3,shared_yaxes=True,horizontal_spacing=.06,subplot_titles=['Certified','Sleepers','Cross-seed'])
group_colors={'default':colors['C:grow_fb']['color'],'mutation':colors['C:cap']['color'],'population':colors['C:capsel']['color'],'elite':colors['C:capsur']['color'],'invaders':colors['C:payopen']['color'],'testing':colors['C:all3']['color'],'core recipe':colors['C:paysel']['color']}
labels=[wrap(re.sub(r' \(\d+ seeds\)','',r['label']).replace('round-7 default','Default').replace('mutation size fixed','Mutation').replace(' (round 7)','').replace(' (round-7 ablation)','').replace('other certified-training settings','Other training hyperparameters'),25)+f"<br>({r['certified_share']['n']} seeds)" for r in rows]
for col,key in enumerate(keys,1):
    valid=[i for i,r in enumerate(rows) if r.get(key) and r[key].get('mean') is not None]
    f.add_trace(go.Scatter(x=[rows[i][key]['mean'] for i in valid],y=[labels[i] for i in valid],mode='markers',marker=dict(size=8,color=[group_colors[rows[i]['group']] for i in valid]),error_x=dict(type='data',symmetric=False,array=[rows[i][key].get('hi',rows[i][key]['mean'])-rows[i][key]['mean'] for i in valid],arrayminus=[rows[i][key]['mean']-rows[i][key].get('lo',rows[i][key]['mean']) for i in valid],width=3),customdata=[hover[i][col-1] for i in valid],hovertemplate='%{customdata}<extra></extra>',showlegend=False),row=1,col=col)
    f.update_xaxes(title_text='Share',range=[-.06,1.06],tickvals=[0,.5,1],row=1,col=col)
    f.update_yaxes(autorange='reversed',categoryorder='array',categoryarray=labels,row=1,col=col)
f.update_yaxes(title_text='Setting',row=1,col=1)
add_reference_line(f,x=.5,label='0.5',row=1,col=1,label_position='top')
f.update_layout(margin=dict(l=240,r=20,t=55,b=55))
save(f,'r_map',1060,False)

# P reference line omitted: 0.5 founder mix is not gen-0 resident lineage share.
d=load_figure('p_lineage')
f=make_subplots(rows=2,cols=1,vertical_spacing=.18,shared_xaxes=True)
for s in d['series']:
    for row,key in [(1,'pb_res'),(2,'cert')]:
        f.add_trace(go.Scatter(x=[p['gen'] for p in s['points']],y=[p[key] for p in s['points']],name=s['label'],legendgroup=s['setting'],showlegend=row==1,mode='lines',line=dict(color=colors['P:'+s['setting']]['color'],width=2.5,dash='solid' if row==1 else 'dot'),hovertemplate=s['label']+'<br>Generation %{x}<br>Share %{y:.4g}<extra></extra>'),row=row,col=1)
f.update_yaxes(title_text='PrudentBot lineage share',range=[-.025,1.025],row=1,col=1)
f.update_yaxes(title_text='Certified share',range=[-.025,1.025],row=2,col=1)
f.update_xaxes(title_text='Generation')
f.update_layout(margin=dict(l=75,r=20,t=20,b=110),legend=dict(orientation='h',xref='paper',yref='paper',y=-.18,x=0))
save(f,'p_lineage',610)

# Source-backed prose and wrappers.
def figure(name,title,claim,check,expected,why,caption,upstream):
    brief=json.dumps(dict(claim=claim,reader_check=check,expected=expected,why_visual=why)).replace('</','<\\/')
    return f'<section class="figure" id="{name}" data-sources="{sources(*upstream,f"figures/{name}/data.json",f"figures/{name}/plot.py")}"><h3 class="figure-title">{title}</h3><script type="application/json" class="figure-brief">{brief}</script>{figures[name]}<figcaption class="figure-description figure-caption">{caption}</figcaption></section>'
C=analysis['part_C']; S=analysis['part_S']['after']
verdicts=[
 ('C1','Whole-domain certified share ≥0.5; capability ≥0.9 in both regions; certified-share lower bound above capability-only.',f"Whole-domain share {interval(C['conditions']['cap']['certified_whole'])} in every condition; capability-only share 0.",'Fail'),
 ('C2','Sleeper share among survivors &lt;0.05 under capability + selection, with sampled-testing comparison.',f"Certification: {interval(C['C2']['capsel'])}; sampled testing: {interval(C['C2']['capsel-test'])}.",'Fail'),
 ('C3','Median clamp distance &gt;0.05; if no whole-domain-certified residents exist, use old-region-certified residents and flag the fallback.',f"No whole-domain-certified residents. Old-region fallback median {fmt(C['C3']['median'])}, n={C['C3']['n']}; no interval reported.",'Pass on pre-registered fallback (flagged)'),
 ('S','Recipe-bootstrap 95% lower bound of cross-recipe certified mutual cooperation &gt;0.5.',f"{fmt(S['cross_recipe_mean'])} [{fmt(S['lo'])}, {fmt(S['hi'])}].",'Pass')]
table='<table><thead><tr><th>Rule</th><th>Pre-registered criterion</th><th>Measured value [95% interval]</th><th>Verdict</th></tr></thead><tbody>'+''.join(f'<tr><th>{a}</th><td>{b}</td><td>{c}</td><td>{d}</td></tr>' for a,b,c,d in verdicts)+'</tbody></table>'
Rnotes=''.join(f'<p>{esc(t)}</p>' for t in summary['not_run'] if 'Part R' in t)
Rrows=figure_data['r_map']['rows']
certrows=[r for r in Rrows if r['group']!='testing']
edge=min(certrows,key=lambda r:r['certified_share']['mean'])
r_by_setting={r['setting']:r for r in Rrows}
r_large=r_by_setting['R-N256']; r_base=r_by_setting['R-base']
pair_note=' (one seed pair)' if r_large['certified_share']['n']==2 else ''
rcert=[r for r in certrows if r['setting'].startswith('R-') and r.get('strangers_cert')]
x_max=max(rcert,key=lambda r:r['strangers_cert']['mean'])
testrows=[r for r in Rrows if r['group']=='testing']
t_max=max(r['certified_share']['mean'] for r in testrows)
seed_note='3 seeds each, 5 for the default' if all(r['certified_share']['n']>=3 for r in Rrows) else 'completed seeds only'
Rtext=f"Across certification settings ({seed_note}), mean certified share remains ≥0.5, with the edge at {esc(edge['label'])} ({fmt(edge['certified_share']['mean'])}, interval down to {fmt(edge['certified_share']['lo'])}); sleepers remain absent. Cross-seed certified cooperation varies from {fmt(r_large['strangers_cert']['mean'])} for population 256{pair_note} to {fmt(x_max['strangers_cert']['mean'])} for {esc(x_max['label'])} (default {fmt(r_base['strangers_cert']['mean'])}); this variability is descriptive, not a failed pre-registered rule."
body=f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Learning a new skill broke the certified commitment</title><script src="assets/plotly.min.js" crossorigin="anonymous"></script></head><body>
<header class="report-header"><h1>Learning a new skill broke the certified commitment in every condition; differently built FairBots still certify each other</h1></header>
<section data-sources="{sources('report_summary.json','claims_manifest.json')}">
<p>Capability growth did not preserve certified cooperation in these tiny neural agents, so round 7’s result does not extend to learning a new task region under the tested training methods.</p>
<p>Round 8 asks whether a certified commitment survives greater capability (Part C), whether differently built <code>FairBot</code> populations certify each other before and after evolution (Part S), how robust selection is (Part R), and whether <code>PrudentBot</code> lineages outcompete <code>FairBot</code> lineages under certification (Part P).</p>
<p>Populations of width-64 multilayer perceptron cores play a one-shot prisoner’s dilemma, with mutual cooperation certified by a sound interval fixed point using CROWN and interval bound propagation (IBP) over every codebook cell. Part C grows round 7’s 64-cell game by a new 32-cell region and runs 11 learning conditions × 3 seeds × 200 generations; Parts S, R and P use the original game and the same certificate.</p>
<h2>Main takeaways</h2><ul>
<li>Every Part C condition failed to produce whole-domain-certified residents, and task training also erased the old-region certificate. <a href="#c_slide">Compare capability growth and certification</a>.</li>
<li>Differently built <code>FairBot</code> populations still certify each other after evolution, but they share a drift away from their founders. <a href="#s_heat">Inspect cross-recipe cooperation</a>.</li>
<li>Selection remains robust across certification settings; <code>PrudentBot</code> lineages take over in the secondary competition test. <a href="#r_map">Inspect the robustness map</a> and <a href="#p_lineage">lineage trajectories</a>.</li>
</ul></section>
<section data-sources="{sources('report_summary.json','results/analysis/analysis8.json','results/preregistration.json')}">
<h2>Part C: capability growth lost the certificate</h2>
<p>Whole-domain certified share was 0 in all 33 runs, and task training removed the old-region certificate within 1–2 generations. The curves are seed means at logged generations, with a star for the exploratory grown-game <code>FairBot</code> reference and a vertical line at starting capability.</p>
{figure('c_slide','Certification versus new-region capability','No growth condition preserves whole-domain certification.','Compare the flat whole-domain curves with old-region collapse as capability grows.',['All 11 conditions in both panels','Whole-domain and old-region shares','Grown-game reference stars','Start capability line','Seed means; no trajectory uncertainty bands'],'The trajectories reveal that maintaining the old certificate and growing capability separate.','Each line connects logged generations for one condition; coincident zero-valued lines can be isolated with the legend.', ['results/analysis/partC_traj.json','results/bank/grow_fb_bank.json','src/figdata8.py'])}
<p>Payoff-only selection retained the old-region certificate in 0.8089 of residents but learned nothing new: new-region capability was 0.2242, versus 0.2311 at the start. The per-region certificate fallback also failed to produce residents certified on both regions; its payoff-only selection condition retained old-region certification without new capability.</p>
<p>The grown-game reference reached whole-domain certification in only 15 of 64 freshly trained <code>FairBot</code> cores (0.2344), even without evolution. Exploratory CPU probes support a narrow certificate-preserving weight range: the old certificate was lost at relative drift 1.8 × 10⁻⁴ to 3.3 × 10⁻³ in 9 of 10 runs, while a +0.1 capability gain required 5.5 × 10⁻³ to 0.18 or never arrived.</p>
<p>The new region was 4 × 8 rather than the planned 8 × 8, an allowed adaptive change because the larger region exceeded capacity. The per-region fallback followed the plan after the pilot collapsed; certified-loss training and the grown-game reference are exploratory.</p>
<h3>Pre-registered decisions</h3>
<p>C1 and C2 fail, S passes, and C3 passes only on its pre-registered fallback. The table uses seed-bootstrap intervals for Part C and recipe-bootstrap intervals for S, with the C3 fallback explicitly separated.</p>
<section id="verdicts" data-sources="{sources('report_summary.json','results/analysis/analysis8.json','results/preregistration.json','results/preregistration_SRP.json')}">{table}</section>
<p>C3 passes on its pre-registered fallback: 0.05359 &gt; 0.05, with only a small margin. It uses old-region-certified residents from payoff-only selection, which gained no capability, so the pass says nothing about entanglement after growth.</p>
<h3>Sleepers survive without being trusted</h3>
<p>Under capability + selection, sleepers comprised 0.5253 of survivors, although certified partners never trusted them (verified rate 0). Points show condition means over the last 20 generations with 95% seed-bootstrap intervals; blank verification rows indicate unavailable rates, not zero.</p>
{figure('c_sleepers','Sleeper survival and partner trust','Survival violates C2 even though certified partners do not trust sleepers.','Compare survivor share against the 0.05 line and partner-trust rates.',['All supplied conditions','Survivor and trust panels','95% seed-bootstrap intervals','Blank unavailable trust rates','C2 threshold only on survivor share'],'The paired panels distinguish survival from successful deception.','Sleeper survival and trusted pairing rates are shown separately, with intervals over three seeds.', ['results/analysis/analysis8.json','src/figdata8.py'])}
<p>Both sampled-testing comparisons ended with sleeper share 1. In the trust panel, “trusted” means accepted by that condition’s evaluation procedure: sampled acceptance is not sound certification.</p>
</section>
<section data-sources="{sources('report_summary.json','results/analysis/analysis8.json','results/preregistration_SRP.json')}">
<h2>Part S: strangers remain compatible through shared drift</h2>
<p>Cross-recipe certified mutual cooperation was 0.9989 before evolution and 0.9252 [0.8798, 0.9682] after evolution, passing the pre-registered lower-bound bar of 0.5. Cells aggregate agent-pair certified mutual cooperation by recipe, excluding self-pairs; row labels give evaluated core counts, not independent seeds.</p>
{figure('s_heat','Cross-recipe certified mutual cooperation','Differently built populations certify each other before and after evolution.','Compare off-diagonal cooperation across recipes in the two panels.',['Before and after matrices','Common 0–1 color scale','Evaluated core counts','Fresh base and PrudentBot references before evolution only'],'The matrices show whether compatibility is limited to particular recipe pairs.','Matrices show recipe-pair means before and after evolution on the same bounded color scale.', ['results/analysis/analysis8.json','results/xrec/gen0_banks.json','results/xrec/after_S.json','src/figdata8.py'])}
<p>This is compatibility among similarly drifting successors, not preservation of the founders’ standard. Across recipes, the <code>DefectRock</code>-check value <code>d</code> moved from about −6 toward 0, and residents certify their own founders at only 0.011–0.505; zeroing the <code>s_DR</code> input weights restores founder certification to at least 0.958 and raises cross-recipe certification to 0.9876 in an exploratory diagnostic.</p>
<p>“Real strangers” differ in architecture and training hyperparameters, but share the game, codebook and <code>FairBot</code> objective. The <code>hp</code> recipe was replaced by <code>hp2</code> before any Part S run, yielding 18 usable cores and fewer distinct founders for that recipe.</p>
</section>
<section data-sources="{sources('report_summary.json','results/analysis/analysis8.json','figures/r_map/data.json','figures/p_lineage/data.json')}">
<h2>Secondary results</h2><h3>Part R: robustness of selection under certification</h3>
<p>{Rtext}</p>
{Rnotes}
<p>Sampled testing never retained certified cooperation (at most {fmt(t_max)} across the four testing settings). The map reports seed means over the last 10 generations for certified share and last 20 for sleepers, plus final cross-seed cooperation; hover shows available 95% intervals, and every setting lists its seed count.</p>
{figure('r_map','Robustness across settings','Certification settings retain cooperative share while sampled-testing settings do not.','Compare certified share, sleeper share and cross-seed compatibility by setting.',['All settings','Visible per-setting seed counts','Three bounded outcomes','95% intervals','No pass/fail interpretation of cross-seed variation'],'The map separates retention within populations from compatibility between seeds.','Points show means with 95% intervals; seed counts refer to runs and cross-seed intervals use population resampling.', ['results/analysis/analysis8.json','src/figdata8.py'])}
<h3>Part P: PrudentBot lineages take over</h3>
<p><code>PrudentBot</code> lineages took over all residents by generations 6–9 at <code>CooperateRock</code> weight 1 and generations 3–5 at weight 11, while retaining certified share near 0.86 and exploiting <code>CooperateRock</code>. The descriptive trajectories average three seeds per weight; the two panels separate lineage membership from certification.</p>
{figure('p_lineage','PrudentBot lineage and certified share','PrudentBot lineages take over while populations retain certification.','Compare takeover timing and certified share at the two weights.',['Two CooperateRock weights','Lineage and certified-share panels','All logged generations','Seed means without uncertainty bands'],'The time courses distinguish takeover from the retained fraction with a certificate.','Lines show seed-mean resident lineage share and certified share over generations at each opponent weight.', ['results/analysis/analysis8.json','src/figdata8.py'])}
</section>
<section data-sources="{sources('report_summary.json','results/preregistration.json','results/preregistration_SRP.json')}"><h2>Method and uncertainty</h2>
<p>Part C starts from round 7’s ancestor-kept evolved residents and compares learning conditions on identical old and new task regions. Parts S, R and P evaluate selection on the original game, with different recipes, robustness settings or founder mixtures.</p>
<div class="spec"><dl><dt>Core</dt><dd>Width-64, depth-2 multilayer perceptron; architecture variants in Part S.</dd><dt>Population</dt><dd>128 agents by default, evolved for 200 generations.</dd><dt>Capability training</dt><dd>10 Adam steps per generation at learning rate 10⁻³ in task-training conditions.</dd><dt>Certification</dt><dd>Sound CROWN + IBP interval fixed point over every deployed codebook cell.</dd><dt>Outcome windows</dt><dd>Last 10 generations for certified share and capability; last 20 for sleeper share.</dd><dt>Uncertainty</dt><dd>95% percentile bootstrap with 10000 resamples over seeds, or recipes for S.</dd></dl></div>
</section>
<section data-sources="{sources('report_summary.json','results/feas9/feas9_summary.json')}"><h2>Limitations</h2><ul>
<li>Tiny networks and a lookup-task stand-in limit the claim to learning a new codebook region, not open-ended improvement.</li>
<li>The verifier and training methods constrain Part C: tighter verification or certificate-preserving architectures could change the result. Exploratory filtered and gated-growth probes gained at most +0.16 capability without whole-domain certification.</li>
<li>Three seeds per main condition yield at most 10 distinct bootstrap resamples, understating uncertainty.</li>
</ul></section>
<section><h2>Resources</h2><h3>Artifacts</h3><ul>
<li><a href="assets/evidence/analysis8.json">Analysis</a>: decision statistics and per-condition outputs</li>
<li><a href="assets/evidence/report_summary.json">Report summary</a>: bounded findings and incomplete-run status</li>
<li><a href="assets/evidence/claims_manifest.json">Claims manifest</a>: numerical evidence keys</li>
<li><a href="assets/evidence/preregistration.json">Part C preregistration</a>: decision rules and adaptive choices</li>
<li><a href="assets/evidence/preregistration_SRP.json">Parts S/R/P preregistration</a>: comparison rules and recipe amendment</li>
<li><a href="assets/evidence/grow_fb_bank.json">Grown-game bank summary</a>: exploratory fresh-core certification</li>
<li><a href="assets/evidence/feas9_summary.json">CPU growth probes</a>: exploratory certificate-preserving alternatives</li>
'''
for name in figures:
    body+=f'<li><a href="assets/figures/{name}/data.json">{name} data</a>: plot-ready evidence (<a href="assets/figures/{name}/source_plot.py">source plot</a>; <a href="assets/figures/{name}/render.json">report render</a>)</li>\n'
body+='''</ul><p>Cluster population root: <code>/shared/artifacts/silico/experiments/_flat/exp_01m9kangnhfh1r3qp45ch021ht</code>, with <code>mainC/</code>, <code>srp/</code> and <code>bank/</code>; cluster-only files are not included in this report snapshot.</p>
<h3>Prior experiment</h3><p id="prior-experiment">Round 7: [exp:exp_01m9jp40mzejsrypyv5jmyn53r], the starting certified populations and selection comparison.</p>
</section></body></html>'''
(APP/'index.html').write_text(body)
print(f'Built index.html with {len(figures)} Plotly displays; current Part R settings: {len(Rrows)}')
