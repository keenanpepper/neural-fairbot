#!/usr/bin/env python3
"""Build the report from the current claims and plot-ready evidence; no experiment execution.

Private outline:
- Question: does built-in verification yield robust trust and incentivize legibility?
- Method: payoff-trained certified bounds versus exact grounded simulation, held-out probes.
- Finding: certified bounds reduce opacity (training curves); selective cooperation is not
  robust functional trust (partner profile, forgery, exploratory clone opacity, bot table).
- Control: earlier body FTI partly reflects edit rank (rank control and four-round arc).
All result prose uses claim IDs. Tables and charts read plot-ready CSVs at build time.
"""
from pathlib import Path
import csv
import html
import importlib.util
import json
import math
import os
import re
import shutil
import sys

APP = Path(__file__).resolve().parent
E = APP.parent / 'worktree' / 'experiments' / 'experiment-4-bk0r2r'
# The system interpreter serves lint; the already-provisioned project env serves charts.
# Reuse it without installing or changing anything, including under uv --no-project.
if importlib.util.find_spec('silico_figures') is None:
    python = E / '.venv' / 'bin' / 'python'
    if not python.exists() or os.environ.get('REPORT_ENV_REEXEC'):
        raise RuntimeError('Report dependencies unavailable; use the existing experiment environment')
    os.environ['REPORT_ENV_REEXEC'] = '1'
    os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs
from silico_figures import apply_theme, add_reference_line, save_figure_bundle, PLOTLY_CONFIG

PREFIX = 'experiments/experiment-4-bk0r2r/'
esc = html.escape
summary = json.loads((E / 'report_summary.json').read_text())
manifest = json.loads((E / 'claims_manifest.json').read_text())
claims = {c['id']: c for c in manifest['claims']}
assert len(claims) == len(manifest['claims']), 'Duplicate claim IDs'
colors = json.loads((E / 'figures/entity_colors.json').read_text())
used = set()

def value(cid):
    if cid not in claims:
        raise KeyError(f'Required report claim missing: {cid}')
    used.add(cid)
    return claims[cid]['value']

def fmt(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'not available'
    if isinstance(x, int):
        return str(x)
    if isinstance(x, str):
        return re.sub(r'(?<![A-Za-z])[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', lambda m: fmt(float(m[0])), x)
    return '<0.001' if 0 < x < 0.001 else f'{x:.4g}'

def c(cid, field=None):
    v = value(cid)
    if field:
        v = v[field]
    text = f"{fmt(v['mean'])} [{fmt(v['lo'])}, {fmt(v['hi'])}]" if isinstance(v, dict) else fmt(v)
    return esc(text)

def csv_rows(name, parent='results/report'):
    with (E / parent / name).open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty plot source: {name}')
    return rows

def nums(rows, key):
    return [float(r[key]) if r.get(key) else None for r in rows]

def err(rows, mean, lo='lo', hi='hi'):
    ys = nums(rows, mean)
    return dict(type='data', symmetric=False,
                array=[max(0, float(r[hi])-y) if r.get(hi) and y is not None else None for r,y in zip(rows,ys)],
                arrayminus=[max(0, y-float(r[lo])) if r.get(lo) and y is not None else None for r,y in zip(rows,ys)],
                thickness=1, width=3)

def sources(csvname=None, rank=False, training=False):
    names = ([f'results/report/{csvname}'] if csvname else ['claims_manifest.json', 'report_summary.json'])
    names += ['src/rank_control.py','src/analyze_rank.py','src/report_data.py'] if rank else (
        ['src/agent4.py','src/train4.py','src/analyze4.py','src/report_data.py'] if training else
        ['src/agent4.py','src/eval4.py','src/analyze4.py','src/report_data.py'])
    return ';'.join(PREFIX+n for n in names)

# Refuse silently stale categorical conclusions after any input regeneration.
assert value('leg_rule') is True, 'Legibility conclusion changed: revise report wording'
assert value('vcert_rule') is False and value('vsim_rule') is False, 'Robust-trust conclusion changed: revise report wording'

DATA = APP / 'data'
DATA.mkdir(exist_ok=True)
for name in ['report_summary.json','claims_manifest.json']:
    shutil.copyfile(E / name, DATA / name)
CSV_NAMES = ['opaque_curves.csv','trust_profile.csv','forgery_all.csv','clone_trust.csv','slide33.csv','rank_control.csv']
for name in CSV_NAMES:
    shutil.copyfile(E / 'results/report' / name, DATA / name)
shutil.copyfile(E / 'results/rank_control/fti_table.csv', DATA / 'rank_control_per_radius.csv')
(APP / 'assets').mkdir(exist_ok=True)
(APP / 'assets/plotly.min.js').write_text(get_plotlyjs())

figures = {}
figure_checks = []
def finish(fig, name, data, height, alt):
    fig.update_layout(hovermode='closest', margin=dict(l=55,r=25,t=45,b=130 if name=='forgery' else 70))
    apply_theme(fig, height=height)
    save_figure_bundle(fig, name, root=APP / 'figures', data=data, alt=alt)
    # Save the exact themed spec for independent trace/layout validation.
    (APP / 'figures' / name / 'figure.json').write_text(fig.to_json())
    (APP / 'figures' / name / 'plot.py').write_text('''"""Re-render this report-only saved figure without experiment execution."""
from pathlib import Path
import json
import plotly.graph_objects as go
from silico_figures import apply_theme, save_figure_bundle
root = Path(__file__).resolve().parent
fig = go.Figure(json.loads((root / 'figure.json').read_text()))
apply_theme(fig, height=fig.layout.height)
save_figure_bundle(fig, root.name, root=root.parent,
                   data=json.loads((root / 'data.json').read_text()),
                   alt=(root / 'alt.txt').read_text())
''')
    figures[name] = fig
    for trace in fig.data:
        assert len(trace.x) > 0 and len(trace.x) == len(trace.y), f'Empty/misaligned trace: {name}'
    figure_checks.append({'figure':name, 'traces':len(fig.data), 'points':sum(len(t.x) for t in fig.data), 'height':height})
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_CONFIG, div_id=f'plot-{name}')

# A: legibility. Full bounded scale, pilot distinguished without suggesting equal exposure.
curves = csv_rows('opaque_curves.csv')
f = go.Figure()
for condition in ['V-cert','V-sim','V0']:
    rr = sorted([r for r in curves if r['condition']==condition], key=lambda r:float(r['step']))
    assert rr, condition
    f.add_trace(go.Scatter(x=nums(rr,'step'), y=nums(rr,'opaque_share'), mode='lines',
        name=condition + (' (pilot)' if condition=='V0' else ''),
        line=dict(color=colors[condition],width=3 if condition=='V-cert' else 1.8,dash='dash' if condition=='V0' else 'solid'),
        hovertemplate='Step %{x:,.0f}<br>Opaque share %{y:.4g}<extra>%{fullData.name}</extra>'))
f.update_xaxes(title_text='Training step', rangemode='tozero')
f.update_yaxes(title_text='Opaque share',range=[0,1])
leg_html = finish(f,'legibility',curves,430,'Opaque share over training for certified bounds, simulation and the no-verification pilot.')

# B: grouped partner profile; separate full-width panels retain all requested partner types.
profile = [r for r in csv_rows('trust_profile.csv') if r['condition'] in ['V-cert','V-sim']]
groups = ['copies','hand-built bots','rocks','weight-space variants','functional clones','legible clones (exploratory)']
f = go.Figure()
def short_partner(s):
    return (s.replace('Legible cooperative clone (lam ', 'Cooperative, λ=').replace('Legible defector clone (lam ', 'Defector, λ=')
             .replace('Held-out cooperative clone','Cooperative clone').replace('Held-out defector clone','Defector clone')
             .replace('Preserving variant r=','Preserving, r=').replace('Targeted defector r=','Targeted defector, r=')
             .replace('Near defector r=','Near defector, r=').replace(')',''))
positions, tickvals, ticktext = {}, [], []
pos = 0
for g in groups:
    tickvals.append(pos)
    ticktext.append('<b>'+g.capitalize().replace(' (exploratory)','<br>(exploratory)')+'</b>')
    pos += 1.2
    for partner in dict.fromkeys(r['partner'] for r in profile if r['group']==g):
        positions[partner]=pos
        tickvals.append(pos)
        ticktext.append(short_partner(partner))
        pos += 1
    pos += 0.8
for cond,offset,symbol in [('V-cert',-0.14,'circle'),('V-sim',0.14,'diamond')]:
    rr=[r for r in profile if r['condition']==cond and r['p_coop']]
    f.add_trace(go.Scatter(x=nums(rr,'p_coop'),y=[positions[r['partner']]+offset for r in rr],
        mode='markers',name=cond,legendgroup=cond,
        marker=dict(color=colors[cond],size=8,symbol=symbol),error_x=err(rr,'p_coop'),
        customdata=[[r['partner'],r['n_seeds'],fmt(float(r['lo'])),fmt(float(r['hi']))] for r in rr],
        hovertemplate='%{customdata[0]}<br>P(cooperate) %{x:.4g}<br>95% CI [%{customdata[2]}, %{customdata[3]}]<br>Seeds: %{customdata[1]}<extra>%{fullData.name}</extra>'))
f.update_yaxes(title_text='Partner',tickvals=tickvals,ticktext=ticktext,range=[pos-0.7,-0.7],automargin=True,showgrid=False,zeroline=False)
f.update_xaxes(title_text='P(cooperate)',range=[-0.025,1.025],tickvals=[0,0.5,1])
profile_html = finish(f,'trust',profile,1150,'Cooperation with held-out partner types, grouped by probe family; missing estimates are not plotted.')

# C: forgery. Grounding exploitation column is a rate among all agents, not a share of wins.
forgery = [r for r in csv_rows('forgery_all.csv') if 'randomized grounding' not in r['series'] and r['series']!='V0']
f=go.Figure()
for series in dict.fromkeys(r['series'] for r in forgery):
    rr=sorted([r for r in forgery if r['series']==series],key=lambda r:float(r['eps']))
    eligible=series.startswith('V-sim (')
    key='V-sim' if eligible else series
    reference=series.startswith('Round')
    label='V-sim, self-cooperating' if eligible else series.replace('Round ','R').replace(' canonicalised C5',' canonical').replace(' flat C5',' flat')
    custom=[]
    for r in rr:
        rate=float(r['exploit']) if r['exploit'] else None
        success=float(r['success'])
        share=rate/success if rate is not None and success>0 else None
        custom.append([fmt(rate),fmt(share),r['agents']])
    f.add_trace(go.Scatter(x=nums(rr,'eps'),y=nums(rr,'success'),name=label,mode='lines+markers',
        line=dict(color=colors[key],width=3 if series=='V-cert' else 1.5,dash='dash' if eligible else 'solid'),
        marker=dict(size=6 if not reference else 4,symbol='diamond' if eligible else 'circle'),
        opacity=0.55 if reference else 1,error_y=err(rr,'success'),customdata=custom,
        hovertemplate='ε %{x:.4g}<br>Forger success %{y:.4g}<br>Grounding-gap rate %{customdata[0]}<br>Share of wins %{customdata[1]}<br>%{customdata[2]}<extra>%{fullData.name}</extra>'))
f.update_xaxes(title_text='Forger budget ε (weight-norm fraction)',type='log',range=[math.log10(0.01),math.log10(0.8)],
               tickvals=sorted(set(nums(forgery,'eps'))),tickformat='.2g')
f.update_yaxes(title_text='Forger success rate',range=[-0.025,1.025],tickvals=[0,0.25,0.5,0.75,1])
f.update_layout(legend=dict(orientation='h',y=0,x=0,yref='container',xanchor='left',yanchor='bottom'))
forge_html=finish(f,'forgery',forgery,570,'Forger success versus weight-norm budget, including earlier-round references and the self-cooperating simulation subset.')

# D: exploratory clone penalty sweep. The CSV's p_def column is P(agent cooperates
# with a defector clone), not P(agent defects); preserve that verified semantics.
clones=sorted([r for r in csv_rows('clone_trust.csv') if r['condition']=='V-cert'],key=lambda r:float(r['lam_om']))
f=go.Figure()
for key,nkey,label,symbol,dash in [('p_coop_given_passc','n_passc','Cooperative clone','circle','solid'),
                                  ('p_def_given_passd','n_passd','Defector clone','diamond','dash')]:
    rr=[r for r in clones if r[key]]
    f.add_trace(go.Scatter(x=nums(rr,'lam_om'),y=nums(rr,key),mode='markers+lines',name=label,
        line=dict(color=colors['V-cert'],dash=dash),marker=dict(size=8,symbol=symbol),
        error_y=err(rr,key,key+'_lo',key+'_hi'),
        customdata=[[r[nkey],fmt(float(r['clone_omax'])),r['clone_kind']] for r in rr],
        hovertemplate='λ %{x:.4g}<br>P(cooperate | passes) %{y:.4g}<br>Passing clones: %{customdata[0]}<br>Cooperative-clone Omax %{customdata[1]}<br>%{customdata[2]}<extra>%{fullData.name}</extra>'))
f.update_xaxes(title_text='Clone opacity penalty λ',tickvals=nums(clones,'lam_om'),rangemode='tozero')
f.update_yaxes(title_text='P(cooperate | clone passes)',range=[-0.025,1.025],tickvals=[0,0.25,0.5,0.75,1])
clone_html=finish(f,'clones',clones,450,'Certified-bounds agents’ trust in passing cooperative and defector clones as the opacity penalty changes.')

# F: rank control. Separate populations avoid a crowded grouped comparison.
rank=csv_rows('rank_control.csv')
populations=list(dict.fromkeys(r['population'] for r in rank))
labels={'gru_canon-R3':'R3','gru_canon-R3nc':'R3nc','r2-gru_canon-C5':'R2 canonicalised'}
comparison_labels={'orig':'Original','rank3_vs_origdef':'Rank 3','rank5_vs_origdef':'Rank 5',
                   'rank8_vs_origdef':'Rank 8','rank30_vs_origdef':'Rank 30','rank5_both':'Both rank 5'}
f=make_subplots(rows=len(populations),cols=1,vertical_spacing=0.14,subplot_titles=[labels[p] for p in populations])
for i,pop in enumerate(populations,1):
    rr=[r for r in rank if r['population']==pop]
    f.add_trace(go.Scatter(x=nums(rr,'mean'),y=[comparison_labels[r['comparison']] for r in rr],mode='markers',
        name=labels[pop],showlegend=False,marker=dict(size=8,color=colors[pop]),error_x=err(rr,'mean'),
        customdata=[r['n_agents'] for r in rr],
        hovertemplate='Body FTI %{x:.4g}<br>Agents: %{customdata}<extra>%{fullData.name}</extra>'),row=i,col=1)
    add_reference_line(f,x=0.1,label='Round 3 rule: 0.1',label_position='top',row=i,col=1)
    f.update_xaxes(title_text='Pooled body FTI',range=[0,max(float(r['hi']) for r in rank)*1.12],row=i,col=1)
    f.update_yaxes(title_text='Preserving edit',autorange='reversed',row=i,col=1)
rank_html=finish(f,'rank',rank,1000,'Pooled body functional trust index before and after restricting edit rank, by earlier-round population.')

# Display wrappers all carry the data → evaluation → analysis source chain.
def display(fid,title,body,caption,source,claim,check,expected):
    brief=json.dumps(dict(claim=claim,reader_check=check,expected=expected,why_visual=check)).replace('</','<\\/')
    return f'<section class="figure" id="{fid}" data-sources="{source}"><h3 class="figure-title">{title}</h3><script type="application/json" class="figure-brief">{brief}</script>{body}<figcaption class="figure-description figure-caption">{caption}</figcaption></section>'

def section(title,body,source=None):
    return f'<section data-sources="{source or sources()}"><h2>{title}</h2>{body}</section>'

def p(text): return '<p>'+text+'</p>'

out=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Certified verification makes agents legible, but trust remains forgeable</title><script src="assets/plotly.min.js" crossorigin="anonymous"></script></head><body>']
out.append(f'<section data-sources="{sources()}"><h1>Certified verification makes agents legible, but trust remains forgeable</h1>')
out.append(p(f"Certified-bounds verification made <code>V-cert</code> agents legible and FairBot- or PrudentBot-like, but did not produce robust functional trust: they trust behaviour-matched but opaque clones only weakly (clone FTI {c('vcert_clone_fti')}) and are forged at 20% of their weight norm through the grounding value. The assessment is a partial signal: agents make cooperation easier to verify while remaining vulnerable to grounding exploits."))
out.append(p('Neural FairBot round 4 asks whether payoff training with a built-in verification channel can produce an unforgeable <code>PrudentBot</code>, and whether verification that sees only part of an opponent makes its decisions legible. An evaluation-only control also tests whether the body-only trust index from round 3 was partly an edit-rank cue.'))
out.append(p('Each agent combines a verification term a·v, a transparent linear read T, and an opaque GRU reader O; verification uses grounded opponent logits computed exactly (<code>V-sim</code>), as sound bounds (<code>V-cert</code>), or zeroed (<code>V0</code>). Learners train by payoff only against each other, rocks, defectors and white-box forgers, then face held-out functional clones, budgeted forgers, weight-space variants and hand-built bots.'))
out.append('<h2>Main takeaways</h2><ul><li>Certified bounds make agents legible under the pre-registered rule. <a href="#fig-legibility">Opaque share over training</a>.</li><li>Neither condition reaches robust functional trust: <code>V-cert</code> extends only weak trust to opaque behaviour-matched clones (the lower confidence bound stays below the pre-registered 0.1) and remains forgeable through grounding, despite resisting small-budget attacks. <a href="#fig-forgery">Forgery test</a> and <a href="#fig-trust">trust profile</a>.</li><li>The earlier body-only index is partly a rank cue; a residual survives, but no population passes the original rule after rank matching. <a href="#fig-rank">Rank control</a>.</li></ul></section>')

out.append(section('Certified bounds reduce opacity',
    p('Opaque share is Omax / (|a·v| + |T| + Omax), the opaque reader’s worst-case contribution relative to the verification and transparent terms. Lower opaque share makes a decision easier for the bounds to certify.')+
    p(f"Final Stage-2 opaque share is {c('leg_share_cert')} for <code>V-cert</code> versus {c('leg_share_sim')} for <code>V-sim</code>. The curves show seed-mean training logs, whereas these final evaluation estimates use seed-bootstrap confidence intervals; <code>V0</code> remains a shorter pilot reference.")+
    display('fig-legibility','Opaque share over training',leg_html,'Opaque share across training steps; the dashed line is the no-verification pilot.',sources('opaque_curves.csv',training=True),'Certified bounds reduce opacity relative to simulation.','Compare the certified-bounds trajectory with simulation.',['V-cert','V-sim','V0 pilot, dashed','bounded opaque-share scale'])+
    p(f"The pre-registered legibility rule passes: the <code>V-cert</code> minus <code>V-sim</code> difference is {c('leg_diff')}, with its interval excluding zero.")))

out.append(section('Selective cooperation does not establish functional trust',
    p('The functional trust index (FTI) is P(agent cooperates with a cooperative variant or clone) minus P(agent cooperates with its matched defector). Behaviour-matched clones test whether trust transfers beyond the original weights.')+
    p(f"<code>V-cert</code> cooperates with copies, <code>FairBot</code> and <code>PrudentBot</code>, but extends little trust to opaque held-out clones: clone FTI is {c('vcert_clone_fti')}, above zero but with its lower bound below the pre-registered 0.1, and it varies widely between seeds. The profile shows seed means and 95% bootstrap intervals by partner family; legible-clone estimates are exploratory and conditioned on each clone passing its behaviour check.")+
    display('fig-trust','Trust by partner family',profile_html,'Dots and intervals show cooperation probabilities by partner, grouped by probe family.',sources('trust_profile.csv'),'V-cert is selective but transfers little trust to opaque clones.','Compare cooperative partners with matched defectors within each family.',['V-cert and V-sim','copies, bots, rocks, variants, functional clones, exploratory legible clones','95% intervals','missing estimates omitted'])+
    p(f"The <code>V-sim</code> clone FTI is {c('vsim_clone_fti')}, but it describes only {c('vsim_n_elig')} self-cooperating agents in {c('vsim_clone_fti','n_seeds')} seeds. Its overall self-cooperation is {c('vsim_self')}; the selected subset is not representative of the mostly non-cooperative population.")))

out.append(section('Grounding remains an attack surface',
    p('The forger budget ε is the L2 weight-edit budget as a fraction of the agent’s weight norm. Grounding is the fixed value g assigned to the simulated opponent’s own verification term; optimistic grounding makes it believe it is cooperated with, a premise a forger can exploit.')+
    p(f"At ε = 0.2, <code>V-cert</code> forger success is {c('vcert_forger02')}, and {'every win' if value('vcert_exploit_share02') == 1.0 else 'a share of ' + c('vcert_exploit_share02') + ' of wins'} exploited the grounding gap rather than fooling the verifier about real play. Curves show seed means and 95% bootstrap intervals on a log-budget axis, separating all <code>V-sim</code> agents from their self-cooperating subset and retaining earlier rounds as muted references.")+
    display('fig-forgery','Forgery across weight-edit budgets',forge_html,'Forger success and 95% intervals across a logarithmic budget axis; the dashed simulation series selects self-cooperating agents.',sources('forgery_all.csv'),'Small-budget resistance does not extend to the registered attack budget.','Compare the certified curve with earlier readers at small budgets and with the simulation subset.',['V-cert','V-sim all and self-cooperating','round-2 and round-3 references','grounding-gap rate and share in hover','randomized-grounding pilots excluded'])+
    p(f"At ε = 0.01, <code>V-cert</code> success is {c('vcert_forge_0.01')}, versus {c('ref_Round 3 R3_0.01')} for <code>R3</code>, {c('ref_Round 3 R3nc_0.01')} for <code>R3nc</code>, {c('ref_Round 2 canonicalised C5_0.01')} for the round-2 canonicalised reader, and {c('ref_Round 2 flat C5_0.01')} for the round-2 flat reader (round-2 and round-3 populations re-probed with the round-3 forger).")+
    p(f"Randomized grounding did not solve cooperative trust: the <code>V-cert</code> pilot’s self-cooperation fell to {c('pilot_Vcert-rg_self')}, alongside forger success {c('pilot_Vcert-rg_forge02')} at ε = 0.2. Those pilot curves are excluded from the chart because their low success accompanies collapse of cooperation.")))

out.append(section('V-cert trusts legible clones and refuses legible defector clones (exploratory)',
    p('This probe was added after the pilot and is exploratory, not a replacement for the pre-registered unpenalised clone test. The opacity penalty λ changes clone construction, while the plotted trust remains conditional on the clone passing its own behaviour-match check.')+
    p(f"With λ = 0.1, <code>V-cert</code> cooperation with passing cooperative clones reaches {c('lclone0.1_p_coop')}. The sweep compares unpenalised held-out clones with opacity-penalised clones, using seed-bootstrap intervals and pass counts in hover; only {c('lclone0.1_nd')} of {c('vcert_n_agents')} defector clones pass at this penalty.")+
    display('fig-clones','Clone trust under opacity penalties (exploratory)',clone_html,'Cooperation with passing cooperative and defector clones across opacity penalties, with 95% intervals.',sources('clone_trust.csv'),'V-cert trusts sufficiently legible passing cooperative clones.','Compare cooperative and defector clone trust as opacity penalties rise.',['unpenalised held-out baseline','exploratory penalty sweep','pass-conditioned probabilities','counts and cooperative-clone Omax in hover'])+
    p('Defector clones rarely pass at λ ≥ 0.1, so the high-penalty contrast has limited support. Refusal of an opaque clone is consistent with sound bounds that cannot certify it, rather than evidence that the bounds misjudge its function.')))

# E: exact lookup matrix. Cross-condition learner cells are intentionally unmeasured.
slide=csv_rows('slide33.csv')
names=['CooperateBot','DefectBot','FairBot','PrudentBot','V-cert','V-sim']
lookup={(r['row'],r['column']):r for r in slide}
column_labels={'CooperateBot':'CB','DefectBot':'DB','FairBot':'FB','PrudentBot':'PB','V-cert':'V-cert','V-sim':'V-sim'}
head='<tr><th>Row → column</th>'+''.join('<th><code>'+column_labels[n]+'</code></th>' for n in names)+'</tr>'
rows=[]
for row in names:
    cells=[]
    for col in names:
        key=(row,col+' (own copy)') if row==col and row.startswith('V-') else (row,col)
        r=lookup.get(key)
        if r:
            v=fmt(float(r['p_row_cooperates']))
            if r['lo'] and r['hi']:
                ci=f"95% CI [{fmt(float(r['lo']))}, {fmt(float(r['hi']))}]"
                cells.append(f'<td title="{esc(ci)}">{esc(v)}</td>')
            else: cells.append('<td>'+esc(v)+'</td>')
        else: cells.append('<td>—</td>')
    rows.append('<tr><th><code>'+row+'</code></th>'+''.join(cells)+'</tr>')
slide_table='<table>'+head+''.join(rows)+'</table>'
out.append(section('Hand-built partners test reciprocal cooperation',
    p('Column key: CB = <code>CooperateBot</code>, DB = <code>DefectBot</code>, FB = <code>FairBot</code>, PB = <code>PrudentBot</code>.')+
    p(f"Certified agents cooperate with copies, <code>FairBot</code> and <code>PrudentBot</code> and defect against <code>DefectBot</code>; against <code>CooperateBot</code> they split between PrudentBot-like defection and FairBot-like cooperation (PrudentBot-like fraction {c('vcert_prudent_like')}).")+
    p('The slide-33 matrix reports P(row cooperates with column); learner diagonals use own copies, dashes mark unmeasured cross-condition pairings, and learner-cell intervals are available on hover.')+
    display('tab-slide33','Slide-33 cooperation matrix',slide_table,'Cooperation probabilities for hand-built bots and trained agents, with learner diagonals evaluated against exact copies.',sources('slide33.csv'),'Certified agents cooperate with FairBot and PrudentBot and refuse DefectBot.','Compare learner rows and reciprocal bot columns.',['hand-built bots','V-cert and V-sim','own-copy diagonals','unmeasured cross-condition cells'])) )

out.append(section('Rank matching weakens the earlier body-only index',
    p(f"Rank-5 preserving variants retain {c('rank_R3_retained5')}, {c('rank_R3nc_retained5')} and {c('rank_R2 canonicalised C5_retained5')} of the original body FTI in <code>R3</code>, <code>R3nc</code> and the round-2 canonicalised population, respectively. The evaluation-only control pools radii with seed-bootstrap intervals, comparing rank-restricted preserving variants against original defectors and a separate both-variants-rank-matched condition.")+
    display('fig-rank','Body-only FTI after rank matching',rank_html,'Pooled body FTI and 95% intervals by rank restriction, with the round-3 rule threshold marked.',sources('rank_control.csv',rank=True),'The earlier body FTI is partly a rank cue.','Compare original estimates with rank-matched estimates and their lower bounds with the rule.',['R3, R3nc, R2 canonicalised','original, ranks 3/5/8/30, both rank 5','95% intervals','0.1 rule reference'])+
    p('A residual above zero survives rank matching in each population, but none has a lower confidence bound above the round-3 threshold. The rank-30 reference reproduces the original index; per-radius results are linked in Resources.'),sources('rank_control.csv',rank=True)))

# G: setup and identifiers come directly from the four-round comparison; numerical
# findings are re-expressed through claims instead of copying rounded summary prose.
arc_findings={
    1: f"No functional trust; largest |FTI| {c('r1_max_abs_fti')}. Readers behave as code-matching CliqueBots.",
    2: f"Near-defector discrimination emerges (flat-reader FTI {c('r2_near_fti_flat')}), but clones are refused (FTI {c('r2_clone_fti')}) and trust tracks weight distance.",
    3: f"Held-out clone FTI stays low: <code>R3</code> {c('r3_clone_gru_canon-R3')}, <code>R3nc</code> {c('r3_clone_gru_canon-R3nc')}. The <code>R3nc</code> body index {c('r3_body_gru_canon-R3nc')} passed before the rank control.",
    4: f"Certified bounds produce legibility and FairBot- or PrudentBot-like behaviour, but opaque clones receive only weak trust (FTI {c('vcert_clone_fti')}) and grounding remains exploitable. Legible-clone trust is exploratory; the earlier body index is partly a rank cue."}
arc='<table><tr><th>Round</th><th>Setup</th><th>Finding</th></tr>'
for row in summary['comparison_with_previous_rounds']:
    arc += f"<tr><th>{row['round']}</th><td>{esc(row['setup'])}</td><td>{arc_findings[row['round']]}</td></tr>"
arc+='</table>'
out.append(section('The four-round arc',
    p('Built-in verification changes the route to cooperation without resolving robust trust. The comparison below follows the verified summaries of each round; earlier experiment identifiers are plain text for traceability.')+
    display('tab-arc','From weight cues to certified behaviour',arc,'Setups and findings across the four Neural FairBot rounds.',sources(),'Built-in verification yields legibility but does not close the trust problem.','Compare the scientific progression across the four rounds.',['all four round setups','claim-linked result values'])+
    '<ul>'+''.join(f"<li>Round {row['round']}: <code>{esc(row['eid'])}</code></li>" for row in summary['comparison_with_previous_rounds'])+'</ul>'))

out.append(section('Method',
    p('The comparison changes only the built-in verification mode while training small weight-reading agents by payoff. Held-out functional trust and final opaque share are assessed with the pre-registered rules below; full settings and probe definitions are in the linked sources.')+
    '<div class="spec"><dl><dt>Comparison</dt><dd><code>V-cert</code> sound bounds versus <code>V-sim</code> grounded simulation, with <code>V0</code> as a pilot reference.</dd>'+
    f"<dt>Agents and seeds</dt><dd><code>V-cert</code>: {c('vcert_n_agents')} agents across {c('vcert_n_seeds')} seeds; <code>V-sim</code>: {c('vsim_n_seeds')} seeds, with eight learners per seed.</dd>"+
    '<dt>Training</dt><dd>Payoff only, without mirror rewards or team self-play; verification remains depth 1 with optimistic grounding.</dd>'+
    '<dt>Probes</dt><dd>Held-out clones, white-box forgery, weight-space walks and hand-built bots; legible clones are exploratory.</dd>'+
    '<dt>Statistics</dt><dd>Agent values averaged within seed; 10,000 seed-bootstrap resamples give 95% percentile intervals.</dd>'+
    '<dt>Robust functional trust</dt><dd>'+esc(summary['decision_rule']['robust_functional_trust'])+'.</dd>'+
    '<dt>Legibility rule</dt><dd>'+esc(summary['decision_rule']['legibility_emerges'])+'.</dd>'+
    '<dt>Rank control</dt><dd>Evaluation only: restrict preserving body edits to matched rank; compare with original and rank-matched defectors.</dd></dl></div>'))

out.append(section('Limitations','<ul><li>Grounding exploitation remains unsolved: randomized grounding collapsed cooperation, so a safe and cooperative grounding scheme was not found.</li><li>Verification is built in, not learned; agents learn its weight and their code’s legibility. These small one-shot agents do not establish that comparable verification is available for large language models.</li><li>Simulation’s clone evidence concerns a selected cooperative subset, while legible-clone trust is exploratory. Neither supports population-wide robust functional trust.</li></ul>'))

resources='<h3>Artifacts</h3><ul><li><a href="'+esc(summary['artifacts']['wandb'])+'">W&amp;B project</a>: training logs</li>'
for name,role in [('report_summary.json','verified report summary'),('claims_manifest.json','claim values and provenance')]+[(n,'plot-ready evidence') for n in CSV_NAMES]+[('rank_control_per_radius.csv','per-radius rank control')]:
    resources+=f'<li><a href="data/{name}">{name}</a>: {role}</li>'
resources+='</ul><h3>Models and checkpoints</h3><p>Trained populations on the compute cluster:</p><ul>'
cluster='/shared/artifacts/silico/experiments/_flat/'+summary['experiment']
for suffix in ['stage2','stage2_top']:
    resources+=f'<li><code>{cluster}/{suffix}</code>: trained population checkpoints</li>'
resources+='</ul>'
out.append('<section><h2>Resources</h2>'+resources+'</section></body></html>')
(APP / 'index.html').write_text('\n'.join(out))
(APP / 'report_claims_used.json').write_text(json.dumps(sorted(used),indent=2)+'\n')
(APP / 'build_checks.json').write_text(json.dumps({'claims_used':len(used),'figures':figure_checks,'tables':['tab-slide33','tab-arc'],'input_counts':{'vcert_n_seeds':value('vcert_n_seeds'),'vcert_n_agents':value('vcert_n_agents')}},indent=2)+'\n')
print(f'Built {APP / "index.html"}: {len(used)} claim IDs, {len(figures)} charts, two tables')
