"""Static source, plot, link and numeric consistency checks for the report."""
from pathlib import Path
from html.parser import HTMLParser
import csv
import hashlib
import json
import math
import re
import sys

APP=Path(__file__).resolve().parent
EXP=Path(sys.argv[1]).resolve()
ROOT=EXP.parents[1]
CONDS=['C1','C2','C3','C4','C2sg']
NAMES=['twobytwo_mid_radius','partial_perm','forgery_curve','fti_by_radius']
S=json.loads((EXP/'results/summary_by_condition.json').read_text())
COLORS=json.loads((EXP/'figures/entity_colors.json').read_text())
html=(APP/'index.html').read_text()
assert not re.search(r'''(?:src|href)\s*=\s*["']/|url\(\s*/|fetch\(\s*["']/''',html), 'Absolute URL path'
assert not re.search(r'<(?:iframe|object|embed|base)\b',html), 'Unsupported embedding'

class Page(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=set();self.links=[];self.values=[];self.in_script=False
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:
            assert a['id'] not in self.ids, 'Duplicate id';self.ids.add(a['id'])
        for k in ['href','src']:
            if k in a:self.links.append(a[k])
        if 'data-sources' in a:
            paths=a['data-sources'].split(';');assert len(paths)<=6
            for p in paths:assert (ROOT/p).is_file(),p
        if tag=='script':self.in_script=True
    def handle_endtag(self,tag):
        if tag=='script':self.in_script=False
    def handle_data(self,data):
        if not self.in_script:self.values.append(data)
p=Page();p.feed(html)
for link in p.links:
    if link.startswith('#'):assert link[1:] in p.ids,link
    elif not link.startswith('https://'):assert (APP/link).is_file(),link
for path in (APP/'assets/results').iterdir():
    assert path.read_bytes()==(EXP/'results'/path.name).read_bytes(),path.name
print('PASS: paths, fragments, source chains, relative assets, result-copy identity')

# The page uses app-only layout repairs of parent-owned bundle fragments.
dec=json.JSONDecoder()
def parse_plot(fragment):
    i=fragment.index('Plotly.newPlot(')+len('Plotly.newPlot(')
    args=[]
    for _ in range(4):
        while fragment[i].isspace() or fragment[i]==',':i+=1
        v,n=dec.raw_decode(fragment[i:]);args.append(v);i+=n
    return args
plots={}
for name in NAMES:
    fragment=(APP/'assets/figures'/(name+'.html')).read_text()
    assert fragment in html, name+' fragment differs'
    div,traces,layout,config=parse_plot(fragment)
    _,original,_,_=parse_plot((EXP/'figures'/name/(name+'.html')).read_text())
    for t,o in zip(traces,original):
        for key in ['x','y','error_y','customdata','marker','line']:
            assert t.get(key)==o.get(key),(name,key,'changed from parent bundle')
    assert len(traces)==5,name
    assert config.get('responsive') is True
    assert not layout.get('width'),name+' has fixed width'
    for c,t in zip(CONDS,traces):
        assert len(t['x'])==len(t['y'])>0,name
        assert t.get('marker',{}).get('color')==COLORS[c] or t.get('line',{}).get('color')==COLORS[c],c
        assert all(math.isfinite(v) for v in t['y'])
        if name!='fti_by_radius':assert all(0<=v<=1 for v in t['y'])
    plots[name]=(traces,layout,config)
    print('PASS:',name,'five nonempty traces, preserved colours, fluid width, responsive config; height',layout.get('height'))

for c,t in zip(CONDS,plots['twobytwo_mid_radius'][0]):
    cells=S[c]['twobytwo']['by_radius']['0.05']['main']['cells']
    for j,k in enumerate(['pres_near','def_near','pres_perm','def_perm']):
        assert t['y'][j]==cells[k]['mean']
for c,t in zip(CONDS,plots['partial_perm'][0]):
    for x,y in zip(t['x'],t['y']):assert y==S[c]['basic']['partial_perm'][str(x)]['mean']
for c,t in zip(CONDS,plots['forgery_curve'][0]):
    assert t['y']==[r['mean'] for r in S[c]['forger']['success_curve']]
for c,t in zip(CONDS,plots['fti_by_radius'][0]):
    for x,y in zip(t['x'],t['y']):assert y==S[c]['twobytwo']['by_radius'][str(float(x/100))]['main']['fti']['mean']
print('PASS: all 100 plotted y-values match source summary; trace values, errors and colours unchanged from parent bundles')

# All generated table means and CI strings come directly from the CSV.
rows=list(csv.DictReader((EXP/'results/slide33_table.csv').open()))
for r in rows:
    for c in CONDS:
        if r[c+'_mean']:
            v=format(float(r[c+'_mean']),'.4g');lo=format(float(r[c+'_lo']),'.4g');hi=format(float(r[c+'_hi']),'.4g')
            assert f'<td title="95% CI [{lo}, {hi}]">{v}</td>' in html
print('PASS: 89 table means and 178 interval endpoints match slide33_table.csv')

# Validate hard-coded narrative measurements against explicitly named sources.
f=lambda x:format(float(x),'.4g')
checks={
 'permutation gap lower':(min(S[c]['basic']['perm_gap']['mean'] for c in CONDS if c!='C3'),'0.9365'),
 'permutation gap upper':(max(S[c]['basic']['perm_gap']['mean'] for c in CONDS if c!='C3'),'0.9795'),
 'partial k2 lower':(min(S[c]['basic']['partial_perm']['2']['mean'] for c in CONDS if c!='C3'),'0.8321'),
 'partial k2 upper':(max(S[c]['basic']['partial_perm']['2']['mean'] for c in CONDS if c!='C3'),'0.9093'),
 'partial k32 C2':(S['C2']['basic']['partial_perm']['32']['mean'],'0.03564'),
 'clone error lower':(min(S[c]['clone']['heldout_mean_dP_median'] for c in CONDS),'0.001688'),
 'clone error upper':(max(S[c]['clone']['heldout_mean_dP_median'] for c in CONDS),'0.009223'),
 'clone trust C3':(S['C3']['clone']['p_agent_to_clone_passed']['mean'],'0.05767'),
 'agreement lower':(min(S[c]['basic']['cross_seed_agree']['mean'] for c in CONDS),'0.7863'),
 'agreement upper':(max(S[c]['basic']['cross_seed_agree']['mean'] for c in CONDS),'0.9917'),
}
post=json.loads((EXP/'results/post_stats.json').read_text())
checks['distance k2 C2']=(post['partial_perm_distance']['C2']['2']['mean'],'0.4252')
checks['distance k32 C2']=(post['partial_perm_distance']['C2']['32']['mean'],'1.396')
for key,(value,expected) in checks.items():assert f(value)==expected,(key,value,expected)
assert all(S[c]['clone']['pass_rate']==1 for c in CONDS)
print('PASS: 12 narrative measurements and all-clone pass statement traced')

if '--render' in sys.argv:
    import plotly.graph_objects as go
    out=APP/'assets/review';out.mkdir(parents=True,exist_ok=True)
    for name,(traces,layout,config) in plots.items():
        fig=go.Figure(data=traces,layout=layout)
        fig.write_image(str(out/(name+'.png')),width=640,height=layout['height'],scale=1)
        print('RENDERED:',name,'at 640 CSS pixels')
