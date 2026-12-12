"""Read-only structural and evidence checks for the round-5 report."""
from pathlib import Path
from html.parser import HTMLParser
import json, re, csv
import os
ROOT=Path(__file__).resolve().parents[1]
APP=Path(os.environ['SILICO_APP_DIR'])
WORKTREE=ROOT.parents[1]
page=(APP/'index.html').read_text()
class Check(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids=[]; self.refs=[]; self.sources=[]; self.briefs=0; self.specs=0; self.tables=0; self.figure_ids=[]
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        assert tag not in ['iframe','object','embed','base'], tag
        if a.get('id'): self.ids.append(a['id'])
        if a.get('data-sources'): self.sources.append(a['data-sources'])
        for k in ['href','src']:
            if k in a: self.refs.append(a[k])
        if a.get('class')=='figure-brief': self.briefs+=1
        if a.get('class')=='spec': self.specs+=1
        if a.get('class')=='figure': self.figure_ids.append(a['id'])
        if tag=='table': self.tables+=1
c=Check(); c.feed(page)
assert len(c.ids)==len(set(c.ids)), 'duplicate IDs'
for ref in c.refs:
    if ref.startswith('#'): assert ref[1:] in c.ids, ref
    else:
        assert not re.match(r'^(?:/|[a-z]+:)',ref), ref
        assert (APP/ref).is_file(), ref
for group in c.sources:
    assert len(group.split(';'))<=6
    for source in group.split(';'): assert (WORKTREE/source).is_file(), source
assert c.briefs==8 and c.tables==4 and c.specs==1, (c.briefs,c.tables,c.specs)
assert '—' not in page
assert 'Stage 2 was not run' in page
assert 'Not interpretable' in page and 'Not measured' in page
assert '2.534 × 10' in page and '2.793 × 10' in page
for raw in re.findall(r'<script type="application/json" class="figure-brief">(.*?)</script>',page,re.S):
    b=json.loads(raw); assert set(b)=={'claim','reader_check','expected','why_visual'}

def parse_plot(text):
    start=text.index('Plotly.newPlot(')+len('Plotly.newPlot(')
    text=text[start:].lstrip(); decoder=json.JSONDecoder(); out=[]
    for _ in range(4):
        val,n=decoder.raw_decode(text); out.append(val); text=text[n:].lstrip()
        if text.startswith(','): text=text[1:].lstrip()
    return out
expected_traces={'forger_channels':4,'forgery_curve':8,'coop_training':12,'fp_diagnosis':None}
reports=[]
for name in expected_traces:
    fragment=(ROOT/f'figures/{name}/{name}.html').read_text()
    id,traces,layout,config=parse_plot(fragment)
    assert id in c.ids
    embedded=parse_plot(page[page.index(f'Plotly.newPlot(                        "{id}"'):]) if f'Plotly.newPlot(                        "{id}"' in page else None
    assert embedded and embedded[1:]==[traces,layout,config], 'embedding differs from current bundle'
    if expected_traces[name]: assert len(traces)==expected_traces[name]
    for t in traces:
        assert t.get('type') in ['scatter','bar']
        assert len(t.get('x',[]))==len(t.get('y',[]))>0
    data=json.loads((ROOT/f'figures/{name}/data.json').read_text())
    if name=='forger_channels':
        for i,r in enumerate(data['rows']):
            for t,channel in zip(traces,['ver_me','ver_dr','nonver_T','nonver_O']):
                assert t['y'][i]==r['share_'+channel]
            assert abs(sum(t['y'][i] for t in traces)-r['n_wins']/r['n_agents'])<1e-12
        assert layout['yaxis']['range']==[0,1]
    if name=='forgery_curve':
        assert layout['xaxis']['type']=='log'
        for k,t in zip(['R4Vcert','FPcert','FPcert-w1000','FPcert-w2500'],traces[1::2]):
            rows=sorted([r for r in data['rows'] if r['config']==k],key=lambda r:r['eps'])
            assert t['x']==[r['eps'] for r in rows]
            assert t['y']==[r['success'] for r in rows]
    if name=='coop_training':
        for i,metric in enumerate(['cross_coop','a_me','Omax']):
            for j,k in enumerate(['R4Vcert','FPcert','FPcert-w1000','FPcert-w2500']):
                rows=sorted([r for r in data['rows'] if r['run']==k and r['metric']==metric],key=lambda r:r['step'])
                assert traces[4*i+j]['x']==[r['step'] for r in rows]
                assert traces[4*i+j]['y']==[r['value'] for r in rows]
        assert 'never exceeds about 0.43' not in fragment
    if name=='fp_diagnosis':
        assert sum(len(t['x']) for t in traces)==1024
        assert len(data['rows'])==1024
        actual=sorted((x,y,c[1]) for t in traces for x,y,c in zip(t['x'],t['y'],t['customdata']))
        expected=sorted((r['c'],r['cX'],r['u']) for r in data['rows'])
        assert actual==expected
        assert all('range' not in layout[k] or len(layout[k]['range'])==2 for k in layout if k.startswith('xaxis'))
    reports.append({'figure':name,'traces':len(traces),'observations_or_vertices':sum(len(t['x']) for t in traces),'height':layout.get('height'),'static_evidence_check':'passed'})
print(json.dumps({'result':'passed','source_groups':len(c.sources),'figures_and_tables':c.briefs,'tables':c.tables,'method_specs':c.specs,'local_references_checked':len(c.refs),'figure_checks':reports,'rendered_640px_check':'not run: no local browser available; parent/platform review required'},indent=2))
