"""Read-only evidence checks; render inspection images only within the app tree."""
from pathlib import Path
import json, re, sys
import plotly.graph_objects as go
APP=Path(__file__).resolve().parent
E=APP.parent/'worktree/experiments/experiment-2-3sx715'
text=(APP/'index.html').read_text()
names=['fti_by_config','near_fti_by_radius','trust_by_distance','forgery_curve_rounds']
checks=[]
for name in names:
    fragment=(E/'figures'/name/(name+'.html')).read_text()
    assert fragment in text, name+' fragment changed'
    tail=fragment.split('Plotly.newPlot(',1)[1].lstrip()
    dec=json.JSONDecoder(); ident,end=dec.raw_decode(tail); tail=tail[end:].lstrip().lstrip(',').lstrip()
    traces,end=dec.raw_decode(tail); tail=tail[end:].lstrip().lstrip(',').lstrip()
    layout,end=dec.raw_decode(tail)
    for trace in traces:
        assert len(trace['x'])==len(trace['y']) and len(trace['x'])>0
    assert layout['xaxis']['title']['text']
    assert layout['yaxis']['title']['text']
    fig=go.Figure(data=traces,layout=layout)
    (APP/'validation').mkdir(exist_ok=True)
    png=APP/'validation'/f'{name}-640.png'
    # White backdrop only for inspection screenshots, not the embedded chart.
    fig.update_layout(paper_bgcolor='white',plot_bgcolor='white')
    fig.write_image(str(png),width=640,height=layout['height'],scale=1)
    checks.append({'figure':name,'traces':len(traces),'nonempty':True,'embedded_unchanged':True,'inspection_width':640})
assert len(re.findall('class="figure-brief"',text))==4
assert '<style' not in text and '<iframe' not in text and '<base' not in text
assert not re.search(r'(?:src|href)=[\"\']/|url\(/|\$SILICO|artifact://',text)
for x in re.findall(r'data-sources="([^"]*)"',text):
    assert len(x.split(';'))<=6
    for p in x.split(';'): assert (APP.parent/'worktree'/p).is_file(),p
ids=re.findall(r'\bid="([^"]+)"',text)
assert len(ids)==len(set(ids))
for target in re.findall(r'href="#([^"]+)"',text): assert target in ids
claims={c['id']:c for c in json.loads((E/'claims_manifest.json').read_text())['claims']}
ledger=json.loads((APP/'numeric_claims.json').read_text())
for record in ledger['claims']+ledger['plotted_claims']:
    if record['claim_id']: assert record['claim_id'] in claims
    assert (APP.parent/'worktree'/record['source']).is_file()
checks.append({'static':'sources, fragments, IDs, relative paths, forbidden markup: passed','numeric_prose_table_entries':len(ledger['claims']),'numeric_plot_entries':len(ledger['plotted_claims']),'manifest_ids_valid':True})
(APP/'validation'/'checks.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
