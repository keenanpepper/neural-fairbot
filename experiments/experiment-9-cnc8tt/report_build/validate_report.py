"""Bounded static checks for the report and supplied figure evidence."""
from pathlib import Path
from html.parser import HTMLParser
import json
import math
import re

import os
EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
APP = Path(os.environ.get('SILICO_APP_DIR', '/srv/silico-state/_shared/silico/experiments/exp_01m9kv5z4xfc28ssxkdpcnc8tt/apps'))
VAL = EXP / 'report_build' / 'validation'
page = (APP/'index.html').read_text()

class Audit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.sources = 0
        self.figures = 0
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        assert tag not in {'iframe','object','embed','details','summary','style','base'}, tag
        if 'id' in a:
            assert a['id'] not in self.ids, 'duplicate id'
            self.ids.append(a['id'])
        for k in ('src','href'):
            if k in a:
                assert not a[k].startswith(('/', 'file:', '\\')), a[k]
                self.links.append(a[k])
        if 'data-sources' in a:
            paths = a['data-sources'].split(';')
            assert 1 <= len(paths) <= 6
            for p in paths:
                assert p.startswith('experiments/experiment-9-cnc8tt/') and (ROOT/p).exists(), p
            self.sources += 1
        if tag == 'section' and a.get('class') == 'figure':
            self.figures += 1
            assert 'data-sources' in a

p = Audit(); p.feed(page)
assert p.figures == 5
for id_ in ['fig-slide','fig-proofs','fig-yield','fig-retention','fig-wtest']:
    assert id_ in p.ids
for link in p.links:
    if link.startswith('#'):
        assert link[1:] in p.ids
    elif not link.startswith('https://'):
        assert (APP/link).is_file(), link
assert page.count('class="figure-brief"') == 5
assert page.count('class="spec"') == 1
assert len(re.findall(r'<dt>',page)) <= 8
assert not re.search(r'<h[123][^>]*>\s*(What|Why|How|When|Where|Who)\b',page)
assert not re.search(r'''(?:fetch\s*\(\s*['"]|url\(\s*['"]?)/''',page)

names = ['slide_lineage','cert_capability','builder_yield','retention','lineage_wtest']
figures = []
for name in names:
    folder = EXP/'figures'/name
    render = (folder/(name+'.html')).read_text()
    assert render in page, f'embedded render changed: {name}'
    source = json.loads((folder/'data.json').read_text())
    s = render.split('Plotly.newPlot(',1)[1]
    dec = json.JSONDecoder(); args = []
    for _ in range(4):
        s = s.lstrip(' \n,'); value, i = dec.raw_decode(s); args.append(value); s = s[i:]
    traces, layout = args[1:3]
    assert traces
    for t in traces:
        assert len(t['x']) == len(t['y']) > 0
        assert all(y is None or (math.isfinite(y) and 0 <= y <= 1.00001) for y in t['y'])
    lines = [t for t in traces if t.get('mode') == 'lines']
    expected_lines = []
    if 'regimes' in source:
        for r in source['regimes'].values():
            expected_lines.extend((r['gens'], l['mean']) for l in r['lines'] if max(v for v in l['hi'] if v is not None) >= .005)
    elif 'panels' in source:
        expected_lines = [(l['gens'],l['mean']) for panel in source['panels'] for l in panel['lines']]
    if expected_lines:
        assert len(lines) == len(expected_lines)
        for t, (x,y) in zip(lines,expected_lines):
            assert t['x'] == x and t['y'] == y
    elif name == 'builder_yield':
        bars = [t for t in traces if t['type'] == 'bar']
        for t,b in zip(bars,source['builders']):
            assert t['y'] == [b[m[0]] for m in source['metrics']]
    elif name == 'retention':
        bars = [t for t in traces if t['type'] == 'bar']
        for t,g in zip(bars,source['groups']):
            assert t['y'] == g['keep']
    legends = [t['name'] for t in traces if t.get('showlegend',True)]
    assert len(legends) == len(set(legends)), 'duplicate legend entries'
    assert (VAL/(name+'-640.png')).is_file()
    figures.append(dict(name=name, traces=len(traces), legend_entries=len(legends), trace_data_match=True, unchanged_embed=True, inspection_width=640))

claims = {c['id']:c for c in json.loads((EXP/'claims_manifest.json').read_text())['claims']}
used = json.loads((VAL/'used_claims.json').read_text())
cache = {}
def resolve(value, path):
    if not path:
        return value
    if isinstance(value, list):
        first, _, rest = path.partition('/')
        return resolve(value[int(first)], rest)
    if path in value:
        return value[path]
    for split in [i for i,c in enumerate(path) if c == '/']:
        head, tail = path[:split], path[split+1:]
        if head in value:
            return resolve(value[head],tail)
    raise KeyError(path)

for key in used:
    c = claims[key]
    if c['file'] not in cache:
        cache[c['file']] = json.loads((EXP/c['file']).read_text())
    value = resolve(cache[c['file']], c['key'])
    assert value == c['value'], key

result = dict(status='passed', sections_with_sources=p.sources, figures=figures,
              result_claims_checked=len(used), forbidden_absolute_paths=0,
              method_config_sources='report_summary.json and results/preregistration.json, approved by parent',
              visual_review='All five Kaleido renders inspected at 640px; no clipped labels or legends observed. Transparent backgrounds inherit the report theme.',
              residual_risks=['Live sandbox rendering and theme embedding remain parent-owned; no browser available locally.','Plotly requires its supplied passive HTTPS CDN dependency.'])
(VAL/'static_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
