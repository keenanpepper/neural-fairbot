#!/usr/bin/env python3
"""Bounded static acceptance checks for the generated Round 11b page."""
import json
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path('/srv/silico-state/_shared/silico/experiments/exp_01m9n042wkfk6bvh4hf8aj4zba/apps')
class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.sections = []
        self.scripts = 0
        self.figures = []
        self.table_rows = 0
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            assert attrs['id'] not in self.ids, 'duplicate id'
            self.ids.add(attrs['id'])
        for key in ['src', 'href']:
            if key in attrs:
                self.links.append(attrs[key])
        assert tag not in {'iframe', 'object', 'embed', 'base'}, tag
        if tag == 'section':
            assert attrs.get('data-sources'), 'section without provenance'
            assert len(attrs['data-sources'].split(';')) <= 6
        if attrs.get('class') == 'figure-brief':
            self.scripts += 1
        if attrs.get('class') == 'plotly-graph-div':
            assert attrs.get('aria-label'), 'figure lacks alt text'
            self.figures.append(attrs['id'])
        if tag == 'tr':
            self.table_rows += 1

page = (ROOT / 'index.html').read_text()
p = Page()
p.feed(page)
for link in p.links:
    if link.startswith('#'):
        assert link[1:] in p.ids, link
    elif link.startswith('https://'):
        pass
    else:
        assert not link.startswith('/'), link
        assert (ROOT / link).is_file(), link
assert len(p.figures) == p.scripts == 7
assert p.table_rows == 25, p.table_rows  # 15 per-seed rows + 8 secondary rows + headers
assert not re.search(r'localStorage|sessionStorage|indexedDB|new WebSocket|fetch\(', page)
assert not (ROOT / 'manifest.json').exists()
summary = json.loads((ROOT / 'assets/report_summary.json').read_text())
a = json.loads((ROOT / 'assets/analysis11b.json').read_text())
assert len(a['status']) == 21
assert all(v['done'] for v in a['status'].values())
assert summary['title'] in page
for group, verdict in a['verdicts'].items():
    for run in verdict['runs']:
        assert run in page
        assert format(a['runs'][run]['certifies']['final_nr'], '.4g') in page
recovered = [k for k,v in a['runs'].items() if v['certifies']['final_nr'] >= .9]
assert all(a['ancestry'][k]['frac_expansion'] == 1 and a['ancestry'][k]['frac_reacquisition'] == 0 and a['ancestry'][k]['frac_entrant'] == 0 for k in recovered)
m = json.loads((ROOT / 'assets/posthoc_mut11b.json').read_text())
assert all(v == 0 for states in m['summary'].values() for state in states.values() for v in state['reacq'].values() if v is not None)
assert 'not reached by 150' in page
assert 'post hoc' in page.lower() and 'Not run / pending' in page
print('PASS: 7 nonempty figures with alt text and private briefs; 25 table rows; provenance, links, 21 completed runs, verdict values, sandbox restrictions and no manifest verified.')
