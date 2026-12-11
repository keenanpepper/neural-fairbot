"""Narrow static regression checks for this report; no experiment analysis or writes."""
from pathlib import Path
from html.parser import HTMLParser
import ast
import csv
import html
import json
import math
import re
import unittest

APP=Path(__file__).resolve().parent
E=APP.parent/'worktree/experiments/experiment-4-bk0r2r'

class Parser(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids=[]; self.links=[]; self.sources=[]; self.tags=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs); self.tags.append(tag)
        if 'id' in a: self.ids.append(a['id'])
        for key in ['href','src']:
            if key in a: self.links.append(a[key])
        if 'data-sources' in a: self.sources.append(a['data-sources'])

class ReportTests(unittest.TestCase):
    def test_contract_and_links(self):
        text=(APP/'index.html').read_text(); p=Parser();p.feed(text)
        required=['fig-legibility','fig-trust','fig-forgery','fig-clones','tab-slide33','fig-rank','tab-arc']
        for ident in required: self.assertEqual(p.ids.count(ident),1)
        self.assertEqual(len(p.ids),len(set(p.ids)))
        self.assertFalse(set(p.tags)&{'iframe','object','embed','base'})
        self.assertNotRegex(text,r'(?:src|href)=[\"\']/')
        self.assertNotRegex(text,r"fetch\(['\"]/")
        for link in p.links:
            if link.startswith('#'): self.assertIn(link[1:],p.ids)
            elif not link.startswith('https://'): self.assertTrue((APP/link).is_file(),link)
        for sources in p.sources:
            self.assertLessEqual(len(sources.split(';')),6)
            for source in sources.split(';'):
                self.assertTrue((APP.parent/'worktree'/source).is_file(),source)
        for heading in re.findall(r'<h[123][^>]*>(.*?)</h[123]>',text,re.S):
            self.assertNotRegex(heading,r'^(What|Why|How|When|Where|Who)\b')

    def test_claim_inventory_and_count_refresh(self):
        claims={c['id']:c for c in json.loads((E/'claims_manifest.json').read_text())['claims']}
        used=json.loads((APP/'report_claims_used.json').read_text())
        self.assertEqual(len(used),len(set(used)))
        self.assertTrue(set(used)<=set(claims))
        for key in ['vcert_n_seeds','vcert_n_agents','vsim_n_seeds','vsim_n_elig']:
            self.assertIn(key,used)
        checks=json.loads((APP/'build_checks.json').read_text())
        for key,v in checks['input_counts'].items():self.assertEqual(v,claims[key]['value'])
        self.assertEqual((APP/'data/claims_manifest.json').read_bytes(),(E/'claims_manifest.json').read_bytes())

    def test_fail_loudly_and_format_from_claims(self):
        tree=ast.parse((APP/'build_report.py').read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['value','fmt','c']]
        ns={'claims':{},'used':set(),'math':math,'re':re,'esc':html.escape}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'claim_helpers','exec'),ns)
        with self.assertRaisesRegex(KeyError,'Required report claim missing'):ns['c']('absent')
        ns['claims']['sample']={'value':{'mean':0.123456,'lo':0.0001,'hi':0.987654,'n_seeds':5}}
        self.assertEqual(ns['c']('sample'),'0.1235 [&lt;0.001, 0.9877]')
        self.assertEqual(ns['c']('sample','n_seeds'),'5')
        ns['claims']['sample']['value']['n_seeds']=7
        self.assertEqual(ns['c']('sample','n_seeds'),'7')
        self.assertEqual(ns['fmt'](-0.5012265),'-0.5012')

    def test_every_plot_against_saved_data(self):
        expected={'legibility':3,'trust':2,'forgery':7,'clones':2,'rank':3}
        for name,n in expected.items():
            folder=APP/'figures'/name
            fig=json.loads((folder/'figure.json').read_text())
            data=json.loads((folder/'data.json').read_text())
            self.assertEqual(len(fig['data']),n,name)
            self.assertNotIn('width',fig['layout'])
            for t in fig['data']:
                self.assertTrue(t['x'],name);self.assertEqual(len(t['x']),len(t['y']))
                self.assertEqual(t['type'],'scatter')
                if name=='legibility':
                    rows=[r for r in data if r['condition']==t['name'].split(' ')[0]]
                    self.assertEqual(t['y'],[float(r['opaque_share']) for r in rows])
                elif name=='trust':
                    rows=[r for r in data if r['condition']==t['name'] and r['p_coop']]
                    self.assertEqual(t['x'],[float(r['p_coop']) for r in rows])
                elif name=='clones':
                    key='p_coop_given_passc' if t['name']=='Cooperative clone' else 'p_def_given_passd'
                    self.assertEqual(t['y'],[float(r[key]) for r in data if r[key]])
                elif name=='rank':
                    label={'R3':'gru_canon-R3','R3nc':'gru_canon-R3nc','R2 canonicalised':'r2-gru_canon-C5'}[t['name']]
                    self.assertEqual(t['x'],[float(r['mean']) for r in data if r['population']==label])
            if name=='forgery':
                self.assertFalse(any('randomized' in r['series'] for r in data))
                self.assertEqual(fig['layout']['xaxis']['type'],'log')
                for t in fig['data']:
                    label=t['name']
                    if label=='V-sim, self-cooperating':
                        rows=[r for r in data if r['series'].startswith('V-sim (')]
                        self.assertEqual(t['line']['dash'],'dash')
                    elif label.startswith('R'):
                        rev={'R3 R3':'Round 3 R3','R3 R3nc':'Round 3 R3nc','R2 canonical':'Round 2 canonicalised C5','R2 flat':'Round 2 flat C5'}
                        rows=[r for r in data if r['series']==rev[label]]
                    else:rows=[r for r in data if r['series']==label]
                    self.assertEqual(t['y'],[float(r['success']) for r in rows])
            self.assertTrue((folder/'plot.py').is_file())

    def test_copied_csv_evidence(self):
        for name in ['opaque_curves','trust_profile','forgery_all','clone_trust','slide33','rank_control']:
            self.assertEqual((APP/f'data/{name}.csv').read_bytes(),(E/f'results/report/{name}.csv').read_bytes())

if __name__=='__main__':unittest.main(verbosity=2)
