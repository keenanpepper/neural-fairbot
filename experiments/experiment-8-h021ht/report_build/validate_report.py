"""Lightweight report regression checks; no experiment execution."""
import json
from pathlib import Path
from html.parser import HTMLParser
import unittest

APP=Path(__file__).resolve().parent
SRC=APP.parent/'worktree'
class Markup(HTMLParser):
    def __init__(self, text):
        super().__init__();self.links=[];self.sources=[];self.ids=[];self.tags=[];self.figures=[];self.feed(text)
    def handle_starttag(self,tag,attrs):
        a=dict(attrs);self.tags.append(tag)
        self.links.extend(a[k] for k in ('src','href') if k in a)
        if 'data-sources' in a:self.sources.extend(a['data-sources'].split(';'))
        if 'id' in a:self.ids.append(a['id'])
        if tag=='section' and a.get('class')=='figure':self.figures.append(a['id'])
def data(name):return json.loads((APP/'assets/figures'/name/'data.json').read_text())
def render(name):return json.loads((APP/'assets/figures'/name/'render.json').read_text())
class ReportChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text=(APP/'index.html').read_text();cls.html=Markup(cls.text)
    def test_entrypoint_and_links(self):
        self.assertEqual(self.html.figures,['c_slide','c_sleepers','s_heat','r_map','p_lineage'])
        self.assertEqual(len(self.html.ids),len(set(self.html.ids)))
        for link in self.html.links:
            self.assertFalse(link.startswith('/'),link)
            if link.startswith('#'):self.assertIn(link[1:],self.html.ids)
            elif not link.startswith('https://'):self.assertTrue((APP/link).is_file(),link)
        for tag in ('iframe','object','embed','style','base'):self.assertNotIn(tag,self.html.tags)
    def test_evidence_paths_and_refresh(self):
        for source in self.html.sources:self.assertTrue((SRC/source).is_file(),source)
        evidence=SRC/'experiments/experiment-8-h021ht'
        for name in ['report_summary.json','claims_manifest.json']:
            self.assertEqual((APP/'assets/evidence'/name).read_bytes(),(evidence/name).read_bytes())
        for name in self.html.figures:
            self.assertEqual(data(name),json.loads((evidence/'figures'/name/'data.json').read_text()))
    def test_slide_all_conditions_and_exact_points(self):
        d=data('c_slide');r=render('c_slide')
        self.assertEqual(len(d['conditions']),11)
        self.assertEqual(len(r['data']),24)
        for i,c in enumerate(d['conditions']):
            for j,key in enumerate(['cert_whole','cert_old_res']):
                t=r['data'][2*i+j]
                self.assertEqual(t['x'],[p['cap_new'] for p in c['points']])
                self.assertEqual(t['y'],[p[key] for p in c['points']])
                self.assertEqual(t['customdata'],[p['gen'] for p in c['points']])
            self.assertTrue(r['data'][2*i]['showlegend'])
            self.assertTrue(all(p['cert_whole']==0 for p in c['points']))
        self.assertAlmostEqual(r['data'][-2]['y'][0],d['grow_fb']['copy_cert_whole'])
    def test_sleepers_missingness_and_intervals(self):
        d=data('c_sleepers');r=render('c_sleepers');expected=[]
        for key in ['sleeper_share','sleeper_verified_rate']:
            for row in reversed(d['rows']):
                if row.get(key):expected.append(row[key])
        self.assertEqual(len(expected),len(r['data']))
        for trace,v in zip(r['data'],expected):
            self.assertEqual(trace['x'],[v['mean']])
            self.assertAlmostEqual(trace['error_x']['array'][0],v['hi']-v['mean'])
            self.assertAlmostEqual(trace['error_x']['arrayminus'][0],v['mean']-v['lo'])
    def test_s_matrices_and_bounded_scale(self):
        d=data('s_heat');r=render('s_heat')
        self.assertEqual(len(r),2)
        for panel,fig in zip(d['panels'],r):
            self.assertEqual(fig['data'][0]['z'],panel['matrix'])
            self.assertEqual(fig['data'][0]['zmin'],0)
            self.assertEqual(fig['data'][0]['zmax'],1)
            for name,n in panel['n_per_recipe'].items():
                self.assertTrue(any(f'(n={n})' in s for s in fig['data'][0]['y']))
    def test_r_seed_counts_and_metrics(self):
        d=data('r_map');r=render('r_map')
        self.assertEqual(len(r['data']),3)
        for col,key in enumerate(['certified_share','sleeper_share','strangers_cert']):
            rows=[row for row in d['rows'] if row.get(key) and row[key].get('mean') is not None]
            self.assertEqual(r['data'][col]['x'],[row[key]['mean'] for row in rows])
            for label,row in zip(r['data'][col]['y'],rows):
                self.assertIn(f"({row['certified_share']['n']} seeds)",label)
        summary=json.loads((APP/'assets/evidence/report_summary.json').read_text())
        for note in summary['not_run']:
            if 'Part R' in note:self.assertIn(note,self.text)
    def test_p_points_and_no_false_founder_line(self):
        d=data('p_lineage');r=render('p_lineage')
        self.assertEqual(len(r['data']),4)
        for i,s in enumerate(d['series']):
            for j,key in enumerate(['pb_res','cert']):self.assertEqual(r['data'][2*i+j]['y'],[p[key] for p in s['points']])
        self.assertFalse(r['layout'].get('shapes'))
    def test_decision_table(self):
        self.assertIn('Pass on pre-registered fallback (flagged)',self.text)
        self.assertNotIn('Not evaluable after growth',self.text)
        self.assertIn('0.05359',self.text)
        self.assertIn('0.5253 [0.4656, 0.5789]',self.text)
        self.assertIn('0.9252 [0.8798, 0.9682]',self.text)
        self.assertIn('says nothing about entanglement after growth',self.text)
        claims=json.loads((APP/'assets/evidence/claims_manifest.json').read_text())
        c3=next(c for c in claims['claims'] if c['id']=='C3:pass')
        self.assertTrue(c3['value'])
if __name__=='__main__':unittest.main(verbosity=2)
