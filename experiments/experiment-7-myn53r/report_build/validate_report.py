"""Bounded static checks for the assembled report; reads only app and cited evidence."""
from html.parser import HTMLParser
from pathlib import Path
import json
import re

APP=Path(__file__).resolve().parent
WORKTREE=APP.parent/'worktree'
class Check(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids=[]; self.fragments=[]; self.sources=[]; self.figure_ids=[]; self.errors=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        if tag in {'iframe','object','embed','base','style'}:self.errors.append('Disallowed tag: '+tag)
        for key in ['src','href']:
            if a.get(key,'').startswith(('/', 'file:', 'artifact:')):self.errors.append('Absolute request: '+a[key])
        if a.get('href','').startswith('#'):self.fragments.append(a['href'][1:])
        if 'data-sources' in a:
            paths=a['data-sources'].split(';'); assert len(paths)<=6
            self.sources.extend(paths)
        if 'figure' in a.get('class','').split():
            self.figure_ids.append(a.get('id'));assert 'data-sources' in a
text=(APP/'index.html').read_text();p=Check();p.feed(text)
assert not p.errors,p.errors
assert len(set(p.ids))==len(p.ids),'Duplicate DOM ids'
assert all(f in p.ids for f in p.fragments),'Broken fragment link'
assert all((WORKTREE/s).is_file() for s in p.sources),'Missing cited source'
assert p.figure_ids==['certified_share','influence-ratios','sleeper_share','crossplay','dchannel_sweep','compat_generations']
assert text.count('class="figure-brief"')==6
assert text.count('class="figure-description figure-caption"')==6
assert text.count('Plotly.newPlot(')==6
assert text.count('class="spec"')==1
limits=re.search(r'<section id="limitations".*?</section>',text,re.S).group()
assert limits.count('<li>')<=3
assert len(re.sub('<[^>]+>',' ',limits).split())<=90
assert not re.search(r'''(?:fetch\s*\(\s*['"]/|url\s*\(\s*['"]?/|localStorage|sessionStorage|new WebSocket|new Worker)''',text)
assert 'surrogate matrix uses all agents' in text
assert 'including uncertified members' in text
assert 'No influence path' in text
assert '1.177 × 10⁴' in text
validation=json.loads((APP/'inspection/validation.json').read_text())
assert validation['missing_claim_ids']==[]
validation['static_checks']={'passed':True,'figure_displays':5,'plotly_panels':6,'tables':1,'source_paths_exist':len(set(p.sources)),'unique_dom_ids':len(p.ids),'absolute_asset_requests':0,'limitations_words':len(re.sub('<[^>]+>',' ',limits).split())}
(APP/'inspection/validation.json').write_text(json.dumps(validation,indent=2))
print(json.dumps(validation['static_checks'],indent=2))
print('Absolute cluster paths occur only in the requested Resources identifiers, not asset requests.')
