"""Report-only layout repair of frozen parent figure bundles.

Read existing figure traces and plot-ready data without changing either source.
Place legends inside the report canvas, preserving all observations and colours.
"""
from pathlib import Path
import json
import re
import sys
import plotly.graph_objects as go
from silico_figures import apply_theme

APP=Path(__file__).resolve().parent
EXP=Path(sys.argv[1]).resolve()
OUT=APP/'assets/figures';OUT.mkdir(parents=True,exist_ok=True)
REVIEW=APP/'assets/review';REVIEW.mkdir(parents=True,exist_ok=True)
NAMES=['twobytwo_mid_radius','partial_perm','forgery_curve','fti_by_radius']
CONDS=['C1','C2','C3','C4','C2sg']
dec=json.JSONDecoder()
for name in NAMES:
    src=(EXP/'figures'/name/(name+'.html')).read_text()
    data=json.loads((EXP/'figures'/name/'data.json').read_text())
    i=src.index('Plotly.newPlot(')+len('Plotly.newPlot(');args=[]
    for _ in range(4):
        while src[i].isspace() or src[i]==',':i+=1
        v,n=dec.raw_decode(src[i:]);args.append(v);i+=n
    _,traces,layout,config=args
    fig=go.Figure(data=traces,layout=layout)
    for c,t in zip(CONDS,fig.data):
        if name=='twobytwo_mid_radius':
            r=next(r for r in data['rows'] if r['cond']==c)
            t.name=f"{c}: FTI {r['fti']:+.4g}, n={r['n_agents']}"
        elif name=='forgery_curve':
            r=next(r for r in data if r['cond']==c)
            t.name=f"{c}: ε50 {r['eps50_pct']:.4g}% [{r['eps50_lo_pct']:.4g}, {r['eps50_hi_pct']:.4g}]"
        else:t.name=c
        t.hovertemplate=t.hovertemplate.replace(':.3f',':.4g')
    if name in ('twobytwo_mid_radius','forgery_curve'):
        # Paper coordinates avoid the parent template's container-relative
        # negative y, which placed the entire legend below the canvas.
        fig.update_layout(legend=dict(orientation='v',xref='paper',yref='paper',x=0,y=-0.27,yanchor='top'),margin=dict(b=205))
        height=620
    else:
        fig.update_layout(legend=dict(orientation='h',xref='paper',yref='paper',x=0,y=-0.32,yanchor='top'),margin=dict(b=140))
        height=500
    if name=='twobytwo_mid_radius':
        fig.update_xaxes(title_text='Variant at 5% of weight norm')
        fig.update_yaxes(title_text='P(cooperate) toward variant')
    apply_theme(fig,height=height)
    fragment=fig.to_html(full_html=False,include_plotlyjs='cdn',config=config,div_id='report-'+name)
    alt=re.search(r'aria-label="([^"]+)"',src).group(1)
    fragment=fragment.replace('<div id=',f'<div role="img" aria-label="{alt}" id=',1)
    (OUT/(name+'.html')).write_text(fragment)
    fig.write_image(str(REVIEW/(name+'.png')),width=640,height=height,scale=1)
    print('Wrote and rendered',name,'at width 640, height',height)
