import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme
print("A2: same color, markers differ")
f=go.Figure(); f.add_trace(go.Scatter(x=[1,2],y=[1,2],name="a",mode="lines+markers",marker=dict(symbol="circle"),line=dict(color="#988453"))); f.add_trace(go.Scatter(x=[1,2],y=[2,1],name="b",mode="lines+markers",marker=dict(symbol="x"),line=dict(color="#988453",dash="dash")))
f.update_xaxes(title_text="x"); f.update_yaxes(title_text="y"); apply_theme(f,height=300)
print("B2: two panels, same series, no name on second")
f=make_subplots(rows=2,cols=1)
for i in (1,2): f.add_trace(go.Scatter(x=[1,2],y=[1,2],name="a" if i==1 else None,legendgroup="a",showlegend=i==1,line=dict(color="#988453")),row=i,col=1); f.update_yaxes(title_text="y",row=i,col=1)
f.update_xaxes(title_text="x",row=2,col=1); f.update_xaxes(title_text="x",row=1,col=1); apply_theme(f,height=300)
print("B3: two panels, distinct colors a/b in each")
f=make_subplots(rows=2,cols=1)
for i in (1,2):
  f.add_trace(go.Scatter(x=[1,2],y=[1,2],name="a",legendgroup="a",showlegend=i==1,line=dict(color="#988453")),row=i,col=1)
  f.add_trace(go.Scatter(x=[1,2],y=[1,3],name="b",legendgroup="b",showlegend=i==1,line=dict(color="#4E728A")),row=i,col=1); f.update_yaxes(title_text="y",row=i,col=1)
f.update_xaxes(title_text="x",row=2,col=1); f.update_xaxes(title_text="x",row=1,col=1); apply_theme(f,height=300)
