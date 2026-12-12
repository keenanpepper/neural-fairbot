import plotly.graph_objects as go
from plotly.subplots import make_subplots
from silico_figures import apply_theme
print("A: single panel, same color, dash differs")
f=go.Figure(); f.add_trace(go.Scatter(x=[1,2],y=[1,2],name="a",line=dict(color="#988453"))); f.add_trace(go.Scatter(x=[1,2],y=[2,1],name="b",line=dict(color="#988453",dash="dash")))
f.update_xaxes(title_text="x"); f.update_yaxes(title_text="y"); apply_theme(f,height=300)
print("B: two panels, same series, legendgroup")
f=make_subplots(rows=2,cols=1)
for i in (1,2): f.add_trace(go.Scatter(x=[1,2],y=[1,2],name="a",legendgroup="a",showlegend=i==1,line=dict(color="#988453")),row=i,col=1); f.update_yaxes(title_text="y",row=i,col=1)
f.update_xaxes(title_text="x",row=2,col=1); f.update_xaxes(title_text="x",row=1,col=1); apply_theme(f,height=300)
