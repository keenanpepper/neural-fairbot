import plotly.graph_objects as go
from silico_figures import apply_theme
cols={"IBP-cert":"#988453","Norm-cert":"#B9605B","Sample-check":"#7495AB","No verifier":"#31362E","xonly":"#84713A"}
f=go.Figure()
for i,(k,c) in enumerate(cols.items()): f.add_trace(go.Scatter(x=[1,2],y=[i,i+1],name=k,line=dict(color=c)))
f.update_xaxes(title_text="x"); f.update_yaxes(title_text="y"); apply_theme(f,height=300)
