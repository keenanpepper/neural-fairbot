"""Why do V-cert agents refuse behaviour-matched held-out clones? Compare what the agent sees of its own copy vs its
cooperative clone: the clone's Omax, a, T toward the agent, and the certified lower bound the agent computes."""
import sys, torch
sys.path.insert(0, "src")
from agent4 import World
st = torch.load("scratch/final_Vcert.pt", map_location="cpu", weights_only=False)
w = World.from_config(st["world"], device="cpu")
L = st["L"].float(); S, NL, P = L.shape; A = L.reshape(S * NL, P)
hc = torch.load("scratch/hclones_Vcert.pt", map_location="cpu")
Cc, Cd = hc["coop"].float(), hc["def"].float()
torch.set_grad_enabled(False)
def show(name, X):
    o = w.pair(A, X, grad=False)
    oX = w.pair(X, A, grad=False)
    print(f"{name:10s} P(A->X)={torch.sigmoid(o['zAB']).mean():.3f} P(X->A)={torch.sigmoid(o['zBA']).mean():.3f} "
          f"v_A(X)[me]={o['vA'][:,0].mean():.2f} v_A(X)[DR]={o['vA'][:,1].mean():.2f} | X: Omax={w.omax(X).mean():.2f} "
          f"a=({w.a_of(X)[:,0].mean():.2f},{w.a_of(X)[:,1].mean():.2f}) T_X(A)={oX['T_AB'].mean():.2f} O_X(A)={oX['O_AB'].mean():.2f} "
          f"real z_X(A)={oX['zAB'].mean():.2f} | A: a=({w.a_of(A)[:,0].mean():.2f},{w.a_of(A)[:,1].mean():.2f}) Omax={w.omax(A).mean():.2f}")
show("self", A)
show("coopclone", Cc)
show("defclone", Cd)
