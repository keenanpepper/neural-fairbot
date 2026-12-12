"""Pilot diagnostic (round 11): why do two whole-domain-certified agents fail to cooperate in mixed proof/test pairs?
Attribute the failure to the DefectRock-check channel (s_DR) by re-solving certified x certified pairs (R9 final pop,
seed 0) with the s_DR channel forced to one mode for both sides while the s_me value channel follows the genes.
Writes $ART/pilot11/diag_channels11.json."""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "configs"))
from make_configs import COMMON, COND  # noqa: E402
from evo11 import Pop11, get_args  # noqa: E402
from core6 import Core, sq  # noqa: E402
from common7 import copy_certified  # noqa: E402

ART = os.environ.get("SILICO_EXPERIMENT_ARTIFACTS_DIR", "/tmp")


@torch.no_grad()
def main():
    a = get_args(COMMON + COND["C1"] + ["--seed", "0", "--wandb", "0", "--out", "/tmp/d11", "--name", "diag"])
    pop = Pop11(a)
    W, game, dev = pop.W, pop.game, pop.dev
    g = torch.Generator(device=dev).manual_seed(7)
    cert, _ = copy_certified(pop.instr, pop.TH, g)
    ci = cert.nonzero().squeeze(1)
    m = 1024
    A = pop.TH[ci[torch.randint(0, ci.numel(), (m,), generator=g, device=dev)]]
    X = pop.TH[ci[torch.randint(0, ci.numel(), (m,), generator=g, device=dev)]]
    c, cell = game.sample((m, 32), g)
    kc = game.k[cell]
    samps = W.draw(m, g)
    sA, sX, sAd, sXd = samps
    T = torch.ones(m, dtype=torch.bool, device=dev)
    out = {}
    # DR-check values each mode reports about certified agents
    dp, dt = W.Wp.dr_check(A), W.Ws.dr_check(A, sAd)
    out["dr_proof_mean"], out["dr_test_mean"] = float(dp.mean()), float(dt.mean())
    out["dr_proof_q"] = [float(x) for x in dp.quantile(torch.tensor([0.05, 0.5, 0.95], device=dev))]
    out["dr_test_q"] = [float(x) for x in dt.quantile(torch.tensor([0.05, 0.5, 0.95], device=dev))]

    def solve(gA, gX, drA, drX):
        dA = W.dr(X, drA, sAd)
        dX = W.dr(A, drX, sXd)
        FX = lambda w_: sq(W.cert(X, w_, dX, gA, sA))
        FA = lambda u_: sq(W.cert(A, u_, dA, gX, sX))
        u, w, it, res, fb = W.solve(FA, FX, m, dev, ~(gA & gX))
        zA = pop.core.logits(A, W.xin(u, dA, c))
        zX = pop.core.logits(X, W.xin(w, dX, c))
        pA, pX = Core.pk_from_logits(zA, kc).mean(1), Core.pk_from_logits(zX, kc).mean(1)
        return dict(mutual=float((pA * pX).mean()), verified=float(((u > 0) & (w > 0)).float().mean()),
                    u_pos=float((u > 0).float().mean()), w_pos=float((w > 0).float().mean()))

    for nm, (gA, gX) in {"PT": (T, ~T), "TP": (~T, T), "PP": (T, T), "TT": (~T, ~T)}.items():
        out[nm] = {"channels_follow_gene": solve(gA, gX, gA, gX),
                   "dr_forced_proof": solve(gA, gX, T, T),
                   "dr_forced_test": solve(gA, gX, ~T, ~T)}
    # can the proof instrument certify a certified agent at the s_DR value a test-user feeds it?
    top = torch.full((m,), 8.0, device=dev)
    out["cert_at_proof_dr_top"] = float((W.Wp.cert(A, top, dp) > 0).float().mean())
    out["cert_at_test_dr_top"] = float((W.Wp.cert(A, top, dt) > 0).float().mean())
    json.dump(out, open(os.path.join(ART, "pilot11", "diag_channels11.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
