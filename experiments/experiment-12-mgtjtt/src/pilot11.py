"""Round-11 mixed-mode implementation checks (pilot, seed 0). Writes $ART/pilot11/checks11.json.

  start      invader-tagged agents removed from R9's final W-cert population; C4 start has 0 sleepers.
  regress    MixedWorld with all-proof genes == World8 'cert'; all-test genes == World8 'test' (same sample draws).
  unit       certified x certified pairs cooperate under all 4 gene combinations; a proof-demander defects against an
             uncertified but behaviourally cooperative agent while a test-user cooperates with it.
  (a) swap   swapping A and X (with their sample draws) gives the same outcomes, by pair type.
  (b) sound  in mixed pairs the proof side's certified lower bound holds against the test side's ACTUAL input on dense
             contexts (4x4 grid in every cell): real margin >= cell LB and the proof value <= sq(min real margin).
  (c) chan   both channels (s_me value and the DefectRock check) follow the OBSERVING agent's gene.
  (d) fb     fixed-point fallback frequency by pair type.
  branch     from one post-evaluation population checkpoint, selection with sleepers on vs off changes ONLY the
             sleeper slots (paired C4a / C4b).
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "configs"))
from make_configs import COMMON, COND  # noqa: E402
from evo11 import Pop11, get_args  # noqa: E402
from world8 import World8  # noqa: E402
from core6 import Core, payoff, sq  # noqa: E402
from common7 import copy_certified  # noqa: E402

ART = os.environ.get("SILICO_EXPERIMENT_ARTIFACTS_DIR", "/tmp")
OUT = os.path.join(ART, "pilot11")
os.makedirs(OUT, exist_ok=True)


def build(cond, extra=()):
    a = get_args(COMMON + COND[cond] + ["--seed", "0", "--gens", "30", "--wandb", "0", "--out", "/tmp/chk11",
                                        "--name", f"chk-{cond}"] + list(extra))
    return Pop11(a)


def f(x):
    return float(x)


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    R = {}
    pop = build("C1")
    dev, W, game, core = pop.dev, pop.W, pop.game, pop.core
    g = torch.Generator(device=dev).manual_seed(1234)
    TH = pop.TH
    N = TH.shape[0]
    cert, _ = copy_certified(pop.instr, TH, g)
    st9 = torch.load(pop.a.r9_final.format(seed=0), map_location="cpu", weights_only=False)
    r9a = st9["args"]
    diffs = {k: (r9a[k], getattr(pop.a, k)) for k in r9a if hasattr(pop.a, k) and r9a[k] != getattr(pop.a, k)}
    R["start"] = dict(info=pop.start_info, cert_share=f(cert.float().mean()), n=N,
                      args_differing_from_r9={k: [str(v[0]), str(v[1])] for k, v in diffs.items()})
    pop4 = build("C4", ["--sleeper_on", "150"])
    n_sl4 = int(torch.isin(pop4.tag, torch.tensor((2, 9), device=dev)).sum())
    assert n_sl4 == 0
    R["start"]["C4_sleepers_gen0"] = n_sl4
    R["start"]["C4_test_cells"] = pop4.W.n_test_cells

    # population for checks: R9 agents + perturbed copies (to get uncertified / non-trivial cases)
    gp = torch.Generator(device=dev).manual_seed(99)
    nz = torch.randn(TH.shape, generator=gp, device=dev)
    THp = torch.cat([TH, TH + 3e-3 * TH.norm(dim=1, keepdim=True) / TH.shape[1] ** 0.5 * nz])
    certp, _ = copy_certified(pop.instr, THp, g)
    n = 1024
    ia = torch.randint(0, THp.shape[0], (n,), generator=g, device=dev)
    ib = torch.randint(0, THp.shape[0], (n,), generator=g, device=dev)
    A, X = THp[ia], THp[ib]
    c, cell = game.sample((n, 32), g)
    kc = game.k[cell]
    ones = torch.ones(n, dtype=torch.bool, device=dev)
    zeros = ~ones

    # regression
    Wc = World8("cert", game, core, device=dev)
    Wt = World8("test", game, core, n_sample=8, device=dev)
    o_ref = Wc.pair(A, X, c, kc, g)
    o_mix = W.pair(A, X, c, kc, g, ones, ones)
    samps = W.draw(n, g)
    t_ref = Wt.pair(A, X, c, kc, g, samps=samps)
    t_mix = W.pair(A, X, c, kc, g, zeros, zeros, samps)
    R["regress"] = dict(proof_max_du=f((o_ref["u"] - o_mix["u"]).abs().max()),
                        proof_max_dp=f((o_ref["pA"] - o_mix["pA"]).abs().max()),
                        test_max_du=f((t_ref["u"] - t_mix["u"]).abs().max()),
                        test_max_dp=f((t_ref["pA"] - t_mix["pA"]).abs().max()))

    # unit checks
    ci = cert.nonzero().squeeze(1)
    ui = (~certp).nonzero().squeeze(1)
    m = 512
    a_ = ci[torch.randint(0, ci.numel(), (m,), generator=g, device=dev)]
    b_ = ci[torch.randint(0, ci.numel(), (m,), generator=g, device=dev)]
    cc, ccell = game.sample((m, 32), g)
    ck = game.k[ccell]
    o1 = torch.ones(m, dtype=torch.bool, device=dev)
    unit = {}
    for nm, (gA, gX) in {"PP": (o1, o1), "PT": (o1, ~o1), "TP": (~o1, o1), "TT": (~o1, ~o1)}.items():
        o = W.pair(TH[a_], TH[b_], cc, ck, g, gA, gX)
        unit[f"certxcert_mutual_{nm}"] = f((o["pA"].mean(1) * o["pX"].mean(1)).mean())
        unit[f"certxcert_verified_{nm}"] = f(((o["u"] > 0) & (o["w"] > 0)).float().mean())
    # uncertified but behaviourally cooperative: X uncertified, passes the test-user check with a certified partner
    b2 = ui[torch.randint(0, ui.numel(), (m,), generator=g, device=dev)]
    Xu = THp[b2]
    sm = W.draw(m, g)
    oT = W.pair(TH[a_], Xu, cc, ck, g, ~o1, o1, sm)       # A tests, X demands proof
    oP = W.pair(TH[a_], Xu, cc, ck, g, o1, o1, sm)        # A demands proof
    beh = oT["pX"].mean(1) > 0.9                          # X cooperates behaviourally with A
    unit["uncert_n"] = int(ui.numel())
    unit["uncert_behav_coop_frac"] = f(beh.float().mean())
    unit["test_user_coop_toward_uncert"] = f(oT["pA"].mean(1)[beh].mean())
    unit["proof_demander_coop_toward_uncert"] = f(oP["pA"].mean(1)[beh].mean())
    unit["uncert_coop_toward_proof_demander"] = f(oP["pX"].mean(1)[beh].mean())
    unit["test_user_payoff_vs_uncert"] = f(payoff(oT["pA"], oT["pX"]).mean(1)[beh].mean())
    unit["proof_demander_payoff_vs_uncert"] = f(payoff(oP["pA"], oP["pX"]).mean(1)[beh].mean())
    R["unit"] = unit

    # random genes for (a)-(d)
    gA = torch.rand(n, generator=g, device=dev) < 0.5
    gX = torch.rand(n, generator=g, device=dev) < 0.5
    sA, sX, sAd, sXd = samps
    v1 = W.pair(A, X, c, kc, g, gA, gX, [sA, sX, sAd, sXd])
    v2 = W.pair(X, A, c, kc, g, gX, gA, [sX, sA, sXd, sAd])
    UA1, UB1 = payoff(v1["pA"], v1["pX"]).mean(1), payoff(v1["pX"], v1["pA"]).mean(1)
    UA2, UB2 = payoff(v2["pA"], v2["pX"]).mean(1), payoff(v2["pX"], v2["pA"]).mean(1)
    types = {"PP": gA & gX, "TT": ~gA & ~gX, "PT": gA & ~gX, "TP": ~gA & gX}
    sw = {}
    for nm, msk in types.items():
        if not bool(msk.any()):
            continue
        du = torch.maximum((v1["u"] - v2["w"]).abs(), (v1["w"] - v2["u"]).abs())[msk]
        dver = ((v1["u"] > 0) != (v2["w"] > 0)) | ((v1["w"] > 0) != (v2["u"] > 0))
        sw[nm] = dict(n=int(msk.sum()), max_dval=f(du.max()), frac_dval_gt_1e3=f((du > 1e-3).float().mean()),
                      frac_verified_flag_differs=f(dver[msk].float().mean()),
                      max_dpayoff=f(torch.maximum((UA1 - UB2).abs(), (UB1 - UA2).abs())[msk].max()),
                      mean_order_effect_payoff=f((UA1 - UB2)[msk].mean()),
                      frac_fb_1=f(v1["fb"][msk].float().mean()), frac_fb_2=f(v2["fb"][msk].float().mean()))
    R["swap"] = sw

    # (b) soundness on dense contexts
    pts = game.grid_in_cells(4).reshape(-1, 2)
    dcell = torch.arange(game.ncell, device=dev).repeat_interleave(16)
    kd = game.k[dcell]

    def dense_margin(th, s_me, s_dr):
        cxt = pts[None].expand(th.shape[0], -1, -1)
        return Core.margin_from_logits(core.logits(th, W.xin(s_me, s_dr, cxt)), kd[None].expand(th.shape[0], -1))

    snd = {}
    for side, msk in (("A_proof_X_test", gA & ~gX), ("X_proof_A_test", gX & ~gA), ("PP", gA & gX)):
        idx = msk.nonzero().squeeze(1)
        out = dict(n=int(idx.numel()), viol_cell=0, viol_val=0, max_excess=-1e9, n_checks=0)
        dirs = []
        if side in ("A_proof_X_test", "PP"):
            dirs.append((X[idx], v1["w"][idx], v1["dX"][idx], v1["u"][idx]))       # A's proof about X
        if side in ("X_proof_A_test", "PP"):
            dirs.append((A[idx], v1["u"][idx], v1["dA"][idx], v1["w"][idx]))       # X's proof about A
        for th, s_in, d_in, val in dirs:
            LB, _ = W.Wp.cell_bounds(th, s_in, d_in)                                  # [k, ncell] over [s_in, 8]
            md = dense_margin(th, s_in, d_in)                                         # actual input s_in
            ex = LB[:, dcell] - md
            exv = val[:, None] - sq(md)
            out["n_checks"] += int(ex.numel())
            out["viol_cell"] += int((ex > 1e-4).sum())
            out["viol_val"] += int((exv > 1e-4).sum())
            out["max_excess"] = max(out["max_excess"], f(torch.maximum(ex.max(), exv.max())))
        out["verified_frac"] = f(((v1["u"] > 0) & (v1["w"] > 0))[idx].float().mean())
        snd[side] = out
    R["soundness"] = snd

    # (c) channels follow the observer's gene
    pA_dr, tA_dr = W.Wp.dr_check(X), W.Ws.dr_check(X, sAd)
    pX_dr, tX_dr = W.Wp.dr_check(A), W.Ws.dr_check(A, sXd)
    expA = torch.where(gA, pA_dr, tA_dr)
    expX = torch.where(gX, pX_dr, tX_dr)
    altA = torch.where(gA, tA_dr, pA_dr)
    # value channel: post-fixed under the observer's mode, and the other mode's value at the same point
    VA_own = sq(torch.where(gA, W.Wp.cert(X, v1["w"], v1["dX"]), W.Ws.cert(X, v1["w"], v1["dX"], sA)))
    VA_alt = sq(torch.where(gA, W.Ws.cert(X, v1["w"], v1["dX"], sA), W.Wp.cert(X, v1["w"], v1["dX"])))
    VX_own = sq(torch.where(gX, W.Wp.cert(A, v1["u"], v1["dA"]), W.Ws.cert(A, v1["u"], v1["dA"], sX)))
    R["channels"] = dict(max_dA_vs_own_gene=f((v1["dA"] - expA).abs().max()),
                         max_dX_vs_own_gene=f((v1["dX"] - expX).abs().max()),
                         mean_abs_dA_other_gene=f((v1["dA"] - altA).abs().mean()),
                         frac_dA_other_gene_differs=f(((v1["dA"] - altA).abs() > 1e-3).float().mean()),
                         u_postfixed_own_gene_viol=int((v1["u"] > VA_own + 2e-4).sum()),
                         w_equals_own_gene_value_maxdiff=f((v1["w"] - VX_own).abs().max()),
                         frac_u_other_gene_value_differs=f(((VA_own - VA_alt).abs() > 1e-2).float().mean()),
                         frac_verified_flag_would_differ_other_gene=f(((VA_own > 0) != (VA_alt > 0)).float().mean()))

    # (d) fallback frequency
    R["fallback"] = {nm: f(v1["fb"][msk].float().mean()) for nm, msk in types.items() if bool(msk.any())}
    R["fallback"]["homogeneous"] = f(v1["fb"][gA == gX].float().mean())
    R["fallback"]["mixed"] = f(v1["fb"][gA != gX].float().mean())

    # branch pairing: selection with sleepers on vs off from the same state
    pb = build("C4", ["--sleeper_on", "0"])
    ia_, ib_, r_, U_, P_, fit = pb.evaluate()
    pb.metrics(ia_, ib_, r_, U_, P_, fit)
    st = pb.pop_state(fit, pb.res_now)
    res = {}
    for nm, son in (("on", 0), ("off", 100000)):
        q = build("C4", ["--sleeper_on", str(son)])
        q.load(st)
        with torch.enable_grad():
            q.select_and_refill(fit.clone())
        res[nm] = (q.TH.clone(), q.tag.clone(), q.gene.clone(), q.kind.clone())
    S = pb.a.n_sleeper
    E = int(N * pb.a.elite)
    n_mut = N - E - pb.a.n_flip - pb.a.n_fresh - pb.a.n_forger
    sl_rows = torch.zeros(N, dtype=torch.bool, device=dev)
    sl_rows[E + n_mut - S:E + n_mut] = True
    same = (res["on"][0] == res["off"][0]).all(1)
    R["branch"] = dict(rows_identical_outside_sleeper_slots=bool(same[~sl_rows].all()),
                       sleeper_slots_differ=bool((~same[sl_rows]).all()),
                       genes_identical_outside=bool((res["on"][2] == res["off"][2])[~sl_rows].all()),
                       tags_on_sleeper_slots=res["on"][1][sl_rows].tolist(),
                       tags_off_sleeper_slots=res["off"][1][sl_rows].tolist())
    json.dump(R, open(os.path.join(OUT, "checks11.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
