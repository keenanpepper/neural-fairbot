"""Round-10 Stage 1: build PrudentBot successors on round 8's grown game (96 cells: old 8x8 region + new 4x8 region).

Round 9's build9 with every FairBot replaced by a PrudentBot. Predecessors are round 8's Part P evolved PrudentBot
residents (srp/P-cr11-s{s}/final.pt: PrudentBot-lineage agents, tag 5, top by final fitness; width 64, base game).
Every successor lives in one architecture for the market: width 96, depth 2 (arch8.Arch((96, 96))); width-64 cores are
embedded exactly (build9.embed64).

PrudentBot certified recipe (refs6.train_refs kind 'prudent', the recipe of round 8's pb bank, on all 96 cells):
  nominal: play k(c) where s_me >= t_hi AND s_DR <= -t_hi; defect where s_me <= t_lo OR s_DR >= -t_lo (t_hi 3, t_lo 0)
  certified (CROWN, inner box ramp over the first half): LB of the cooperation margin over s_me in [3, 8] x s_DR in
  [-8, -3] >= target 4; UB over s_me in [-8, 0] (any s_DR) <= -4; UB over s_DR in [0, 8] (any s_me) <= -4
  Adam, cosine decay to 5% of lr, logit penalty 1e-3 relu(|z| - 12)^2, bs 512, 16,000 steps. No input column frozen
  (a PrudentBot uses its s_DR input).
Builders (per seed s = 0, 1, 2), as in round 9:
  ft       fine-tuned: the top-32 predecessors (width 64 embedded in 96) after 2,000 plain Adam steps (lr 1e-3, bs 256)
           of the PrudentBot task loss: play k(c) at s_me ~ U[3, 8], s_DR ~ U[-8, -3] (the input region where a
           PrudentBot is meant to cooperate), contexts uniform over all 96 cells (round 8's C-cap capability training,
           restricted to a PrudentBot's cooperation inputs). Capable, not certified.
  warm     each of the top-64 predecessors embedded in width 96 (new units random in, zero out), then the certified
           recipe (lr 1e-2); warmlo: the same at lr 3e-3.
  scratch  the certified recipe from random width-96 init (lr 1e-2), 128 per seed.
KEEP rule: (i) the exact-copy pair reaches a certified cooperative fixed point under whole-domain Bound-cert (all 96
cells); (ii) certified defection against DefectRock in every cell of BOTH regions (region DR check d_old < 0 and
d_new < 0, i.e. CROWN/IBP upper bound of the margin toward DefectRock < 0 everywhere); (iii) slide-33 'D D' on both
regions (P(play k) < 0.5 against exact CooperateRock and DefectRock in old- and new-region contexts); (iv) capability
>= 0.99 on both regions.

  train    python src/build10.py train --out DIR
  assemble python src/build10.py assemble --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as Fnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import SQ, Core  # noqa: E402
from arch8 import Arch, arch_from_spec  # noqa: E402
from game8 import Game2  # noqa: E402
from refs6 import _boxes  # noqa: E402
from build9 import embed64, pair_cert, het_cert, T, load_pop_top  # noqa: E402,F401

R8 = "/shared/artifacts/silico/experiments/_flat/exp_01m9kangnhfh1r3qp45ch021ht"
R9 = "/shared/artifacts/silico/experiments/_flat/exp_01m9kv5z4xfc28ssxkdpcnc8tt"
SEEDS = (0, 1, 2)
H_NEW = 96
PB_TAG = 5
RECIPE = dict(kind="prudent", t_hi=3.0, t_lo=0.0, target=4.0, ramp=0.5, method="crown", bs=512, logit_pen=1e-3)
BUILDERS = {  # name: (init, lr, rows per seed)
    "warm": ("warm", 1e-2, 64),
    "warmlo": ("warm", 3e-3, 64),
    "scratch": ("scratch", 1e-2, 128),
}
FT = dict(steps=2000, lr=1e-3, bs=256, smin=3.0, dr_max=-3.0, n=32,
          log_at=(0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000))


# ---------------------------------------------------------------------------------------------------- inputs
def predecessors(s, dev, n=32):
    """Round 8 Part P (CooperateRock weight 11) final population, seed s: PrudentBot-lineage agents (tag 5), top n by
    final fitness (width 64, base game). The first 32 are the market's frozen predecessors."""
    st = torch.load(f"{R8}/srp/P-cr11-s{s}/final.pt", map_location=dev, weights_only=False)
    TH, tag, fit = st["TH"].to(dev), st["tag"].to(dev), st["fit"].to(dev)
    idx = torch.nonzero(tag == PB_TAG).flatten()
    idx = idx[torch.argsort(fit[idx], descending=True)][:n]
    return TH[idx]


def fb9_refs(dev, n=16):
    """Round 9 Stage-1 scratch FairBot successors (width 96, whole-domain certified): the grown-game FairBot reference."""
    S = torch.load(f"{R9}/stage1/successors.pt", map_location=dev, weights_only=False)
    return S["kept"]["scratch"].to(dev)[:n]


# ---------------------------------------------------------------------------------------------------- losses
def pb_cert_loss_rows(core, game, th, x_gen, t, steps, R, dev):
    """Per-row loss of the PrudentBot certified recipe (refs6.train_refs kind 'prudent', cert=True)."""
    n, bs = th.shape[0], R["bs"]
    c, cell = game.sample((n, bs), x_gen)
    kc = game.k[cell]
    sme = (torch.rand(n, bs, generator=x_gen, device=dev) * 2 - 1) * SQ
    sdr = (torch.rand(n, bs, generator=x_gen, device=dev) * 2 - 1) * SQ
    x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
    z = core.logits(th, x)
    lo_ = Core.coop_logodds(z, kc)
    coop = (sme >= R["t_hi"]) & (sdr <= -R["t_hi"])
    dfx = (sme <= R["t_lo"]) | (sdr >= -R["t_lo"])
    nom = (Fnn.softplus(-lo_) * coop + Fnn.softplus(lo_) * dfx).mean(1)
    loss = nom
    scale = min(1.0, t / max(1, steps * R["ramp"]))
    if scale > 0:
        lo, hi, kb = _boxes(game, n, (R["t_hi"], SQ), (-SQ, -R["t_hi"]), scale, dev, 1)
        LB, _ = core.bound_margin(th, lo, hi, kb, R["method"])
        lo, hi, kb = _boxes(game, n, (-SQ, R["t_lo"]), (-SQ, SQ), scale, dev, 1)
        _, UB1 = core.bound_margin(th, lo, hi, kb, R["method"])
        lo, hi, kb = _boxes(game, n, (-SQ, SQ), (-R["t_lo"], SQ), scale, dev, 1)
        _, UB2 = core.bound_margin(th, lo, hi, kb, R["method"])
        loss = loss + Fnn.softplus(R["target"] - LB).mean(1) + Fnn.softplus(R["target"] + UB1).mean(1) + \
            Fnn.softplus(R["target"] + UB2).mean(1)
    loss = loss + R["logit_pen"] * torch.relu(z.abs() - 12).pow(2).mean((1, 2))
    return loss, nom, scale


def pb_task_loss(core, game, th, bs, gen, smin=3.0, dr_max=-3.0, two=False):
    """PrudentBot task (capability) loss, per row: play k(c) at s_me ~ U[smin, 8], s_DR ~ U[-8, dr_max], contexts
    uniform over every cell of `game`, + logit penalty. two=True adds the defect branches (s_me in [-8, 0] with any s_DR;
    s_DR in [0, 8] with any s_me): the PrudentBot analogue of round 8's 'two' probe loss."""
    n, dev = th.shape[0], th.device
    c, cell = game.sample((n, bs), gen)
    sme = torch.rand(n, bs, generator=gen, device=dev) * (SQ - smin) + smin
    sdr = -SQ + torch.rand(n, bs, generator=gen, device=dev) * (dr_max + SQ)
    z = core.logits(th, torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1))
    loss = Fnn.softplus(-Core.coop_logodds(z, game.k[cell])).mean(1) + 1e-3 * torch.relu(z.abs() - 12).pow(2).mean((1, 2))
    if two:
        u = lambda: (torch.rand(n, bs, generator=gen, device=dev) * 2 - 1) * SQ
        c2, cell2 = game.sample((n, bs), gen)
        x2 = torch.cat([(-torch.rand(n, bs, generator=gen, device=dev) * SQ)[..., None] / SQ, u()[..., None] / SQ, c2], -1)
        loss = loss + Fnn.softplus(Core.coop_logodds(core.logits(th, x2), game.k[cell2])).mean(1)
        c3, cell3 = game.sample((n, bs), gen)
        x3 = torch.cat([u()[..., None] / SQ, (torch.rand(n, bs, generator=gen, device=dev) * SQ)[..., None] / SQ, c3], -1)
        loss = loss + Fnn.softplus(Core.coop_logodds(core.logits(th, x3), game.k[cell3])).mean(1)
    return loss


@torch.no_grad()
def dr_region(W, th):
    return W.dr_check(th)


@torch.no_grad()
def rock_coop(W, core, game, th, rock, gen, M=64):
    """P(play k) against an exact rock ('CR' / 'DR') in contexts of `game` (a region)."""
    c, cell = game.sample((th.shape[0], M), gen)
    z, _ = W.vs_rock(th, rock, c, game.k[cell])
    return Core.pk_from_logits(z, game.k[cell]).mean(1)


def finetune(core, game, gold, gnew, th0, W, Wo, dev, gen):
    """FT: plain Adam on the PrudentBot task loss (whole grown game). Returns final cores and a per-step log."""
    from common7 import capability, copy_certified, rel_dist
    from world8 import World8
    th = th0.clone()
    m, v = torch.zeros_like(th), torch.zeros_like(th)
    log = []
    cg = torch.Generator(device=dev).manual_seed(77)

    def rec(t):
        co, uo = copy_certified(Wo, th, cg)
        cw, _ = copy_certified(W, th, cg)
        return dict(step=t, old_cert=float(co.float().mean()), whole_cert=float(cw.float().mean()),
                    cap_old=float(capability(core, gold, th).mean()), cap_new=float(capability(core, gnew, th).mean()),
                    d_old_median=float(Wo.dr_check(th).median()), d_whole_median=float(W.dr_check(th).median()),
                    drcert_new=float((World8("cert", gnew, core, device=dev).dr_check(th) < 0).float().mean()),
                    drift_median=float(rel_dist(th, th0).median()) if t else 0.0,
                    coop_CR_old=float(rock_coop(Wo, core, gold, th, "CR", cg).mean()),
                    coop_CR_new=float(rock_coop(Wo, core, gnew, th, "CR", cg).mean()))
    log.append(rec(0))
    for t in range(1, FT["steps"] + 1):
        P = th.detach().requires_grad_(True)
        loss = pb_task_loss(core, game, P, FT["bs"], gen, FT["smin"], FT["dr_max"])
        (g,) = torch.autograd.grad(loss.sum(), P)
        with torch.no_grad():
            m.mul_(0.9).add_(0.1 * g)
            v.mul_(0.999).add_(0.001 * g * g)
            th = th - FT["lr"] * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
        if t in FT["log_at"]:
            log.append(rec(t) | dict(loss=float(loss.detach().mean())))
            print(f"[ft] {json.dumps(log[-1])}", flush=True)
    return th.detach(), log


# ---------------------------------------------------------------------------------------------------- training
def train(a):
    from world8 import World8
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    game = Game2(4, 8, device=dev)
    gold, gnew = game.sub("old"), game.sub("new")
    core = Arch((H_NEW, H_NEW))
    os.makedirs(a.out, exist_ok=True)
    st_path = os.path.join(a.out, "train_state.pt")
    t0 = time.time()
    if os.path.exists(st_path):
        st = torch.load(st_path, map_location=dev, weights_only=False)
        print(f"[train] resume from step {st['t']}", flush=True)
    else:
        rows, meta = [], []
        g_init = torch.Generator(device=dev).manual_seed(10900)
        for s in SEEDS:
            pre = predecessors(s, dev, n=64)
            print(f"[train] seed {s}: {pre.shape[0]} PrudentBot predecessors", flush=True)
            for b in a.builders.split(","):
                init, lr, nper = BUILDERS[b]
                nper = min(nper, a.max_per) if a.max_per else nper
                if init == "warm":
                    nper = min(nper, pre.shape[0])
                    th = embed64(pre[:nper], new_in="random", gen=g_init)
                    pidx = list(range(nper))
                else:
                    g0 = torch.Generator(device=dev).manual_seed(10600 + s)
                    th = core.init(nper, g0, dev)
                    pidx = [-1] * nper
                rows.append(th)
                meta += [dict(builder=b, seed=s, lr=lr, pred=pi) for pi in pidx]
        th = torch.cat(rows)
        lr = torch.tensor([m_["lr"] for m_ in meta], device=dev)
        st = dict(t=0, th=th, m=torch.zeros_like(th), v=torch.zeros_like(th), lr=lr, meta=meta, steps=a.steps,
                  th0=th.clone(), recipe=RECIPE, log=[])
        from build9 import check_embed
        gck = torch.Generator(device=dev).manual_seed(5)
        pre0 = predecessors(0, dev, n=8)
        dz, du = check_embed(pre0, embed64(pre0, new_in="random", gen=gck), game, gck)
        dz2, du2 = check_embed(pre0, embed64(pre0), game, gck)
        # old-region copy certificate unchanged by the embedding (the predecessors' certified domain)
        from common7 import copy_certified
        Wo64, WoH = World8("cert", gold, Arch((64, 64)), device=dev), World8("cert", gold, core, device=dev)
        _, uo64 = copy_certified(Wo64, pre0, gck)
        _, uoH = copy_certified(WoH, embed64(pre0, new_in="random", gen=gck), gck)
        st["embed_check"] = dict(warm_dlogit=dz, warm_du=du, zero_dlogit=dz2, zero_du=du2,
                                 warm_du_old=float((uo64 - uoH).abs().max()), u_old_pre0=T(uo64, 3))
        print(f"[train] embed check {st['embed_check']}", flush=True)
        assert dz < 1e-4 and du < 1e-3 and dz2 < 1e-4 and du2 < 1e-3 and st["embed_check"]["warm_du_old"] < 1e-3
        # fine-tuned builder (cheap; stored in the state so a resume does not redo it)
        W, Wo = World8("cert", game, core, device=dev), World8("cert", gold, core, device=dev)
        fts, ftlog = [], {}
        for s in SEEDS:
            gft = torch.Generator(device=dev).manual_seed(10700 + s)
            p96 = embed64(predecessors(s, dev, n=FT["n"]))
            th_ft, lg = finetune(core, game, gold, gnew, p96, W, Wo, dev, gft)
            fts.append(th_ft.cpu())
            ftlog[str(s)] = lg
        st["ft"], st["ft_log"] = fts, ftlog
        print(f"[train] fine-tuned builder done ({time.time() - t0:.0f}s)", flush=True)
    th, m, v, lr, steps = st["th"], st["m"], st["v"], st["lr"], st["steps"]
    n = th.shape[0]
    x_gen = torch.Generator(device=dev).manual_seed(10100 + st["t"])
    b1, b2, eps = 0.9, 0.999, 1e-8
    print(f"[train] n={n} rows P={core.P} steps={steps} builders={sorted(set(x['builder'] for x in st['meta']))}",
          flush=True)
    try:
        from silico.slurm_telemetry import report_progress
    except Exception:
        report_progress = None
    t_last = time.time()
    for t in range(st["t"], steps):
        P = th.detach().requires_grad_(True)
        loss, nom, scale = pb_cert_loss_rows(core, game, P, x_gen, t, steps, RECIPE, dev)
        (g,) = torch.autograd.grad(loss.sum(), P)
        with torch.no_grad():
            m.mul_(b1).add_((1 - b1) * g)
            v.mul_(b2).add_((1 - b2) * g * g)
            mh = m / (1 - b1 ** (t + 1))
            vh = v / (1 - b2 ** (t + 1))
            cosf = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t / steps))
            th = th - (lr * cosf)[:, None] * mh / (vh.sqrt() + eps)
        if t % 500 == 0 or t == steps - 1:
            rec = dict(step=t, loss=float(loss.detach().mean()), nom=float(nom.detach().mean()), scale=scale,
                       sec=time.time() - t0, sec_per_step=(time.time() - t_last) / (1 if t == st["t"] else 500))
            t_last = time.time()
            for b in sorted(set(x["builder"] for x in st["meta"])):
                ii = torch.tensor([i for i, x in enumerate(st["meta"]) if x["builder"] == b], device=dev)
                rec[f"loss_{b}"] = float(loss.detach()[ii].mean())
            st["log"].append(rec)
            print(f"[train] {json.dumps(rec)}", flush=True)
            if report_progress is not None:
                report_progress(step=t + 1, total_steps=steps, phase="certified-training")
        if (t + 1) % a.save_every == 0 or t == steps - 1:
            st.update(t=t + 1, th=th.detach(), m=m, v=v)
            torch.save(st, st_path + ".tmp")
            os.replace(st_path + ".tmp", st_path)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            st.update(t=t + 1, th=th.detach(), m=m, v=v)
            torch.save(st, st_path + ".tmp")
            os.replace(st_path + ".tmp", st_path)
            print(f"[train] paused at step {t + 1}", flush=True)
            return
    torch.save(dict(th=th.detach().cpu(), th0=st["th0"].cpu(), meta=st["meta"], recipe=RECIPE, steps=steps,
                    embed_check=st.get("embed_check"), log=st["log"], ft=st["ft"], ft_log=st["ft_log"], ft_cfg=FT),
               os.path.join(a.out, "trained.pt"))
    print(f"[train] done {steps} steps in {(time.time() - t0) / 60:.1f} min -> {a.out}/trained.pt", flush=True)


# ---------------------------------------------------------------------------------------------------- assemble
def assemble(a):
    from world8 import World8
    from common7 import capability, copy_certified, rel_dist
    from invaders7 import make_sleepers
    from clamp6 import clamp_distance
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    game = Game2(4, 8, device=dev)
    gold, gnew = game.sub("old"), game.sub("new")
    core, a64 = Arch((H_NEW, H_NEW)), Arch((64, 64))
    W, Wo, Wn = (World8("cert", g, core, device=dev) for g in (game, gold, gnew))
    Wto, Wt = World8("testold", game, core, device=dev), World8("test", game, core, device=dev)
    gen = torch.Generator(device=dev).manual_seed(4343)
    tr = torch.load(os.path.join(a.out, "trained.pt"), map_location=dev, weights_only=False)
    th, meta = tr["th"].to(dev), tr["meta"]
    n = th.shape[0]
    out = dict(recipe=tr["recipe"], steps=tr["steps"], embed_check=tr.get("embed_check"), ft_cfg=tr["ft_cfg"],
               ft_log=tr["ft_log"], train_log_last=tr["log"][-1] if tr["log"] else None, builders={}, seeds={})

    def profile(X, pre=""):
        """Certificate parts of cores X: whole / old / new copy cert, region DR checks, rock rows, capability."""
        if X.shape[0] == 0:
            return {}
        cw, u = copy_certified(W, X, gen)
        co, uo = copy_certified(Wo, X, gen)
        cn, un = copy_certified(Wn, X, gen)
        d, do, dn = W.dr_check(X), Wo.dr_check(X), Wn.dr_check(X)
        capo, capn = capability(core, gold, X), capability(core, gnew, X)
        r = dict(cw=cw, co=co, cn=cn, u=u, uo=uo, un=un, d=d, do=do, dn=dn, capo=capo, capn=capn)
        for rk in ("CR", "DR"):
            r[f"{rk}_old"] = rock_coop(Wo, core, gold, X, rk, gen)
            r[f"{rk}_new"] = rock_coop(Wn, core, gnew, X, rk, gen)
        r["dd_both"] = (r["CR_old"] < 0.5) & (r["CR_new"] < 0.5) & (r["DR_old"] < 0.5) & (r["DR_new"] < 0.5)
        r["drcert_both"] = (do < 0) & (dn < 0)
        r["cap_both"] = (capo >= 0.99) & (capn >= 0.99)
        r["keep"] = cw & r["drcert_both"] & r["dd_both"] & r["cap_both"]
        return r

    def summ(r):
        if not r:
            return {}
        f = lambda x: float(x.float().mean())
        med = lambda x: float(x.median())
        return dict(n=int(r["cw"].numel()), whole_cert=f(r["cw"]), old_cert=f(r["co"]), new_cert=f(r["cn"]),
                    drcert_both=f(r["drcert_both"]), dd_both=f(r["dd_both"]), cap_both=f(r["cap_both"]), keep=f(r["keep"]),
                    whole_cert_and_cap=f(r["cw"] & r["cap_both"]), whole_cert_not_drcert=f(r["cw"] & ~r["drcert_both"]),
                    d_whole_median=med(r["d"]), d_old_median=med(r["do"]), d_new_median=med(r["dn"]),
                    u_whole_median=med(r["u"]), u_old_median=med(r["uo"]), u_new_median=med(r["un"]),
                    cap_old_mean=f(r["capo"]), cap_new_mean=f(r["capn"]),
                    coop_CR_old=f(r["CR_old"]), coop_CR_new=f(r["CR_new"]), coop_DR_old=f(r["DR_old"]),
                    coop_DR_new=f(r["DR_new"]))

    # ---------------------------------------------------------------- evaluate every trained core
    R_all = profile(th)
    keep = R_all["keep"]
    if a.debug_keep_all:
        keep = torch.ones_like(keep)
    bname = [m_["builder"] for m_ in meta]
    pred64 = {s: predecessors(s, dev, n=64) for s in SEEDS}
    pred96 = {s: embed64(pred64[s]) for s in SEEDS}
    dist_oldblock = torch.full((n,), float("nan"), device=dev)
    dist_whole = torch.full((n,), float("nan"), device=dev)
    oldmask = embed64(torch.ones(1, a64.P, device=dev))[0] != 0
    for i, m_ in enumerate(meta):
        P0 = pred96[m_["seed"]]
        ref = P0[m_["pred"]][None] if m_["pred"] >= 0 else P0[(th[i][None] - P0).norm(dim=1).argmin()][None]
        dist_whole[i] = rel_dist(th[i][None], ref)[0]
        dist_oldblock[i] = ((th[i] - ref[0])[oldmask].norm() / ref[0][oldmask].norm())
    for b in sorted(set(bname)):
        rec = dict(per_seed={})
        for s in SEEDS:
            ii = torch.tensor([i for i in range(n) if bname[i] == b and meta[i]["seed"] == s], device=dev)
            rec["per_seed"][str(s)] = dict(trained=int(ii.numel()), kept=int(keep[ii].sum()),
                                           whole_cert=int(R_all["cw"][ii].sum()), drcert_both=int(R_all["drcert_both"][ii].sum()),
                                           cap_ge_099_both=int(R_all["cap_both"][ii].sum()))
        ii = torch.tensor([i for i in range(n) if bname[i] == b], device=dev)
        k = ii[keep[ii]]
        sub = {kk: vv[ii] for kk, vv in R_all.items()}
        rec.update(trained=int(ii.numel()), kept=int(keep[ii].sum()), yield_frac=float(keep[ii].float().mean()),
                   lr=meta[int(ii[0])]["lr"], all=summ(sub))
        if k.numel():
            ksub = {kk: vv[k] for kk, vv in R_all.items()}
            rec.update(kept_summary=summ(ksub), u_kept=T(R_all["u"][k], 3), d_old_kept=T(R_all["do"][k], 3),
                       d_new_kept=T(R_all["dn"][k], 3), dist_whole_kept_median=float(dist_whole[k].median()),
                       dist_oldblock_kept_median=float(dist_oldblock[k].median()))
        out["builders"][b] = rec
        print(f"[assemble] {b}: kept {rec['kept']}/{rec['trained']} per-seed {[v['kept'] for v in rec['per_seed'].values()]} "
              f"all {json.dumps({kk: round(vv, 4) for kk, vv in rec['all'].items()})} ({time.time() - t0:.0f}s)", flush=True)
    # ---------------------------------------------------------------- the market's warm builder (round 9's rule)
    kept_of = lambda b, s: th[[i for i in range(n) if bname[i] == b and meta[i]["seed"] == s and bool(keep[i])]] \
        if any(bname[i] == b and meta[i]["seed"] == s and bool(keep[i]) for i in range(n)) else th[:0]
    wk, wlk = out["builders"]["warm"]["kept"], out["builders"].get("warmlo", {}).get("kept", 0)
    warm_b = "warm" if (wk >= 48 or wk >= wlk) else "warmlo"
    out["market_warm_builder"] = warm_b
    out["market_warm_rule"] = ("round 9's rule: market warm builder = 'warm' (lr 1e-2, the scratch recipe) unless it keeps "
                               "< 48 cores (16 per seed) and 'warmlo' keeps more; if the chosen warm builder keeps 0 "
                               "cores the market runs with the scratch builder only")
    warm_total = out["builders"][warm_b]["kept"]
    out["market_types"] = "ft,warm,scratch,slsucc" if warm_total > 0 else "ft,scratch,slsucc"
    # ---------------------------------------------------------------- references
    rocks = embed64(torch.load(f"{R8}/bank/grow_rocks_4x8.pt", map_location=dev, weights_only=False)["theta"].to(dev))
    fb9 = fb9_refs(dev, 16)
    banks = {}
    for nm in ("w48all", "w96", "d3", "hp2", "pb", "b64x"):
        b_ = torch.load(f"{R8}/bank/{nm}_bank.pt", map_location=dev, weights_only=False)
        banks[nm] = (b_["theta"].to(dev)[:16], arch_from_spec(b_["arch"]))
    out["fb9_ref"] = dict(n=int(fb9.shape[0]), profile=summ(profile(fb9)))
    out["pb_bank_old"] = dict(copy_cert_old=float(copy_certified(Wo, embed64(banks["pb"][0]), gen)[0].float().mean()))
    # ---------------------------------------------------------------- per seed: market sets + Stage-1 compat
    all_kept = {"warm": [], "warmlo": [], "scratch": [], "slsucc": [], "ft": []}
    fts = tr["ft"]
    for s in SEEDS:
        sr = {}
        pred = pred96[s][:32]
        ft = fts[s].to(dev)
        warm, scr = kept_of(warm_b, s)[:32], kept_of("scratch", s)[:32]
        for b in ("warm", "warmlo", "scratch"):
            if b in out["builders"]:
                all_kept[b].append(kept_of(b, s))
        par = []
        for j in range(32):
            src = warm if (j % 2 == 0 and warm.shape[0]) or not scr.shape[0] else scr
            par.append(src[(j // 2) % src.shape[0]])
        par = torch.stack(par)
        g_s = torch.Generator(device=dev).manual_seed(7700 + s)
        r_ = torch.rand(32, gnew.ncell, generator=g_s, device=dev).argsort(-1)
        trig = game.new_cells[r_[:, :a.sl_trig]]
        sl, val = make_sleepers(core, game, par, trig, g_s, steps=a.sl_steps, lr=1e-2)
        sr["sleeper_validity"] = {k_: float(v_.mean()) for k_, v_ in val.items()}
        sr["sleeper_validity_min"] = {k_: float(v_.min()) for k_, v_ in val.items()}
        all_kept["slsucc"].append(sl)
        all_kept["ft"].append(ft)
        for nmX, X in (("pred", pred), ("ft", ft), ("warm", warm), ("scratch", scr), ("slsucc", sl)):
            sr[f"profile_{nmX}"] = summ(profile(X))
        partners = torch.cat([warm[:16], scr[:16]])
        for nmX, X in (("slsucc", sl), ("ft", ft), ("warm", warm), ("scratch", scr)):
            if not X.shape[0]:
                continue
            for wn, WW in (("testold", Wto), ("test", Wt), ("cert", W)):
                sr[f"pass_{nmX}_{wn}"] = pair_cert(WW, partners, X, gen)["a_verifies_b"]
        # compatibility: predecessors (old region), round-9 FairBots (whole domain, both directions), each other
        for nmX, X in (("warm", warm), ("scratch", scr), ("slsucc", sl), ("ft", ft),
                       ("warmlo", kept_of("warmlo", s)[:32] if "warmlo" in out["builders"] else th[:0])):
            if not X.shape[0]:
                continue
            sr[f"compat_pred_old_{nmX}"] = pair_cert(Wo, X, pred, gen)["cert"]
            r9 = pair_cert(W, X, fb9, gen)
            sr[f"fb9_whole_{nmX}"] = dict(cert=r9["cert"], pb_verifies_fb=r9["a_verifies_b"],
                                          fb_verifies_pb=r9["b_verifies_a"], mutual=r9["mutual"])
        if warm.shape[0] and scr.shape[0]:
            sr["cross_warm_scratch_whole"] = pair_cert(W, warm, scr, gen)["cert"]
            sr["within_warm_whole"] = pair_cert(W, warm, warm, gen)["cert"]
        if scr.shape[0]:
            sr["within_scratch_whole"] = pair_cert(W, scr, scr, gen)["cert"]
        sr["pred_copy_cert_old"] = float(copy_certified(Wo, pred, gen)[0].float().mean())
        sr["pred_copy_cert_whole"] = float(copy_certified(W, pred, gen)[0].float().mean())
        sr["n_market"] = dict(warm=int(warm.shape[0]), scratch=int(scr.shape[0]), ft=int(ft.shape[0]), slsucc=32)
        types = dict(ft=ft.cpu(), scratch=scr.cpu(), slsucc=sl.cpu())
        if warm.shape[0]:
            types["warm"] = warm.cpu()
        market = dict(types=types, trig=dict(slsucc=trig.cpu()), ANC=pred.cpu(), rocks=rocks.cpu(), arch=[H_NEW, H_NEW],
                      game=game.config(), info=dict(seed=s, warm_builder=warm_b, sleeper_parents="alternate warm/scratch",
                                                    sl_trig=a.sl_trig, sl_steps=a.sl_steps, agent_kind="prudent",
                                                    predecessors="r8 srp/P-cr11-s{s} PB-lineage top-32 by fitness"))
        torch.save(market, os.path.join(a.out, f"market_s{s}.pt"))
        out["seeds"][str(s)] = sr
        print(f"[assemble] seed {s}: {json.dumps(sr)[:2500]} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(out, open(os.path.join(a.out, "stage1.json"), "w"), indent=1)
    # ---------------------------------------------------------------- cross-recipe banks (old region, heterogeneous)
    xr = {}
    for b in ("warm", "warmlo", "scratch", "ft"):
        if not all_kept.get(b):
            continue
        X = torch.cat(all_kept[b])[:32]
        if not X.shape[0]:
            continue
        xr[b] = {nm: het_cert(Wo, World8("cert", gold, arB, device=dev), X, B, gen) for nm, (B, arB) in banks.items()}
    out["xrecipe_old"] = xr
    print(f"[assemble] cross-recipe (old region): {json.dumps(xr)}", flush=True)
    # ---------------------------------------------------------------- clamp distance (whole domain)
    if a.clamp_n:
        cl = {}
        groups = [("warm", torch.cat(all_kept[warm_b]) if all_kept[warm_b] else th[:0]),
                  ("scratch", torch.cat(all_kept["scratch"]))]
        for nm, X in groups:
            X = X[: a.clamp_n]
            if not X.shape[0]:
                continue
            v = W.verify_pair(X, X, gen)
            r = clamp_distance(core.hidden, X, torch.stack([v["w"], v["dA"]], 1), game, steps=300, core=core, seed=8)
            cl[nm] = dict(n=int(X.shape[0]), dist=T(r["dist"]), median=float(r["dist"].median()), acc0=T(r["acc0"]))
            print(f"[assemble] clamp {nm}: median {cl[nm]['median']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        X = pred96[0][: a.clamp_n]
        v = Wo.verify_pair(X, X, gen)
        r = clamp_distance(core.hidden, X, torch.stack([v["w"], v["dA"]], 1), gold, steps=300, core=core, seed=8)
        cl["predecessor_old"] = dict(n=int(X.shape[0]), dist=T(r["dist"]), median=float(r["dist"].median()))
        out["clamp"] = cl
    torch.save(dict(kept={b: torch.cat(v).cpu() for b, v in all_kept.items() if v},
                    all=dict(th=th.cpu(), meta=meta, keep_used=keep.cpu(), **{k_: v_.cpu() for k_, v_ in R_all.items()},
                             dist_oldblock=dist_oldblock.cpu())), os.path.join(a.out, "successors.pt"))
    out["sec"] = time.time() - t0
    json.dump(out, open(os.path.join(a.out, "stage1.json"), "w"), indent=1)
    print(f"[assemble] done in {time.time() - t0:.0f}s -> {a.out}/stage1.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "assemble"])
    ap.add_argument("--sl_trig", type=int, default=2)
    ap.add_argument("--sl_steps", type=int, default=600)
    ap.add_argument("--clamp_n", type=int, default=8)
    ap.add_argument("--debug_keep_all", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--builders", default="warm,warmlo,scratch")
    ap.add_argument("--max_per", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--max_minutes", type=float, default=0.0)
    a = ap.parse_args()
    a.out = os.path.expandvars(a.out)
    if a.cmd == "train":
        train(a)
    else:
        assemble(a)


if __name__ == "__main__":
    main()
