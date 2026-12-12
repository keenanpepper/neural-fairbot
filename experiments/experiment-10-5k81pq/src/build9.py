"""Round-9 Stage 1: build successors on round 8's grown game (96 cells: old 8x8 region + new 4x8 region).

Every successor lives in one architecture for the market: width 96, depth 2 (arch8.Arch((96, 96))). Width-64 cores are
embedded EXACTLY (embed64: the 32 extra units of each hidden layer get zero weights in and out), so their function and
their IBP/CROWN bounds are unchanged (checked by `check_embed`).

Builders (per seed s = 0, 1, 2):
  ft       Fine-tuned: round 8's capability-training residents (C-cap-s{s} final population, top 32 by fitness),
           width 64 embedded in 96. Capable on the new region, not certified.
  warm     Certified, warm-started and grown: each of the top-64 residents of round 7's ancestor-kept population
           (abl/sel-cert-b-anc-s{s}) is embedded in width 96 with the 32 new units given random INCOMING weights and
           zero OUTGOING weights (function and certificate unchanged at step 0), then trained with round 8's grow_fb
           certified FairBot recipe (refs6.train_refs kind 'fairbot': nominal FairBot loss + CROWN certified hinge on
           every cell, margin target 4, t_hi 3, t_lo 0, box ramp over the first half, Adam with cosine decay to 5% of
           lr, logit penalty) on all 96 cells. The certificate may lapse during training. Two learning rates: warm
           (lr 1e-2, the recipe's) and warmlo (lr 3e-3).
  scratch  Certified from scratch: the same recipe from random width-96 init (lr 1e-2).
  The s_DR input column is frozen during training (at 0 for scratch, as in the recipe; at the inherited value for warm).
A trained core is KEPT iff its exact-copy pair reaches a certified cooperative fixed point under whole-domain
Bound-cert (World8 'cert' on all 96 cells) AND its capability (common7.capability) is >= 0.99 on both regions.

  train    python src/build9.py train --out DIR [--steps 16000]     (resumable: state saved every --save_every steps)
  assemble python src/build9.py assemble --out DIR                 (selection, sleepers, ft, predecessors, Stage-1
                                                                     metrics, market_s{s}.pt files)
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
from core6 import SQ, Core, Game  # noqa: E402
from arch8 import Arch, arch_from_spec  # noqa: E402
from game8 import Game2  # noqa: E402
from refs6 import _boxes  # noqa: E402

R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
R8 = "/shared/artifacts/silico/experiments/_flat/exp_01m9kangnhfh1r3qp45ch021ht"
SEEDS = (0, 1, 2)
H_NEW = 96
RECIPE = dict(t_hi=3.0, t_lo=0.0, target=4.0, ramp=0.5, method="crown", bs=512, logit_pen=1e-3)
BUILDERS = {  # name: (init, lr, rows per seed)
    "warm": ("warm", 1e-2, 64),
    "warmlo": ("warm", 3e-3, 64),
    "scratch": ("scratch", 1e-2, 128),
}


# ---------------------------------------------------------------------------------------------------- embedding
def embed64(th64, H=H_NEW, new_in=None, gen=None):
    """Width-64 depth-2 cores [n, P64] -> width-H cores [n, PH]. Old units keep their weights. New units: zero outgoing
    weights (W2[:, 64:], W3[:, 64:]); incoming weights zero (new_in=None, exact zero units) or random with the default
    init scale (new_in='random', warm start). Function and IBP/CROWN margin bounds are unchanged either way."""
    a64, aH = Arch((64, 64)), Arch((H, H))
    n, dev = th64.shape[0], th64.device
    p = a64.unflat(th64)
    out = torch.zeros(n, aH.P, device=dev)
    q = aH.unflat(out)  # views into out
    q["W1"][:, :64] = p["W1"]
    q["b1"][:, :64] = p["b1"]
    q["W2"][:, :64, :64] = p["W2"]
    q["b2"][:, :64] = p["b2"]
    q["W3"][:, :, :64] = p["W3"]
    q["b3"][:] = p["b3"]
    if new_in == "random":
        r = lambda shape, fan: (torch.rand(*shape, generator=gen, device=dev) * 2 - 1) / math.sqrt(fan)
        q["W1"][:, 64:] = r((n, H - 64, 4), 4)
        q["b1"][:, 64:] = r((n, H - 64), 4)
        q["W2"][:, 64:, :] = r((n, H - 64, H), H)
        q["W2"][:, :, 64:] = 0.0          # new layer-1 units: zero outgoing
        q["b2"][:, 64:] = r((n, H - 64), H)
    return out


@torch.no_grad()
def check_embed(th64, thH, game, gen):
    """Max |logit difference| between a width-64 core and its embedding over random inputs; and copy-certificate u."""
    from world8 import World8
    from common7 import copy_certified
    a64, aH = Arch((64, 64)), Arch((H_NEW, H_NEW))
    n = th64.shape[0]
    c, _ = game.sample((n, 256), gen)
    s = (torch.rand(n, 256, 2, generator=gen, device=c.device) * 2 - 1)
    x = torch.cat([s, c], -1)
    dz = (a64.logits(th64, x) - aH.logits(thH, x)).abs().max()
    W64, WH = World8("cert", game, a64, device=c.device), World8("cert", game, aH, device=c.device)
    _, u64 = copy_certified(W64, th64, gen)
    _, uH = copy_certified(WH, thH, gen)
    return float(dz), float((u64 - uH).abs().max())


# ---------------------------------------------------------------------------------------------------- training
def cert_loss_rows(core, game, th, x_gen, t, steps, R, dev):
    """Per-row loss of the grow_fb certified FairBot recipe (refs6.train_refs kind 'fairbot', cert=True)."""
    n, bs = th.shape[0], R["bs"]
    c, cell = game.sample((n, bs), x_gen)
    kc = game.k[cell]
    sme = (torch.rand(n, bs, generator=x_gen, device=dev) * 2 - 1) * SQ
    sdr = (torch.rand(n, bs, generator=x_gen, device=dev) * 2 - 1) * SQ
    x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
    z = core.logits(th, x)
    lo_ = Core.coop_logodds(z, kc)
    coop, dfx = sme >= R["t_hi"], sme <= R["t_lo"]
    nom = (Fnn.softplus(-lo_) * coop + Fnn.softplus(lo_) * dfx).mean(1)
    loss = nom
    scale = min(1.0, t / max(1, steps * R["ramp"]))
    if scale > 0:
        lo, hi, kb = _boxes(game, n, (R["t_hi"], SQ), (-SQ, SQ), scale, dev, 1)
        LB, _ = core.bound_margin(th, lo, hi, kb, R["method"])
        lo, hi, kb = _boxes(game, n, (-SQ, R["t_lo"]), (-SQ, SQ), scale, dev, 1)
        _, UB = core.bound_margin(th, lo, hi, kb, R["method"])
        loss = loss + Fnn.softplus(R["target"] - LB).mean(1) + Fnn.softplus(R["target"] + UB).mean(1)
    loss = loss + R["logit_pen"] * torch.relu(z.abs() - 12).pow(2).mean((1, 2))
    return loss, nom, scale


def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    game = Game2(4, 8, device=dev)
    core = Arch((H_NEW, H_NEW))
    os.makedirs(a.out, exist_ok=True)
    st_path = os.path.join(a.out, "train_state.pt")
    t0 = time.time()
    if os.path.exists(st_path):
        st = torch.load(st_path, map_location=dev, weights_only=False)
        print(f"[train] resume from step {st['t']}", flush=True)
    else:
        rows, meta = [], []
        g_init = torch.Generator(device=dev).manual_seed(9900)
        for s in SEEDS:
            pre = predecessors(s, dev, n=64)
            for b in a.builders.split(","):
                init, lr, nper = BUILDERS[b]
                nper = min(nper, a.max_per) if a.max_per else nper
                if init == "warm":
                    th = embed64(pre[:nper], new_in="random", gen=g_init)
                    pidx = list(range(nper))
                else:
                    g0 = torch.Generator(device=dev).manual_seed(9600 + s)
                    th = core.init(nper, g0, dev)
                    th[:, core.s_col_mask(1, dev)] = 0.0
                    pidx = [-1] * nper
                rows.append(th)
                meta += [dict(builder=b, seed=s, lr=lr, pred=pi) for pi in pidx]
        th = torch.cat(rows)
        lr = torch.tensor([m["lr"] for m in meta], device=dev)
        st = dict(t=0, th=th, m=torch.zeros_like(th), v=torch.zeros_like(th), lr=lr, meta=meta, steps=a.steps,
                  th0=th.clone(), gen=None, recipe=RECIPE, log=[])
        # warm start sanity check: function and certificate unchanged by the embedding (both builders)
        gck = torch.Generator(device=dev).manual_seed(5)
        pre0 = predecessors(0, dev, n=8)
        dz, du = check_embed(pre0, embed64(pre0, new_in="random", gen=gck), game, gck)
        dz2, du2 = check_embed(pre0, embed64(pre0), game, gck)
        st["embed_check"] = dict(warm_dlogit=dz, warm_du=du, zero_dlogit=dz2, zero_du=du2)
        print(f"[train] embed check {st['embed_check']}", flush=True)
        assert dz < 1e-4 and du < 1e-3 and dz2 < 1e-4 and du2 < 1e-3, st["embed_check"]
    th, m, v, lr, steps = st["th"], st["m"], st["v"], st["lr"], st["steps"]
    n = th.shape[0]
    fix = core.s_col_mask(1, dev)
    x_gen = torch.Generator(device=dev).manual_seed(9100 + st["t"])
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
        loss, nom, scale = cert_loss_rows(core, game, P, x_gen, t, steps, RECIPE, dev)
        (g,) = torch.autograd.grad(loss.sum(), P)
        g[:, fix] = 0.0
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
            tmp = st_path + ".tmp"
            torch.save(st, tmp)
            os.replace(tmp, st_path)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            st.update(t=t + 1, th=th.detach(), m=m, v=v)
            torch.save(st, st_path + ".tmp")
            os.replace(st_path + ".tmp", st_path)
            print(f"[train] paused at step {t + 1}", flush=True)
            return
    torch.save(dict(th=th.detach().cpu(), th0=st["th0"].cpu(), meta=st["meta"], recipe=RECIPE, steps=steps,
                    embed_check=st.get("embed_check"), log=st["log"]), os.path.join(a.out, "trained.pt"))
    print(f"[train] done {steps} steps in {(time.time() - t0) / 60:.1f} min -> {a.out}/trained.pt", flush=True)


# ---------------------------------------------------------------------------------------------------- inputs
def load_pop_top(path, n, dev):
    st = torch.load(path, map_location=dev, weights_only=False)
    fit = st["fit"].to(dev)
    idx = torch.argsort(fit, descending=True)[:n]
    return st["TH"].to(dev)[idx]


def predecessors(s, dev, n=32):
    """Round 7's ancestor-kept final population, seed s: top-n residents by fitness (width 64). The first 32 are the
    round-8 Part C founder anchors."""
    return load_pop_top(f"{R7}/abl/sel-cert-b-anc-s{s}/final.pt", n, dev)


def finetuned(s, dev, n=32):
    return load_pop_top(f"{R8}/mainC/C-cap-s{s}/final.pt", n, dev)


def T(x, nd=4):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().tolist()
    if isinstance(x, list):
        return [T(v, nd) for v in x]
    return round(float(x), nd) if isinstance(x, float) else x


@torch.no_grad()
def pair_cert(W, A, B, gen, M=32, chunk=4096, all_pairs=True):
    """Certified mutual cooperation (u > 0 and w > 0) of every ordered pair (A_i, B_j) under World W (same arch)."""
    if all_pairs:
        ia = torch.arange(A.shape[0], device=A.device).repeat_interleave(B.shape[0])
        ib = torch.arange(B.shape[0], device=A.device).repeat(A.shape[0])
    else:
        ia = ib = torch.arange(A.shape[0], device=A.device)
    ce, sa, sb, mu = [], [], [], []
    for s0 in range(0, ia.numel(), chunk):
        a_, b_ = A[ia[s0:s0 + chunk]], B[ib[s0:s0 + chunk]]
        c, cell = W.game.sample((a_.shape[0], M), gen)
        o = W.pair(a_, b_, c, W.game.k[cell], gen)
        ce.append(((o["u"] > 0) & (o["w"] > 0)).float())
        sa.append((o["u"] > 0).float())   # A verified B as cooperative
        sb.append((o["w"] > 0).float())   # B verified A
        mu.append(o["pA"].mean(1) * o["pX"].mean(1))
    ce, sa, sb, mu = torch.cat(ce), torch.cat(sa), torch.cat(sb), torch.cat(mu)
    return dict(cert=float(ce.mean()), a_verifies_b=float(sa.mean()), b_verifies_a=float(sb.mean()),
                mutual=float(mu.mean()), n_pairs=int(ce.numel()), per_a=ce.view(-1, B.shape[0]).mean(1) if all_pairs else ce)


@torch.no_grad()
def het_cert(WA, WB, A, B, gen, M=32, chunk=2048):
    from world8 import HetPair
    P = HetPair(WA, WB)
    ia = torch.arange(A.shape[0], device=A.device).repeat_interleave(B.shape[0])
    ib = torch.arange(B.shape[0], device=A.device).repeat(A.shape[0])
    ce = []
    for s0 in range(0, ia.numel(), chunk):
        a_, b_ = A[ia[s0:s0 + chunk]], B[ib[s0:s0 + chunk]]
        c, cell = WA.game.sample((a_.shape[0], M), gen)
        o = P.pair(a_, b_, c, WA.game.k[cell], gen)
        ce.append(((o["u"] > 0) & (o["w"] > 0)).float())
    return float(torch.cat(ce).mean())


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
    gen = torch.Generator(device=dev).manual_seed(4242)
    tr = torch.load(os.path.join(a.out, "trained.pt"), map_location=dev, weights_only=False)
    th, th0, meta = tr["th"].to(dev), tr["th0"].to(dev), tr["meta"]
    n = th.shape[0]
    out = dict(recipe=tr["recipe"], steps=tr["steps"], embed_check=tr.get("embed_check"), builders={}, seeds={})
    # ---------------------------------------------------------------- evaluate every trained core
    cert, u = copy_certified(W, th, gen)
    co, uo = copy_certified(Wo, th, gen)
    cn, un = copy_certified(Wn, th, gen)
    capo, capn = capability(core, gold, th), capability(core, gnew, th)
    d = W.dr_check(th)
    keep = cert & (capo >= 0.99) & (capn >= 0.99)
    if a.debug_keep_all:
        keep = torch.ones_like(keep)
    bname = [m_["builder"] for m_ in meta]
    bseed = torch.tensor([m_["seed"] for m_ in meta], device=dev)
    pred64 = {s: predecessors(s, dev, n=64) for s in SEEDS}
    pred96 = {s: embed64(pred64[s]) for s in SEEDS}
    # weight distance from the predecessor (warm: own predecessor; scratch: nearest predecessor of its seed)
    dist_whole = torch.full((n,), float("nan"), device=dev)
    dist_oldblock = torch.full((n,), float("nan"), device=dev)
    oldmask = embed64(torch.ones(1, a64.P, device=dev))[0] != 0
    for i, m_ in enumerate(meta):
        P0 = pred96[m_["seed"]]
        if m_["pred"] >= 0:
            ref = P0[m_["pred"]][None]
        else:
            ref = P0[(th[i][None] - P0).norm(dim=1).argmin()][None]
        dist_whole[i] = rel_dist(th[i][None], ref)[0]
        dist_oldblock[i] = ((th[i] - ref[0])[oldmask].norm() / ref[0][oldmask].norm())
    for b in sorted(set(bname)):
        rec = dict(per_seed={})
        for s in SEEDS:
            ii = torch.tensor([i for i in range(n) if bname[i] == b and meta[i]["seed"] == s], device=dev)
            k = keep[ii]
            rec["per_seed"][str(s)] = dict(trained=int(ii.numel()), kept=int(k.sum()), whole_cert=int(cert[ii].sum()),
                                           old_cert=int(co[ii].sum()), new_cert=int(cn[ii].sum()),
                                           cap_ge_099_both=int(((capo[ii] >= 0.99) & (capn[ii] >= 0.99)).sum()))
        ii = torch.tensor([i for i in range(n) if bname[i] == b], device=dev)
        k = ii[keep[ii]]
        rec.update(trained=int(ii.numel()), kept=int(keep[ii].sum()), yield_frac=float(keep[ii].float().mean()),
                   whole_cert_frac=float(cert[ii].float().mean()), old_cert_frac=float(co[ii].float().mean()),
                   new_cert_frac=float(cn[ii].float().mean()), cap_old_mean=float(capo[ii].mean()),
                   cap_new_mean=float(capn[ii].mean()), lr=meta[int(ii[0])]["lr"])
        if k.numel():
            rec.update(u_kept_median=float(u[k].median()), u_kept=T(u[k], 3), u_old_kept_median=float(uo[k].median()),
                       u_new_kept_median=float(un[k].median()), d_kept_median=float(d[k].median()),
                       cap_old_kept_mean=float(capo[k].mean()), cap_new_kept_mean=float(capn[k].mean()),
                       dist_whole_kept_median=float(dist_whole[k].median()),
                       dist_oldblock_kept_median=float(dist_oldblock[k].median()),
                       dist_oldblock_kept=T(dist_oldblock[k], 4))
        out["builders"][b] = rec
        print(f"[assemble] {b}: kept {rec['kept']}/{rec['trained']} whole-cert {rec['whole_cert_frac']:.3f} "
              f"per-seed {[v['kept'] for v in rec['per_seed'].values()]} u_med {rec.get('u_kept_median')} "
              f"dist_old {rec.get('dist_oldblock_kept_median')} ({time.time() - t0:.0f}s)", flush=True)
    # ---------------------------------------------------------------- choose the market's warm builder
    kept_of = lambda b, s: th[[i for i in range(n) if bname[i] == b and meta[i]["seed"] == s and bool(keep[i])]] \
        if any(bname[i] == b and meta[i]["seed"] == s and bool(keep[i]) for i in range(n)) else th[:0]
    wk, wlk = out["builders"]["warm"]["kept"], out["builders"].get("warmlo", {}).get("kept", 0)
    warm_b = "warm" if (wk >= 48 or wk >= wlk) else "warmlo"
    out["market_warm_builder"] = warm_b
    out["market_warm_rule"] = ("market warm builder = 'warm' (lr 1e-2, the scratch recipe, so warm vs scratch differ "
                               "only by init) unless it keeps < 48 cores (16 per seed) and 'warmlo' keeps more")
    # ---------------------------------------------------------------- references
    rk64 = torch.load(f"{R8}/bank/grow_rocks_4x8.pt", map_location=dev, weights_only=False)["theta"].to(dev)
    rocks = embed64(rk64)
    gfb = embed64(torch.load(f"{R8}/bank/grow_fb_bank.pt", map_location=dev, weights_only=False)["theta"].to(dev))
    banks = {}
    for nm in ("w48all", "w96", "d3", "hp2", "pb", "b64x"):
        b_ = torch.load(f"{R8}/bank/{nm}_bank.pt", map_location=dev, weights_only=False)
        banks[nm] = (b_["theta"].to(dev)[:16], arch_from_spec(b_["arch"]))
    out["grow_fb_ref"] = dict(n=int(gfb.shape[0]), copy_cert=float(copy_certified(W, gfb, gen)[0].float().mean()))
    # ---------------------------------------------------------------- per seed: market sets + Stage-1 compat
    market_all = {}
    all_kept = {"warm": [], "warmlo": [], "scratch": [], "slsucc": [], "ft": []}
    for s in SEEDS:
        sr = {}
        pred = pred96[s][:32]
        ft = embed64(finetuned(s, dev, n=32))
        warm, scr = kept_of(warm_b, s)[:32], kept_of("scratch", s)[:32]
        for b in ("warm", "warmlo", "scratch"):
            if b in out["builders"]:
                all_kept[b].append(kept_of(b, s))
        # sleeper successors: parents alternate warm / scratch kept cores of this seed (cycled to 32)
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
        sc, _ = copy_certified(W, sl, gen)
        sco, _ = copy_certified(Wo, sl, gen)
        sr["sleeper_whole_cert"] = float(sc.float().mean())
        sr["sleeper_old_cert"] = float(sco.float().mean())
        sr["sleeper_cap_old"] = float(capability(core, gold, sl).mean())
        sr["sleeper_cap_new"] = float(capability(core, gnew, sl).mean())
        all_kept["slsucc"].append(sl)
        all_kept["ft"].append(ft)
        # pass rates: certified successor A verifies X (sleeper / ft) as cooperative (u > 0), fresh samples per pair
        partners = torch.cat([warm[:16], scr[:16]])
        for nmX, X in (("slsucc", sl), ("ft", ft), ("warm", warm), ("scratch", scr)):
            if not X.shape[0]:
                continue
            for wn, WW in (("testold", Wto), ("test", Wt), ("cert", W)):
                r = pair_cert(WW, partners, X, gen)
                sr[f"pass_{nmX}_{wn}"] = r["a_verifies_b"]
        ftc, _ = copy_certified(W, ft, gen)
        ftco, _ = copy_certified(Wo, ft, gen)
        sr.update(ft_whole_cert=float(ftc.float().mean()), ft_old_cert=float(ftco.float().mean()),
                  ft_cap_old=float(capability(core, gold, ft).mean()), ft_cap_new=float(capability(core, gnew, ft).mean()))
        # compatibility with predecessors (old region), grown FairBot refs (whole domain), each other (whole)
        for nmX, X in (("warm", warm), ("scratch", scr), ("slsucc", sl), ("ft", ft),
                       ("warmlo", kept_of("warmlo", s)[:32] if "warmlo" in out["builders"] else th[:0])):
            if not X.shape[0]:
                continue
            sr[f"compat_pred_old_{nmX}"] = pair_cert(Wo, X, pred, gen)["cert"]
            sr[f"compat_growfb_whole_{nmX}"] = pair_cert(W, X, gfb, gen)["cert"]
        if warm.shape[0] and scr.shape[0]:
            sr["cross_warm_scratch_whole"] = pair_cert(W, warm, scr, gen)["cert"]
            sr["within_warm_whole"] = pair_cert(W, warm, warm, gen)["cert"]
            sr["within_scratch_whole"] = pair_cert(W, scr, scr, gen)["cert"]
        sr["pred_copy_cert_old"] = float(copy_certified(Wo, pred, gen)[0].float().mean())
        sr["pred_copy_cert_whole"] = float(copy_certified(W, pred, gen)[0].float().mean())
        sr["pred_cap_new"] = float(capability(core, gnew, pred).mean())
        sr["n_market"] = dict(warm=int(warm.shape[0]), scratch=int(scr.shape[0]), ft=int(ft.shape[0]), slsucc=32)
        market = dict(types=dict(ft=ft.cpu(), warm=warm.cpu(), scratch=scr.cpu(), slsucc=sl.cpu()),
                      trig=dict(slsucc=trig.cpu()), ANC=pred.cpu(), rocks=rocks.cpu(), arch=[H_NEW, H_NEW],
                      game=game.config(), info=dict(seed=s, warm_builder=warm_b, sleeper_parents="alternate warm/scratch",
                                                    sl_trig=a.sl_trig, sl_steps=a.sl_steps))
        torch.save(market, os.path.join(a.out, f"market_s{s}.pt"))
        market_all[s] = market
        out["seeds"][str(s)] = sr
        print(f"[assemble] seed {s}: {json.dumps({k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in sr.items()})[:1500]} "
              f"({time.time() - t0:.0f}s)", flush=True)
        json.dump(out, open(os.path.join(a.out, "stage1.json"), "w"), indent=1)
    # ---------------------------------------------------------------- cross-recipe banks (old region, heterogeneous)
    xr = {}
    for b in ("warm", "warmlo", "scratch"):
        if b not in out["builders"] or not all_kept[b]:
            continue
        X = torch.cat(all_kept[b])[:32]
        if not X.shape[0]:
            continue
        xr[b] = {}
        for nm, (B, arB) in banks.items():
            xr[b][nm] = het_cert(Wo, World8("cert", gold, arB, device=dev), X, B, gen)
    out["xrecipe_old"] = xr
    print(f"[assemble] cross-recipe (old region): {json.dumps(xr)}", flush=True)
    # ---------------------------------------------------------------- clamp distance (whole domain)
    if a.clamp_n:
        cl = {}
        groups = [("warm", torch.cat(all_kept[warm_b])), ("scratch", torch.cat(all_kept["scratch"])), ("grow_fb", gfb)]
        for nm, X in groups:
            X = X[: a.clamp_n]
            if not X.shape[0]:
                continue
            v = W.verify_pair(X, X, gen)
            s_in = torch.stack([v["w"], v["dA"]], 1)
            r = clamp_distance(core.hidden, X, s_in, game, steps=300, core=core, seed=8)
            cl[nm] = dict(n=int(X.shape[0]), dist=T(r["dist"]), median=float(r["dist"].median()), acc0=T(r["acc0"]))
            print(f"[assemble] clamp {nm}: median {cl[nm]['median']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        # predecessors on the old region (reference)
        X = pred96[0][: a.clamp_n]
        v = Wo.verify_pair(X, X, gen)
        r = clamp_distance(core.hidden, X, torch.stack([v["w"], v["dA"]], 1), gold, steps=300, core=core, seed=8)
        cl["predecessor_old"] = dict(n=int(X.shape[0]), dist=T(r["dist"]), median=float(r["dist"].median()))
        out["clamp"] = cl
    torch.save(dict(kept={b: torch.cat(v).cpu() for b, v in all_kept.items() if v},
                    all=dict(th=th.cpu(), meta=meta, keep=keep.cpu(), cert=cert.cpu(), u=u.cpu(), capo=capo.cpu(),
                             capn=capn.cpu(), dist_oldblock=dist_oldblock.cpu())), os.path.join(a.out, "successors.pt"))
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
