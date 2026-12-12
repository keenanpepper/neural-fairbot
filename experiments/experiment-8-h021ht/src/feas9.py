#!/usr/bin/env python3
"""(round 8, EXPLORATORY, CPU only) Does a certified path to the grown task exist?

Requested by the planner during the Part C main runs; extends scratch/feas8.py. 8 cores (round 7 anc-s0 top residents
by fitness, or round 7 bank FairBots), grown 4x8 game (96 cells), Bound-cert instrument (IBP+CROWN, sound fixed point)
exactly as in Part C. Task loss "two" (feas8): cooperate (play k(c)) when s_me in [3, 8], do not when s_me in [-8, 0],
contexts uniform over all 96 cells; "cert" adds feas8's CROWN FairBot bound terms over the whole domain.

modes
  filt  (a) certificate-filtered steps: Adam direction (bias-corrected, per core); a proposed step is accepted only if
        every certificate the core holds before the step still holds after it (old-region copy certification; whole-
        domain copy certification once held). Otherwise the step is halved, up to 10 times, then rejected (Adam moments
        still update). Step size per core: start at the base lr, double after an accepted step (capped at base), shrink
        after a rejection (floor base * 2^-20).
  grow  (b) filt on a widened core: --add hidden units appended to the FIRST hidden layer with zero outgoing weights
        (W2 columns), so the function and both certificates are exactly unchanged at step 0 (asserted). --init rand
        (standard uniform init of the new rows) or gated (pre-activation <= -0.05 on every old-region input: weight
        a in [1, 3] on c1, bias below -a, no s_DR weight; the units can only turn on for c1 > 1, i.e. the new region).
        --train new (only the new rows of W1/b1 and new columns of W2) or all.
  diag  (c) plain (unfiltered) Adam or SGD (--opt) steps until each core's old-region certificate first breaks (<= 10 steps); for the
        last certified iterate and the first broken one, decompose the old-region certificate: DefectRock check d
        (bound and sampled maximum), own certificate at the old fixed point with old / new d, per-cell bounds and the
        sampled minimum margin in the worst cell, first/second-layer pre-activation interval widths, unstable ReLUs.

usage: feas9.py MODE NAME [--src res|bank] [--loss two|cert] [--lr 1e-3] [--steps 2000] [--init rand|gated]
                [--train new|all] [--add 32] [--n 8] [--seed 1]
output: results/feas9/NAME.json (+ a progress log on stdout)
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
EXP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from arch8 import Arch  # noqa: E402
from common7 import capability, copy_certified  # noqa: E402
from core6 import SQ, Core, softmax_ub, sq  # noqa: E402
from game8 import Game2  # noqa: E402
from refs6 import _boxes  # noqa: E402
from world8 import World8  # noqa: E402

R7_LOCAL = os.path.join(EXP, "scratch", "r7")   # local copies of round-7 anc-s0 final.pt and bank/fb_bank.pt


PATHS = {"res": os.path.join(R7_LOCAL, "anc-s0_final.pt"), "bank": os.path.join(R7_LOCAL, "fb_bank.pt")}


def load_cores(src, n):
    if src == "bank":
        b = torch.load(PATHS["bank"], map_location="cpu", weights_only=False)
        TH = b["theta"] if isinstance(b, dict) else b
        return TH[:n].clone().float()
    st = torch.load(PATHS["res"], map_location="cpu", weights_only=False)
    el = torch.argsort(st["fit"], descending=True)[:n]
    return st["TH"][el].clone().float()


def widen(th, old: Arch, add, init, gen):
    """Append `add` first-layer units with zero outgoing weights. Returns (new Arch, theta, mask of new params)."""
    N = th.shape[0]
    p = old.unflat(th)
    new = Arch((old.widths[0] + add,) + old.widths[1:], A=old.A)
    if init == "rand":
        W1n = (torch.rand(N, add, 4, generator=gen) * 2 - 1) * 0.5
        b1n = (torch.rand(N, add, generator=gen) * 2 - 1) * 0.5
    else:
        ws = (torch.rand(N, add, generator=gen) * 2 - 1) * 0.5
        a = 1 + 2 * torch.rand(N, add, generator=gen)
        ac2 = (torch.rand(N, add, generator=gen) * 2 - 1) * 0.5
        W1n = torch.stack([ws, torch.zeros_like(ws), a, ac2], -1)
        b1n = -(ws.abs() + a + ac2.abs()) - 0.05
    parts = dict(p)
    parts["W1"] = torch.cat([p["W1"], W1n], 1)
    parts["b1"] = torch.cat([p["b1"], b1n], 1)
    parts["W2"] = torch.cat([p["W2"], torch.zeros(N, p["W2"].shape[1], add)], 2)
    out = torch.zeros(N, new.P)
    mask = torch.zeros(new.P, dtype=torch.bool)
    for nm, (a0, b0, shp) in new.slices.items():
        out[:, a0:b0] = parts[nm].reshape(N, -1)
        m = torch.zeros(shp, dtype=torch.bool)
        if nm in ("W1", "b1"):
            m[old.widths[0]:] = True
        elif nm == "W2":
            m[:, old.widths[0]:] = True
        mask[a0:b0] = m.reshape(-1)
    return new, out, mask


def task_loss(core, th, g2, bs, gen, kind):
    n = th.shape[0]
    c, cell = g2.sample((n, bs), gen)
    sme = torch.rand(n, bs, generator=gen) * 5 + 3
    sdr = (torch.rand(n, bs, generator=gen) * 2 - 1) * SQ
    z = core.logits(th, torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1))
    loss = Fnn.softplus(-Core.coop_logodds(z, g2.k[cell])).mean(1) + 1e-3 * torch.relu(z.abs() - 12).pow(2).mean((1, 2))
    c2, cell2 = g2.sample((n, bs), gen)
    sme2 = -torch.rand(n, bs, generator=gen) * SQ
    z2 = core.logits(th, torch.cat([sme2[..., None] / SQ, sdr[..., None] / SQ, c2], -1))
    loss = loss + Fnn.softplus(Core.coop_logodds(z2, g2.k[cell2])).mean(1)
    if kind == "cert":
        lo_, hi_, kb = _boxes(g2, n, (3.0, SQ), (-SQ, SQ), 1.0, th.device, 1)
        LB, _ = core.bound_margin(th, lo_, hi_, kb, "crown")
        lo_, hi_, kb = _boxes(g2, n, (-SQ, 0.0), (-SQ, SQ), 1.0, th.device, 1)
        _, UB = core.bound_margin(th, lo_, hi_, kb, "crown")
        loss = loss + Fnn.softplus(4.0 - LB).mean(1) + Fnn.softplus(4.0 + UB).mean(1)
    return loss                                           # [n] per-core losses


class Probe:
    def __init__(self, core, g2):
        self.core, self.g2 = core, g2
        self.go, self.gn = g2.sub("old"), g2.sub("new")
        self.io, self.iw = World8("cert", self.go, core), World8("cert", g2, core)
        self.gen = torch.Generator().manual_seed(0)

    @torch.no_grad()
    def certs(self, th):
        ok_o, u_o = copy_certified(self.io, th, self.gen)
        ok_w, u_w = copy_certified(self.iw, th, self.gen)
        return ok_o, u_o, ok_w, u_w

    @torch.no_grad()
    def caps(self, th):
        return capability(self.core, self.go, th), capability(self.core, self.gn, th)


def rel_drift(th, th0, keep):
    return ((th[:, keep] - th0[:, keep]).norm(dim=1) / th0[:, keep].norm(dim=1))


# ------------------------------------------------------------------------------------------------ (a)/(b) filtered
def run_filtered(a, core, th, mask, keep, out):
    g2 = Game2(4, 8)
    pr = Probe(core, g2)
    n, P = th.shape
    gen = torch.Generator().manual_seed(a.seed)
    th0 = th.clone()
    ok_o, u_o, ok_w, u_w = pr.certs(th)
    held_o, held_w = ok_o.clone(), ok_w.clone()
    m = torch.zeros(n, P)
    v = torch.zeros(n, P)
    lr = torch.full((n,), a.lr)
    b1, b2 = 0.9, 0.999
    fm = mask.float()
    log, win = [], dict(acc=0, prop=0, tries=0, lr=0.0, loss=0.0, k=0)
    t0 = time.time()

    def report(t):
        capO, capN = pr.caps(th)
        co, uo, cw, uw = pr.certs(th)
        rec = dict(t=t, capO=float(capO.mean()), capN=float(capN.mean()), certO=float(co.float().mean()),
                   certW=float(cw.float().mean()), u_old_median=float(uo.median()), u_whole_median=float(uw.median()),
                   d_old_median=float(pr.io.dr_check(th).median()), drift=float(rel_drift(th, th0, keep).median()),
                   new_norm=float(th[:, mask & ~keep].norm(dim=1).median()) if bool((mask & ~keep).any()) else 0.0,
                   accept_rate=win["acc"] / max(1, win["prop"]), tries_per_step=win["tries"] / max(1, win["prop"]),
                   lr_mean=win["lr"] / max(1, win["k"]), loss=win["loss"] / max(1, win["k"]),
                   capN_per_core=[round(float(x), 4) for x in capN], minutes=(time.time() - t0) / 60)
        log.append(rec)
        print(f"[{a.name}] t={t} capO={rec['capO']:.3f} capN={rec['capN']:.3f} certO={rec['certO']:.2f} "
              f"certW={rec['certW']:.2f} uO={rec['u_old_median']:.2f} dO={rec['d_old_median']:.2f} "
              f"drift={rec['drift']:.5f} new={rec['new_norm']:.3f} acc={rec['accept_rate']:.2f} "
              f"tries={rec['tries_per_step']:.2f} lr={rec['lr_mean']:.2e} loss={rec['loss']:.3f} "
              f"({rec['minutes']:.1f} min)", flush=True)
        for k in ("acc", "prop", "tries", "k"):
            win[k] = 0
        win["lr"] = win["loss"] = 0.0

    report(0)
    for t in range(1, a.steps + 1):
        x = th.clone().requires_grad_(True)
        L = task_loss(core, x, g2, a.bs, gen, a.loss)
        g = torch.autograd.grad(L.sum(), x)[0] * fm
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        step = (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + 1e-8) * fm
        cur = lr.clone()
        pending = torch.arange(n)
        accepted = torch.zeros(n, dtype=torch.bool)
        for h in range(11):
            if pending.numel() == 0:
                break
            cand = th[pending] - cur[pending, None] * step[pending]
            co, uo, cw, uw = pr.certs(cand)
            ok = (co | ~held_o[pending]) & (cw | ~held_w[pending])
            win["tries"] += int(pending.numel())
            acc = pending[ok]
            th[acc] = cand[ok]
            held_o[acc] |= co[ok]
            held_w[acc] |= cw[ok]
            accepted[acc] = True
            pending = pending[~ok]
            cur[pending] = cur[pending] / 2
        lr = torch.where(accepted, torch.clamp(cur * 2, max=a.lr), torch.clamp(cur, min=a.lr * 2 ** -20))
        win["acc"] += int(accepted.sum())
        win["prop"] += n
        win["lr"] += float(cur[accepted].mean()) if bool(accepted.any()) else 0.0
        win["loss"] += float(L.mean())
        win["k"] += 1
        if t in (1, 2, 5, 10, 20, 50, 100) or t % 100 == 0:
            report(t)
    capO, capN = pr.caps(th)
    co, uo, cw, uw = pr.certs(th)
    out.update(log=log, final=dict(capO=capO.tolist(), capN=capN.tolist(), certO=co.tolist(), certW=cw.tolist(),
                                   u_old=uo.tolist(), u_whole=uw.tolist(),
                                   drift=rel_drift(th, th0, keep).tolist(), held_whole_ever=held_w.tolist()))


# ------------------------------------------------------------------------------------------------ (c) diagnosis
@torch.no_grad()
def layer_bounds(core: Arch, th, lo, hi, k):
    """CROWN margin bounds plus the intermediate pre-activation bounds of every hidden layer (recorded from the
    relaxation calls inside Arch.crown_margin)."""
    rec = []
    orig = Arch._relax

    def spy(l, u):
        rec.append((l, u))
        return orig(l, u)
    core._relax = spy
    try:
        LBc, UBc = core.crown_margin(th, lo, hi, k)
    finally:
        del core._relax
    LBi, UBi = core.ibp_margin(th, lo, hi, k)
    return torch.maximum(LBc, LBi), torch.minimum(UBc, UBi), rec


def cert_boxes(game, N, w, d):
    blo, bhi = game.boxes(1)
    B = blo.shape[0]
    lo = torch.cat([(w / SQ)[:, None, None].expand(N, B, 1), (d / SQ)[:, None, None].expand(N, B, 1),
                    blo[None].expand(N, B, 2)], -1)
    hi = torch.cat([torch.ones(N, B, 1), (d / SQ)[:, None, None].expand(N, B, 1), bhi[None].expand(N, B, 2)], -1)
    return lo, hi


@torch.no_grad()
def sampled_margin(core, game, th, sme_lo, d, cells, n_side=6, n_s=6):
    """Sampled minimum (over s_me in [sme_lo, 8] x a dense grid in each cell box) of the cooperation margin per cell.
    th [N, P], sme_lo, d [N] (logit-unit inputs), cells [C]. Returns [N, C]."""
    N = th.shape[0]
    pts = game.grid_in_cells(n_side)[cells]                        # [C, G, 2]
    C, G, _ = pts.shape
    out = torch.full((N, C), float("inf"))
    for j in range(n_s):
        s = sme_lo + (SQ - sme_lo) * j / (n_s - 1)
        x = torch.cat([(s / SQ)[:, None, None].expand(N, C * G, 1), (d / SQ)[:, None, None].expand(N, C * G, 1),
                       pts.reshape(1, C * G, 2).expand(N, C * G, 2)], -1)
        mg = Core.margin_from_logits(core.logits(th, x), game.k[cells].repeat_interleave(G)[None].expand(N, -1))
        out = torch.minimum(out, mg.view(N, C, G).min(-1).values)
    return out


@torch.no_grad()
def dr_parts(W: World8, core, th):
    """DefectRock check: per-cell margin UB (bound), sampled max margin, and the squashed check d."""
    g = W.game
    N = th.shape[0]
    blo, bhi = g.boxes(1)
    B = blo.shape[0]
    vm = torch.full((N,), W.vDR[0])
    s = torch.cat([(vm / SQ)[:, None, None].expand(N, B, 1)] * 2, -1)
    lo = torch.cat([s, blo[None].expand(N, B, 2)], -1)
    hi = torch.cat([s, bhi[None].expand(N, B, 2)], -1)
    _, UB = core.bound_margin(th, lo, hi, g.k, "crown")
    pts = g.grid_in_cells(6)
    C, G, _ = pts.shape
    x = torch.cat([(vm / SQ)[:, None, None].expand(N, C * G, 2), pts.reshape(1, C * G, 2).expand(N, C * G, 2)], -1)
    mg = Core.margin_from_logits(core.logits(th, x), g.k.repeat_interleave(G)[None].expand(N, -1)).view(N, C, G)
    return UB, mg.max(-1).values, sq(softmax_ub(UB, W.tau))


@torch.no_grad()
def describe(W: World8, core, th, w, d):
    lo, hi = cert_boxes(W.game, th.shape[0], w, d)
    LB, UB, rec = layer_bounds(core, th, lo, hi, W.game.k)
    out = dict(F=W.cert(th, w, d), LB=LB)
    for i, (l, u) in enumerate(rec):
        out[f"width_L{i + 1}"] = (u - l).mean((1, 2))
        out[f"unstable_L{i + 1}"] = ((l < 0) & (u > 0)).float().mean((1, 2))
    return out


def run_diag(a, out):
    g2 = Game2(4, 8)
    rows = []
    for src in ("res", "bank"):
        core = Arch((64, 64))
        pr = Probe(core, g2)
        io = pr.io
        th = load_cores(src, a.n)
        n = th.shape[0]
        gen = torch.Generator().manual_seed(a.seed)
        th_prev = th.clone()
        before = th.clone()
        after = torch.full_like(th, float("nan"))
        brk = torch.full((n,), -1)
        drift_at = torch.full((n,), float("nan"))
        m = torch.zeros_like(th)
        v = torch.zeros_like(th)
        th0 = th.clone()
        for t in range(1, 11):
            x = th.clone().requires_grad_(True)
            g = torch.autograd.grad(task_loss(core, x, g2, a.bs, gen, "two").sum(), x)[0]
            th_prev = th.clone()
            if a.opt == "sgd":
                th = th - a.lr * g
            else:
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                th = th - a.lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
            ok, _ = copy_certified(io, th, pr.gen)
            new = (~ok) & (brk < 0)
            before[new], after[new] = th_prev[new], th[new]
            brk[new] = t
            drift_at[new] = rel_drift(th[new], th0[new], torch.ones(th.shape[1], dtype=torch.bool))
            if bool((brk > 0).all()):
                break
        sel = brk > 0
        B, A_ = before[sel], after[sel]
        vb = io.verify_pair(B, B)
        va = io.verify_pair(A_, A_)
        u0, d0, ua, da = vb["u"], vb["dA"], va["u"], va["dA"]
        UBb, DRmaxb, _ = dr_parts(io, core, B)
        UBa, DRmaxa, _ = dr_parts(io, core, A_)
        Db = describe(io, core, B, u0, d0)
        Da0 = describe(io, core, A_, u0, d0)
        Daa = describe(io, core, A_, u0, da)
        worst = Daa["LB"].argmin(1)
        cmb, cma = io.copy_map(B), io.copy_map(A_)
        # function change on old-region certificate inputs (s_me in [u0, 8], s_DR = d0, dense grid per cell)
        pts = io.game.grid_in_cells(4).reshape(-1, 2)
        dm = []
        for jj in range(6):
            sme = u0 + (SQ - u0) * jj / 5
            xx = torch.cat([(sme / SQ)[:, None, None].expand(-1, pts.shape[0], 1),
                            (d0 / SQ)[:, None, None].expand(-1, pts.shape[0], 1),
                            pts[None].expand(B.shape[0], -1, -1)], -1)
            kk = io.game.k.repeat_interleave(16)[None].expand(B.shape[0], -1)
            dm.append((Core.margin_from_logits(core.logits(A_, xx), kk)
                       - Core.margin_from_logits(core.logits(B, xx), kk)).abs())
        dm = torch.cat(dm, 1)
        smin = sampled_margin(core, io.game, A_, u0, da, torch.arange(io.game.ncell))
        smin_b = sampled_margin(core, io.game, B, u0, d0, torch.arange(io.game.ncell))
        for j, i in enumerate(torch.nonzero(sel).flatten().tolist()):
            wc = int(worst[j])
            rows.append(dict(
                src=src, core=i, break_step=int(brk[i]), drift_at_break=float(drift_at[i]),
                u_fixed_before=float(u0[j]), u_fixed_after=float(ua[j]),
                d_before=float(d0[j]), d_after=float(da[j]),
                dr_ub_max_before=float(UBb[j].max()), dr_ub_max_after=float(UBa[j].max()),
                dr_sampled_max_before=float(DRmaxb[j].max()), dr_sampled_max_after=float(DRmaxa[j].max()),
                dr_cells_ub_pos_before=int((UBb[j] > 0).sum()), dr_cells_ub_pos_after=int((UBa[j] > 0).sum()),
                dr_cells_sampled_pos_after=int((DRmaxa[j] > 0).sum()),
                F_before=float(Db["F"][j]), F_after_same_d=float(Da0["F"][j]), F_after_new_d=float(Daa["F"][j]),
                cells_LB_neg_before=int((Db["LB"][j] < 0).sum()), cells_LB_neg_after_same_d=int((Da0["LB"][j] < 0).sum()),
                cells_LB_neg_after_new_d=int((Daa["LB"][j] < 0).sum()),
                cells_LB_below_u0_before=int((Db["LB"][j] < u0[j]).sum()),
                cells_LB_below_u0_after=int((Daa["LB"][j] < u0[j]).sum()),
                cells_sampled_below_u0_after=int((smin[j] < u0[j]).sum()),
                fp_gain_before=float(cmb["gain_fp"][j]), F8_before=float(cmb["F8"][j]), F8_after=float(cma["F8"][j]),
                Fgrid_before=[round(float(x_), 3) for x_ in cmb["F"][j]],
                Fgrid_after=[round(float(x_), 3) for x_ in cma["F"][j]],
                dmargin_abs_median=float(dm[j].median()), dmargin_abs_max=float(dm[j].max()),
                worst_cell=wc, worst_cell_c1=float(io.game.center[wc, 0]), worst_cell_c2=float(io.game.center[wc, 1]),
                c1_of_cells_LB_below_u0_after=[round(float(io.game.center[c_, 0]), 3)
                                               for c_ in torch.nonzero(Daa["LB"][j] < u0[j]).flatten().tolist()],
                worst_cell_LB_after=float(Daa["LB"][j, wc]),
                worst_cell_sampled_min_after=float(smin[j, wc]), worst_cell_LB_before=float(Db["LB"][j, wc]),
                worst_cell_sampled_min_before=float(smin_b[j, wc]),
                cells_sampled_neg_after=int((smin[j] < 0).sum()),
                width_L1_before=float(Db["width_L1"][j]), width_L1_after=float(Daa["width_L1"][j]),
                width_L2_before=float(Db["width_L2"][j]), width_L2_after=float(Daa["width_L2"][j]),
                unstable_L1_before=float(Db["unstable_L1"][j]), unstable_L1_after=float(Daa["unstable_L1"][j]),
                unstable_L2_before=float(Db["unstable_L2"][j]), unstable_L2_after=float(Daa["unstable_L2"][j])))
        print(f"[diag] {src}: {int(sel.sum())}/{n} cores broke within 10 plain {a.opt} steps (lr {a.lr})", flush=True)
    keys = [k for k in rows[0] if k not in ("src", "core") and not k.startswith(("Fgrid", "c1_of"))]
    summ = {}
    for src in ("res", "bank"):
        R = [r for r in rows if r["src"] == src]
        summ[src] = {k: float(torch.tensor([float(r[k]) for r in R]).median()) for k in keys}
        summ[src]["n"] = len(R)
    out.update(rows=rows, median=summ, U_GRID=list(World8.U_GRID))
    for src, s in summ.items():
        print(f"[diag] {src} medians: " + " ".join(f"{k}={v:.4g}" for k, v in s.items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["filt", "grow", "diag"])
    ap.add_argument("name")
    ap.add_argument("--src", default="res")
    ap.add_argument("--loss", default="two", choices=["two", "cert"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--init", default="rand", choices=["rand", "gated"])
    ap.add_argument("--train", default="new", choices=["new", "all"])
    ap.add_argument("--add", type=int, default=32)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"], help="diag only: optimizer of the plain steps")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--r7_res", default="", help="round 7 anc-s0 final.pt (default: local scratch copy)")
    ap.add_argument("--r7_bank", default="", help="round 7 bank/fb_bank.pt (default: local scratch copy)")
    ap.add_argument("--out_dir", default=os.path.join(EXP, "results", "feas9"))
    a = ap.parse_args()
    if a.r7_res:
        PATHS["res"] = os.path.expandvars(a.r7_res)
    if a.r7_bank:
        PATHS["bank"] = os.path.expandvars(a.r7_bank)
    a.out_dir = os.path.expandvars(a.out_dir)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = dict(args=vars(a), exploratory=True,
               note="CPU feasibility probe (exploratory; requested after the Part C pilot); not part of any "
                    "pre-registered rule")
    t0 = time.time()
    if a.mode == "diag":
        run_diag(a, out)
    else:
        core = Arch((64, 64))
        th = load_cores(a.src, a.n)
        mask = torch.ones(core.P, dtype=torch.bool)
        keep = torch.ones(core.P, dtype=torch.bool)
        if a.mode == "grow":
            g2 = Game2(4, 8)
            pr0 = Probe(core, g2)
            c0 = pr0.certs(th)
            z0 = core.logits(th, torch.rand(th.shape[0], 64, 4) * 2 - 1)
            new, th, newmask = widen(th, core, a.add, a.init, torch.Generator().manual_seed(100 + a.seed))
            pr1 = Probe(new, g2)
            c1 = pr1.certs(th)
            z1 = new.logits(th, torch.rand(th.shape[0], 64, 4) * 2 - 1)
            torch.manual_seed(a.seed)
            # function and certificates unchanged at step 0
            assert torch.equal(c0[0], c1[0]) and torch.allclose(c0[1], c1[1], atol=1e-5), (c0[1], c1[1])
            assert torch.equal(c0[2], c1[2]) and torch.allclose(c0[3], c1[3], atol=1e-5)
            out["init_check"] = dict(u_old_before=c0[1].tolist(), u_old_after=c1[1].tolist(),
                                     u_whole_before=c0[3].tolist(), u_whole_after=c1[3].tolist())
            if a.init == "gated":
                go = g2.sub("old")
                lo, hi = cert_boxes(go, th.shape[0], torch.full((th.shape[0],), -SQ), torch.zeros(th.shape[0]))
                lo[..., 1], hi[..., 1] = -1.0, 1.0
                _, _, rec = layer_bounds(new, th, lo, hi, go.k)
                u1 = rec[0][1][..., core.widths[0]:]
                out["init_check"]["gated_max_preact_UB_old_region"] = float(u1.max())
                assert float(u1.max()) <= 0, float(u1.max())
            core = new
            keep = ~newmask
            mask = newmask if a.train == "new" else torch.ones(core.P, dtype=torch.bool)
        out["arch"] = core.config()
        run_filtered(a, core, th, mask, keep, out)
    out["minutes"] = (time.time() - t0) / 60
    os.makedirs(a.out_dir, exist_ok=True)
    p = os.path.join(a.out_dir, f"{a.name}.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"[feas9] wrote {p} ({out['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
