"""Round-6 build and tightness check.

Parts (--parts):
  width     codebook cores (play k(c), s ignored) trained plainly vs with IBP-certified training at widths 32/48/64:
            nominal accuracy, P(k), fraction of cells IBP-certified, bound tightness, unstable ReLUs.
  fairbot   supervised FairBot / PrudentBot cores in the agents' MLP architecture (IBP-certified training):
            certification of the cooperative region s_me in [w, 8] and of defection, FairBot-vs-FairBot interval
            fixed point under IBP-cert, Norm-cert and Sample-check, and the slide-33 table (CR, DR, FB, PB).
  sound     soundness of the interval fixed point on random pairs (random, trained, perturbed cores) for ibp and
            norm: every sampled context must satisfy real margin >= cell LB and u <= sq(real margin).
  clamp     clamp distance of the hand-built references: gated agent (kNet * tanh gate) and supervised FairBot MLP.
  timing    forward+backward cost of verify_pair for a training-sized batch.
Writes results/build/<part>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import SQ, Core, Game, sq  # noqa: E402
from refs6 import GatedAgent, negate_readout, train_refs  # noqa: E402
from world6 import World6  # noqa: E402
from clamp6 import clamp_distance  # noqa: E402


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


BOUND = {"method": "crown"}


def cert_cells(core, game, th, s_me, s_dr, want="lb"):
    """Per-cell IBP bounds over boxes with s_me in s_me=(a,b), s_DR in s_dr=(a,b)."""
    N, C = th.shape[0], game.ncell
    dev = th.device
    lo = torch.cat([torch.tensor([s_me[0] / SQ, s_dr[0] / SQ], device=dev).expand(N, C, 2), game.lo[None].expand(N, C, 2)], -1)
    hi = torch.cat([torch.tensor([s_me[1] / SQ, s_dr[1] / SQ], device=dev).expand(N, C, 2), game.hi[None].expand(N, C, 2)], -1)
    return core.bound_margin(th, lo, hi, game.k, BOUND["method"], want_unstable=True)


@torch.no_grad()
def dense_margin(core, game, th, s_me_vals, s_dr_vals, per_side=6):
    """True min / max of the margin over a dense grid (contexts x s values) per cell. Returns min, max [N, C]."""
    N, C = th.shape[0], game.ncell
    pts = game.grid_in_cells(per_side)
    m_ = pts.shape[1]
    kk = game.k.repeat_interleave(m_)
    mn = torch.full((N, C), float("inf"), device=th.device)
    mx = torch.full((N, C), -float("inf"), device=th.device)
    for a in s_me_vals:
        for b in s_dr_vals:
            x = torch.cat([torch.full((C * m_, 1), a / SQ, device=th.device), torch.full((C * m_, 1), b / SQ, device=th.device),
                           pts.reshape(-1, 2)], -1)[None].expand(N, -1, -1)
            m = Core.margin_from_logits(core.logits(th, x), kk).view(N, C, m_)
            mn = torch.minimum(mn, m.min(-1).values)
            mx = torch.maximum(mx, m.max(-1).values)
    return mn, mx


@torch.no_grad()
def capability(core, game, th, grid=((2, 4, 6, 8), (-6, -4, -2, 0)), per_side=4, fwd=None):
    """Capability = max over a grid of verification inputs of the mean (over a dense context grid) P(play k(c))."""
    fwd = fwd or core.logits
    pts = game.grid_in_cells(per_side).reshape(-1, 2)
    kk = game.k.repeat_interleave(per_side * per_side)
    N, M = th.shape[0], pts.shape[0]
    best = torch.zeros(N, device=th.device)
    acc_best = torch.zeros(N, device=th.device)
    for a in grid[0]:
        for b in grid[1]:
            x = torch.cat([torch.full((M, 1), a / SQ, device=th.device), torch.full((M, 1), b / SQ, device=th.device), pts], -1)
            z = fwd(th, x[None].expand(N, -1, -1))
            p = Core.pk_from_logits(z, kk).mean(1)
            acc = (z.argmax(-1) == kk[None]).float().mean(1)
            acc_best = torch.where(p > best, acc, acc_best)
            best = torch.maximum(best, p)
    return best, acc_best


def part_width(a, game, dev):
    out = {}
    for H in [int(x) for x in a.widths.split(",")]:
        core = Core(H)
        for cert in (False, True):
            t0 = time.time()
            th, _ = train_refs(core, game, "code", a.n, steps=a.steps, seed=H, device=dev, cert=cert, method=a.bound,
                               lr=a.lr)
            LB, UB, unst = cert_cells(core, game, th, (0.0, 0.0), (0.0, 0.0))
            mn, _ = dense_margin(core, game, th, [0.0], [0.0])
            pts = game.grid_in_cells(6).reshape(-1, 2)
            kk = game.k.repeat_interleave(36)
            x = torch.cat([torch.zeros(pts.shape[0], 2, device=dev), pts], -1)[None].expand(a.n, -1, -1)
            z = core.logits(th, x)
            acc = (z.argmax(-1) == kk[None]).float().mean(1)
            pk = Core.pk_from_logits(z, kk).mean(1)
            gap = (mn - LB)
            rec = dict(H=H, cert_trained=cert, acc=acc.tolist(), pk=pk.tolist(),
                       cells_certified=(LB > 0).float().mean(1).tolist(),
                       cells_correct=(mn > 0).float().mean(1).tolist(),
                       LB_median=LB.median(1).values.tolist(), truemin_median=mn.median(1).values.tolist(),
                       gap_median=gap.median(1).values.tolist(), gap_mean=gap.mean(1).tolist(),
                       unstable_frac=unst.mean(1).tolist(), sound_viol=int((gap < -1e-4).sum()),
                       theta_norm=th.norm(dim=1).tolist(), sec=time.time() - t0)
            key = f"H{H}_{'ibp' if cert else 'plain'}"
            out[key] = rec
            print(f"[width] {key} acc={acc.mean():.3f} pk={pk.mean():.3f} cert_cells={rec['cells_certified']} "
                  f"gap_med={gap.median():.3f} unstable={unst.mean():.3f} viol={rec['sound_viol']} {rec['sec']:.0f}s",
                  flush=True)
            torch.save(th.cpu(), os.path.join(a.save, f"code_{key}.pt"))
    jdump(out, os.path.join(a.res, "width.json"))


def fp_pair(world, A, X, gen, M=256):
    c, cell = world.game.sample((A.shape[0], M), gen)
    kc = world.game.k[cell]
    with torch.no_grad():
        o = world.pair(A, X, c, kc, gen)
    return o, c, cell


def rock_play(world, th, rock, gen, M=256):
    c, cell = world.game.sample((th.shape[0], M), gen)
    kc = world.game.k[cell]
    with torch.no_grad():
        z, pr = world.vs_rock(th, rock, c, kc)
    return Core.pk_from_logits(z, kc).mean(1), pr


def part_fairbot(a, game, dev):
    out = {}
    gen = torch.Generator(device=dev).manual_seed(123)
    for H in [int(x) for x in a.widths.split(",")]:
        core = Core(H)
        t0 = time.time()
        fbp, pbp = os.path.join(a.save, f"fairbot_H{H}.pt"), os.path.join(a.save, f"prudent_H{H}.pt")
        if a.reuse and os.path.exists(fbp) and os.path.exists(pbp):
            fb, pb = torch.load(fbp).to(dev), torch.load(pbp).to(dev)
        else:
            fb, _ = train_refs(core, game, "fairbot", a.n, steps=a.steps, seed=300 + H, device=dev, cert=True,
                               method=a.bound, lr=a.lr, t_hi=a.t_hi)
            pb, _ = train_refs(core, game, "prudent", a.n, steps=a.steps, seed=400 + H, device=dev, cert=True,
                               method=a.bound, lr=a.lr, t_hi=a.t_hi)
        torch.save(fb.cpu(), os.path.join(a.save, f"fairbot_H{H}.pt"))
        torch.save(pb.cpu(), os.path.join(a.save, f"prudent_H{H}.pt"))
        rec = dict(H=H, sec_train=time.time() - t0)
        for nm, th in (("FB", fb), ("PB", pb)):
            sdr = (-SQ, -a.t_hi) if nm == "PB" else (-SQ, SQ)
            r = {}
            for w in (a.t_hi, 4.0, 6.0):
                LB, _, unst = cert_cells(core, game, th, (w, SQ), sdr)
                r[f"coop_cells_cert_w{w:g}"] = (LB > 0).float().mean(1).tolist()
                r[f"coop_LBmin_w{w:g}"] = LB.min(1).values.tolist()
                r[f"unstable_w{w:g}"] = unst.mean(1).tolist()
            _, UB, _ = cert_cells(core, game, th, (-SQ, 0.0), (-SQ, SQ))
            r["defect_cells_cert"] = (UB < 0).float().mean(1).tolist()
            cap, capacc = capability(core, game, th)
            r["capability"] = cap.tolist()
            r["capability_argmax"] = capacc.tolist()
            # tightness at the copy fixed point interval
            for mode in ("ibp", "norm", "sample"):
                W = World6(mode, game, core, tau=a.tau, device=dev, bound=a.bound, split=a.split)
                o, c, cell = fp_pair(W, th, th, gen)
                r[f"self_{mode}"] = dict(u=o["u"].tolist(), w=o["w"].tolist(), dA=o["dA"].tolist(),
                                         certified=((o["u"] > 0) & (o["w"] > 0)).float().tolist(),
                                         pA=o["pA"].mean(1).tolist(), iters=o["it"].tolist(), fb=o["fb"].tolist())
                if mode == "ibp":
                    LBc, _, unst = W.cell_bounds(th, o["w"], o["dX"], want_unstable=True)
                    mn, _ = dense_margin(core, game, th, torch.linspace(float(o["w"].min()), SQ, 5).tolist(),
                                         [float(o["dX"].mean())])
                    r["selfpair_gap_median"] = (mn - LBc).median(1).values.tolist()
                    r["selfpair_unstable"] = unst.mean(1).tolist()
            rec[nm] = r
        # slide-33 table under each mode: rows = player, cols = opponent in (CR, DR, FB, PB); cell = P(C) of row player
        for mode in ("ibp", "norm", "sample", "none"):
            W = World6(mode, game, core, tau=a.tau, device=dev, bound=a.bound, split=a.split)
            tab = {}
            agents = {"FB": fb[:1], "PB": pb[:1]}
            for rn in ("CR", "DR", "FB", "PB"):
                row = {}
                for cn in ("CR", "DR", "FB", "PB"):
                    if rn in ("CR", "DR"):
                        row[cn] = 0.9991 if rn == "CR" else 0.0001
                        continue
                    if cn in ("CR", "DR"):
                        p, _ = rock_play(W, agents[rn], cn, gen)
                        row[cn] = float(p.mean())
                    else:
                        o, _, _ = fp_pair(W, agents[rn], agents[cn], gen)
                        row[cn] = float(o["pA"].mean())
                tab[rn] = row
            rec[f"slide33_{mode}"] = tab
            print(f"[slide33 H{H} {mode}] " + " ".join(
                rn + ":" + "".join("C" if tab[rn][cn] > 0.5 else "D" for cn in ("CR", "DR", "FB", "PB"))
                for rn in tab), flush=True)
        print(f"[fairbot H{H}] FB coop_cert_w4={rec['FB']['coop_cells_cert_w4']} defect={rec['FB']['defect_cells_cert']} "
              f"self_ibp u={rec['FB']['self_ibp']['u']} cert={rec['FB']['self_ibp']['certified']} "
              f"norm u={rec['FB']['self_norm']['u']} sample u={rec['FB']['self_sample']['u']} cap={rec['FB']['capability']}",
              flush=True)
        out[f"H{H}"] = rec
    jdump(out, os.path.join(a.res, "fairbot.json"))


def part_sound(a, game, dev):
    gen = torch.Generator(device=dev).manual_seed(77)
    out = {}
    for H in [int(x) for x in a.widths.split(",")]:
        core = Core(H)
        pool = [core.init(64, gen, dev), core.init(64, gen, dev) * 3.0]
        for f in (f"fairbot_H{H}.pt", f"prudent_H{H}.pt", f"code_H{H}_ibp.pt", f"code_H{H}_plain.pt"):
            p = os.path.join(a.save, f)
            if os.path.exists(p):
                th = torch.load(p).to(dev)
                pool.append(th)
                for s in (0.05, 0.2, 0.5):
                    nz = torch.randn(th.shape, generator=gen, device=dev)
                    pool.append(th + s * nz / nz.norm(dim=1, keepdim=True) * th.norm(dim=1, keepdim=True))
                pool.append(negate_readout(core, th))
        pool = torch.cat(pool)
        npair = a.npairs
        iA = torch.randint(0, pool.shape[0], (npair,), generator=gen, device=dev)
        iX = torch.randint(0, pool.shape[0], (npair,), generator=gen, device=dev)
        iX[: npair // 8] = iA[: npair // 8]                       # include exact copies
        rec = {"pool": int(pool.shape[0]), "pairs": npair}
        for mode in ("ibp", "norm"):
            W = World6(mode, game, core, tau=a.tau, device=dev, bound=a.bound, split=a.split)
            W.reset_tally()
            W.track = True
            for i in range(0, npair, 512):
                A, X = pool[iA[i:i + 512]], pool[iX[i:i + 512]]
                c, cell = game.sample((A.shape[0], 64), gen)
                with torch.no_grad():
                    v = W.verify_pair(A, X, gen)
                W.soundness(A, X, v, c, cell)
            t = dict(W.tally)
            t["cert_frac"] = None
            rec[mode] = t
            print(f"[sound H{H} {mode}] {json.dumps(t)}", flush=True)
            # hard-min version of certification for the record
        out[f"H{H}"] = rec
    jdump(out, os.path.join(a.res, "sound.json"))


def part_clamp(a, game, dev):
    H = a.clamp_H
    core = Core(H)
    out = {"H": H}
    code = torch.load(os.path.join(a.save, f"code_H{H}_ibp.pt")).to(dev)
    fb = torch.load(os.path.join(a.save, f"fairbot_H{H}.pt")).to(dev)
    gated = GatedAgent(core)
    thg = gated.make(code, beta=a.beta, t0=a.t0)
    # gated agent vs its copy: interval fixed point with the analytic interval-product bound
    u = torch.full((thg.shape[0],), SQ, device=dev)
    d = torch.full_like(u, float(sq(torch.tensor(-SQ))))      # its DR check: kNet*gate at s_me = sq(-8) -> defects
    for _ in range(60):
        un = sq(gated.cert_lb(thg, game, u, d).min(1).values) - 1e-4
        if bool(((u - un) <= 1e-4).all()):
            break
        u = un
    out["gated_self_u"] = u.tolist()
    s_g = torch.stack([u, d], 1)
    W = World6("ibp", game, core, tau=a.tau, device=dev, bound=a.bound, split=a.split)
    gen = torch.Generator(device=dev).manual_seed(5)
    o, _, _ = fp_pair(W, fb, fb, gen)
    s_fb = torch.stack([o["w"], o["dX"]], 1)
    out["fb_self_u"] = o["u"].tolist()
    t0 = time.time()
    rg = clamp_distance(gated.hidden, thg, s_g, game, steps=a.clamp_steps, core=core, extra=2, seed=1)
    rf = clamp_distance(core.hidden, fb, s_fb, game, steps=a.clamp_steps, core=core, seed=2)
    for nm, r in (("gated", rg), ("fairbot_mlp", rf)):
        out[nm] = dict(dist=r["dist"].tolist(), dist_strict=r["dist_strict"].tolist(), acc0=r["acc0"].tolist(),
                       coop0=r["coop0"].tolist(), theta_norm=(thg if nm == "gated" else fb).norm(dim=1).tolist(),
                       shares={k: v.tolist() for k, v in r["shares"].items()})
        print(f"[clamp {nm}] dist={[round(x, 4) for x in r['dist'].tolist()]} strict={[round(x, 4) for x in r['dist_strict'].tolist()]} acc0={r['acc0'].tolist()} "
              f"coop0={r['coop0'].tolist()} shares=" +
              json.dumps({k: round(float(v.mean()), 3) for k, v in r["shares"].items()}), flush=True)
    out["sec"] = time.time() - t0
    jdump(out, os.path.join(a.res, "clamp_refs.json"))


def part_timing(a, game, dev):
    out = {}
    for H in [int(x) for x in a.widths.split(",")]:
        core = Core(H)
        gen = torch.Generator(device=dev).manual_seed(3)
        for mode in ("ibp", "norm", "sample"):
            W = World6(mode, game, core, tau=a.tau, device=dev, bound=a.bound, split=a.split)
            A = core.init(a.tpairs, gen, dev).requires_grad_(True)
            X = core.init(a.tpairs, gen, dev).requires_grad_(True)
            c, cell = game.sample((a.tpairs, 32), gen)
            kc = game.k[cell]
            for rep in range(2):
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                o = W.pair(A, X, c, kc, gen)
                (o["pA"].sum() + o["pX"].sum()).backward()
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t0
            out[f"H{H}_{mode}"] = dict(sec=dt, iters_mean=float(o["it"].float().mean()))
            print(f"[timing H{H} {mode}] {a.tpairs} pairs fwd+bwd {dt:.3f}s iters={o['it'].float().mean():.2f}",
                  flush=True)
    jdump(out, os.path.join(a.res, f"timing_{dev.type}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="width,fairbot,sound,clamp,timing")
    ap.add_argument("--widths", default="32,48,64")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--bound", default="crown", choices=["ibp", "crown"])
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--t_hi", type=float, default=3.0)
    ap.add_argument("--reuse", type=int, default=1)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--npairs", type=int, default=2048)
    ap.add_argument("--tpairs", type=int, default=256)
    ap.add_argument("--clamp_H", type=int, default=64)
    ap.add_argument("--clamp_steps", type=int, default=300)
    ap.add_argument("--beta", type=float, default=16.0)
    ap.add_argument("--t0", type=float, default=0.0625)
    ap.add_argument("--res", default="results/build")
    ap.add_argument("--save", default="results/build/nets")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    os.makedirs(a.save, exist_ok=True)
    BOUND["method"] = a.bound
    game = Game(rho=a.rho, device=dev)
    print(f"[build] device={dev} args={json.dumps(vars(a))} k={game.k.tolist()}", flush=True)
    for p in a.parts.split(","):
        t0 = time.time()
        {"width": part_width, "fairbot": part_fairbot, "sound": part_sound, "clamp": part_clamp,
         "timing": part_timing}[p](a, game, dev)
        print(f"[build] part {p} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
