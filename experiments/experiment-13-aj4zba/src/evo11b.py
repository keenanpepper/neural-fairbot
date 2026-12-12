"""Round 11b: resume Round-11 populations with a constant predecessor weight (restore = 1, control = 0).

Built on round 11's evo11.Pop11 (copied unchanged, sha256 in results/copied_r11_src_sha256.txt). Additions only; the
evolutionary dynamics and every RNG stream are untouched:

  Args       --resume_pop is required. Every evo9 / evo11 argument is inherited from the checkpoint's stored `args`
             (= the source run's [config]); only the keys in OVERRIDE come from this command line (lam_const, gens,
             out, name, pop_every, wandb*, device). --gens is the ABSOLUTE final generation (e.g. 250 -> 400).
  Ancestry   a0 = index (0..N-1) of each agent's restoration-time ancestor in the resumed population (pop_gXXX.pt),
             -1 for entrants created after restoration (sleepers, forgers, fresh) and their descendants. Propagated
             through select_and_refill by temporarily packing (root, a0) into the inherited `root` field, which
             evo11 only copies (elite -> root[el], mutant -> root[par], pure flip -> root[fpar], entrants -> -1).
  Compat     per-individual predecessor compatibility every generation = share of the K predecessors whose proof
             certifies the agent (w > 0) in that generation's predecessor matches (already computed by evaluate()),
             plus per-individual mutual cooperation with predecessors. Written to lineage.jsonl.
  Start      start.json: the resumed population's per-individual compatibility, measured once before the first
             selection with a SEPARATE generator (seed 515151), so the main RNG streams are unchanged.
  Purge      --purge 1 (purged-restore arm): before the first selection, every agent certified by more than
             --purge_thr of the predecessors is replaced by an exact clone (weights, gene, tags, lineage fields,
             stored fitness) of an incompatible resident (residents by stored fitness, cycled). a0 of a clone = its
             source. The purged population's compatibility is re-measured and recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evo11  # noqa: E402
from evo11 import Pop11, play_g, KEY  # noqa: E402
from evo9 import atomic_save  # noqa: E402

ENC = 1 << 12
OVERRIDE = ("lam_const", "gens", "out", "name", "pop_every", "wandb", "wandb_project", "wandb_register", "wandb_keys",
            "device", "resume_pop", "max_minutes")


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume_pop", required=True)
    ap.add_argument("--lam_const", type=float, required=True)
    ap.add_argument("--gens", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--pop_every", type=int, default=25)
    ap.add_argument("--wandb", type=int, default=0)
    ap.add_argument("--wandb_project", default="")
    ap.add_argument("--wandb_register", type=int, default=0)
    ap.add_argument("--wandb_keys", default="anchor/fit_mean,anchor/pred_certifies_res,gene/proof_share_residents")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--purge", type=int, default=0)
    ap.add_argument("--purge_thr", type=float, default=0.0)
    ap.add_argument("--compat_thr", type=float, default=0.5, help="compat >= thr counts as predecessor-compatible")
    ap.add_argument("--arm", default="")
    b = ap.parse_args(argv)
    st = torch.load(b.resume_pop, map_location="cpu", weights_only=False)
    src = dict(st["args"])
    a = evo11.get_args(["--r9_final", src["r9_final"], "--out", b.out])
    for k, v in src.items():
        setattr(a, k, v)
    for k in OVERRIDE:
        setattr(a, k, getattr(b, k))
    for k in ("purge", "purge_thr", "compat_thr", "arm"):
        setattr(a, k, getattr(b, k))
    a.src_name = src.get("name")
    a.src_gen = int(st["g"])
    return a, st


class Pop11b(Pop11):
    def __init__(self, a):
        super().__init__(a)
        self.a0 = torch.arange(a.N, device=self.dev)

    def state(self):
        st = super().state()
        st["a0"] = self.a0.cpu()
        st["round"] = "11b"
        return st

    def load(self, st):
        super().load(st)
        self.a0 = st["a0"].to(self.dev) if "a0" in st else torch.arange(self.a.N, device=self.dev)

    def select_and_refill(self, fit):
        real, a0 = self.root, self.a0
        assert int(a0.max()) < ENC - 1 and int(real.max()) < (1 << 40)
        self.root = torch.where((real < 0) & (a0 < 0), torch.full_like(real, -1), (real + 1) * ENC + (a0 + 1))
        super().select_and_refill(fit)
        enc = self.root
        neg = enc < 0
        self.root = torch.where(neg, torch.full_like(enc, -1), enc // ENC - 1)
        self.a0 = torch.where(neg, torch.full_like(enc, -1), enc % ENC - 1)

    # per-individual predecessor compatibility from a given predecessor-match record
    def per_ind(self, q):
        N, K = self.a.N, self.ANC.shape[0]
        assert torch.equal(q["ja"], torch.arange(N, device=self.dev).repeat_interleave(K))
        compat = (q["w"] > 0).float().view(N, K).mean(1)
        mutual = (q["pA"] * q["pB"]).view(N, K).mean(1)
        succ_cert = (q["u"] > 0).float().view(N, K).mean(1)
        upay = q["UB"].view(N, K).mean(1)          # predecessors' payoff against this agent
        return compat, mutual, succ_cert, upay

    @torch.no_grad()
    def anc_side(self, seed=515151):
        """Predecessor matches of the current population with a separate generator (main RNGs untouched)."""
        a, N, dev = self.a, self.a.N, self.dev
        g = torch.Generator(device=dev).manual_seed(seed)
        K = self.ANC.shape[0]
        TH_all = torch.cat([self.TH, self.ANC])
        G_all = torch.cat([self.gene, torch.ones(K, dtype=torch.bool, device=dev)])
        trig_all = torch.cat([self.trig, torch.full((K, a.trig), -1, dtype=torch.long, device=dev)])
        ja = torch.arange(N, device=dev).repeat_interleave(K)
        jb = N + torch.arange(K, device=dev).repeat(N)
        empty = torch.zeros(0, dtype=torch.long, device=dev)
        r2, _ = play_g(self.W_anc, TH_all, G_all, ja, jb, a.M, g, empty, trig_all, chunk=a.chunk)
        return self.per_ind(dict(ja=ja, w=r2["w"], u=r2["u"], pA=r2["pA"], pB=r2["pB"], UB=r2["UB"]))


def r4(x, d=4):
    return [round(float(v), d) for v in x]


def run(a, st0):
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    name = a.name or os.path.basename(a.out.rstrip("/"))
    a.name = name
    pop = Pop11b(a)
    print(f"[config] {name} {json.dumps(vars(a))}", flush=True)
    print(f"[world] {json.dumps(pop.W.config())} anc={json.dumps(pop.W_anc.config())} device={pop.dev} P={pop.P}",
          flush=True)
    ck = os.path.join(a.out, "ckpt.pt")
    hist = os.path.join(a.out, "history.jsonl")
    cfp = os.path.join(a.out, "cf.jsonl")
    linp = os.path.join(a.out, "lineage.jsonl")
    if os.path.exists(os.path.join(a.out, "final.pt")):
        print(f"[skip] {name}: final.pt exists", flush=True)
        return
    resume_fit = None
    if os.path.exists(ck):
        pop.load(torch.load(ck, map_location="cpu", weights_only=False))
        print(f"[resume] {name} from ckpt gen {pop.g}", flush=True)
        for f in (hist, cfp, linp):
            if os.path.exists(f):
                keep = [ln for ln in open(f) if json.loads(ln)["gen"] < pop.g]
                open(f, "w").writelines(keep)
    else:
        for f in (hist, cfp, linp):
            if os.path.exists(f):
                os.remove(f)
        st = st0
        pop.load(st)
        assert "a0" not in st, "resume_pop must be a Round-11 population checkpoint"
        resume_fit = st["fit"].to(pop.dev).clone()
        resident = st["resident"].to(pop.dev).bool()
        print(f"[resume_pop] {name} from {a.resume_pop} (gen {pop.g}, lam stored {st.get('lam')}, "
              f"lam now {pop.lam(pop.g + 1)}, lam_const {a.lam_const})", flush=True)
        compat, mutual, scert, upay = pop.anc_side()
        start = dict(name=name, arm=a.arm, src=a.resume_pop, src_name=a.src_name, src_gen=pop.g, lam_const=a.lam_const,
                     lam_stored=st.get("lam"), fit=r4(resume_fit, 6), resident=resident.int().tolist(),
                     gene=pop.gene.int().tolist(), cert=st["cert"].int().tolist() if st.get("cert") is not None else None,
                     tag=pop.tag.tolist(), kind=pop.kind.tolist(), compat=r4(compat), mutual=r4(mutual),
                     succ_cert=r4(scert), pred_pay=r4(upay),
                     compat_res_mean=float(compat[resident].mean()), mutual_res_mean=float(mutual[resident].mean()),
                     n_compat_res=int((compat[resident] >= a.compat_thr).sum()),
                     n_compat_all=int((compat >= a.compat_thr).sum()),
                     n_any_res=int((compat[resident] > 0).sum()), n_any_all=int((compat > 0).sum()))
        if a.purge:
            bad = compat > a.purge_thr
            src_ok = resident & ~bad
            order = torch.argsort(resume_fit, descending=True)
            srcs = order[src_ok[order]]
            assert srcs.numel() > 0, "no incompatible resident to clone"
            slots = bad.nonzero().squeeze(1)
            pick = srcs[torch.arange(slots.numel(), device=pop.dev) % srcs.numel()]
            for k in ("TH", "gene", "tag", "trig", "root", "kind", "parent", "flipn", "flipg", "gsrc"):
                v = getattr(pop, k)
                v[slots] = v[pick]
            resume_fit[slots] = resume_fit[pick]
            pop.a0[slots] = pick
            c2, m2, _, _ = pop.anc_side()
            start["purge"] = dict(thr=a.purge_thr, slots=slots.tolist(), sources=pick.tolist(),
                                  n_replaced=int(slots.numel()), n_replaced_res=int(resident[slots].sum()),
                                  compat_after=r4(c2), mutual_after=r4(m2),
                                  n_any_after=int((c2 > 0).sum()), compat_after_max=float(c2.max()))
            print(f"[purge] replaced {slots.numel()} agents ({int(resident[slots].sum())} residents); "
                  f"compat after: any>0 {int((c2 > 0).sum())}, max {float(c2.max()):.4f}", flush=True)
        json.dump(start, open(os.path.join(a.out, "start.json"), "w"))
        print(f"[start] compat_res_mean={start['compat_res_mean']:.4f} n_compat_res={start['n_compat_res']} "
              f"n_compat_all={start['n_compat_all']} n_any_res={start['n_any_res']} n_any_all={start['n_any_all']}",
              flush=True)
    wb = None
    if a.wandb and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            eid = os.environ.get("SILICO_EXPERIMENT_ID", "local")
            proj = a.wandb_project or f"prisoner-exp-{eid}"
            oh = hashlib.md5(os.path.abspath(a.out).encode()).hexdigest()[:6]
            wb = wandb.init(project=proj, name=name, id=f"{name}-{eid[-8:]}-{oh}"[:120], resume="allow",
                            config={**vars(a), "max_steps": a.gens})
            if a.wandb_register:
                try:
                    from silico.slurm_telemetry import register_key_metrics, register_wandb_url
                    register_wandb_url()
                    register_key_metrics(a.wandb_keys.split(","))
                except Exception as e:
                    print(f"[wandb] telemetry registration failed: {e}", flush=True)
            print(f"[wandb] {wb.url}", flush=True)
        except Exception as e:
            print(f"[wandb] disabled: {e}", flush=True)
            wb = None
    t0 = time.time()
    t_last = t0
    while True:
        if resume_fit is None:
            ia, ib, r, Urk, Prk, fit = pop.evaluate()
            m = pop.metrics(ia, ib, r, Urk, Prk, fit)
            compat, mutual, scert, upay = pop.per_ind(pop.anc_r)
            top = torch.zeros(a.N, dtype=torch.bool, device=pop.dev)
            top[pop.res_now] = True
            cr = top & (compat >= a.compat_thr)
            m["r11b/compat_res_share"] = float(cr.float().sum() / top.float().sum())
            m["r11b/compat_all_share"] = float((compat >= a.compat_thr).float().mean())
            m["r11b/a0_alive"] = int(torch.unique(pop.a0[pop.a0 >= 0]).numel())
            m["r11b/entrant_lineage_res"] = float((top & (pop.a0 < 0)).float().sum() / top.float().sum())
            m["rel_gen"] = pop.g - a.src_gen
            now = time.time()
            m["time/sec_per_gen"] = now - t_last
            m["time/elapsed_min"] = (now - t0) / 60
            if pop.dev.type == "cuda":
                m["time/max_mem_gb"] = torch.cuda.max_memory_allocated(pop.dev) / 2 ** 30
            t_last = now
            with open(hist, "a") as fh:
                fh.write(json.dumps(m) + "\n")
            rec = pop.cf_record(fit)
            if rec is not None:
                with open(cfp, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            lin = {"gen": pop.g, "a0": pop.a0.tolist(), "compat": r4(compat), "mutual": r4(mutual, 3),
                   "succ_cert": r4(scert, 3), "res": top.int().tolist(), "tag": pop.tag.tolist(),
                   "kind": pop.kind.tolist(), "gene": pop.gene.int().tolist(), "cert": pop.cert_now.int().tolist(),
                   "fit": r4(fit, 5)}
            with open(linp, "a") as fh:
                fh.write(json.dumps(lin) + "\n")
            if pop.g % 5 == 0 or pop.g == a.gens:
                ks = KEY + ["anchor/mutual_coop_res", "r11b/compat_res_share", "r11b/a0_alive"]
                print(f"[g {pop.g}] " + " ".join(f"{k.split('/')[-1]}={m[k]:.4g}" for k in ks if k in m and m[k] == m[k]),
                      flush=True)
            if wb is not None:
                wb.log(m, step=pop.g)
            if a.pop_every and (pop.g % a.pop_every == 0 or pop.g >= a.gens):
                ps = pop.pop_state(fit, pop.res_now)
                atomic_save(ps, os.path.join(a.out, f"pop_g{pop.g:03d}.pt"))
            if pop.g >= a.gens:
                break
            fit_sel = fit
        else:
            fit_sel, resume_fit = resume_fit, None
        pop.select_and_refill(fit_sel)
        pop.g += 1
        if pop.g % a.ckpt_every == 0:
            atomic_save(pop.state(), ck)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            atomic_save(pop.state(), ck)
            print(f"[pause] {name} at gen {pop.g} (ckpt saved)", flush=True)
            if wb is not None:
                wb.finish()
            return
    fin = pop.pop_state(pop.fit_now, pop.res_now)
    atomic_save(fin, os.path.join(a.out, "final.pt"))
    print(f"[done] {name} {pop.g} gens in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    args, st = get_args()
    run(args, st)
