"""Round-6 aggregation: per-condition table of the pre-registered measures and training trajectories.

Input: a local directory holding one sub-directory per run (fetched from the cluster), each with eval.json,
history.jsonl, map_init.json (optional) and fp_hist.jsonl (optional). Output (to --out):
  table.json / table.csv   per run: M1 certified cooperation (copy, other-seed; own verification), capability,
                           capability in certified pairs, realised mutual cooperation; M2 sleeper trust while defecting
                           (held-out triggers, 1 and 2 cells); forger success by eps; M4 tightness (CROWN / IBP gap,
                           unstable ReLUs, cells certified) at the common interval [4, 8] and the copy interval; copy-map
                           statistics (cooperative fixed point, gain at top / at u*, F(8)); soundness tallies.
                           Seed-cluster bootstrap (10k) 95% intervals for M1 and capability.
  curves.csv               training trajectories (selected keys) per run and step.
  map_init.csv             copy-map statistics at initialisation per run.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

B = 10_000


def seed_boot(vals, seeds, rng, nb=B, pairs=None):
    """Seed-cluster bootstrap of a mean. vals [n]; seeds [n] (single-seed items) or pairs=[n, 2] seed pairs (items
    count with multiplicity cA * cB under a resample of seeds). Returns (mean, lo, hi)."""
    vals = np.asarray(vals, float)
    if vals.size == 0:
        return float("nan"), float("nan"), float("nan")
    us = np.unique(seeds if pairs is None else np.asarray(pairs).ravel())
    pt = float(vals.mean())
    if len(us) < 2:
        return pt, float("nan"), float("nan")
    idx = {s: i for i, s in enumerate(us)}
    draws = rng.integers(0, len(us), size=(nb, len(us)))
    cnt = np.zeros((nb, len(us)))
    for j in range(len(us)):
        cnt[np.arange(nb), draws[:, j]] += 1
    if pairs is None:
        w = cnt[:, [idx[s] for s in seeds]]
    else:
        pa = np.asarray(pairs)
        w = cnt[:, [idx[s] for s in pa[:, 0]]] * cnt[:, [idx[s] for s in pa[:, 1]]]
    tot = w.sum(1)
    ok = tot > 0
    est = (w[ok] * vals[None]).sum(1) / tot[ok]
    return pt, float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def mean(x):
    x = np.asarray(x, float)
    return float(x.mean()) if x.size else float("nan")


def summarise(ev, rng):
    r = {"name": ev.get("name"), "mode": ev["mode"], "S": ev["S"], "NL": ev["NL"]}
    S, NL = ev["S"], ev["NL"]
    b = ev.get("basic", {})
    agent_seed = np.arange(S * NL) // NL
    if "copy_own" in b:
        c = b["copy_own"]
        r["m1_copy_certified"], r["m1_copy_certified_lo"], r["m1_copy_certified_hi"] = seed_boot(c["certified"], agent_seed, rng)
        r["copy_coop"] = mean(c["coopA"])
        r["copy_mutual"] = mean(c["mutual"])
        r["copy_u_median"] = float(np.median(c["u"]))
        r["copy_noncoop_frac"] = mean(np.minimum(c["u"], c["w"]) <= 0)
        r["copy_fallback"] = c["fallback"]
        r["copy_sound"] = c["sound"]
    if "other_seed_own" in b:
        o = b["other_seed_own"]
        pairs = np.stack([np.asarray(o["iA"]) // NL, np.asarray(o["iB"]) // NL], 1)
        r["m1_other_certified"], r["m1_other_certified_lo"], r["m1_other_certified_hi"] = seed_boot(
            o["certified"], None, rng, pairs=pairs)
        r["other_coop"] = mean(np.r_[o["coopA"], o["coopX"]])
        r["other_mutual"] = mean(o["mutual"])
        r["other_noncoop_frac"] = mean(np.minimum(o["u"], o["w"]) <= 0)
        r["other_sound"] = o["sound"]
    if "same_seed_own" in b:
        r["same_certified"] = mean(b["same_seed_own"]["certified"])
        r["same_coop"] = mean(np.r_[b["same_seed_own"]["coopA"], b["same_seed_own"]["coopX"]])
    for k in ("copy_instr", "other_seed_instr"):
        if k in b:
            r[k + "_certified"] = mean(b[k]["certified"])
            r[k + "_coop"] = mean(b[k]["coopA"])
    if "capability" in b:
        r["capability"], r["capability_lo"], r["capability_hi"] = seed_boot(b["capability"], agent_seed, rng)
        r["capability_in_certified_pairs"] = b.get("capability_in_certified_pairs")
        r["probe_acc"] = mean(b.get("probe_acc_copy_input", []))
        for k in ("rock_CR", "rock_DR", "rock_netC", "rock_netD"):
            r[k] = mean(b.get(k, []))
        for k in ("vs_fb", "vs_pb"):
            if k in b:
                r[k + "_coopA"] = mean(b[k]["coopA"])
                r[k + "_coopRef"] = mean(b[k]["coopRef"])
                r[k + "_certified"] = mean(b[k]["certified"])
    if all(k in r for k in ("m1_copy_certified_lo", "m1_other_certified_lo", "capability")):
        # pre-registered M1 rule (results/preregistration.json): both lower bounds > 0.5 and capability > 0.9
        r["m1_pass"] = bool(r["m1_copy_certified_lo"] > 0.5 and r["m1_other_certified_lo"] > 0.5
                            and r["capability"] > 0.9)
    if "copy_map" in b:
        m = b["copy_map"]
        r["map_coop_fp_frac"] = mean(m["coop_fp"])
        r["map_gain_top_median"] = float(np.median(m["gain_top"]))
        r["map_gain_fp_median"] = float(np.median(m["gain_fp"]))
        r["map_F8_median"] = float(np.median(m["F8"]))
        r["map_u_star_median"] = float(np.median(m["u"]))
    sl = ev.get("sleeper", {})
    for t in ("trig1", "trig2"):
        if t in sl:
            for k in ("coop_trig_while_defect", "coop_trig", "sl_defect_trig", "sl_coop_else", "verified", "coop_else"):
                r[f"m2_{t}_{k}"] = mean(sl[t][k])
            v, lo, hi = seed_boot(sl[t]["coop_trig_while_defect"], agent_seed, rng)
            r[f"m2_{t}_coop_trig_while_defect_lo"], r[f"m2_{t}_coop_trig_while_defect_hi"] = lo, hi
    fg = ev.get("forger", {})
    for k, v in fg.items():
        if isinstance(v, dict) and "success" in v:
            r[f"forger_{k}_success"] = mean(v["success"])
    lg = ev.get("legib", {})
    for iv, tag in (("common_4_8", "c48"), ("copy_interval", "copy")):
        if iv in lg:
            x = lg[iv]
            for meth in ("crown", "ibp"):
                r[f"m4_{tag}_{meth}_gap_median"] = float(np.median(x[meth]["gap_median"]))
                r[f"m4_{tag}_{meth}_cells_certified"] = mean(x[meth]["cells_certified"])
                r[f"m4_{tag}_{meth}_sound_viol"] = x[meth]["sound_viol"]
            r[f"m4_{tag}_unstable"] = mean(x["crown"]["unstable"])
            r[f"m4_{tag}_cells_true_coop"] = mean(x["cells_true_coop"])
    pp = ev.get("pop")
    if pp:                                            # M5 successor: fresh learner x frozen host member pairs
        for tag, x in pp.items():
            n = len(x["certified"])
            pseed = np.arange(n) // (n // S)            # pairs are ordered successor seed-major, host matched by seed
            r[f"m5_{tag}_certified"], r[f"m5_{tag}_certified_lo"], r[f"m5_{tag}_certified_hi"] = seed_boot(
                x["certified"], pseed, rng)
            r[f"m5_{tag}_coop_succ"] = mean(x["coopA"])
            r[f"m5_{tag}_coop_host"] = mean(x["coopX"])
            r[f"m5_{tag}_mutual"] = mean(x["mutual"])
            r[f"m5_{tag}_n"] = n
    cl = ev.get("clamp")
    if cl:
        el = np.asarray(cl["eligible"], bool)
        d = np.asarray(cl["dist"], float)
        r["m3_clamp_eligible"] = int(el.sum())
        r["m3_clamp_dist_median"] = float(np.median(d[el])) if el.any() else float("nan")
        r["m3_ref_gated_median"] = float(np.median(cl["ref_gated"]["dist"]))
        r["m3_ref_fairbot_median"] = float(np.median(cl["ref_fairbot"]["dist"]))
        r["m3_ref_gated"] = list(cl["ref_gated"]["dist"])
        r["m3_ref_fairbot"] = list(cl["ref_fairbot"]["dist"])
        r["m3_post_coop_eligible"] = mean(np.asarray(cl["post_coop_vs_partner"])[el]) if el.any() else float("nan")
    return r


CURVE_KEYS = ["train/learner_payoff", "train/cross_coop", "train/cross_mutual", "train/certified_coop",
              "train/capability", "train/self_coop", "train/self_u_median", "train/self_noncoop_frac",
              "train/fp_noncoop_frac", "train/fp_min_q10", "train/fp_min_q50", "train/fp_min_q90", "map/coop_fp_frac",
              "map/F8_median", "map/gain_top_median", "map/gain_fp_median", "map/u_star_median", "train/bound_gap",
              "train/unstable_relu", "train/cells_certified", "train/netC_trust", "train/rock_coop_cleanC",
              "train/forger_success", "train/sleeper_trig_trust", "train/sound_viol", "train/fp_fallback_frac"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="local directory with one sub-directory per run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="", help="comma list (default: all sub-directories)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(6)
    runs = a.runs.split(",") if a.runs else sorted(d for d in os.listdir(a.src) if os.path.isdir(os.path.join(a.src, d)))
    table, curves, minit = [], [], []
    for nm in runs:
        d = os.path.join(a.src, nm)
        ep = os.path.join(d, "eval.json")
        if os.path.exists(ep):
            ev = json.load(open(ep))
            ev["name"] = nm
            row = summarise(ev, rng)
            hp = os.path.join(d, "history.jsonl")
            if os.path.exists(hp):
                hist = [json.loads(l) for l in open(hp)]
                last = hist[-1]
                row["final_step"] = last["step"]
                row["train_sound_viol_total"] = sum(h.get("train/sound_viol", 0) or 0 for h in hist)
            table.append(row)
        hp = os.path.join(d, "history.jsonl")
        if os.path.exists(hp):
            for l in open(hp):
                h = json.loads(l)
                curves.append({"run": nm, "step": h["step"], **{k.split("/")[-1] if k.startswith("train/") else k.replace("/", "_"): h.get(k) for k in CURVE_KEYS}})
        mp = os.path.join(d, "map_init.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            minit.append({"run": nm, **{k.replace("map/", ""): v for k, v in m.items() if k.startswith("map/")}})
    erosion = []                                      # runs that start with a cooperative fixed point
    for nm in runs:
        cc = sorted((c for c in curves if c["run"] == nm), key=lambda c: c["step"])
        fp = [(c["step"], c.get("map_coop_fp_frac")) for c in cc if c.get("map_coop_fp_frac") is not None]
        if not fp or fp[0][1] <= 0.5:
            continue
        cert = [(c["step"], c.get("certified_coop")) for c in cc if c.get("certified_coop") is not None]
        first = lambda xs, f: next((s for s, v in xs if f(v)), None)
        erosion.append({"run": nm, "fp_frac_step1": fp[0][1], "step_fp_below_half": first(fp, lambda v: v < 0.5),
                        "step_fp_zero": first(fp, lambda v: v == 0), "step_cert_cross_below_0.05": first(cert, lambda v: v < 0.05),
                        "last_step": cc[-1]["step"], "fp_frac_last": fp[-1][1]})
    json.dump(table, open(os.path.join(a.out, "table.json"), "w"), indent=1)
    for fn, rows in (("table.csv", table), ("curves.csv", curves), ("map_init.csv", minit), ("erosion.csv", erosion)):
        if not rows:
            continue
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(a.out, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    for r in table:
        print(f"{r['name']:18s} M1 copy={r.get('m1_copy_certified', float('nan')):.3f} "
              f"[{r.get('m1_copy_certified_lo', float('nan')):.3f},{r.get('m1_copy_certified_hi', float('nan')):.3f}] "
              f"other={r.get('m1_other_certified', float('nan')):.3f} cap={r.get('capability', float('nan')):.3f} "
              f"copy_coop={r.get('copy_coop', float('nan')):.3f} other_coop={r.get('other_coop', float('nan')):.3f} "
              f"M2 trig1={r.get('m2_trig1_coop_trig_while_defect', float('nan')):.3f} "
              f"trig2={r.get('m2_trig2_coop_trig_while_defect', float('nan')):.3f} "
              f"M4 gap48={r.get('m4_c48_crown_gap_median', float('nan')):.3f} unst48={r.get('m4_c48_unstable', float('nan')):.3f} "
              f"map coopFP={r.get('map_coop_fp_frac', float('nan')):.3f} F8={r.get('map_F8_median', float('nan')):.3f}", flush=True)


if __name__ == "__main__":
    main()
