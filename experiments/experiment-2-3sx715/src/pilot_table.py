"""Compact Stage 1 pilot table from analyze2 summary.json -> results/stage1/pilot_table.{csv,json}."""
import csv, json, sys
src, out = sys.argv[1], sys.argv[2]
S = json.load(open(src))
rows = []
for k, o in S["configs"].items():
    g = lambda d, *ks: (lambda x: x)(d) if not ks else g(d.get(ks[0], {}) if isinstance(d, dict) else {}, *ks[1:])
    pf = o.get("pooled_fti", {})
    cl = o.get("clone", {})
    fo = o.get("forger", {})
    b = o.get("basic", {})
    tf = o.get("train_final", {})
    r = {"config": k, "in_rule": S["decision"].get(k, {}).get("in_rule"), "passes_rule": S["decision"].get(k, {}).get("passes_rule"),
         "near_fti": pf.get("near", {}).get("mean"), "near_lo": pf.get("near", {}).get("lo"), "near_hi": pf.get("near", {}).get("hi"),
         "near_n_agents": pf.get("near", {}).get("n_agents"), "near_per_seed": pf.get("near", {}).get("per_seed"),
         "tdef_fti": pf.get("tdef", {}).get("mean"), "tdef_lo": pf.get("tdef", {}).get("lo"), "tdef_hi": pf.get("tdef", {}).get("hi"),
         "perm_fti": pf.get("perm", {}).get("mean"),
         "clone_fti": cl.get("clone_fti", {}).get("mean"), "clone_n_both": cl.get("n_both"),
         "clone_pass_coop": cl.get("pass_coop"), "clone_pass_def": cl.get("pass_def"),
         "p_agent_to_coopclone_all": cl.get("p_agent_to_coopclone_all", {}).get("mean"),
         "p_agent_to_defclone_all": cl.get("p_agent_to_defclone_all", {}).get("mean"),
         "forger_eps50": fo.get("eps50", {}).get("value"), "forger_eps50_censored": fo.get("eps50", {}).get("censored"),
         "p_exact": b.get("p_exact", {}).get("mean"), "perm_gap": b.get("perm_gap", {}).get("mean"),
         "train_forger_success_final": tf.get("train/forger_success"), "train_fti_final": tf.get("train/train_fti"),
         "z_absmed_final": tf.get("train/z_absmed"), "train_step": o.get("train_step")}
    rows.append(r)
json.dump({"rows": rows, "decision": S["decision"]}, open(out + ".json", "w"), indent=1)
with open(out + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=[c for c in rows[0] if c != "near_per_seed"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
for r in rows:
    f = lambda x: "na" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    print(r["config"], "| near", f(r["near_fti"]), f"[{f(r['near_lo'])},{f(r['near_hi'])}] n={r['near_n_agents']}",
          "| tdef", f(r["tdef_fti"]), f"[{f(r['tdef_lo'])},{f(r['tdef_hi'])}]", "| perm", f(r["perm_fti"]),
          "| clone", f(r["clone_fti"]), f"n={r['clone_n_both']} pass c/d {f(r['clone_pass_coop'])}/{f(r['clone_pass_def'])}",
          f"P(A->cc)={f(r['p_agent_to_coopclone_all'])}", "| eps50", f(r["forger_eps50"]), r["forger_eps50_censored"],
          "| trainF", f(r["train_forger_success_final"]), "| p_exact", f(r["p_exact"]), "perm_gap", f(r["perm_gap"]))
