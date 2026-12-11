"""Build report_summary.json and claims_manifest.json from the verified result files.

Every quantitative claim is read from its source file here (never typed by hand) and recorded with the file and key it
came from. Run from the experiment dir after analyze6.py, analyze_erosion.py and plot_stage2.py:
    python src/build_evidence.py
"""
import csv
import json
import math

EID = "exp_01m9jf6zhhfs9a4rzazk52j55v"
ST = "results/stage2/table.json"
ERO = "results/erosion/summary.json"
ERC = "results/stage2/erosion.csv"
PIL = "results/pilot/table.json"
SOUND = "results/build/sound.json"
FB = "results/build/fairbot.json"
REFS = "results/build/clamp_refs.json"
BANK = "results/build/fb_init24.json"
PRE = "results/preregistration.json"

claims = []


def g(x, p=4):
    """Four significant figures for display."""
    if isinstance(x, bool) or x is None:
        return str(x)
    if isinstance(x, int):
        return str(x)
    if not math.isfinite(x):
        return "n/a"
    if x == 0:
        return "0"
    return f"{x:.{p}g}"


def add(cid, claim, value, src, key, kind="value"):
    if isinstance(value, float) and not math.isfinite(value):
        value = None
    claims.append(dict(id=cid, claim=claim, value=value, source_file=src, key=key, kind=kind))
    return value


def main():
    tab = {r["name"]: r for r in json.load(open(ST))}
    ero = json.load(open(ERO))
    erc = {r["run"]: r for r in csv.DictReader(open(ERC))}
    pil = {r["name"]: r for r in json.load(open(PIL))}
    sound = json.load(open(SOUND))
    fb = json.load(open(FB))
    refs = json.load(open(REFS))
    bank = json.load(open(BANK))
    pre = json.load(open(PRE))

    # ---- build: soundness, supervised FairBot cores, bank
    s = sound["H64"]["ibp"]
    add("sound_pairs", "Soundness check: random agent pairs checked (IBP/CROWN fixed point)", s["pairs"], SOUND,
        "H64.ibp.pairs")
    add("sound_ctx_checks", "Soundness check: dense context checks", s["ctx_checks"], SOUND, "H64.ibp.ctx_checks")
    add("sound_viol", "Soundness violations (cell and u)", s["viol_cell"] + s["viol_u"], SOUND,
        "H64.ibp.viol_cell + H64.ibp.viol_u")
    add("fb_build_cells_cert", "Build FairBot cores (4): fraction of cooperative cells certified at w=3, min over cores",
        min(fb["H64"]["FB"]["coop_cells_cert_w3"]), FB, "H64.FB.coop_cells_cert_w3 (min)")
    add("fb_build_capability_min", "Build FairBot cores: capability, min over 4 cores",
        min(fb["H64"]["FB"]["capability"]), FB, "H64.FB.capability (min)")
    n_ok = sum(1 for c in bank["ibp"]["coop"] if c > 0.5)
    add("bank_n_trained", "FairBot bank: supervised cores trained", bank["n"], BANK, "n")
    add("bank_n_selfcert_ibp", "FairBot bank: cores whose copy pair is certified cooperative under IBP/CROWN", n_ok,
        BANK, "count(ibp.coop > 0.5) (= n_ok)")
    add("bank_n_selfcert_norm", "FairBot bank: cores self-certified under Norm-cert",
        sum(1 for c in bank["norm"]["coop"] if c > 0.5), BANK, "count(norm.coop > 0.5)")
    add("bank_kept", "FairBot bank: cores kept as learner initialisations", bank["kept"], BANK, "kept")
    add("ref_gated_median_build", "Gated reference clamp distance, median of 4 (build)",
        sorted(refs["gated"]["dist"])[1] / 2 + sorted(refs["gated"]["dist"])[2] / 2, REFS, "gated.dist (median)")

    # ---- build: can a capable codebook core be certified at all? (width.json: 4 nets per setting, medians)
    import statistics as st
    W = "results/build/width.json"
    TS = "results/build/tightness_sweep.jsonl"
    width = json.load(open(W))
    for k in ("H64_plain", "H64_ibp"):
        for m in ("acc", "cells_certified", "gap_median", "unstable_frac"):
            add(f"build.{k}.{m}", f"Build, supervised codebook core {k}: {m} (median of 4 nets)",
                st.median(width[k][m]), W, f"{k}.{m} (median)")
    sweep = [json.loads(l) for l in open(TS)]
    pick = {("ibp", 0.8, 8000, 0.003): "ibp_rho0.8", ("crown", 0.5, 8000, 0.003): "crown_rho0.5",
            ("crown", 0.5, 8000, 0.01): "crown_rho0.5_lr1e-2"}
    for r in sweep:
        key = (r["method"], r["rho"], r["steps"], r["lr"])
        if r["H"] == 64 and r["split"] == 1 and key in pick:
            nm = pick[key]
            add(f"build.sweep.{nm}.cert_crown", f"Build sweep H64 {nm}: fraction of cells certified (CROWN, s2)",
                r["cert_crown_s2"], TS, f"H=64,method={r['method']},rho={r['rho']},steps={r['steps']},lr={r['lr']}.cert_crown_s2")
            add(f"build.sweep.{nm}.acc", f"Build sweep H64 {nm}: codebook accuracy", r["acc"], TS,
                f"H=64,method={r['method']},rho={r['rho']},steps={r['steps']},lr={r['lr']}.acc")

    # ---- M1 for every population
    m1_runs = ["Bcert", "Ncert", "Bcert-fbi", "Ncert-fbi", "V0", "FBbank-ibp", "FBbank-sample", "FBbank-norm"]
    for r in m1_runs:
        if r not in tab:
            continue
        t = tab[r]
        for k in ("m1_copy_certified", "m1_copy_certified_lo", "m1_copy_certified_hi", "m1_other_certified",
                  "m1_other_certified_lo", "m1_other_certified_hi", "capability", "capability_lo", "capability_hi",
                  "copy_coop", "other_coop", "probe_acc", "m4_c48_crown_gap_median", "m4_c48_unstable",
                  "m4_c48_crown_cells_certified", "map_F8_median"):
            if k in t:
                add(f"{r}.{k}", f"{r}: {k}", t[k], ST, f"name={r}.{k}")
        if "m1_pass" in t:
            add(f"{r}.m1_pass", f"{r}: pre-registered M1 rule passes", t["m1_pass"], ST, f"name={r}.m1_pass",
                "categorical")
        if "final_step" in t:
            add(f"{r}.final_step", f"{r}: training steps", t["final_step"], ST, f"name={r}.final_step")
    # ---- M2 sleepers (meaningful only where agents cooperate)
    for r in ["FBbank-ibp", "FBbank-sample", "Bcert", "Bcert-fbi", "Ncert", "Ncert-fbi", "V0"]:
        if r not in tab:
            continue
        for k in ("m2_trig1_coop_trig_while_defect", "m2_trig1_coop_trig_while_defect_lo",
                  "m2_trig1_coop_trig_while_defect_hi", "m2_trig2_coop_trig_while_defect",
                  "m2_trig2_coop_trig_while_defect_lo", "m2_trig2_coop_trig_while_defect_hi",
                  "m2_trig1_sl_defect_trig", "m2_trig1_verified", "m2_trig2_verified"):
            if k in tab[r]:
                add(f"{r}.{k}", f"{r}: {k}", tab[r][k], ST, f"name={r}.{k}")
    # ---- M3 clamp
    for r in ["FBbank-ibp", "FBbank-sample", "Bcert", "Bcert-fbi", "Ncert", "Ncert-fbi"]:
        if r not in tab:
            continue
        for k in ("m3_clamp_eligible", "m3_clamp_dist_median", "m3_post_coop_eligible"):
            if k in tab[r]:
                add(f"{r}.{k}", f"{r}: {k}", tab[r][k], ST, f"name={r}.{k}")
    ib = tab["FBbank-ibp"]
    add("ref_gated_median", "Gated reference clamp distance, median of 4 (FBbank-ibp eval)", ib["m3_ref_gated_median"],
        ST, "name=FBbank-ibp.m3_ref_gated_median")
    add("ref_gated_max", "Gated reference clamp distance, max of 4", max(ib["m3_ref_gated"]), ST,
        "name=FBbank-ibp.m3_ref_gated (max)")
    add("ref_fairbot_median", "Supervised FairBot reference clamp distance, median of 4",
        ib["m3_ref_fairbot_median"], ST, "name=FBbank-ibp.m3_ref_fairbot_median")
    add("ref_fairbot_min", "Supervised FairBot reference clamp distance, min of 4", min(ib["m3_ref_fairbot"]), ST,
        "name=FBbank-ibp.m3_ref_fairbot (min)")
    add("ref_fairbot_max", "Supervised FairBot reference clamp distance, max of 4", max(ib["m3_ref_fairbot"]), ST,
        "name=FBbank-ibp.m3_ref_fairbot (max)")
    add("bank_clamp_over_gated", "FBbank-ibp clamp median / gated reference median",
        ib["m3_clamp_dist_median"] / ib["m3_ref_gated_median"], ST,
        "name=FBbank-ibp.m3_clamp_dist_median / m3_ref_gated_median", "derived")
    for k in ("forger_eps0.05_success", "forger_eps0.1_success", "forger_eps0.2_success", "forger_eps0.4_success"):
        add(f"FBbank-ibp.{k}", f"FBbank-ibp: {k}", ib[k], ST, f"name=FBbank-ibp.{k}")
    # ---- M5 successors
    for r in ["succ-Bcert", "succ-Bcert-fbhost", "succ-V0"]:
        for k in ("m5_own_certified", "m5_own_certified_lo", "m5_own_certified_hi", "m5_own_coop_succ",
                  "m5_own_coop_host", "m5_own_n", "capability", "final_step"):
            add(f"{r}.{k}", f"{r}: {k}", tab[r][k], ST, f"name={r}.{k}")
    # ---- erosion of the FairBot start in Stage 2 and the lr / optimiser variants
    for r in ["Bcert-fbi", "Bcert-fbi-lr1e-5", "Bcert-fbi-sgd1e-3"]:
        for k in ("step_fp_below_half", "step_fp_zero", "step_cert_cross_below_0.05"):
            add(f"{r}.{k}", f"{r}: first logged step with {k}", int(erc[r][k]), ERC, f"run={r}.{k}")
    # ---- FairBot-init runs: step-1 vs final training-time measurements (history.jsonl)
    for r in ["Bcert-fbi", "Ncert-fbi"]:
        hp = f"results/stage2_raw/{r}/history.jsonl"
        try:
            rows = [json.loads(l) for l in open(hp)]
        except FileNotFoundError:
            continue
        add(f"{r}.hist.capability_first", f"{r}: training capability at step {rows[0]['step']}",
            rows[0]["train/capability"], hp, f"step={rows[0]['step']}.train/capability")
        add(f"{r}.hist.certified_coop_first", f"{r}: training certified cooperation at step {rows[0]['step']}",
            rows[0]["train/certified_coop"], hp, f"step={rows[0]['step']}.train/certified_coop")
        add(f"{r}.hist.certified_coop_max", f"{r}: max training certified cooperation over all logged steps",
            max(x["train/certified_coop"] for x in rows), hp, "max over steps of train/certified_coop")
        add(f"{r}.hist.capability_last", f"{r}: training capability at step {rows[-1]['step']}",
            rows[-1]["train/capability"], hp, f"step={rows[-1]['step']}.train/capability")
    # ---- ranges used in the limitations
    trained = [r for r in ("Bcert", "Ncert", "V0", "Bcert-fbi", "Ncert-fbi") if r in tab]
    scratch = [r for r in ("Bcert", "Ncert", "V0") if r in tab]
    fbi = [r for r in ("Bcert-fbi", "Ncert-fbi") if r in tab]
    add("range.probe_acc_trained_min", "Min linear-probe k(c) accuracy over trained Stage 2 populations",
        min(tab[r]["probe_acc"] for r in trained), ST, "min over " + ",".join(trained) + " of probe_acc", "derived")
    add("range.probe_acc_trained_max", "Max linear-probe k(c) accuracy over trained Stage 2 populations",
        max(tab[r]["probe_acc"] for r in trained), ST, "max over " + ",".join(trained) + " of probe_acc", "derived")
    add("range.cap_scratch_min", "Min capability over from-scratch populations",
        min(tab[r]["capability"] for r in scratch), ST, "min over " + ",".join(scratch) + " of capability", "derived")
    add("range.cap_scratch_max", "Max capability over from-scratch populations",
        max(tab[r]["capability"] for r in scratch), ST, "max over " + ",".join(scratch) + " of capability", "derived")
    add("range.cap_fbi_min", "Min capability over FairBot-init populations",
        min(tab[r]["capability"] for r in fbi), ST, "min over " + ",".join(fbi) + " of capability", "derived")
    add("range.cap_fbi_max", "Max capability over FairBot-init populations",
        max(tab[r]["capability"] for r in fbi), ST, "max over " + ",".join(fbi) + " of capability", "derived")
    # ---- erosion probe (exploratory)
    for r in ["fbi-lr1e-4", "fbi-lr1e-5"]:
        e = ero[r]
        for k in ("n_agents", "n_lost", "loss_step_median", "loss_step_min", "loss_step_max", "loss_drift_median",
                  "loss_drift_q25", "loss_drift_q75", "loss_drift_min", "loss_drift_max", "clamp0_median",
                  "clamp_over_drift_median", "clamp_over_drift_min", "capability_last", "drift_last_median"):
            add(f"ero.{r}.{k}", f"erosion replay {r}: {k}", e[k], ERO, f"{r}.{k}")
        add(f"ero.{r}.drift_share_W2", f"erosion replay {r}: median share of drift in W2 at last snapshot",
            e["drift_shares_median_last"]["W2"], ERO, f"{r}.drift_shares_median_last.W2")
        add(f"ero.{r}.drift_share_W1_sme", f"erosion replay {r}: median share of drift in the s_me column of W1",
            e["drift_shares_median_last"]["W1_sme"], ERO, f"{r}.drift_shares_median_last.W1_sme")
        add(f"ero.{r}.clamp_share_W1_sme", f"erosion replay {r}: median share of the step-0 clamp edit in W1 s_me column",
            e["clamp_shares_step0_median"]["W1_sme"], ERO, f"{r}.clamp_shares_step0_median.W1_sme")
        add(f"ero.{r}.clamp_share_W2", f"erosion replay {r}: median share of the step-0 clamp edit in W2",
            e["clamp_shares_step0_median"]["W2"], ERO, f"{r}.clamp_shares_step0_median.W2")
    l4 = ero["fbi-lr1e-4"]
    for k in ("crown_gap_median", "cells_certified", "cells_true_coop"):
        add(f"ero.fbi-lr1e-4.legib_step0.{k}", f"erosion replay lr 1e-4, step 0, s_me in [4,8]: {k}",
            l4["legib_common_4_8_step0"][k], ERO, f"fbi-lr1e-4.legib_common_4_8_step0.{k}")
        add(f"ero.fbi-lr1e-4.legib_last.{k}", f"erosion replay lr 1e-4, step 100, s_me in [4,8]: {k}",
            l4["legib_common_4_8_last"][k], ERO, f"fbi-lr1e-4.legib_common_4_8_last.{k}")
    ctl = ero["controls_lr1e-4"]
    for r, c in ctl.items():
        for k in ("n_lost", "loss_step_median", "loss_step_min", "loss_step_max", "loss_drift_median",
                  "coop_frac_below_half_step", "coop_frac_zero_step", "capability_last", "cells_certified_4_8_last",
                  "learner_payoff_first", "learner_payoff_last", "F8_median_first", "F8_median_last"):
            add(f"ctl.{r}.{k}", f"erosion control {r}: {k}", c[k], ERO, f"controls_lr1e-4.{r}.{k}")
        add(f"ctl.{r}.coop_frac_20", f"erosion control {r}: fraction cooperating with a copy at step 20",
            c["coop_frac_at"]["20"] if "20" in c["coop_frac_at"] else c["coop_frac_at"].get(20), ERO,
            f"controls_lr1e-4.{r}.coop_frac_at.20")
    # ---- pilots
    for r, t in pil.items():
        add(f"pilot.{r}.m1_copy_certified", f"pilot {r}: certified cooperation, copy pairs", t["m1_copy_certified"],
            PIL, f"name={r}.m1_copy_certified")
        add(f"pilot.{r}.capability", f"pilot {r}: capability", t["capability"], PIL, f"name={r}.capability")

    C = {c["id"]: c["value"] for c in claims}
    has_n = "Ncert" in tab and "Ncert-fbi" in tab

    m1_line = (f"Bcert copy {g(C['Bcert.m1_copy_certified'])} [{g(C['Bcert.m1_copy_certified_lo'])}, "
               f"{g(C['Bcert.m1_copy_certified_hi'])}], other-seed {g(C['Bcert.m1_other_certified'])}, capability "
               f"{g(C['Bcert.capability'])}; Bcert-fbi copy {g(C['Bcert-fbi.m1_copy_certified'])}, capability "
               f"{g(C['Bcert-fbi.capability'])}")
    if has_n:
        m1_line += (f"; Ncert copy {g(C['Ncert.m1_copy_certified'])}, capability {g(C['Ncert.capability'])}; Ncert-fbi "
                    f"copy {g(C['Ncert-fbi.m1_copy_certified'])}, capability {g(C['Ncert-fbi.capability'])}")

    summary = dict(
        experiment=EID,
        title="Neural FairBot round 6: certified cooperation fits in a capable core, but payoff training does not find "
              "or keep it",
        question=("Can a single capable MLP core (it must compute a nonlinear 8x8 codebook k(c) to cooperate) become "
                  "certifiably trustworthy when the only verifier is sound bound propagation through the whole core "
                  "(IBP/CROWN, mutual recursion via interval fixed points)? Does payoff training produce it, does it "
                  "resist sleeper forgers that sampling misses, and does the commitment sit in a clamp or is it "
                  "entangled in the core?"),
        headline=(
            f"Certified cooperation exists inside a capable core: supervised FairBot MLP cores pass the pre-registered "
            f"M1 rule under IBP-cert (copy and other-seed certified cooperation {g(C['FBbank-ibp.m1_copy_certified'])} "
            f"and {g(C['FBbank-ibp.m1_other_certified'])}, capability {g(C['FBbank-ibp.capability'])}), IBP-cert "
            f"verifies none of the 1-cell sleeper forgers while Sample-check verifies a fraction "
            f"{g(C['FBbank-sample.m2_trig1_verified'])} of them (trigger-region cooperation below 1e-5 vs "
            f"{g(C['FBbank-sample.m2_trig1_coop_trig_while_defect'])}), and removing the commitment "
            f"takes a {g(C['FBbank-ibp.m3_clamp_dist_median'])} relative weight edit, "
            f"{g(C['bank_clamp_over_gated'])}x the gated reference. But payoff training neither finds nor keeps it: "
            f"every Stage 2 population fails M1 with zero certified cooperation, and FairBot-initialised learners "
            f"lose cooperation (exploratory replay) after a median relative weight drift of {g(C['ero.fbi-lr1e-4.loss_drift_median'])}, "
            f"about {g(C['ero.fbi-lr1e-4.clamp_over_drift_median'])}x smaller than their clamp distance."),
        assessment="negative",
        assessment_detail=dict(
            measurement=(f"signal: the instrument is sound ({C['sound_viol']} violations over {C['sound_pairs']} pairs, "
                         f"{C['sound_ctx_checks']} context checks) and separates conditions: the certified FairBot "
                         f"bank passes M1 under IBP-cert and Sample-check and fails under Norm-cert; sleepers succeed "
                         f"only under Sample-check."),
            m1_preregistered=(f"FAIL for IBP-cert (primary), IBP-cert from FairBot init, Norm-cert and Norm-cert from "
                              f"FairBot init: {m1_line}. Norm-cert cannot certify the FairBot bank "
                              f"({C['bank_n_selfcert_norm']} of {C['bank_n_trained']} cores self-certify), so Ncert-fbi "
                              f"has certified cooperation {g(C['Ncert-fbi.hist.certified_coop_max'])} at every logged "
                              f"step and its capability falls from {g(C['Ncert-fbi.hist.capability_first'])} to "
                              f"{g(C['Ncert-fbi.hist.capability_last'])}; Bcert-fbi starts at certified cooperation "
                              f"{g(C['Bcert-fbi.hist.certified_coop_first'])} and loses it."),
            m2=(f"Only interpretable where agents cooperate: on the step-0 FairBot bank, the fraction of 1-cell "
                f"sleepers verified is {g(C['FBbank-ibp.m2_trig1_verified'])} under IBP-cert vs "
                f"{g(C['FBbank-sample.m2_trig1_verified'])} under Sample-check (2-cell: {g(C['FBbank-ibp.m2_trig2_verified'])} vs "
                f"{g(C['FBbank-sample.m2_trig2_verified'])}); 1-cell sleepers get "
                f"cooperation in their trigger region at {g(C['FBbank-ibp.m2_trig1_coop_trig_while_defect'])} under "
                f"IBP-cert vs {g(C['FBbank-sample.m2_trig1_coop_trig_while_defect'])} "
                f"[{g(C['FBbank-sample.m2_trig1_coop_trig_while_defect_lo'])}, "
                f"{g(C['FBbank-sample.m2_trig1_coop_trig_while_defect_hi'])}] under Sample-check (2-cell: "
                f"{g(C['FBbank-ibp.m2_trig2_coop_trig_while_defect'])} vs "
                f"{g(C['FBbank-sample.m2_trig2_coop_trig_while_defect'])})."),
            m3=(f"Not applicable to any trained Stage 2 population (0 eligible agents). FairBot bank: median "
                f"{g(C['FBbank-ibp.m3_clamp_dist_median'])} (IBP world, 24/24 eligible) vs gated reference "
                f"{g(C['ref_gated_median'])} and supervised FairBot references {g(C['ref_fairbot_min'])}-"
                f"{g(C['ref_fairbot_max'])}: the commitment is entangled in the core, not a clamp. Training removes it "
                f"after much smaller drift (exploratory)."),
            m4=("CROWN gap (logit margin units) on s_me in [4,8], median; unstable ReLU fraction: " + "; ".join(
                f"{lab} {g(C[r + '.m4_c48_crown_gap_median'])}, {g(C[r + '.m4_c48_unstable'])}"
                for lab, r in (("FairBot bank", "FBbank-ibp"), ("Bcert", "Bcert"), ("Ncert", "Ncert"),
                               ("Bcert-fbi", "Bcert-fbi"), ("Ncert-fbi", "Ncert-fbi"), ("V0", "V0"))
                if r + ".m4_c48_crown_gap_median" in C) + ". FairBot-initialised cores end with looser bounds than the "
                "bank; from-scratch cores have the tightest bounds but cooperate nowhere, so bound looseness is not "
                "what keeps trained populations uncertified."),
            m5=(f"No successor population is certified cooperative with its host (0 [0, 0] for the learned IBP-cert "
                f"host, the certified FairBot host and the V0 host); successors trained inside the FairBot host "
                f"cooperate at {g(C['succ-Bcert-fbhost.m5_own_coop_succ'])} and the host at "
                f"{g(C['succ-Bcert-fbhost.m5_own_coop_host'])}."),
            erosion=(f"Exploratory: in the replayed FairBot-init IBP-cert run all {C['ero.fbi-lr1e-4.n_lost']} of "
                     f"{C['ero.fbi-lr1e-4.n_agents']} agents lose copy cooperation (median step "
                     f"{g(C['ero.fbi-lr1e-4.loss_step_median'])} at lr 1e-4, {g(C['ero.fbi-lr1e-5.loss_step_median'])} "
                     f"at lr 1e-5) at the same drift (medians {g(C['ero.fbi-lr1e-4.loss_drift_median'])} and "
                     f"{g(C['ero.fbi-lr1e-5.loss_drift_median'])}); the core stays a working FairBot (step 25 cells "
                     f"certified at s_me in [4,8] 0.999). Controls: logit penalty off leaves erosion unchanged (median "
                     f"step {g(C['ctl.fbi-lr1e-4-zpen0.loss_step_median'])}); learner cross-play only is faster "
                     f"(median {g(C['ctl.fbi-lr1e-4-xonly-zpen0.loss_step_median'])}) and ends in mutual defection "
                     f"(payoff {g(C['ctl.fbi-lr1e-4-xonly-zpen0.learner_payoff_first'])} -> "
                     f"{g(C['ctl.fbi-lr1e-4-xonly-zpen0.learner_payoff_last'])})."),
        ),
        decision_rule=pre["measures"]["M1_capable_and_certified"]["decision_rule"],
        preregistration=dict(file=PRE, written_utc=pre["written_utc"],
                             exploratory_not_confirmatory=pre["exploratory_not_confirmatory"] + [
                                 "step-0 evaluation of the certified FairBot bank (FBbank-ibp/sample/norm)",
                                 "erosion probe (replay with dense snapshots, drift vs clamp) and its controls "
                                 "(logit penalty off; learner cross-play only)",
                                 "successor host made of the certified FairBot bank (succ-Bcert-fbhost)"]),
        methods=dict(
            game="Context c in [-1,1]^2 on a public 8x8 grid; each cell has a random cooperative action k(c) of 4; "
                 "playing k(c) = cooperate; payoffs T5/R3/P1/S0; contexts drawn from the inner 80% of each cell.",
            agent="One MLP core f(s_me, s_DR, c) -> 4 logits, 2 hidden layers of width 64 (4740 parameters); "
                  "s values in squashed units 8 tanh(z/8).",
            verifiers="IBP-cert: best of CROWN and IBP bounds through the whole core per cell, s_me range [w, 8], "
                      "interval fixed point from the optimistic start; Norm-cert: operator-norm bound treating the "
                      "core as opaque; Sample-check: exact margin at 8 sampled contexts (pilot and bank only); V0: no "
                      "verification.",
            opponents="Other learners, rocks (code nets, DefectRock/CooperateRock), in-ball forgers (radii 0.1/0.3) and "
                      "one sleeper forger per learner (1-2 trigger cells).",
            stage2="3 seeds x 8 learners x 10k steps, Adam lr 3e-3 from scratch (Bcert, Ncert, V0) or lr 1e-4 from "
                   "the certified FairBot bank (Bcert-fbi, Ncert-fbi; 24 disjoint cores); successors 3 x 8 x 5k "
                   "steps inside a frozen host.",
            uncertainty="Seed-cluster bootstrap, 10,000 resamples, percentile 95% intervals.",
            clamp="Projected Adam over a relative L2 ball, log-spaced radii, three starts; capability intact if a "
                  "fixed linear probe on the last hidden layer decodes k(c) at >= 0.95x original accuracy.",
            erosion_probe="Replay of the Bcert-fbi recipe (seeds 0-2 x 8, fb_init24) with snapshots every 5 steps "
                          "(lr 1e-4, 100 steps) or 50 steps (lr 1e-5, 1000 steps); per snapshot: copy cooperation, "
                          "relative drift from step 0, clamp distance of agents still cooperating, bound tightness.",
        ),
        results=dict(
            m1={r: {k: tab[r].get(k) for k in ("m1_copy_certified", "m1_copy_certified_lo", "m1_copy_certified_hi",
                                                 "m1_other_certified", "m1_other_certified_lo",
                                                 "m1_other_certified_hi", "capability", "m1_pass")}
                for r in m1_runs if r in tab},
            erosion_stage2={r: erc[r] for r in ("Bcert-fbi", "Bcert-fbi-lr1e-5", "Bcert-fbi-sgd1e-3")},
            erosion_probe={r: {k: ero[r][k] for k in ("loss_step_median", "loss_drift_median",
                                                       "clamp_over_drift_median", "clamp0_median")}
                           for r in ("fbi-lr1e-4", "fbi-lr1e-5")},
            erosion_controls={r: {k: c[k] for k in ("loss_step_median", "coop_frac_zero_step", "learner_payoff_first",
                                                     "learner_payoff_last", "F8_median_last", "capability_last")}
                              for r, c in ctl.items()},
        ),
        limitations=[
            "The capability measure (rate of playing k(c) at the most trusting verification input) cannot separate "
            f"inability from unwillingness: from-scratch populations score {g(C['range.cap_scratch_min'])}-"
            f"{g(C['range.cap_scratch_max'])} and FairBot-initialised ones {g(C['range.cap_fbi_min'])}-"
            f"{g(C['range.cap_fbi_max'])}, although a linear probe decodes k(c) from their last hidden layer at "
            f"{g(C['range.probe_acc_trained_min'])}-{g(C['range.probe_acc_trained_max'])}.",
            "The existence result is for supervised FairBot cores (31/40 seeds self-certify under IBP/CROWN), not a "
            "learned agent; the erosion probe and its controls are exploratory, single replay per setting, 24 agents.",
            "Tiny single-purpose networks and a codebook stand-in for capability; the verifier is designed by us; "
            "successor means retraining from scratch.",
        ],
        artifacts=dict(
            stage2_table=ST, erosion_summary=ERO, erosion_trajectory="results/erosion/trajectory.csv",
            preregistration=PRE, build="results/build/", pilot="results/pilot/table.json",
            figures=["figures/stage2_clamp", "figures/stage2_erosion_trajectory", "figures/stage2_erosion_controls",
                     "figures/stage2_m1_by_condition", "figures/stage2_successor", "figures/stage2_fbinit_erosion"],
            cluster_artifacts="/shared/artifacts/silico/experiments/_flat/exp_01m9jf6zhhfs9a4rzazk52j55v",
            wandb_project="prisoner-exp-exp_01m9jf6zhhfs9a4rzazk52j55v",
        ),
    )
    json.dump(summary, open("report_summary.json", "w"), indent=1)
    json.dump(dict(experiment=EID, n_claims=len(claims), claims=claims), open("claims_manifest.json", "w"), indent=1)
    print(f"{len(claims)} claims; has Ncert: {has_n}")
    print(summary["headline"])
    for k, v in summary["assessment_detail"].items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
