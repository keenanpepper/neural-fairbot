import json
import os

A = os.environ["SILICO_EXPERIMENT_ARTIFACTS_DIR"] + "/smoke11b"
SRC = "/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt/market11"
src = {}
for ln in open(f"{SRC}/C1-s0/history.jsonl"):
    d = json.loads(ln)
    if 241 <= d["gen"] <= 245:
        src[d["gen"]] = d
mine = [json.loads(ln) for ln in open(f"{A}/S-ctrl240-C1-s0/history.jsonl")]
nd, nk, worst = 0, 0, []
for d in mine:
    s = src[d["gen"]]
    for k, v in s.items():
        if k.startswith("time/") or not isinstance(v, (int, float)):
            continue
        nk += 1
        w = d.get(k)
        if w is None or not ((v != v and w != w) or v == w):
            nd += 1
            worst.append((d["gen"], k, v, w))
print(f"ctrl240 vs R11 C1-s0 gens {sorted(src)}: {nk} numeric values compared, {nd} differ")
print(worst[:10])


def cfg(path):
    for ln in open(path):
        if ln.startswith("[config]"):
            return json.loads(ln.split(" ", 2)[2])


ov = {"lam_const", "gens", "out", "name", "pop_every", "wandb", "wandb_project", "wandb_register", "wandb_keys",
      "device", "resume_pop", "max_minutes", "purge", "purge_thr", "compat_thr", "arm", "src_name", "src_gen"}
for run, s in (("S-restore-C1-s0", "C1-s0"), ("S-restore-C1sd-s0", "C1sd-s0")):
    c, cs = cfg(f"{A}/{run}.log"), cfg(f"{SRC}/{s}.log")
    diff = {k: (cs.get(k), c.get(k)) for k in set(c) | set(cs) if k not in ov and cs.get(k) != c.get(k)}
    print(run, "vs", s, "non-override differences:", diff, "| sleeper_on", c["sleeper_on"], "dr_mode", c["dr_mode"],
          "fade", c["fade"], "lam_const", c["lam_const"])
h = [json.loads(ln) for ln in open(f"{A}/S-restore-C1-s0/history.jsonl")]
print("restore lambda per gen:", [(d["gen"], d["fade/lambda"], round(d["anchor/fit_mean"], 4)) for d in h])
st = json.load(open(f"{A}/S-purge-C1-s0/start.json"))
print("purge:", {k: st["purge"][k] for k in ("slots", "sources", "n_replaced", "n_replaced_res", "n_any_after")})
for r in ("S-restore-C1-s0", "S-restore-C1sd-s0"):
    st = json.load(open(f"{A}/{r}/start.json"))
    comp = [(i, c, st["resident"][i]) for i, c in enumerate(st["compat"]) if c > 0]
    print(r, "start compat>0 (idx, compat, resident):", comp, "resident compat mean", st["compat_res_mean"])
lin = [json.loads(ln) for ln in open(f"{A}/S-restore-C1-s0/lineage.jsonl")]
print("lineage gens", [x["gen"] for x in lin], "a0 sample", lin[-1]["a0"][:20],
      "compat>0 at", [(i, c, lin[-1]["a0"][i]) for i, c in enumerate(lin[-1]["compat"]) if c > 0])
