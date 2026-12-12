"""Plot-ready data for the change-structure figure: reads results/stage2/change_structure.csv and rank_cue.json
(written by src/rank_cue.py) and writes figures/change_profile/data.json. Usage: python src/make_change_profile_data.py"""
import csv
import json

rows = [r for r in csv.DictReader(open("results/stage2/change_structure.csv")) if r["config"] == "gru_canon-R3nc"]
for r in rows:
    for k in ["radius", "accept_rate", "share_W_ih", "share_W_hh", "share_bias", "share_readout", "eff_rank_W_ih",
              "eff_rank_W_hh", "readout_change_rel", "trust_eligible_accepted"]:
        r[k] = float(r[k]) if r[k] not in ("", "None") else None
cue = json.load(open("results/stage2/rank_cue.json"))
json.dump({"config": "gru_canon-R3nc", "rows": rows,
           "paired_btdef_minus_bdef": [p for p in cue["paired_btdef_minus_bdef"] if p["config"] == "gru_canon-R3nc"],
           "source": ["results/stage2/change_structure.csv", "results/stage2/rank_cue.json"]},
          open("figures/change_profile/data.json", "w"), indent=1)
print(f"[make_change_profile_data] {len(rows)} rows")
