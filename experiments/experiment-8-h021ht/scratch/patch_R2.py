"""Update Part R text/claims after job 54775 completed (all R settings now 3+ seeds)."""
import json
p = 'results/report_text.json'
d = json.load(open(p))
A = 'results/analysis/analysis8.json'
CERT = "not k.startswith('R-test')"
d['assessment'] = [x.replace(
    "Part R is descriptive. Selection under certification kept the certified share above 0.5 in every certification setting and kept sleepers out (share 0). The edge is fixed mutation size 3e-3 (0.5086). Sampled testing never kept certified cooperation.",
    "Part R is descriptive. Selection under certification kept the mean certified share above 0.5 in every certification setting and kept sleepers out (share 0). The edge is fixed mutation size 3e-3 (0.5102, interval reaching 0.4906); four times the invader rate gives 0.5820. Sampled testing never kept certified cooperation (at most 0.002604).") for x in d['assessment']]
d['results']['R'] = [
    "Round-7 default (5 seeds): certified share 0.7334 [0.7261, 0.7414]; cross-seed certified mutual cooperation 0.9654; sleepers 0.",
    "Every setting that selects under certification kept mean certified share above 0.5 (3 seeds each). The lowest was fixed mutation size 3e-3 (0.5102 [0.4906, 0.5266]) and the highest fixed mutation size 5e-4 (0.8688). Invader rate x4: 0.5820; population 64: 0.6635; population 256: 0.7372; elite fraction 0.25: 0.7026; elite fraction 0.75: 0.8190; no invaders: 0.7451; recipe variants (width 48, width 96, depth 3, other training hyperparameters) 0.7021 to 0.7247.",
    "Sampled testing never kept certified cooperation: certified share 0 with 8 tests, 16 tests and shifted tests, and 0.002604 with 4 tests. Under shifted testing every survivor was a sleeper (1.0); with 4 tests sleepers were 0.1669 of survivors.",
    "Sleeper share among survivors was 0 in every certification setting.",
    "Cross-seed certified mutual cooperation varied more than within-run certification: 0.6992 for population 256 up to 0.9756 for elite fraction 0.75 (default 0.9654).",
]
d['not_run'] = []
for r in d['decision_rules']:
    if r['part'] == 'R':
        r['evidence'] = "mean certified share >= 0.5 in every certification setting (lowest 0.5102 at mutation size 3e-3); sampled-testing settings <= 0.002604"
def c(i, text, key, value, transform=None):
    e = {"id": i, "text": text, "file": A, "key": key, "value": value}
    if transform:
        e["transform"] = transform
    return e
new = [
    c("R.cert_min", "lowest certification-setting certified share", "part_RP",
      0.5102, f"min(c['certified_share']['mean'] for k,c in v.items() if c['certified_share'] and {CERT})"),
    c("R.sig3e-3", "mutation 3e-3", "part_RP/R-sig3e-3/certified_share/mean", 0.5102),
    c("R.sig3e-3.lo", "mutation 3e-3 lower", "part_RP/R-sig3e-3/certified_share/lo", 0.4906),
    c("R.sig3e-3.hi", "mutation 3e-3 upper", "part_RP/R-sig3e-3/certified_share/hi", 0.5266),
    c("R.sig5e-4", "mutation 5e-4", "part_RP/R-sig5e-4/certified_share/mean", 0.8688),
    c("R.cert_max_R", "highest R-setting certified share", "part_RP",
      0.8688, "max(c['certified_share']['mean'] for k,c in v.items() if c['certified_share'] and k.startswith('R-'))"),
    c("R.inv4x", "invader rate x4", "part_RP/R-inv4x/certified_share/mean", 0.5820),
    c("R.N256", "population 256", "part_RP/R-N256/certified_share/mean", 0.7372),
    c("R.el0.75", "elite 0.75", "part_RP/R-el0.75/certified_share/mean", 0.8190),
    c("R.test.max", "sampled testing certified share", "part_RP",
      0.002604, "max(c['certified_share']['mean'] for k,c in v.items() if c['certified_share'] and k.startswith('R-test'))"),
    c("R.test-n4.sleepers", "4-test sleepers", "part_RP/R-test-n4/sleeper_share_survivors/mean", 0.1669),
    c("R.N256.xseed", "population 256 cross-seed", "part_RP/R-N256/eval/xseed_offdiag/mean", 0.6992),
    c("R.el0.75.xseed", "elite 0.75 cross-seed", "part_RP/R-el0.75/eval/xseed_offdiag/mean", 0.9756),
    c("R.xseed_min_cert", "lowest cross-seed among certification settings", "part_RP",
      0.6992, f"min(c['eval']['xseed_offdiag']['mean'] for k,c in v.items() if c.get('eval') and {CERT})"),
    c("R.xseed_max_R", "highest cross-seed among R settings", "part_RP",
      0.9756, f"max(c['eval']['xseed_offdiag']['mean'] for k,c in v.items() if c.get('eval') and k.startswith('R-') and {CERT})"),
    c("R.n_min_cert", "seeds per certification setting (min)", "part_RP",
      3, f"min(c['certified_share']['n'] for k,c in v.items() if c['certified_share'])"),
]
ids = {e['id'] for e in new}
d['claims'] = [e for e in d['claims'] if e['id'] not in ids] + new
json.dump(d, open(p, 'w'), indent=1)
print(len(d['claims']))
