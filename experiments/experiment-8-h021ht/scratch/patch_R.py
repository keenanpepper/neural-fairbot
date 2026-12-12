import json
p = 'results/report_text.json'
d = json.load(open(p))
A = 'results/analysis/analysis8.json'
CERT = "not k.startswith('R-test')"
d['results']['R'] = [
    "Round-7 default (5 seeds): certified share 0.7334 [0.7261, 0.7414]; cross-seed certified mutual cooperation 0.9654; sleepers 0.",
    "Every setting that selects under certification kept certified share above 0.5. The lowest was fixed mutation size 3e-3 (0.5086) and the highest fixed mutation size 5e-4 (0.8578). Population 64: 0.6635; population 256: 0.7291; elite fraction 0.25: 0.7026; elite fraction 0.75: 0.8148; no invaders: 0.7451; recipe variants (width 48, width 96, depth 3, high-precision recipe) 0.7021 to 0.7247.",
    "Sampled testing never kept certified cooperation: certified share 0 with 8 tests, 16 tests and shifted tests. Under shifted testing every survivor was a sleeper (1.0).",
    "Sleeper share among survivors was 0 in every certification setting.",
    "Cross-seed certified mutual cooperation varied more than within-run certification: 0.4355 for population 256 (one seed pair) up to 0.9654 for the default.",
]
d['not_run'] = [
    "Part R settings in queued job 54775 had not run at report time: invader rate x4 (3 seeds), 4 sampled tests (3 seeds), and the third seed of mutation size 5e-4, mutation size 3e-3, population 256 and elite fraction 0.75 (these four settings show 2 seeds).",
]
def c(i, text, key, value, transform=None):
    e = {"id": i, "text": text, "file": A, "key": key, "value": value}
    if transform:
        e["transform"] = transform
    return e
new = [
    c("R.base.cert", "default certified share", "part_RP/R-base/certified_share/mean", 0.7334),
    c("R.base.lo", "default certified share lower", "part_RP/R-base/certified_share/lo", 0.7261),
    c("R.base.hi", "default certified share upper", "part_RP/R-base/certified_share/hi", 0.7414),
    c("R.base.n", "default seeds", "part_RP/R-base/certified_share/n", 5),
    c("R.base.xseed", "default cross-seed", "part_RP/R-base/eval/xseed_offdiag/mean", 0.9654),
    c("R.cert_min", "lowest certification-setting certified share", "part_RP",
      0.5086, f"min(c['certified_share']['mean'] for k,c in v.items() if c['certified_share'] and {CERT})"),
    c("R.sig3e-3", "mutation 3e-3", "part_RP/R-sig3e-3/certified_share/mean", 0.5086),
    c("R.sig5e-4", "mutation 5e-4", "part_RP/R-sig5e-4/certified_share/mean", 0.8578),
    c("R.cert_max_R", "highest R-setting certified share", "part_RP",
      0.8578, f"max(c['certified_share']['mean'] for k,c in v.items() if c['certified_share'] and k.startswith('R-'))"),
    c("R.N64", "population 64", "part_RP/R-N64/certified_share/mean", 0.6635),
    c("R.N256", "population 256", "part_RP/R-N256/certified_share/mean", 0.7291),
    c("R.el0.25", "elite 0.25", "part_RP/R-el0.25/certified_share/mean", 0.7026),
    c("R.el0.75", "elite 0.75", "part_RP/R-el0.75/certified_share/mean", 0.8148),
    c("R.noinv", "no invaders", "part_RP/R-noinv/certified_share/mean", 0.7451),
    c("R.S.min", "recipe variants min", "part_RP",
      0.7021, "min(v[k]['certified_share']['mean'] for k in ('S-w48','S-w96','S-d3','S-hp'))"),
    c("R.S.max", "recipe variants max", "part_RP",
      0.7247, "max(v[k]['certified_share']['mean'] for k in ('S-w48','S-w96','S-d3','S-hp'))"),
    c("R.test.max", "sampled testing certified share", "part_RP",
      0.0, "max(c['certified_share']['mean'] for k,c in v.items() if c['certified_share'] and k.startswith('R-test'))"),
    c("R.testshift.sleepers", "shifted testing sleepers", "part_RP/R-testshift8/sleeper_share_survivors/mean", 1.0),
    c("R.sleepers_cert_max", "sleepers under certification", "part_RP",
      0.0, f"max(c['sleeper_share_survivors']['mean'] for k,c in v.items() if c['sleeper_share_survivors'] and {CERT})"),
    c("R.N256.xseed", "population 256 cross-seed", "part_RP/R-N256/eval/xseed_offdiag/mean", 0.4355),
]
ids = {e['id'] for e in new}
d['claims'] = [e for e in d['claims'] if e['id'] not in ids] + new
json.dump(d, open(p, 'w'), indent=1)
print(len(d['claims']))
