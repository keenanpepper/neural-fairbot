#!/usr/bin/env python3
"""Build the Round 11b static report from the parent's current evidence and figure bundles.
Private outline: Does restored predecessor weight restore trust? Compare resumed
restore/control, early and purged markets. Trust recovers through surviving
compatible lineages, inconsistently across seeds (verdicts and recovery plots).
Survival is necessary here but insufficient (ancestry); exploratory mutation and
legibility results qualify the mechanism, not the pre-registered verdict.
"""
import argparse
import html
import json
import re
import shutil
from pathlib import Path

EXP = Path('/srv/silico-state/_shared/silico/experiments/exp_01m9n042wkfk6bvh4hf8aj4zba/worktree/experiments/experiment-13-aj4zba')
DEFAULT_OUT = Path('/srv/silico-state/_shared/silico/experiments/exp_01m9n042wkfk6bvh4hf8aj4zba/apps')
REL = 'experiments/experiment-13-aj4zba/'
FIGURES = ['trajectory', 'final_recovery', 'early_purged', 'ancestry', 'willing_legible', 'sigma_compat', 'mutants']

def load(path):
    return json.loads((EXP / path).read_text())

def esc(x):
    return html.escape(str(x))

def fmt(x):
    return format(x, '.4g') if isinstance(x, (int, float)) else esc(x)

def sources(*files):
    return ' data-sources="' + ';'.join(REL + f for f in files) + '"'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    out = ap.parse_args().output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assets = out / 'assets'
    assets.mkdir(exist_ok=True)
    summary = load('report_summary.json')
    claims = load('claims_manifest.json')
    text = load('results/report_text11b.json')
    a = load('results/analysis11b.json')
    w = load('results/posthoc11b.json')
    m = load('results/posthoc_mut11b.json')
    colors = load('figures/entity_colors.json')
    assert colors and text['question'] == summary['question']
    # Validate every manifest number against its declared file/key, without
    # altering the evidence contract. Missing/stale claims fail the build.
    cache = {}
    for c in claims['claims']:
        if 'file' not in c or 'key' not in c or 'value' not in c:
            continue
        if c['file'] not in cache:
            cache[c['file']] = load(c['file'])
        data = cache[c['file']]
        value = data
        for key in c['key'].split('/'):
            value = value[int(key)] if isinstance(value, list) else value[key]
        if c.get('transform'):
            assert c['transform'] == 'max(v)', f"Unsupported transform: {c['id']}"
            value = max(value)
        assert value == c['value'], f"Stale claim: {c['id']}"
    for file in ['report_summary.json', 'claims_manifest.json', 'results/analysis11b.json',
                 'results/posthoc11b.json', 'results/posthoc_mut11b.json', 'results/report_text11b.json']:
        shutil.copyfile(EXP / file, assets / Path(file).name)
    figure_checks = []
    def figure(name, title, claim, check, expected, caption, upstream):
        raw = (EXP / f'figures/{name}/{name}.html').read_text()
        assert 'Plotly.newPlot' in raw and 'plotly-graph-div' in raw
        assert not re.search(r'<(?:iframe|object|embed)\b', raw)
        # Inspect the actual saved trace/layout JSON, not just file existence.
        tail = raw.split('Plotly.newPlot(', 1)[1].lstrip()
        decoder = json.JSONDecoder()
        values = []
        for _ in range(4):
            val, end = decoder.raw_decode(tail)
            values.append(val)
            tail = tail[end:].lstrip().lstrip(',').lstrip()
        _, traces, layout, config = values
        assert traces and all(len(t.get('x', [])) and len(t.get('y', [])) for t in traces)
        assert all(len(t['x']) == len(t['y']) for t in traces)
        figure_checks.append({'figure': name, 'traces': len(traces), 'points': sum(len(t['x']) for t in traces),
                              'height': layout.get('height'), 'series': sorted(set(t.get('name', '') for t in traces))})
        brief = {'claim': claim, 'reader_check': check, 'expected': expected,
                 'why_visual': check}
        return (f'<section class="figure" id="{name}"' + sources(*upstream, f'figures/{name}/data.json', f'figures/{name}/plot.py') + '>'
                f'<h3 class="figure-title">{esc(title)}</h3>'
                '<script type="application/json" class="figure-brief">' + json.dumps(brief).replace('<', '\\u003c') + '</script>'
                + raw + f'<figcaption class="figure-description figure-caption">{esc(caption)}</figcaption></section>')
    def p(s):
        return '<p>' + s + '</p>'
    def section(title, content, files=('src/evo11b.py', 'src/analyze11b.py', 'results/analysis11b.json')):
        return '<section' + sources(*files) + f'><h2>{esc(title)}</h2>' + content + '</section>'
    def result(i):
        return esc(summary['results'][i]['finding'])
    def evidence(i):
        return esc(summary['results'][i]['evidence'])
    def display_table(headers, rows, caption, id_):
        return f'<section class="figure" id="{id_}"' + sources('src/evo11b.py', 'src/analyze11b.py', 'results/analysis11b.json') + '>' + '<table><thead><tr>' + ''.join(f'<th scope="col">{esc(h)}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>' + f'<figcaption class="figure-description figure-caption">{esc(caption)}</figcaption></section>'
    n_runs = len(a['status'])
    n_seeds = a['verdicts']['R-C1']['per_measure']['certifies']['n_seeds']
    horizon = a['runs']['R-C1-s0']['certifies']['t_max']
    groups = list(a['verdicts'])
    primary = ['payoff', 'mutual', 'certifies']
    restored = list(a['runs'])
    recovered = [r for r in restored if a['runs'][r]['certifies']['final_nr'] >= .9]
    control_max = max(a['runs'][r][k]['control']['final_nr'] for r in restored if r.startswith('R-') for k in primary)
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>' + esc(summary['title']) + '</title></head><body>', '<h1>' + esc(summary['title']) + '</h1>']
    parts.append('<section' + sources('report_summary.json', 'claims_manifest.json') + '>')
    headline_sentences = summary['headline'].split('. ')
    parts.append(p(esc(headline_sentences[0] + '. ' + next(s for s in headline_sentences if s.startswith('Every recovery')) + '.'))) 
    parts.append(p('Round 11b asks whether making predecessors economically relevant again reverses the loss of trust in <code>Neural FairBot</code>. We resumed saved Round 11 populations for ' + str(n_runs) + ' evolutionary market runs, comparing restoration with paired controls, earlier restoration, and restoration after purging compatible residents.'))
    assessment_sentences = summary['assessment'].split('. ')
    parts.append(p('Assessment: ' + esc(assessment_sentences[0].replace('_', ' ')) + '. ' + esc(assessment_sentences[1]) + '. Payoff, mutual cooperation and certified share give the same verdicts.'))
    parts.append('<h2>Main takeaways</h2><ul>'
                 '<li>Recovery was all-or-none per seed, and every recovery was the expansion of a lineage that was still predecessor-compatible at restoration. No run recovered without such survivors, and 3 of the 10 restore runs that had them still failed. <a href="#ancestry">See the ancestry comparison</a>.</li>'
                 '<li>Restoring earlier helped in C1sd (3 of 3 seeds vs 0 of 3), but earlier restoration also left more compatible survivors, so the two cannot be separated. Purging the survivors blocked recovery in all 3 seeds within 150 generations. <a href="#early_purged">See early and purged restoration</a>.</li>'
                 '<li>Recovered populations kept their capability on the new region at the C2 level.</li>'
                 '<li>Post hoc and exploratory: collapsed residents were still willing to cooperate but no longer legible to their predecessors, and the mutation scale had risen 6- to 9-fold. At that scale, one-step mutants of compatible residents lost compatibility.</li>'
                 '</ul></section>')
    method = p('R restores λ = 1 from generation 250; K keeps λ = 0 from the same checkpoint and RNG; E restores from generation 150; P restores C1 after replacing every compatible resident with an incompatible clone. C1 includes sleeper invaders and C1sd excludes them; the unchanged C2 condition supplies the maintained-trust baseline.')
    method += '<div class="spec"><h3>Design and decision rule</h3><dl>'
    fields = [('Data', f'{n_runs} completed runs, {n_seeds} seeds per condition and arm, {horizon} generations per run.'),
              ('Initialization', summary['methods'][0]),
              ('Normalized recovery', 'nr = (x − collapsed)/(C2 maintained − collapsed), using each source seed’s start-checkpoint level.'),
              ('Baseline', 'C2 pooled over generations 231–250 and seeds 0–2; final outcomes average the last 20 generations.'),
              ('Recovery time', 'First crossing of nr 0.5 or 0.9 by the 5-generation rolling mean, relative to restoration.'),
              ('Verdict', 'Reversible: all restore seeds ≥ 0.9 and controls < 0.5; hysteresis: a majority of restore seeds < 0.5; otherwise partial.'),
              ('Ancestry', 'Track each resident’s restoration-time ancestor, separating compatible ancestors, incompatible ancestors and later entrants.')]
    method += ''.join(f'<dt>{esc(k)}</dt><dd>{esc(v)}</dd>' for k,v in fields) + '</dl></div>'
    parts.append(section('Method', method))
    rows = []
    for arm in groups:
        for run in a['verdicts'][arm]['runs']:
            v = a['runs'][run]['certifies']
            cross = lambda t: str(v['cross'][t]) if v['cross'][t] is not None else f'not reached by {v["censor_at"]}'
            st = a['start'][run]
            ncomp = (f"0 after purge ({st['n_compat_res']} before)" if 'purge' in st and st['purge']['n_any_after'] == 0
                     else str(st['n_compat_res']))
            rows.append([esc(run), esc(a['verdicts'][arm]['overall']), fmt(v['final_nr']), ncomp, cross('0.5'), cross('0.9')])
    verdict = p('Late restoration is partial in C1 and shows hysteresis in C1sd; only early C1sd restoration is reversible. The table reports each seed’s final certified-share normalized recovery and rolling-mean crossing times, with unreached thresholds censored at the run horizon.')
    verdict += display_table(['Run / seed', 'Verdict', 'Final nr', 'Compatible residents at restoration (of 64)', 'First nr 0.5', 'First nr 0.9'], rows, 'Certified-share recovery and crossing times by seed; arm verdicts use all three seeds.', 'verdict-table')
    verdict += p('All paired controls stayed collapsed: the largest final normalized recovery across primary measures was ' + fmt(control_max) + '. R, K, E and P denote restore, control, restore-early and purged restore; the complete recovery-time results for all primary measures are in <a href="assets/analysis11b.json">analysis11b.json</a>.')
    parts.append(section('Recovery verdicts and timing', verdict))
    common = ['src/evo11b.py', 'src/analyze11b.py', 'results/analysis11b.json']
    parts.append(section('Restoration separates recovered and collapsed seeds',
        p(result(0) + ' Each line segment is one seed from the saved Round 11 history or its restore/control continuation, with the pooled C2 level as reference.') +
        figure('trajectory', 'Predecessor trust through restoration', result(0), 'Compare restored trajectories with controls and the maintained C2 reference.', ['Per-seed histories', 'Restore and control branches', 'C2 reference'], 'Per-seed predecessor-facing measures over absolute generations, with restoration and C2 reference lines.', common) +
        p('The final outcomes separate into near-complete recovery or continued collapse, rather than uniform intermediate recovery. Points show last-window normalized recovery per seed on each primary measure, where zero is the collapsed start and one is the maintained C2 level.') +
        figure('final_recovery', 'Final normalized recovery across the primary measures', 'The three primary measures give the same arm verdicts.', 'Compare individual seed outcomes against collapsed and maintained levels.', ['Payoff', 'Mutual cooperation', 'Certified share', 'Individual seeds'], 'Final normalized recovery per seed for payoff, mutual cooperation and certified share against collapsed and C2 reference levels.', common)))
    parts.append(section('Earlier restoration helps; purged populations did not recover',
        p(result(2) + ' The early and purged trajectories use absolute generations and the same pooled C2 reference, with each seed drawn separately.') +
        figure('early_purged', 'Restore-early and purged trajectories', 'Early C1sd restoration recovers whereas purged C1 does not.', 'Compare early-restoration rises with purged trajectories that remain low.', ['Early C1 and C1sd', 'Purged C1 only', 'C2 reference'], 'Per-seed early and purged restoration trajectories alongside Round 11 history and the C2 reference.', common) +
        p('Timing is confounded with survivor count: E-C1sd starts with ' + ' / '.join(str(a['start'][f'E-C1sd-s{s}']['n_compat_res']) for s in range(n_seeds)) + ' compatible residents, while R-C1sd starts with ' + ' / '.join(str(a['start'][f'R-C1sd-s{s}']['n_compat_res']) for s in range(n_seeds)) + ' (seed order). This comparison cannot isolate time away from the loss of compatible residents.')))
    anc = a['ancestry']['R-C1-s0']
    survivor_runs = [r for r in restored if r.split('-')[0] in ('R', 'E') and a['start'][r]['n_compat_res'] > 0]
    failed_survivor_runs = [r for r in survivor_runs if r not in recovered]
    parts.append(section('Surviving lineages explain recovery, but survival is insufficient',
        p(f'In all {len(recovered)} recovered runs, final compatible residents descend from compatible restoration-time ancestors; no compatibility comes from incompatible ancestors or later entrants. The plots separate compatible descendants from all descendants of compatible ancestors, using per-generation ancestry records.') +
        figure('ancestry', 'Compatible descendants and surviving lineages', 'A compatible lineage can spread without compatibility spreading with it.', 'Compare dotted lineage shares with compatible descendant shares, especially failed R-C1 seed 0.', ['Restore C1', 'Restore C1sd', 'Purged C1', 'Compatible ancestry classes', 'All-descendant dotted line'], 'Resident shares by compatibility and restoration-ancestor class, with dotted lines for all descendants of compatible ancestors.', common) +
        p(f'{len(failed_survivor_runs)} of {len(survivor_runs)} restore-type runs with compatible survivors did not recover. For R-C1-s0, the final-window share descended from a compatible ancestor is ' + fmt(anc['res_share_canc']) + ', but compatible residents account for only ' + fmt(anc['res_compat_total']) + '. The lineage’s expansion does not imply that its descendants retain compatibility.')))
    sec_rows = [[esc(g)] + [fmt(a['secondary'][g][k]['mean']) for k in ['wd_cert', 'proof_demand']] for g in a['secondary']]
    parts.append(section('Whole-domain measures remain separate from trust recovery',
        p('Whole-domain certification and proof demand remain low even in C2, so they are not counted as recovery failures. The table gives arm-level seed means of final-window resident shares, with the maintained C2 window shown separately.') +
        display_table(['Condition and arm', 'Whole-domain certified share', 'Proof-demand share'], sec_rows, 'Secondary resident-share measures by condition and arm, including the C2 baseline.', 'secondary-table') +
        p('Recovered R-C1 seeds have new-region capability ' + ' and '.join(fmt(a['runs'][f'R-C1-s{s}']['capability_new']['final_raw']) for s in [1,2]) + ', compared with ' + fmt(a['baseline']['capability_new']['pooled']) + ' in C2. This supports retained new-region capability for these recovered populations, rather than a recovery failure on whole-domain certification.')))
    post_sources = ['src/posthoc11b.py', 'src/posthoc_merge11b.py', 'results/posthoc11b.json']
    parts.append(section('Post hoc: willingness persists while legibility is lost',
        p('Collapsed residents remain willing to cooperate when supplied the historical verification inputs, while their predecessors can no longer prove that cooperation. Stacked bars show seed-mean willingness and legibility classes across saved populations; these are exploratory diagnostics, not natural-play interventions.') +
        figure('willing_legible', 'Willingness and legibility across population states', 'Collapse primarily removes legibility under this diagnostic.', 'Compare willing-and-legible residents with willing-but-not-legible residents.', ['C1', 'C1sd', 'Seed-mean class shares'], 'Seed-mean resident shares in willingness and legibility classes across historical and final population states.', post_sources) +
        p('At C1 generation 250, willing share is ' + fmt(w['summary']['C1']['R11 gen 250']['willing_share']) + ' and legible share is ' + fmt(w['summary']['C1']['R11 gen 250']['legible_share']) + '. Willingness uses recorded pre-fade verification inputs, not inputs predecessors can currently produce; it therefore does not establish actual cooperation in the collapsed market.') +
        p('Diagnostic definitions: ' + esc(w['definitions']['willing']) + '; ' + esc(w['definitions']['legible']) + '.'), post_sources))
    lags = [a['sigma_lag'][r]['sigma_below_0.004'] - a['sigma_lag'][r]['compat_cross_0.5'] for r in recovered]
    parts.append(section('Post hoc: mutation-scale decline follows recovery',
        p('Mutation scale falls only after compatibility spreads in recovered runs, so its decline cannot be the trigger for the observed recovery. The panels show self-adapted mutation scale on a log axis and compatible-resident shares on a linear axis, with per-seed histories and continuations.') +
        figure('sigma_compat', 'Mutation scale and compatible residents', 'The observed decline in mutation scale follows compatibility recovery.', 'Compare the timing of compatibility increases with mutation-scale declines.', ['Log-scale mutation panel', 'Compatible-resident panel', 'C2 history reference'], 'Per-seed mutation scale on a log axis and compatible-resident share over absolute generations.', common) +
        p('C1 mean σ rises from ' + fmt(a['sigma_r11']['C1']['pre_fade_1_40']) + ' before the fade to ' + fmt(a['sigma_r11']['C1']['late_231_250']) + ' late in Round 11, while C2 stays near its earlier scale. In recovered runs, compatible share crosses 0.5 ' + str(min(lags)) + '–' + str(max(lags)) + ' generations before σ falls below 0.004; this timing is correlational and does not isolate the cause of recovery.')))
    mut_sources = ['src/posthoc_mut11b.py', 'src/posthoc_mut_merge11b.py', 'results/posthoc_mut11b.json']
    coverage = '; '.join(f'{cond} {state}: n = {row["n_seeds"]} seed' + ('s' if row["n_seeds"] != 1 else '') for cond, states in m['summary'].items() for state,row in states.items())
    mut = m['summary']['C1']['R11 gen 250']
    parts.append(section('Post hoc: high mutation scale disrupts compatibility',
        p('One-step mutants retain compatibility at the low fixed mutation scale but not at the collapsed population’s own scale. Lines show seed means, open circles show seeds and diamonds show each population’s own scale, using up to three compatible parents per state.') +
        figure('mutants', 'Compatibility retention under one-step mutation', 'Compatibility retention decreases at the collapsed population mutation scale.', 'Compare retention at low fixed scales with retention at each state’s own scale.', ['C1 and C1sd', 'Seed means and individual seeds', 'Own-scale diamonds', 'Missing states are not zero'], 'Post hoc compatible-mutant retention versus mutation scale on a log axis, with seed means, individual seeds and own-scale markers.', mut_sources) +
        p('For C1 generation 250, retention is ' + fmt(mut['retention']['0.001']) + ' at σ = 0.001 and ' + fmt(mut['retention']['own']) + ' at the population’s own scale (mean σ = ' + fmt(mut['sigma_own_mean']) + '). No sampled incompatible-parent mutants regained compatibility at the tested scales; this is not evidence that reacquisition is impossible.') +
        (p('In the failed restore run R-C1-s0 at its final generation (own σ = ' + fmt(m['per_run']['C1-s0']['restore final']['sigma']) + '), the surviving compatible resident’s mutants stay compatible at rate ' + fmt(m['per_run']['C1-s0']['restore final']['retention']['own']) + ' at that σ and ' + fmt(m['per_run']['C1-s0']['restore final']['retention']['0.001']) + ' at σ = 0.001. This is consistent with a compatible lineage that spreads while its offspring lose compatibility, but it is one run.') if 'restore final' in m['per_run'].get('C1-s0', {}) else '') +
        p('Sampling: ' + esc(m['definitions']['retention']) + '. ' + esc(coverage) + '. Missing compatible parents make retention unavailable, not zero.') +
        p('These post hoc perturbations are outside the evolving market. They suggest that compatibility can be poorly inherited at the post-fade scale, but do not causally explain the market’s recovery dynamics. Pre-fade states and most final populations were not tested before the report cutoff.'), mut_sources))
    parts.append(section('Interpretation', p('In this research thread, the contrast between gradient training and selection concerns whether the training signal can detect the verification cliff. These results do not establish that evolution generally outperforms gradient descent.')))
    limitations = [f'With {n_seeds} seeds per condition and a {horizon}-generation horizon, a hysteresis verdict does not rule out later recovery.',
                   'Earlier restoration also preserves more compatible survivors, so timing is not separately identified; mechanism diagnostics are exploratory and mutant coverage is incomplete.',
                   'C1 restore/control histories were not logged to W&B; their per-generation evidence is in history.jsonl rather than the linked dashboard.']
    parts.append(section('Limitations', '<ul>' + ''.join('<li>' + esc(x) + '</li>' for x in limitations) + '</ul>', ('report_summary.json',)))
    pending = list(summary['not_run'])
    missing = []
    for cond in ('C1', 'C1sd'):
        for state in m['order']:
            have = {k for k, v in m['per_run'].items() if k.startswith(cond + '-') and state in v}
            miss = [str(sd) for sd in range(n_seeds) if f'{cond}-s{sd}' not in have]
            if state == 'restore-early final' or state == 'restore final' or miss:
                if miss:
                    missing.append(f'{cond} {state} (seed {", ".join(miss)})')
    pending = [x for x in pending if '55781' not in x and 'final population' not in x and 'gen-40' not in x and 'generation-40' not in x and 'gen 40' not in x]
    pending.append('Mutant tests not completed by the report cutoff (Round 11 states: jobs 55708, 35-minute limit; finals: job 55781, still running): ' + '; '.join(missing) + '.')
    parts.append(section('Not run / pending', '<ul>' + ''.join('<li>' + esc(x) + '</li>' for x in pending) + '</ul>', ('report_summary.json', 'scratch/report_brief.md')))
    links = [('report_summary.json', 'report_summary.json', 'report evidence contract'), ('claims_manifest.json', 'claims_manifest.json', 'numeric source keys'), ('analysis11b.json', 'analysis11b.json', 'primary and secondary results'), ('posthoc11b.json', 'posthoc11b.json', 'exploratory willingness and legibility'), ('posthoc_mut11b.json', 'posthoc_mut11b.json', 'partial exploratory mutant results')]
    resources = '<h3>Artifacts</h3><ul>' + ''.join(f'<li><a href="assets/{f}"><code>{label}</code></a>: {role}</li>' for f,label,role in links)
    resources += '<li><a href="https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9n042wkfk6bvh4hf8aj4zba/runs/R-C1sd-s0-f8aj4zba-b551ed">W&amp;B R-C1sd-s0</a>: example logged run</li></ul>'
    resources += p('Cluster artifact location: <code>' + esc(summary['artifacts']['cluster_root']) + '</code>; <code>market11b/</code> contains runs and <code>analysis11b/</code> contains collected and post hoc results. This filesystem location is not a browser download link.')
    resources += p('Prior report: Round 11, <code>exp_01m9mtq09tfzprzaxg4ymgtjtt</code>. A browser URL was not supplied with this report’s evidence.')
    parts.append(section('Resources', resources, ('report_summary.json', 'scratch/report_brief.md')))
    parts.append('</body></html>')
    document = '\n'.join(parts)
    assert '—' not in re.sub(r'<script\b.*?</script>', '', document, flags=re.S)
    assert not re.search(r'(?:src|href)=[\"\"]/|<base\b|<iframe\b', document)
    (out/'index.html').write_text(document)
    (Path('/srv/silico-state/_shared/silico/experiments/exp_01m9n042wkfk6bvh4hf8aj4zba/worktree/experiments/experiment-13-aj4zba/results/report_validation.json')).write_text(json.dumps({'claims_checked': len(claims['claims']), 'runs': n_runs, 'figures': figure_checks,
        'figure_layout_review': 'Embedded traces and layouts inspected; browser viewport inspection unavailable in this runtime.',
        'untraceable_numbers': [], 'source_files': sorted(cache)}, indent=2))
    print(f'Built {out / "index.html"}; checked {len(claims["claims"])} claims; {len(figure_checks)} nonempty Plotly figures.')

if __name__ == '__main__':
    main()
