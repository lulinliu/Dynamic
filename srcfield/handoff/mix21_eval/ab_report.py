#!/usr/bin/env python3
"""ab_report.py -- session 4, mix21_eval (EVALUATION ONLY): one table + paired decomposition of the old 45.69 vs the new ~22, from products only
(per-view records; no video, mask or test file is read). Standard library + numpy (h3probe env, -I).
Measurements (per view, sid 1..198; score and four parts in [0, 1]):
  old ruler records    runs/lpd-piq/<run>/rec.*.jsonl (historical M23-C) and a_oldruler.py's oldruler_<name>.jsonl: fields score, score_<part>
  official per view    a_trunc.py's per_view_F<F>.csv: '<run>:final', '<run>:<metric>_score'
Each --m NAME=KIND:PATH[:RUN] (KIND = oldrec | oldruler | official; PATH = file or run dir; RUN = column prefix for official).
Each --step A>B:label = a paired difference B - A on the 198 views: mean x100, 95 % percentile bootstrap over the 66 scenarios (10,000, seed
20261220), views / scenarios higher / lower / equal, four parts, leave-one-category-out range, the 5 scenarios with the largest |contribution|
(scenario sum of differences / 198). Steps are reported as given (one path through the factors; with interactions the order matters).
-> OUT/report.json, OUT/table.md"""
import os, sys, csv, json, glob, argparse, collections
import numpy as np
PARTS = ('spatial', 'weighted_spatial', 'spatiotemporal', 'mse')
OFF = dict(spatial='spatial_iou_v1', weighted_spatial='weighted_spatial_iou_v1', spatiotemporal='spatiotemporal_iou_v1', mse='v1_mse')
SEED, NB = 20261220, 10000


def load(kind, path, run=None):
    out = {}
    if kind in ('oldrec', 'oldruler'):
        files = sorted(glob.glob(os.path.join(path, 'rec.s*of*.jsonl'))) if os.path.isdir(path) else [path]
        for f in files:
            for l in open(f):
                o = json.loads(l)
                if o['sid'] in out: raise SystemExit('duplicate sid %d in %s' % (o['sid'], path))
                out[o['sid']] = dict(final=float(o['score']), **{p: float(o['score_' + p]) for p in PARTS})
    elif kind == 'official':
        for r in csv.DictReader(open(path, newline='')):
            out[int(r['sid'])] = dict(final=float(r['%s:final' % run]), **{p: float(r['%s:%s_score' % (run, OFF[p])]) for p in PARTS})
    else: raise SystemExit('kind %s' % kind)
    if sorted(out) != list(range(1, 199)): raise SystemExit('%s: %d views, not sids 1..198' % (path, len(out)))
    return out


def keys_from(per_view_csv):
    K = {}
    for r in csv.DictReader(open(per_view_csv, newline='')): K[int(r['sid'])] = dict(scenario=r['scenario'], view=r['view'], cat=r['cat'])
    if sorted(K) != list(range(1, 199)) or len({k['scenario'] for k in K.values()}) != 66: raise SystemExit('keys')
    return K


def boot(vals_by_scen):
    names = sorted(vals_by_scen); rng = np.random.default_rng(SEED); bs = np.empty(NB)
    for b in range(NB):
        pick = rng.integers(0, len(names), len(names)); bs[b] = np.mean(np.concatenate([vals_by_scen[names[j]] for j in pick]))
    bs.sort(); return [float(bs[int(0.025 * NB)]), float(bs[int(0.975 * NB) - 1])]


def step(A, B, K):
    d = {s: B[s]['final'] - A[s]['final'] for s in K}; bys = collections.defaultdict(list); byc = collections.defaultdict(list)
    for s in sorted(K): bys[K[s]['scenario']].append(d[s]); byc[K[s]['cat']].append(s)
    sm = {k: float(np.mean(v)) for k, v in bys.items()}; mean = float(np.mean(list(d.values())))
    loco = {c: 100 * float(np.mean([d[s] for s in K if K[s]['cat'] != c])) for c in sorted(byc)}
    contrib = sorted(((k, 100 * float(np.sum(v)) / len(K)) for k, v in bys.items()), key=lambda x: -abs(x[1]))
    ci = boot({k: np.array(v) for k, v in bys.items()})
    return dict(n_views=len(d), n_scenarios=len(bys), diff_x100=100 * mean, ci95_x100=[100 * x for x in ci], interval_excludes_0=bool(ci[0] > 0 or ci[1] < 0),
                views_higher=sum(v > 0 for v in d.values()), views_lower=sum(v < 0 for v in d.values()), views_equal=sum(v == 0 for v in d.values()),
                scenarios_higher=sum(v > 0 for v in sm.values()), scenarios_lower=sum(v < 0 for v in sm.values()), scenarios_equal=sum(v == 0 for v in sm.values()),
                parts_diff_x100={p: 100 * float(np.mean([B[s][p] - A[s][p] for s in K])) for p in PARTS},
                leave_one_category_out_x100=dict(min=min(loco.values()), max=max(loco.values()), by_left_out=loco), top5_scenario_contrib_x100=contrib[:5])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--keys', required=True, help='a per_view_F*.csv of a_trunc.py (sid, scenario, view, cat)')
    ap.add_argument('--m', action='append', required=True); ap.add_argument('--desc', action='append', default=[], help='NAME=text')
    ap.add_argument('--step', action='append', default=[], help='A>B:label'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=False); K = keys_from(a.keys); M = {}; src = {}
    for x in a.m:
        name, rest = x.split('=', 1); parts = rest.split(':'); M[name] = load(parts[0], parts[1], parts[2] if len(parts) > 2 else None); src[name] = rest
    D = dict(x.split('=', 1) for x in a.desc)
    R = dict(version='mix21_eval ab_report v1', measurements={}, steps=[])
    for n, v in M.items():
        R['measurements'][n] = dict(source=src[n], desc=D.get(n, ''), score_x100=100 * float(np.mean([v[s]['final'] for s in K])), parts_x100={p: 100 * float(np.mean([v[s][p] for s in K])) for p in PARTS},
                                    by_category_x100={c: 100 * float(np.mean([v[s]['final'] for s in K if K[s]['cat'] == c])) for c in sorted({k['cat'] for k in K.values()})})
    for x in a.step:
        ab, label = x.split(':', 1); A, B = ab.split('>'); R['steps'].append(dict(label=label, a=A, b=B, **step(M[A], M[B], K)))
    json.dump(R, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    L = ['| measurement | description | score x100 | spatial | weighted spatial | spatiotemporal | mse |', '|---|---|---|---|---|---|---|']
    for n, v in R['measurements'].items(): L.append('| %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f |' % (n, v['desc'], v['score_x100'], *[v['parts_x100'][p] for p in PARTS]))
    L += ['', '| step (B - A) | A | B | diff x100 | 95 % interval (66 scenarios) | views +/-/= | scenarios +/-/= | leave-one-category-out | parts (sp / wsp / st / mse) |', '|---|---|---|---|---|---|---|---|---|']
    for s in R['steps']:
        L.append('| %s | %s | %s | %+.2f | [%+.2f, %+.2f] | %d / %d / %d | %d / %d / %d | %+.2f .. %+.2f | %s |' % (s['label'], s['a'], s['b'], s['diff_x100'], s['ci95_x100'][0], s['ci95_x100'][1], s['views_higher'], s['views_lower'], s['views_equal'],
                 s['scenarios_higher'], s['scenarios_lower'], s['scenarios_equal'], s['leave_one_category_out_x100']['min'], s['leave_one_category_out_x100']['max'], ' / '.join('%+.2f' % s['parts_diff_x100'][p] for p in PARTS)))
    open(os.path.join(a.out, 'table.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); return 0


if __name__ == '__main__': sys.exit(main())
