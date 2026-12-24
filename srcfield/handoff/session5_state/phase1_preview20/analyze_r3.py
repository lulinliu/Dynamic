#!/usr/bin/env python3
"""phase1_preview20/analyze_r3.py -- session 5 (2026-12-20, the user's 10:33 instructions). Post-processing of ONE analyze_r2 output folder
(units.csv: the held-out predictions are taken as they are; nothing is refitted). r1 / r2 pooled numbers (including AUC < 0.5 and negative R^2)
are kept untouched and copied next to the grouped ones.
  grouped     per held-out PAIR and per RUN: AUC of every probe (base / A / B / C) for the binary targets (n, positives), R^2 and MSE for the
              continuous residual (baseline = that group's own mean; can be negative)
  seed flips  discrimination across seeds is estimated ONLY on bodies whose final-film outcome actually differs between seeds:
              evaluable body = >= 2 seeds with a determinable film outcome; flip body = both outcomes among them. Concordance = share of
              (departed seed, not-departed seed) pairs of the same body ranked correctly by the score (ties 1/2). Scores: each probe's
              held-out film_departed prediction (per capture) and the draft RGB statistic draft_S (early / mid / late; a draft with a
              whole-frame change is excluded). Reported pooled, per run and per pair, with counts (flip bodies / evaluable bodies, pairs) and
              95% bootstrap intervals over pairs AND over runs (few groups: both shown; neither is a population claim).
              exec_fail flips exactly when film_departed flips (truth does not depend on the seed): the same pairs, no separate estimate.
  identity    for labels that do not change across seeds (truth_moved, plan_wrong, resid) A and C see the same set of (features, label) pairs
              when seeds are swapped: A == C is an identity there and is NOT evidence about the trajectory (stated in the output).
  plan        the pre-set threshold (0.25 token) is kept; with every unit over it, plan correctness is UNKNOWN; the continuous residual
              |true displacement - plan displacement| at offset 68 is summarised per run / role (tokens).
Outputs (new folder): summary.json, per_group.csv, flips.csv (one row per flip body x capture), p1_r3_<tag>.zip.
Modes: selftest | run --r2 <analyze_r2 folder> --out <new folder> --tag <name>."""
import os, sys, json, csv, zipfile, argparse, traceback
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))); HERE = DW + '/srcfield/handoff/session5_state/phase1_preview20'
sys.path.insert(0, HERE)
import analyze as A1
VERSION = 'phase1_preview20/analyze_r3'
PROBES = ('base', 'A_correct_readback', 'B_wrong_object', 'C_other_noise')
BIN_T = ('truth_moved', 'plan_wrong', 'film_departed', 'exec_fail')
NBOOT = 2000


def tobool(s): return None if s in ('', 'None', None) else s == 'True'


def tofloat(s): return None if s in ('', 'None', None) else float(s)


def load_units(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ('truth_moved', 'plan_departs', 'plan_wrong', 'film_global', 'film_departed', 'exec_fail', 'missed', 'false_motion', 'draft_global'): r[k] = tobool(r.get(k))
        for k in ('film_S', 'draft_S', 'resid_x', 'resid_y', 'sigma'): r[k] = tofloat(r.get(k))
        r['seed'] = int(r['seed']); r['body'] = int(r['body'])
        r['probe'] = {k[6:]: json.loads(v) for k, v in r.items() if k.startswith('probe|') and v not in ('', None)}
    return rows


def concordance(items):
    """items: [(body_key, score, outcome bool)] -> dict(pairs, good, concordance, bodies)"""
    by = {}
    for b, s, y in items:
        if s is None or y is None: continue
        by.setdefault(b, []).append((s, y))
    tot = good = 0.0; nb = 0
    for b, v in by.items():
        P_ = [s for s, y in v if y]; N_ = [s for s, y in v if not y]
        if not P_ or not N_: continue
        nb += 1
        for a in P_:
            for c in N_: tot += 1; good += 1.0 if a > c else 0.5 if a == c else 0.0
    return dict(bodies=nb, pairs=int(tot), good=good, concordance=(good / tot) if tot else None)


def boot(groups_of_items, nboot=NBOOT, seed=0):
    """groups_of_items: {group: [items]} -> 95% percentile interval of the pooled concordance over resampled groups"""
    G = sorted(groups_of_items); rng = np.random.default_rng(seed); vals = []
    if len(G) < 2: return None
    for _ in range(nboot):
        it = [('%d#%s' % (k, x[0]), x[1], x[2]) for k, g in enumerate(rng.choice(G, len(G), replace=True)) for x in groups_of_items[g]]   # a group drawn twice counts as two groups
        c = concordance(it)['concordance']
        if c is not None: vals.append(c)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 20 else None


def selftest():
    ok = []

    def case(n, g, info=''):
        ok.append((n, bool(g))); print('CASE %s %s %s' % (n, 'ok' if g else 'FAIL', info), flush=True)
    c = concordance([('a', 0.9, True), ('a', 0.1, False), ('b', 0.2, True), ('b', 0.8, False), ('c', 0.5, True), ('c', 0.6, True)])
    case('concordance_only_flip_bodies', c['bodies'] == 2 and c['pairs'] == 2 and c['concordance'] == 0.5, str(c))
    case('concordance_ties_half', concordance([('a', 1, True), ('a', 1, False)])['concordance'] == 0.5)
    ci = boot({'g1': [('a', 1, True), ('a', 0, False)], 'g2': [('b', 0, True), ('b', 1, False)]}, 400)
    case('bootstrap_over_groups_spans', ci is not None and ci[0] == 0.0 and ci[1] == 1.0, str(ci))
    case('bootstrap_single_group_none', boot({'g1': [('a', 1, True), ('a', 0, False)]}, 100) is None)
    case('parsing', tobool('True') is True and tobool('') is None and tofloat('None') is None and tofloat('1.5') == 1.5)
    bad = [n for n, g in ok if not g]
    print('P1ANA3_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed %s' % bad), flush=True); return not bad


def run(r2dir, out, tag):
    U = load_units(os.path.join(r2dir, 'units.csv')); S2 = json.load(open(os.path.join(r2dir, 'summary.json')))
    arms = sorted({u['arm'] for u in U}); caps = [c for c in A1.CAPS if c in {u['capture'] for u in U}]
    grouped, rows_g, flips_rows, flip = [], [], [], {}
    for arm in arms:
        for c in caps:
            V = [u for u in U if u['arm'] == arm and u['capture'] == c and u['pair']]
            for gkind in ('pair', 'run'):
                for g in sorted({u[gkind] for u in V}):
                    W = [u for u in V if u[gkind] == g]
                    for t in BIN_T:
                        for p in PROBES:
                            sc = [(u['probe'].get('%s|%s' % (t, p)), u[t]) for u in W]; sc = [(s, y) for s, y in sc if s is not None and y is not None]
                            a = A1.auc([s for s, _ in sc], [y for _, y in sc]) if sc else None
                            rows_g.append(dict(arm=arm, capture=c, sigma=W[0]['sigma'], group_kind=gkind, group=g, target=t, probe=p, n=len(sc), positives=sum(y for _, y in sc), denominator=len(W),
                                               metric='auc', value=None if a is None else round(a, 4)))
                    for p in PROBES:
                        pr = [(u['probe'].get('resid|%s' % p), (u['resid_x'], u['resid_y'])) for u in W]; pr = [(np.array(a), np.array(b)) for a, b in pr if a is not None]
                        if len(pr) >= 2:
                            P_ = np.stack([a for a, _ in pr]); Y = np.stack([b for _, b in pr]); sst = float(((Y - Y.mean(0)) ** 2).sum()); mse = float(((P_ - Y) ** 2).sum(-1).mean())
                            r2 = (1 - float(((P_ - Y) ** 2).sum()) / sst) if sst > 0 else None
                        else: mse = r2 = None
                        rows_g.append(dict(arm=arm, capture=c, sigma=W[0]['sigma'], group_kind=gkind, group=g, target='resid', probe=p, n=len(pr), positives=None, denominator=len(W), metric='r2',
                                           value=None if r2 is None else round(r2, 4)))
                        rows_g.append(dict(arm=arm, capture=c, sigma=W[0]['sigma'], group_kind=gkind, group=g, target='resid', probe=p, n=len(pr), positives=None, denominator=len(W), metric='mse',
                                           value=None if mse is None else round(mse, 4)))
            # seed flips: evaluable / flip bodies on the final-film outcome
            byb = {}
            for u in V: byb.setdefault((u['run'], u['body']), []).append(u)
            evaluable = {b: v for b, v in byb.items() if sum(x['film_departed'] is not None for x in v) >= 2}
            flipb = {b: v for b, v in evaluable.items() if len({x['film_departed'] for x in v if x['film_departed'] is not None}) == 2}
            scores = {p: (lambda u, p=p: u['probe'].get('film_departed|%s' % p)) for p in PROBES}
            if c in ('early', 'mid', 'late'): scores['draft_S'] = lambda u: None if u['draft_global'] else u['draft_S']
            res = {}
            for sname, fn in scores.items():
                items = [('%s|%d' % b, fn(x), x['film_departed']) for b, v in flipb.items() for x in v]
                pooled = concordance(items); by_pair, by_run = {}, {}
                for b, v in flipb.items():
                    pr_ = v[0]['pair']; rn = b[0]
                    for x in v: by_pair.setdefault(pr_, []).append(('%s|%d' % b, fn(x), x['film_departed'])); by_run.setdefault(rn, []).append(('%s|%d' % b, fn(x), x['film_departed']))
                res[sname] = dict(pooled=pooled, ci95_over_pairs=boot(by_pair), ci95_over_runs=boot(by_run, seed=1),
                                  per_run={r: dict(concordance(it), evaluable_bodies=sum(1 for b in evaluable if b[0] == r), flip_bodies=sum(1 for b in flipb if b[0] == r)) for r, it in sorted(by_run.items())},
                                  per_pair={g: concordance(it) for g, it in sorted(by_pair.items())})
            runs_all = sorted({u['run'] for u in V})
            flip['%s|%s' % (arm, c)] = dict(sigma=V[0]['sigma'] if V else None, evaluable_bodies=len(evaluable), flip_bodies=len(flipb), bodies_total=len(byb),
                                            per_run_counts={r: dict(bodies=sum(1 for b in byb if b[0] == r), evaluable=sum(1 for b in evaluable if b[0] == r), flips=sum(1 for b in flipb if b[0] == r)) for r in runs_all},
                                            scores=res, note='exec_fail flips exactly when film_departed flips (truth is seed-invariant): same pairs, no separate estimate')
            for b, v in flipb.items():
                for x in sorted(v, key=lambda x: x['seed']):
                    flips_rows.append(dict(arm=arm, capture=c, sigma=x['sigma'], run=b[0], pair=x['pair'], role=x['role'], body=b[1], body_id=x['body_id'], cls=x['cls'], seed=x['seed'], film_departed=x['film_departed'],
                                           film_S=x['film_S'], draft_S=x['draft_S'] if c in ('early', 'mid', 'late') else None, **{'p_%s' % p: x['probe'].get('film_departed|%s' % p) for p in PROBES}))
    # continuous residual (plan correctness unknown)
    resid = {}
    for arm in arms:
        V = [u for u in U if u['arm'] == arm and u['capture'] == caps[0] and u['seed'] == min(x['seed'] for x in U if x['arm'] == arm)]
        for gk, f in (('all', lambda u: True), ('collision_runs', lambda u: u['role'] == 'collision'), ('near_miss_runs', lambda u: u['role'] == 'near_miss'), ('truth_moved', lambda u: u['truth_moved']), ('truth_still', lambda u: not u['truth_moved'])):
            m = np.array([np.hypot(u['resid_x'], u['resid_y']) for u in V if f(u)])
            resid['%s|%s' % (arm, gk)] = dict(n=int(len(m)), mean=None if not len(m) else round(float(m.mean()), 4), median=None if not len(m) else round(float(np.median(m)), 4), p90=None if not len(m) else round(float(np.percentile(m, 90)), 4))
        for r in sorted({u['run'] for u in V}):
            m = np.array([np.hypot(u['resid_x'], u['resid_y']) for u in V if u['run'] == r]); resid['%s|run|%s' % (arm, r)] = dict(n=int(len(m)), mean=round(float(m.mean()), 4), median=round(float(np.median(m)), 4))
    plan_n = sum(1 for u in U if u['capture'] == caps[0]); plan_dep = sum(1 for u in U if u['capture'] == caps[0] and u['plan_departs'])
    summ = dict(version=VERSION, tag=tag, source=dict(folder=os.path.basename(r2dir), units_sha256=A1.sha256_file(os.path.join(r2dir, 'units.csv')), summary_sha256=A1.sha256_file(os.path.join(r2dir, 'summary.json')), r2_version=S2.get('version')),
                kept_pooled_r2=S2.get('results'), seed_flips=flip, residual_tokens=resid,
                plan=dict(threshold_token=0.25, units=plan_n, plan_departs=plan_dep, correctness='UNKNOWN: every unit is over the pre-set threshold (the ridge plan has a mean drift); the threshold is not changed; see residual_tokens'),
                identity_note='truth_moved, plan_wrong and resid do not change across seeds; swapping seeds gives A and C the same set of (features, label) pairs, so A == C there is an identity and NOT evidence about the trajectory',
                grouped_note='per_group.csv: AUC / R^2 / MSE inside each held-out pair and each run from the r2 held-out predictions (pooled r2 values, including AUC < 0.5 and negative R^2, are kept in kept_pooled_r2)',
                self_sha256=A1.sha256_file(os.path.abspath(__file__)), job=os.environ.get('SLURM_JOB_ID'))
    os.makedirs(out)
    with open(os.path.join(out, 'summary.json'), 'w') as f: json.dump(summ, f, indent=1, sort_keys=True)
    for nm, rows in (('per_group.csv', rows_g), ('flips.csv', flips_rows)):
        with open(os.path.join(out, nm), 'w', newline='') as f:
            if rows: w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    zp = os.path.join(out, 'p1_r3_%s.zip' % tag)
    with zipfile.ZipFile(zp + '.tmp', 'w', compression=zipfile.ZIP_STORED) as z:
        for nm in ('summary.json', 'per_group.csv', 'flips.csv'): z.write(os.path.join(out, nm), 'p1_r3_%s/%s' % (tag, nm))
    os.replace(zp + '.tmp', zp)
    brief = {k: dict(evaluable=v['evaluable_bodies'], flips=v['flip_bodies'], **{s: (None if r['pooled']['concordance'] is None else round(r['pooled']['concordance'], 3)) for s, r in v['scores'].items()}) for k, v in flip.items()}
    print('P1ANA3_DONE OK groups %d flip rows %d | %s' % (len(rows_g), len(flips_rows), json.dumps(brief)), flush=True); return summ


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'run')); ap.add_argument('--r2'); ap.add_argument('--out'); ap.add_argument('--tag', default='r3'); a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(A1.OUT_ROOT)) or os.path.lexists(a.out): print('P1ANA3_REFUSED out must be a new folder under %s' % A1.OUT_ROOT); return 7
        run(a.r2, a.out, a.tag); return 0
    except Exception as e:
        traceback.print_exc(); print('P1ANA3_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
