#!/usr/bin/env python3
"""phase2_locked20/p2_train_r2.py -- session 1 (2026-12-20): r2 of the corrector TRAINING split only (p2_train.py imported unchanged; it is in the call
chain of the running snapshot jobs 1713345-7 and is not edited). Why: session 5's Phase-1 run list (phase1_preview20/RUNLIST_v1.csv, sha256 pinned
below; 7 same-scene collision / near-miss pairs = 14 runs, all M141 TRAIN runs) is the film set of Phase 2. r1's hash hold-out would have fitted the
correctors on most of them. r2: hold = exactly those 14 pair runs (corrector-unseen; still M141-seen, so exploration only), fit = the other 50 train
runs; validation groups 'hold' (the 14) and 'dev' (the 8 old dev runs). Everything else (snapshots, correctors, loss, steps) is p2_train.train.
Modes: selftest (p2_train's self-test with its own split + the r2 split checks; last line P2TRAINR2_SELFTEST_OK <n> checks) | train."""
import os, sys, csv, hashlib
HERE = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))) + '/srcfield/handoff/phase2_locked20'
if HERE not in sys.path: sys.path.insert(0, HERE)
import p2_train as PT
SELF_R2 = 'srcfield/handoff/phase2_locked20/p2_train_r2.py'
RUNLIST = PT.DW + '/srcfield/handoff/session5_state/phase1_preview20/RUNLIST_v1.csv'
RUNLIST_SHA = '42c8de39c0145e71c96173f36717d8ddf067a9e597d82d128ee5e1964df75518'


def pair_runs(path=RUNLIST, sha=RUNLIST_SHA):
    if PT.sha256_file(path) != sha: raise RuntimeError('RUNLIST_v1.csv is not the pinned file')
    rows = list(csv.DictReader(open(path))); pr = [r['run'] for r in rows if r['role'] in ('collision', 'near_miss')]
    if len(pr) != 14 or len(set(pr)) != 14 or any(r['label'] != 'train' for r in rows if r['role'] in ('collision', 'near_miss')): raise RuntimeError('run list: expected 14 distinct train pair runs')
    return sorted(pr)


def split_r2(train_runs, n_hold=None):
    hold = pair_runs(); miss = [r for r in hold if r not in train_runs]
    if miss: raise RuntimeError('pair runs not among the train runs: %s' % miss)
    return [r for r in train_runs if r not in hold], hold


def selftest():
    ok = [('p2_train_selftest', PT.selftest())]
    tr = ['r%02d' % i for i in range(60)] + ['p%02d' % i for i in range(14)]
    orig = pair_runs
    try:
        globals()['pair_runs'] = lambda *a, **k: sorted('p%02d' % i for i in range(14)); fit, hold = split_r2(tr)
        ok.append(('r2_split_holds_exactly_the_pairs', len(hold) == 14 and len(fit) == 60 and not set(fit) & set(hold)))
        try: split_r2(tr[:-1]); ok.append(('r2_split_refuses_missing_pair', False))
        except RuntimeError: ok.append(('r2_split_refuses_missing_pair', True))
    finally: globals()['pair_runs'] = orig
    for n, g in ok[1:]: print('%s %s' % ('ok' if g else 'FAIL', n), flush=True)
    bad = [n for n, g in ok if not g]
    print('P2TRAINR2_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['selftest']: return 0 if selftest() else 3
    if argv[:1] != ['train']: print('P2_REFUSED r2 supports selftest | train'); return 7
    PT.split_train = split_r2; PT.VERSION = 'phase2_locked20_train_r2'
    PT.EXTRA.clear(); PT.EXTRA.update({'__main__': SELF_R2, 'p2_train': PT.SELF, 'film': 'srcfield/handoff/session5_state/clean_film_v2/film.py',
                                       'p2_core': 'srcfield/handoff/phase2_locked20/p2_core.py', 'backloss_check': 'srcfield/handoff/backloss_check_v1/backloss_check.py'})
    print('P2_R2 hold = %s | r2 sha256 %s runlist %s' % (pair_runs(), PT.sha256_file(os.path.join(PT.DW, SELF_R2)), RUNLIST_SHA[:16]), flush=True)
    return PT.main(argv)


if __name__ == '__main__': sys.exit(main())
