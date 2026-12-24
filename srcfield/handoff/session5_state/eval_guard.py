#!/usr/bin/env python3
"""eval_guard.py -- session 1, 2026-12-12: keep post-hoc evaluations away from the test clips.
Why: job 1508227 (eval_g1_train.py) was submitted with --splits train,val and still computed two ablation rows on the test split, because the
ablation loop had its own hard-coded list. A flag is not a guarantee; this module checks the ACTUAL clip indices.
  parse_splits(s)             only 'train' and 'val' are legal; anything else (also 'test', '') -> SplitError
  check(name, clips, forbid)  the indices that are about to be evaluated must not meet the test list; non-empty intersection -> SplitError
  tripwire(fn, forbid)        wraps the per-clip entry of a model (e.g. G.mem): a test index raises BEFORE any forward
  no_test_keys(res)           a result dict must not carry a key that names the test split
Self-test (no model, no data; pure python):  python3 eval_guard.py   -> EVAL_GUARD_SELFTEST_OK"""
import sys
ALLOWED = ('train', 'val')


class SplitError(RuntimeError): pass


def parse_splits(s):
    sp = [x.strip() for x in str(s).split(',') if x.strip()]
    if not sp: raise SplitError('no split given')
    bad = [x for x in sp if x not in ALLOWED]
    if bad: raise SplitError('split(s) %s not allowed here: only %s' % (bad, list(ALLOWED)))
    if len(set(sp)) != len(sp): raise SplitError('a split is named twice: %s' % sp)
    return sp


def check(name, clips, forbid):
    forbid = set(int(c) for c in forbid); cl = [int(c) for c in clips]
    if not forbid: raise SplitError('the test list is empty: the check would be vacuous')
    if not cl: raise SplitError('%s: no clip selected' % name)
    hit = sorted(set(cl) & forbid)
    if hit: raise SplitError('%s: %d of %d selected clips are TEST clips: %s' % (name, len(hit), len(cl), hit[:12]))
    return len(cl)


def tripwire(fn, forbid, seen=None):
    forbid = set(int(c) for c in forbid)

    def wrapped(ci, *a, **k):
        if int(ci) in forbid: raise SplitError('tripwire: clip %d is a TEST clip; no forward is run' % int(ci))
        if seen is not None: seen.add(int(ci))
        return fn(ci, *a, **k)
    return wrapped


def no_test_keys(res, path=''):
    if isinstance(res, dict):
        for k, v in res.items():
            if 'test' in str(k).lower(): raise SplitError('result key names the test split: %s%s' % (path, k))
            no_test_keys(v, path + str(k) + '.')
    return True


def selftest():
    forbid = [3, 9, 11]; n = 0

    def must_fail(what, f):
        nonlocal n
        try: f()
        except SplitError as e: n += 1; print('EVAL_GUARD negative control ok: %s -> %s' % (what, str(e)[:110])); return
        raise AssertionError('negative control did NOT fail: ' + what)
    assert parse_splits('train,val') == ['train', 'val'] and parse_splits('val') == ['val']
    for s in ('train,val,test', 'test', '', 'train,train', 'val,test_posthoc', 'all'): must_fail('splits %r' % s, lambda s=s: parse_splits(s))
    assert check('train', [0, 1, 2], forbid) == 3
    must_fail('one test index among the training clips', lambda: check('train', [0, 1, 9], forbid))
    must_fail('the whole test list', lambda: check('val', forbid, forbid))
    must_fail('empty test list (vacuous)', lambda: check('train', [0, 1], []))
    must_fail('empty selection', lambda: check('train', [], forbid))
    calls = []; seen = set(); w = tripwire(lambda ci: calls.append(ci) or ci * 2, forbid, seen)
    assert w(4) == 8 and calls == [4] and seen == {4}
    must_fail('tripwire on a test index', lambda: w(11)); assert calls == [4], 'the wrapped function ran on a test clip'
    assert no_test_keys(dict(train=dict(rounds=[1]), val=dict(x=1), ablate=dict(zero_h=dict(val=[1]))))
    must_fail('result with a test_posthoc key', lambda: no_test_keys(dict(val=1, ablate=dict(zero_h=dict(test_posthoc=[1])))))
    print('EVAL_GUARD_SELFTEST_OK %d negative controls failed as they must' % n)


if __name__ == '__main__': selftest()
