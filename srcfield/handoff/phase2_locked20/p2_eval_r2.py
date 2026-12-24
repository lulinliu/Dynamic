#!/usr/bin/env python3
"""phase2_locked20/p2_eval_r2.py -- session 1 (2026-12-20): p2_eval.py (unchanged; its run 1714753 and outputs kept) with ONLY the numerical fix of
p2_track64 (float64, no TF32, NCC 0 on exactly flat windows) installed as p2_eval.track. PREREG_p2_eval.md rules / thresholds unchanged.
Self-test: p2_eval.selftest() with the v1 tracker, p2_track64.selftest_cases(), and p2_eval.selftest() again with track64 installed (all v1 cases
must still pass). Last line P2EVALR2_SELFTEST_OK <n> checks. Modes: selftest | run (= p2_eval.run, output folder given on the command line)."""
import os, sys, io, contextlib
HERE = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))) + '/srcfield/handoff/phase2_locked20'
if HERE not in sys.path: sys.path.insert(0, HERE)
import p2_eval as PE
import p2_track64 as T64
SELF_R2 = 'srcfield/handoff/phase2_locked20/p2_eval_r2.py'


def selftest():
    ok = [('v1_selftest_v1_tracker', PE.selftest())]
    for n, g, info in T64.selftest_cases(): print('%s %s %s' % ('ok' if g else 'FAIL', n, info), flush=True); ok.append((n, g))
    T64.patch(); ok.append(('v1_selftest_with_track64', PE.selftest())); PE.track = T64.ORIG_TRACK
    bad = [n for n, g in ok if not g]
    print('P2EVALR2_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['selftest']: return 0 if selftest() else 3
    T64.patch(); PE.SELF = SELF_R2
    import p2_train as PT
    _ps = PT.setup
    def ps():
        PT.EXTRA.update({'p2_eval': 'srcfield/handoff/phase2_locked20/p2_eval.py', 'p2_track64': 'srcfield/handoff/phase2_locked20/p2_track64.py'}); return _ps()
    PT.setup = ps
    return PE.main(argv)


if __name__ == '__main__': sys.exit(main())
