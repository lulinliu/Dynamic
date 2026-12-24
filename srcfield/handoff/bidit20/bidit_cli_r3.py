#!/usr/bin/env python3
"""bidit20/bidit_cli_r3.py -- session 1 (2026-12-20): r3 of the formal entry. Job 1722228 stopped before any training step: train_short.load_ckpt
binds the M141 checkpoint to schedule_sha256 (computed with TS.schedule), and bidit_cli_r2.install() had already replaced TS.schedule by the +256
offset version, so the binding failed ('schedule_sha256 differ'). r3 = r2 (imported unchanged) with ONE change: the ORIGINAL schedule is in place
while the model / checkpoint is loaded and bound; the +256 offset schedule (the same r2 wrapper) is installed right after setup, so the training
loop uses schedule index = step + 256 (no replay of M141's 200 steps; r2's no-replay check still runs). Modes: selftest | train | sample."""
import os, sys
HERE = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))) + '/srcfield/handoff/bidit20'
if HERE not in sys.path: sys.path.insert(0, HERE)
import bidit_run as BR
import bidit_cli as C
import bidit_cli_r2 as C2
SELF_R3 = 'srcfield/handoff/bidit20/bidit_cli_r3.py'


def install(check_whitelist=True):
    import film as FM
    TS = FM.TS
    C2.install(check_whitelist)                                                                   # clip_state patch, audit extras, whitelist setup, offset schedule
    C.SELF = SELF_R3
    _imp = TS.import_audit
    TS.import_audit = lambda extra=None: _imp(dict(extra or {}, bidit_cli_r2='srcfield/handoff/bidit20/bidit_cli_r2.py'))
    off = TS.schedule
    if getattr(off, 'bidit_offset', None): TS.schedule = off.orig                                 # original schedule during setup / load_ckpt binding
    setup_wl = BR.setup
    def setup_r3():
        r = setup_wl(); TS.schedule = off                                                          # offset schedule for the training loop only
        print('BC3_SCHEDULE offset schedule installed after setup (load_ckpt bound with the original schedule)', flush=True); return r
    BR.setup = setup_r3


def selftest():
    import film as FM
    TS = FM.TS; ok = [('r2_selftest', C2.selftest())]
    orig_sched, orig_setup = TS.schedule, BR.setup; seen = {}
    def fake_setup(): seen['at_setup'] = TS.schedule; return ('FM', TS, type('rd', (), dict(train_runs=C2.whitelist(), identity=[]))(), None, None, dict(seed=0, nref=4, p_none=0.1), None, None, None, dict(ckpt_sha='x'))
    BR.setup = fake_setup
    try:
        install(check_whitelist=True); BR.setup(); after = TS.schedule
        ok.append(('original_schedule_during_setup', seen['at_setup'] is orig_sched))
        ok.append(('offset_schedule_after_setup', getattr(after, 'bidit_offset', None) == C2.SCHED_OFFSET and after(dict(seed=0, nref=4, p_none=0.1), C2.whitelist(), 0)['step'] == C2.SCHED_OFFSET))
    finally:
        TS.schedule, BR.setup = orig_sched, orig_setup
    for n, g in ok[1:]: print('%s %s' % ('ok' if g else 'FAIL', n), flush=True)
    bad = [n for n, g in ok if not g]
    print('BIDITCLIR3_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['selftest']: return 0 if selftest() else 3
    install(); rc = C.main(argv)
    if C2.patched_clip_state.zero_body: print('BC2_ZERO_BODY_CLIPS %d %s' % (len(C2.patched_clip_state.zero_body), sorted(set(C2.patched_clip_state.zero_body))), flush=True)
    return rc


if __name__ == '__main__': sys.exit(main())
