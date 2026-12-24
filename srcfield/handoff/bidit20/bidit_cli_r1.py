#!/usr/bin/env python3
"""bidit20/bidit_cli_r1.py -- session 1 (2026-12-20): r1 of bidit_cli.py's SELF-TEST ONLY. Job 1721683 stopped (rc 3) inside bidit_cli.selftest:
its helper mk(folder, arm, step, **over) was called with arm='uni' as a keyword AND positionally ('got multiple values for argument arm') in the
wrong-arm case; the first 9 CLI cases had passed. The guard / train / sample code of bidit_cli.py is imported UNCHANGED and the self-test drives its
real main(); every v1 case is kept (only the helper's parameter names differ). Modes: selftest | train | sample (delegated to bidit_cli.main)."""
import os, sys, torch
HERE = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))) + '/srcfield/handoff/bidit20'
if HERE not in sys.path: sys.path.insert(0, HERE)
import bidit as BD
import bidit_run_r1 as G
import bidit_cli as C
SELF_R1 = 'srcfield/handoff/bidit20/bidit_cli_r1.py'


def selftest():
    import tempfile, io, contextlib
    ok = []

    def case(name, good, info=''):
        ok.append((name, bool(good))); print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    root = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None); OUT = os.path.realpath(BD.OUT_ROOT)
    def mk(folder, a_, step_, **over):                                                            # r1: parameters renamed (v1 took 'arm' twice)
        os.makedirs(folder, exist_ok=True); d = dict(arm=a_, step=step_, base_ckpt_sha256=C.BASE_SHA, L_MID=BD.L_MID, branch={}, lora={}, opt={}); d.update(over)
        torch.save(d, os.path.join(folder, 'arm_%s_step%d.pt' % (a_, step_)))
    def cli(args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): rc = C.main(args, out_root=root)               # the REAL CLI of bidit_cli.py
        return rc, buf.getvalue()
    ck = os.path.join(root, 'ck')
    for s in (3, 10):
        for a in C.ARMS: mk(ck, a, s)
    rc, o = cli(['sample', '--ckpt-dir', ck, '--run', 'r_1', '--modes', 'bi,noread_slef', '--out', os.path.join(root, 's1'), '--dry-run'])
    case('cli_sample_typo_mode_refused', rc == 7 and 'noread_slef' in o, o.strip()[-120:])
    rc, o = cli(['sample', '--ckpt-dir', ck, '--run', 'r_1', '--modes', 'bi,noread_self,cut,uni', '--out', os.path.join(root, 's2'), '--dry-run'])
    case('cli_sample_valid_picks_step10', rc == 0 and '"step": 10' in o and 'arm_bi_step10.pt' in o, o.strip()[-160:])
    rc, o = cli(['sample', '--ckpt-dir', ck, '--step', '3', '--run', 'r_1', '--modes', 'bi', '--out', os.path.join(root, 's3'), '--dry-run'])
    case('cli_sample_explicit_step3', rc == 0 and 'arm_bi_step3.pt' in o)
    os.makedirs(os.path.join(root, 's4')); rc, o = cli(['sample', '--ckpt-dir', ck, '--run', 'r_1', '--modes', 'bi', '--out', os.path.join(root, 's4'), '--dry-run'])
    case('cli_sample_existing_out_refused', rc == 7 and 'exists' in o)
    rc, o = cli(['train', '--out', os.path.join(root, 't1'), '--steps', '12', '--resume', ck, '--dry-run'])
    case('cli_resume_numeric_step10', rc == 0 and '"start": 10' in o and 'arm_uni_step10.pt' in o, o.strip()[-160:])
    rc, o = cli(['train', '--out', os.path.join(root, 't1'), '--steps', '10', '--resume', ck, '--dry-run'])
    case('cli_resume_step_not_beyond_refused', rc == 7 and 'resume step 10' in o)
    t2 = os.path.join(root, 't2'); mk(t2, 'bi', 5); rc, o = cli(['train', '--out', t2, '--steps', '5', '--dry-run'])
    case('cli_train_overwrite_refused', rc == 7 and 'overwrite' in o)
    rc, o = cli(['train', '--out', os.path.join(root, 't3'), '--steps', '4', '--dry-run']); case('cli_train_fresh_ok', rc == 0 and '"start": 0' in o)
    bad = os.path.join(root, 'bad_base'); mk(bad, 'bi', 3, base_ckpt_sha256='f' * 64); mk(bad, 'uni', 3)
    rc, o = cli(['sample', '--ckpt-dir', bad, '--run', 'r_1', '--modes', 'bi', '--out', os.path.join(root, 's5'), '--dry-run']); case('cli_other_base_refused', rc == 7 and 'base' in o)
    ba = os.path.join(root, 'bad_arm'); mk(ba, 'bi', 3, arm='uni'); rc, o = cli(['sample', '--ckpt-dir', ba, '--run', 'r_1', '--modes', 'bi', '--out', os.path.join(root, 's6'), '--dry-run'])
    case('cli_wrong_arm_refused', rc == 7 and 'arm' in o)
    bs = os.path.join(root, 'bad_step'); mk(bs, 'bi', 3, step=7); rc, o = cli(['sample', '--ckpt-dir', bs, '--run', 'r_1', '--modes', 'bi', '--out', os.path.join(root, 's7'), '--dry-run'])
    case('cli_step_mismatch_refused', rc == 7 and 'step' in o)
    bl = os.path.join(root, 'bad_lmid'); mk(bl, 'bi', 3, L_MID=BD.L_MID - 1); rc, o = cli(['sample', '--ckpt-dir', bl, '--run', 'r_1', '--modes', 'bi', '--out', os.path.join(root, 's8'), '--dry-run'])
    case('cli_layer_mismatch_refused', rc == 7 and 'L_MID' in o)
    mix = os.path.join(root, 'mix'); mk(mix, 'bi', 10); mk(mix, 'uni', 3); rc, o = cli(['train', '--out', os.path.join(root, 't4'), '--steps', '20', '--resume', mix, '--dry-run'])
    case('cli_resume_arms_different_steps_refused', rc == 7 and 'different steps' in o)
    rc, o = cli(['sample', '--ckpt-dir', ck, '--run', 'r_1', '--modes', 'bi', '--out', '/tmp/x', '--dry-run']); case('cli_out_outside_root_refused', rc == 7)
    rc, o = cli(['sample', '--ckpt-dir', ck, '--run', 'r 1;x', '--modes', 'bi', '--out', os.path.join(root, 's9'), '--dry-run']); case('cli_bad_run_refused', rc == 7)
    try: G.GuardedBranch(32, dh=16, d=16, heads=4, seed=1)(torch.zeros(BD.NFU, BD.P, 32), torch.zeros(2, BD.NK, 16), torch.zeros(2, 10), torch.zeros(2, BD.NK, 2), 'bii'); case('forward_time_mode_guard', False)
    except ValueError: case('forward_time_mode_guard', True)
    bad_ = [n for n, gd in ok if not gd]
    print('BIDITCLIR1_SELFTEST_%s %d checks%s' % ('OK' if not bad_ else 'FAIL', len(ok), '' if not bad_ else ' failed: %s' % bad_), flush=True); return not bad_




def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['selftest']: return 0 if selftest() else 3
    C.SELF = SELF_R1; _imp_extra = {'bidit_cli': 'srcfield/handoff/bidit20/bidit_cli.py'}
    import film as FM
    _imp = FM.TS.import_audit
    FM.TS.import_audit = lambda extra=None: _imp(dict(extra or {}, **_imp_extra))
    return C.main(argv)


if __name__ == '__main__': sys.exit(main())
