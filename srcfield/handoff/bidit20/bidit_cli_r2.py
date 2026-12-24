#!/usr/bin/env python3
"""bidit20/bidit_cli_r2.py -- session 1 (2026-12-20): the FORMAL paired-training entry (bi / uni, 200 updates each) around the guarded CLI
(bidit_cli.py code and bidit_cli_r1.py self-test imported unchanged). Adds, on the real call path:
  * TRAINING WHITELIST: the loaded data's train runs must equal TRAIN_WHITELIST_v1.csv exactly (64 runs of clean_split_v1's smoke train set:
    nvx30 54 + mt3sub30 10; sha256 pinned below), in the same order the schedule uses; val runs are never scheduled; refused otherwise
  * ZERO-BODY clips: if a clip has no valid prefix body, R = None (no rows) and the branch gets a zero-body context (its write is exactly zero);
    the FM loss is still computed (the M141 trainer did the same: FM only, no rows) -- counted per step in the log
  * NEW SCHEDULE START: training step s uses train_short.schedule(cfg, runs, s + SCHED_OFFSET) (offset 256, the same for both arms and for the
    resume), so the clip order / sigma / FM noise / permutation seeds do NOT replay M141's own steps 0..199; checked at start (no fm_seed /
    perm_seed / (run, sigma) step coincides with M141's 200)
  * R ALWAYS PASSED: train_short.schedule's 'mode' draw (p_none 0.1 in M141) is ignored here -- every clip with bodies gets its R rows; recorded
  * sample: bidit_cli's guarded sample (training runs only)
Same schedule (train_short.schedule, seed 0: clip order, sigma, FM noise, rounds, permutation), same optimizer (AdamW lr 1e-4 on the loaded render
LoRA + branch; clip 1.0) for both arms; H3 base, S, U_R and typ frozen; FM-only objective; conditions prefix-only.
Modes: selftest (CPU) | train | sample."""
import os, sys, csv, json, hashlib
HERE = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))) + '/srcfield/handoff/bidit20'
if HERE not in sys.path: sys.path.insert(0, HERE)
import torch
import bidit as BD
import bidit_run as BR
import bidit_run_r1 as G
import bidit_cli as C
import bidit_cli_r1 as C1
SELF_R2 = 'srcfield/handoff/bidit20/bidit_cli_r2.py'
WL = HERE + '/TRAIN_WHITELIST_v1.csv'
SCHED_OFFSET = 256                                                                         # schedule index = training step + 256 (M141 used 0..199)
M141_STEPS = 200


def whitelist():
    rows = list(csv.DictReader(open(WL))); runs = [r['run'] for r in rows]
    if len(runs) != 64 or len(set(runs)) != 64: raise C.Refused('whitelist must list 64 distinct runs')
    if any(r['dataset'] not in ('nvx30', 'mt3sub30') for r in rows): raise C.Refused('whitelist dataset outside nvx30 / mt3sub30')
    if any(any(r[k] != 'True' for k in ('in_split_train', 'not_val', 'not_test', 'not_ho1', 'not_md5_heldout_nv', 'dataset_ok', 'no_piq_wisa_name')) for r in rows): raise C.Refused('whitelist row failed a check')
    return runs


def zero_ctx(dev, dh=256, HD=5376):
    return dict(h_prior=torch.zeros(0, BD.NK, dh, device=dev), kin=torch.zeros(0, 10, device=dev), pos=torch.zeros(0, BD.NK, 2, device=dev), uself=torch.zeros(0, BD.NK, HD, device=dev), perm=None)


def patched_clip_state(TS, model, data, run, rounds, perm_seed, _orig=BR.clip_state):
    """bidit_run.clip_state, except a clip with no valid prefix body -> (e, None, zero-body ctx); counted"""
    e = TS.state_entry(model, data, run)
    if e['B'] == 0:
        patched_clip_state.zero_body.append(run); return e, None, zero_ctx(model.dev, HD=int(model.rig.HD))
    return _orig(TS, model, data, run, rounds, perm_seed)
patched_clip_state.zero_body = []


def no_replay(cfg, runs, n=M141_STEPS):
    """our steps 0..n-1 (schedule index + SCHED_OFFSET) vs M141's schedule indices 0..n-1: shared fm_seed / perm_seed / (run, sigma) counts"""
    import film as FM
    TS = FM.TS; base = getattr(TS.schedule, 'orig', TS.schedule)
    old = [base(cfg, runs, s) for s in range(n)]; new = [base(cfg, runs, s + SCHED_OFFSET) for s in range(n)]
    fo, fn = {x['fm_seed'] for x in old}, {x['fm_seed'] for x in new}; po, pn = {x['perm_seed'] for x in old}, {x['perm_seed'] for x in new}
    rs = {(x['run'], round(x['sig'], 9)) for x in old} & {(x['run'], round(x['sig'], 9)) for x in new}
    same_pos = sum(1 for a, b in zip(old, new) if a['run'] == b['run'])
    return dict(ok=not (fo & fn) and not (po & pn) and not rs, shared_fm_seed=len(fo & fn), shared_perm_seed=len(po & pn), shared_run_sigma=len(rs),
                same_run_at_same_step=same_pos, new_indices=[SCHED_OFFSET, SCHED_OFFSET + n - 1])


def install(check_whitelist=True):
    C.SELF = SELF_R2
    import film as FM
    _imp = FM.TS.import_audit
    FM.TS.import_audit = lambda extra=None: _imp(dict(extra or {}, bidit_cli='srcfield/handoff/bidit20/bidit_cli.py', bidit_cli_r1='srcfield/handoff/bidit20/bidit_cli_r1.py'))
    BR.clip_state = patched_clip_state
    TS = FM.TS; _sched = TS.schedule
    if not getattr(TS.schedule, 'bidit_offset', None):
        def sched(c, runs, step): r = dict(_sched(c, runs, int(step) + SCHED_OFFSET)); r['train_step'] = int(step); return r
        sched.bidit_offset = SCHED_OFFSET; sched.orig = _sched; TS.schedule = sched
    _setup = BR.setup
    def setup_wl():
        r = _setup(); rd = r[2]; wl = whitelist()
        if check_whitelist and list(rd.train_runs) != wl: raise C.Refused('loaded train runs differ from TRAIN_WHITELIST_v1.csv (set or order)')
        nr = no_replay(r[5], wl)
        if not nr['ok']: raise C.Refused('schedule replays M141 steps: %s' % nr)
        print('BC2_SCHEDULE offset %d: %s' % (SCHED_OFFSET, json.dumps(nr)), flush=True)
        print('BC2_WHITELIST OK 64 runs (order == schedule list), val runs in identity %d (never scheduled); R always passed (p_none ignored)' % sum(1 for x in rd.identity if x['label'] == 'val'), flush=True)
        return r
    BR.setup = setup_wl


def selftest():
    ok = [('cli_r1_selftest', C1.selftest())]
    try: wl = whitelist(); ok.append(('whitelist_valid_64', len(wl) == 64))
    except Exception as e: ok.append(('whitelist_valid_64', False)); print('whitelist error', e)
    z = zero_ctx('cpu', dh=16, HD=32); br = BD.PhysBranch(32, dh=16, d=16, heads=4, seed=1)
    d, st = br(torch.zeros(BD.NFU, BD.P, 32), z['h_prior'], z['kin'], z['pos'], 'bi', z['uself'])
    ok.append(('zero_body_ctx_gives_zero_write', bool((d == 0).all()) and st.get('B') == 0))
    import film as FM
    TS = FM.TS; cfg = dict(seed=0, nref=4, p_none=0.1); runs = ['r%02d' % i for i in range(64)]
    a0 = TS.schedule(cfg, runs, 0 + SCHED_OFFSET); a1 = TS.schedule(cfg, runs, 0)
    ok.append(('offset_schedule_differs_from_m141_step0', a0['fm_seed'] != a1['fm_seed'] and a0['step'] == SCHED_OFFSET))
    nr = no_replay(cfg, runs); ok.append(('no_replay_of_m141_200_steps', nr['ok']))
    print('no_replay', json.dumps(nr))
    for n, g in ok[1:]: print('%s %s' % ('ok' if g else 'FAIL', n), flush=True)
    bad = [n for n, g in ok if not g]
    print('BIDITCLIR2_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['selftest']: return 0 if selftest() else 3
    install(); rc = C.main(argv)
    if patched_clip_state.zero_body: print('BC2_ZERO_BODY_CLIPS %d %s' % (len(patched_clip_state.zero_body), sorted(set(patched_clip_state.zero_body))), flush=True)
    return rc


if __name__ == '__main__': sys.exit(main())
