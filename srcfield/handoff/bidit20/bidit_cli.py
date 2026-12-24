#!/usr/bin/env python3
"""bidit20/bidit_cli.py -- session 1 (2026-12-20): the GUARDED train / resume / sample entry of bidit20 (supersedes bidit_run.py for new runs;
bidit.py, bidit_run.py, bidit_run_r1.py and their snapshots / receipts are unchanged). Guards are on the REAL call paths:
  * modes: whitelist (bidit_run_r1.check_modes) at argument time AND GuardedBranch at forward time (an unknown mode can never fall back to 'bi')
  * resume: per arm the checkpoint with the largest NUMERIC step (bidit_run_r1.latest_ckpt); both arms must be at the same step
  * every checkpoint read (resume and sample) is checked: base_ckpt_sha256 == the pinned M141 V step 200 sha, 'arm' == the arm needed, 'step' ==
    the step its file name says (and == --step when given), 'L_MID' == bidit.L_MID; anything else is refused before the model is loaded
  * no overwrite: final weights arm_<arm>_step<N>.pt, train_<start>_<N>.json / .csv, and sample output folders must not exist (refused);
    weights are written to a temporary name and renamed
  * --dry-run validates everything (arguments, checkpoints, outputs) and prints the plan WITHOUT loading the model or touching a GPU
Commands (GPU jobs through submit_checked_v3 with bidit_cli.sbatch; dry runs are fine anywhere):
  train   bidit_cli.py train --out runs/lpd-s5/bidit20/<train dir> --steps N [--resume <dir with arm_*_stepK.pt>] [--dry-run]
  sample  bidit_cli.py sample --ckpt-dir <dir> [--step N] --run <training run> --modes bi,noread_self,cut,wrong,uni --seed 0 --out <new dir> [--dry-run]
Modes: selftest (CPU; drives the real CLI main() with bad / good arguments; last line BIDITCLI_SELFTEST_OK <n> checks) | train | sample."""
import os, sys, json, re, time, math, csv, hashlib, argparse, traceback
import torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = DW + '/srcfield/handoff/bidit20'
if HERE not in sys.path: sys.path.insert(0, HERE)
import bidit as BD
import bidit_run as BR
import bidit_run_r1 as G
SELF = 'srcfield/handoff/bidit20/bidit_cli.py'
ARMS = ('bi', 'uni')
BASE_SHA = BD.PINS['ckpt_V']


class Refused(Exception):
    pass


def ckpt_meta(path):
    """the metadata of a saved arm checkpoint (loaded on CPU) + the step its file name says"""
    m = re.fullmatch(r'arm_(bi|uni)_step(\d+)\.pt', os.path.basename(path))
    if not m: raise Refused('not an arm checkpoint name: %s' % path)
    d = torch.load(path, map_location='cpu', weights_only=False); return d, m.group(1), int(m.group(2))


def check_full(d, arm, name_step, want_step=None):
    try: G.check_ckpt(d, arm, BASE_SHA)
    except ValueError as e: raise Refused(str(e))
    if int(d.get('step', -1)) != name_step: raise Refused('checkpoint step %r != file name step %d' % (d.get('step'), name_step))
    if want_step is not None and name_step != want_step: raise Refused('checkpoint step %d != requested --step %d' % (name_step, want_step))


def plan_train(out, steps, resume):
    if steps < 1: raise Refused('--steps must be >= 1')
    start, ck = 0, {}
    if resume:
        for a in ARMS:
            try: p, s = G.latest_ckpt(resume, a)
            except FileNotFoundError as e: raise Refused(str(e))
            d, arm_n, s_n = ckpt_meta(p); check_full(d, a, s_n); ck[a] = (p, d)
        st = {a: int(ck[a][1]['step']) for a in ARMS}
        if len(set(st.values())) != 1: raise Refused('arms are at different steps %s' % st)
        start = st['bi']
    if start >= steps: raise Refused('resume step %d >= --steps %d' % (start, steps))
    outs = [os.path.join(out, 'arm_%s_step%d.pt' % (a, steps)) for a in ARMS] + [os.path.join(out, 'train_%d_%d.%s' % (start, steps, x)) for x in ('json', 'csv')]
    ex = [p for p in outs if os.path.lexists(p)]
    if ex: raise Refused('refusing to overwrite %s' % ex)
    return dict(start=start, steps=steps, resume={a: os.path.basename(ck[a][0]) for a in ck}, outputs=outs), ck


def plan_sample(ckpt_dir, step, run, modes, out):
    try: modes = G.check_modes(modes)
    except ValueError as e: raise Refused(str(e))
    if os.path.lexists(out): raise Refused('sample output folder exists: %s' % out)
    need = sorted({G.ARM_OF[m] for m in modes}); ck = {}
    for a in need:
        if step is None:
            try: p, s = G.latest_ckpt(ckpt_dir, a)
            except FileNotFoundError as e: raise Refused(str(e))
        else: p = os.path.join(ckpt_dir, 'arm_%s_step%d.pt' % (a, step))
        if not os.path.exists(p): raise Refused('missing checkpoint %s' % p)
        d, arm_n, s_n = ckpt_meta(p); check_full(d, a, s_n, step); ck[a] = (p, d)
    steps_ = {int(v[1]['step']) for v in ck.values()}
    if len(steps_) != 1: raise Refused('arms at different steps %s' % steps_)
    if not re.fullmatch(r'[A-Za-z0-9_]+', run or ''): raise Refused('bad --run')
    return dict(modes=modes, run=run, step=steps_.pop(), ckpts={a: os.path.basename(v[0]) for a, v in ck.items()}, out=out), ck


def train(out, steps, resume, dry):
    plan, ck = plan_train(out, steps, resume); print('BC_PLAN train %s' % json.dumps(plan), flush=True)
    if dry: return True
    BR.SELF = SELF; import film as FM
    TS = FM.TS; _imp = TS.import_audit
    TS.import_audit = lambda extra=None: _imp(dict(extra or {}, bidit_run='srcfield/handoff/bidit20/bidit_run.py', bidit_run_r1='srcfield/handoff/bidit20/bidit_run_r1.py'))
    FM_, TS, rd, data, model, cfg, names, lora, ho1, meta = BR.setup(); TS.import_audit = _imp; dev = model.dev; HD = int(model.rig.HD); t0 = time.time()
    if meta['ckpt_sha'] != BASE_SHA: raise Refused('loaded base differs from the pinned sha')
    arms = {}
    for a in ARMS:
        br = G.GuardedBranch(HD, dh=256, d=256, heads=4, nkin=10, seed=BD.u32(BD.TAG, 'branch')).to(dev)
        opt = torch.optim.AdamW([dict(params=lora, lr=1e-4, weight_decay=0.0), dict(params=list(br.parameters()), lr=1e-4, weight_decay=0.0)]); arms[a] = dict(br=br, opt=opt, lora=BR.lora_state(names, lora))
        if a in ck:
            d = ck[a][1]; br.load_state_dict(d['branch']); BR.put_lora(names, lora, d['lora']); opt.load_state_dict(d['opt']); arms[a]['lora'] = d['lora']
    train_runs = list(rd.train_runs); log = []
    for s in range(plan['start'], steps):
        sc = TS.schedule(cfg, train_runs, s); run = sc['run']
        if run not in train_runs or ('nv_' + run) in ho1 or run in ho1: raise Refused('not a training run %s' % run)
        with TS.Expect(data, run):
            e, R, ctx = BR.clip_state(TS, model, data, run, sc['rounds'], sc['perm_seed']); b = TS.batch(model, data, sc, e)
        for a in ARMS:
            A = arms[a]; BR.put_lora(names, lora, A['lora']); A['opt'].zero_grad(set_to_none=True)
            o, stt = BD.bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, A['br'], dict(ctx, mode=a), True)
            L = (o[BD.NC * BD.P:] - (b['x0'] - b['eps'])[BD.NC * BD.P:]).float().square().mean(); L.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(lora + list(A['br'].parameters()), 1.0))
            if not (math.isfinite(float(L)) and math.isfinite(gn)): raise Refused('non-finite loss / gradient at step %d arm %s' % (s, a))
            A['opt'].step(); A['lora'] = BR.lora_state(names, lora)
            log.append(dict(step=s, arm=a, run=run, sig=sc['sig'], B=e['B'], L=float(L), grad_norm=gn, read_norm=stt.get('read_norm', 0.0), write_norm=stt.get('write_norm', 0.0)))
            print('BC_STEP %d %s %s L %.5f gn %.3g' % (s, a, run[-24:], float(L), gn), flush=True); del o, L
    shas = {}
    for a in ARMS:
        shas[a] = BR.save_new(dict(version=BD.VERSION, arm=a, step=steps, branch=arms[a]['br'].state_dict(), lora=arms[a]['lora'], opt=arms[a]['opt'].state_dict(), base_ckpt_sha256=meta['ckpt_sha'],
                                   L_MID=BD.L_MID, resumed_from=plan['resume'] or None, cli_sha256=BD.sha256_file(os.path.join(DW, SELF))), plan['outputs'][ARMS.index(a)])
    with open(plan['outputs'][3], 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys())); w.writeheader(); [w.writerow(r) for r in log]
    ra = data.take(); okf = not [m for m in ra['calls'].get('state', {}) if m in ('future_rows', 'object_loss', 'n_obj')]
    with open(plan['outputs'][2], 'x') as f:
        json.dump(dict(version=BD.VERSION, mode='train', plan=plan, ckpt_sha256=shas, no_future_in_state_role=okf, read_audit=ra, base=meta['ckpt_sha'], self_sha256=BD.sha256_file(os.path.join(DW, SELF)),
                       sec=round(time.time() - t0, 1), job=os.environ.get('SLURM_JOB_ID')), f, indent=1, sort_keys=True)
    print('BC_TRAIN_DONE %s %s' % ('OK' if okf else 'CHECK_FAILED', json.dumps({a: v[:16] for a, v in shas.items()})), flush=True); return okf


def sample(ckpt_dir, step, run, modes, out, seed, dry):
    plan, ck = plan_sample(ckpt_dir, step, run, modes, out); print('BC_PLAN sample %s' % json.dumps(plan), flush=True)
    if dry: return True
    BR.SELF = SELF; import film as FM
    TS = FM.TS; _imp = TS.import_audit
    TS.import_audit = lambda extra=None: _imp(dict(extra or {}, bidit_run='srcfield/handoff/bidit20/bidit_run.py', bidit_run_r1='srcfield/handoff/bidit20/bidit_run_r1.py'))
    BD.PhysBranch_orig = BD.PhysBranch; BD.PhysBranch = G.GuardedBranch                        # bidit_run.sample builds its branch from BD.PhysBranch
    try:
        TS.import_audit = TS.import_audit
        _setup = BR.setup
        def setup_checked():
            r = _setup(); TS.import_audit = _imp
            if r[-1]['ckpt_sha'] != BASE_SHA: raise Refused('loaded base differs from the pinned sha')
            return r
        BR.setup = setup_checked
        return BR.sample(ckpt_dir, plan['step'], plan['run'], plan['modes'], out, seed)
    finally:
        BD.PhysBranch = BD.PhysBranch_orig; BR.setup = _setup


def selftest():
    import tempfile, io, contextlib
    ok = []

    def case(name, good, info=''):
        ok.append((name, bool(good))); print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    root = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None); OUT = os.path.realpath(BD.OUT_ROOT)
    def mk(folder, arm, step, **over):
        os.makedirs(folder, exist_ok=True); d = dict(arm=arm, step=step, base_ckpt_sha256=BASE_SHA, L_MID=BD.L_MID, branch={}, lora={}, opt={}); d.update(over)
        torch.save(d, os.path.join(folder, 'arm_%s_step%d.pt' % (arm, step)))
    def cli(args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): rc = main(args, out_root=root)
        return rc, buf.getvalue()
    ck = os.path.join(root, 'ck')
    for s in (3, 10):
        for a in ARMS: mk(ck, a, s)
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
    print('BIDITCLI_SELFTEST_%s %d checks%s' % ('OK' if not bad_ else 'FAIL', len(ok), '' if not bad_ else ' failed: %s' % bad_), flush=True); return not bad_


def main(argv=None, out_root=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'train', 'sample')); ap.add_argument('--out'); ap.add_argument('--steps', type=int); ap.add_argument('--resume')
    ap.add_argument('--ckpt-dir'); ap.add_argument('--step', type=int); ap.add_argument('--run'); ap.add_argument('--modes', default='bi,noread_self'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    root = os.path.realpath(out_root or BD.OUT_ROOT)
    try:
        if not a.out or not os.path.realpath(a.out).startswith(root + os.sep): raise Refused('--out must be under %s' % root)
        if a.mode == 'train':
            if a.steps is None: raise Refused('--steps is required')
            if not a.dry_run: os.makedirs(a.out, exist_ok=True)
            return 0 if train(a.out, a.steps, a.resume, a.dry_run) else 8
        if not a.ckpt_dir or not a.run: raise Refused('sample needs --ckpt-dir and --run')
        return 0 if sample(a.ckpt_dir, a.step, a.run, a.modes.split(','), a.out, a.seed, a.dry_run) else 8
    except Refused as e:
        print('BC_REFUSED %s' % e, flush=True); return 7
    except Exception as e:
        traceback.print_exc(); print('BC_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
