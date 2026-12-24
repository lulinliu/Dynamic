#!/usr/bin/env python3
"""bidit20/bidit_run_r1.py -- session 1 (2026-12-20): GUARDS for bidit_run.py (bidit.py / bidit_run.py imported unchanged; their runs and receipts
stay as they are) + a NUMERICAL-FLOOR check of the short-trained weights. Fixes (each tested in selftest):
  (1) modes are validated against VALID_MODES (bidit.PhysBranch treats an unknown mode like 'bi' -> silent fallback); GuardedBranch refuses at
      forward time as well
  (2) resume picks the checkpoint with the LARGEST NUMERIC step (bidit_run sorted the file names as strings: step10 < step3)
  (3) sample / floor check every checkpoint's base_ckpt_sha256 against the loaded M141 base, its 'arm' against the arm the mode needs, and its
      L_MID against bidit.L_MID
floor  (no training): the 3-step weights of train_short_v1 (arm_bi_step3.pt), the training prefix dominoes_21b8d802_1614, the sampling seed of
       1721282 (TS.u32('bidit20/v1', 'sample', run, 0)): full 30-step samples bi twice and wrong twice (raw-frame sha256 compared, also with 1721282's
       bi frames sha); the first-step prediction of each; and at FIXED x_t taken from the first bi trajectory (step 0 and step 15): bi (twice),
       wrong, noread_zero, noread_self, cut -> relative change of the future-row prediction vs bi. A new folder; nothing is overwritten.
Modes: selftest | floor."""
import os, sys, json, time, hashlib, argparse, traceback, re
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = DW + '/srcfield/handoff/bidit20'
if HERE not in sys.path: sys.path.insert(0, HERE)
import bidit as BD
import bidit_run as BR
SELF = 'srcfield/handoff/bidit20/bidit_run_r1.py'
NC, NL, P = BD.NC, BD.NL, BD.P
VALID_MODES = ('bi', 'uni', 'cut', 'noread_zero', 'noread_self', 'wrong', 'noisekv')
ARM_OF = dict(bi='bi', cut='bi', noread_zero='bi', noread_self='bi', wrong='bi', noisekv='bi', uni='uni')


def check_modes(modes):
    bad = [m for m in modes if m not in VALID_MODES]
    if bad or not modes: raise ValueError('unknown / empty mode(s) %s (valid: %s)' % (bad, ', '.join(VALID_MODES)))
    return list(modes)


class GuardedBranch(BD.PhysBranch):
    def forward(self, Hfut, h_prior, kin, pos, mode='bi', uself=None, perm=None, read_src=None):
        if mode not in VALID_MODES: raise ValueError('unknown mode %r' % (mode,))
        if mode == 'wrong' and perm is None: raise ValueError("mode 'wrong' needs a derangement (>= 2 bodies)")
        if mode == 'noisekv' and read_src is None: raise ValueError("mode 'noisekv' needs read_src")
        return super().forward(Hfut, h_prior, kin, pos, mode, uself, perm, read_src)


def latest_ckpt(folder, arm):
    """the arm's checkpoint with the largest NUMERIC step -> (path, step)"""
    best = None
    for f in os.listdir(folder):
        m = re.fullmatch(r'arm_%s_step(\d+)\.pt' % re.escape(arm), f)
        if m and (best is None or int(m.group(1)) > best[1]): best = (os.path.join(folder, f), int(m.group(1)))
    if best is None: raise FileNotFoundError('no checkpoint of arm %s in %s' % (arm, folder))
    return best


def check_ckpt(d, arm, base_sha):
    bad = []
    if d.get('base_ckpt_sha256') != base_sha: bad.append('base %s != loaded %s' % (str(d.get('base_ckpt_sha256'))[:16], base_sha[:16]))
    if d.get('arm') != arm: bad.append('arm %r != needed %r' % (d.get('arm'), arm))
    if d.get('L_MID') != BD.L_MID: bad.append('L_MID %r != %d' % (d.get('L_MID'), BD.L_MID))
    if bad: raise ValueError('checkpoint refused: ' + '; '.join(bad))


def rel(a, b):
    x, y = a[NC * P:].double(), b[NC * P:].double(); return float((x - y).norm() / y.norm())


def selftest():
    import tempfile
    ok = []

    def case(name, good, info=''):
        ok.append((name, bool(good))); print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    try: check_modes(['bi', 'noread_slef']); case('typo_mode_refused', False)
    except ValueError: case('typo_mode_refused', True)
    case('valid_modes_pass', check_modes(['bi', 'noread_self', 'cut', 'uni', 'wrong']) == ['bi', 'noread_self', 'cut', 'uni', 'wrong'])
    br = GuardedBranch(32, dh=16, d=16, heads=4, seed=1); g = torch.Generator().manual_seed(2)
    Hf = torch.randn(BD.NFU, P, 32, generator=g); hp = torch.randn(3, BD.NK, 16, generator=g); kin = torch.randn(3, 10, generator=g); pos = torch.rand(3, BD.NK, 2, generator=g) * 10
    try: br(Hf, hp, kin, pos, 'bii'); case('branch_refuses_unknown_mode', False)
    except ValueError: case('branch_refuses_unknown_mode', True)
    try: br(Hf, hp, kin, pos, 'wrong', perm=None); case('wrong_without_perm_refused', False)
    except ValueError: case('wrong_without_perm_refused', True)
    d0, _ = br(Hf, hp, kin, pos, 'bi'); d1, _ = BD.PhysBranch.forward(br, Hf, hp, kin, pos, 'bi'); case('guarded_equals_original_for_valid_mode', torch.equal(d0, d1))
    td = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None)
    for s_ in (3, 10, 2): open(os.path.join(td, 'arm_bi_step%d.pt' % s_), 'w').close()
    open(os.path.join(td, 'arm_bi_step10.pt.tmp'), 'w').close(); open(os.path.join(td, 'arm_uni_step99.pt'), 'w').close()
    p_, s_ = latest_ckpt(td, 'bi'); case('resume_picks_numeric_max', s_ == 10 and p_.endswith('arm_bi_step10.pt'), p_)
    srt = sorted(f for f in os.listdir(td) if f.startswith('arm_bi_step') and f.endswith('.pt')); case('old_string_sort_was_wrong', srt[-1] == 'arm_bi_step3.pt', str(srt))
    base = 'a' * 64; good = dict(base_ckpt_sha256=base, arm='bi', L_MID=BD.L_MID); check_ckpt(good, 'bi', base); case('ckpt_ok_passes', True)
    for nm, d in (('other_base', dict(good, base_ckpt_sha256='b' * 64)), ('other_arm', dict(good, arm='uni')), ('other_LMID', dict(good, L_MID=BD.L_MID + 1))):
        try: check_ckpt(d, 'bi', base); case('ckpt_%s_refused' % nm, False)
        except ValueError: case('ckpt_%s_refused' % nm, True)
    a = torch.randn(NL * P, 4, generator=g); case('rel_zero_on_equal', rel(a, a.clone()) == 0.0)
    HDt = 32; brA = BD.PhysBranch(HDt, dh=256, d=256, heads=4, nkin=10, seed=0); lt = torch.nn.Parameter(torch.randn(3, 3)); opt = torch.optim.AdamW([dict(params=[lt]), dict(params=list(brA.parameters()))])
    for pp in brA.parameters(): pp.grad = None
    lt.grad = torch.ones(3, 3); brA.read.q.weight.grad = torch.ones_like(brA.read.q.weight); brA.w_out.weight.grad = torch.ones_like(brA.w_out.weight); opt.step()
    rp = adam_report(dict(opt=opt.state_dict()), HDt)
    case('adam_report_names_and_nonzero', rp['branch']['read.q.weight']['nonzero'] and rp['branch']['w_out.weight']['nonzero'] and not rp['branch']['read.k.weight']['nonzero'] and rp['lora_tensors_with_nonzero_exp_avg_sq'] == 1,
         str({k: rp['branch'][k]['nonzero'] for k in ('read.q.weight', 'read.k.weight', 'w_out.weight')}))
    bad = [n for n, gd in ok if not gd]
    print('BIDITRUNR1_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def adam_report(d, HD):
    """per named PhysBranch parameter of a saved arm: does the AdamW state have a non-zero exp_avg_sq (= a non-zero gradient in some step)?
    optimizer group 0 = the render LoRA tensors, group 1 = the branch parameters in PhysBranch.parameters() order"""
    names = [n for n, _ in BD.PhysBranch(HD, dh=256, d=256, heads=4, nkin=10, seed=0).named_parameters()]
    og = d['opt']['param_groups']; st = d['opt']['state']; ids = og[1]['params']
    if len(ids) != len(names): raise RuntimeError('optimizer group 1 has %d params, branch has %d' % (len(ids), len(names)))
    rep = {}
    for n, i in zip(names, ids):
        e = st.get(i) or st.get(str(i)); v = e['exp_avg_sq'] if e is not None else None
        rep[n] = dict(exp_avg_sq_sum=float(v.double().sum()) if v is not None else None, nonzero=bool(v is not None and bool((v != 0).any())), steps=int(e['step']) if e is not None and 'step' in e else None)
    lora_ids = og[0]['params']; lz = sum(1 for i in lora_ids if (st.get(i) or st.get(str(i))) is not None and bool(((st.get(i) or st.get(str(i)))['exp_avg_sq'] != 0).any()))
    return dict(branch=rep, lora_tensors_with_nonzero_exp_avg_sq=lz, lora_tensors=len(lora_ids))


def floor_run(ckpt_dir, step, run, seed, out, ref_json):
    BR.SELF = SELF
    import film as FM
    TS = FM.TS
    _imp = TS.import_audit
    TS.import_audit = lambda extra=None: _imp(dict(extra or {}, bidit_run='srcfield/handoff/bidit20/bidit_run.py'))
    FM_, TS, rd, data, model, cfg, names, lora, ho1, meta = BR.setup(); TS.import_audit = _imp; dev = model.dev; HD = int(model.rig.HD); t0 = time.time()
    if run not in rd.train_runs or ('nv_' + run) in ho1 or run in ho1: raise RuntimeError('training prefix only: %s' % run)
    p = os.path.join(ckpt_dir, 'arm_bi_step%d.pt' % step); d = torch.load(p, map_location='cpu'); check_ckpt(d, 'bi', meta['ckpt_sha']); csha = BD.sha256_file(p)
    BR.put_lora(names, lora, d['lora']); br = GuardedBranch(HD, dh=256, d=256, heads=4, nkin=10, seed=0).to(dev); br.load_state_dict(d['branch']); br.eval()
    with TS.Expect(data, run):
        e, R, ctx = BR.clip_state(TS, model, data, run, int(cfg['nref']), TS.u32(FM.FILM_TAG, 'perm', run))
        x0c = TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(dev)
    if ctx['perm'] is None: raise RuntimeError('wrong needs >= 2 bodies')
    # diagnostic 1: the prefix conditions recomputed after switching the render LoRA to the uni weights (and back to bi)
    pu = os.path.join(ckpt_dir, 'arm_uni_step%d.pt' % step); du = torch.load(pu, map_location='cpu'); check_ckpt(du, 'uni', meta['ckpt_sha']); diag1 = {}
    for tag_, dd in (('uni', du), ('bi_again', d)):
        BR.put_lora(names, lora, dd['lora'])
        with TS.Expect(data, run): e2, R2, c2 = BR.clip_state(TS, model, data, run, int(cfg['nref']), TS.u32(FM.FILM_TAG, 'perm', run))
        diag1[tag_] = dict(h_prior_equal=bool(torch.equal(c2['h_prior'], ctx['h_prior'])), ph_ref_equal=bool(torch.equal(c2['pos'], ctx['pos'])), kin_equal=bool(torch.equal(c2['kin'], ctx['kin'])),
                           uself_equal=bool(torch.equal(c2['uself'], ctx['uself'])), R_src_equal=bool(torch.equal(R2['src'], R['src'])), R_pos_equal=bool(torch.equal(R2['pos'], R['pos'])),
                           R_add_equal=bool(torch.equal(R2['add'], R['add'])))
    BR.put_lora(names, lora, d['lora'])
    # diagnostic 2: AdamW state of the saved arms per named branch parameter
    diag2 = dict(bi=adam_report(d, HD), uni=adam_report(du, HD))
    print('BRF_DIAG1 %s' % json.dumps(diag1), flush=True)
    print('BRF_DIAG2 %s' % json.dumps({a_: {k: v['nonzero'] for k, v in r_['branch'].items() if any(t in k for t in ('read.', 'b_att', 't_att', 'write.', 'log_s', 'w_out', 'gate'))} for a_, r_ in diag2.items()}), flush=True)
    def F(x, a, s, sa, m):
        with torch.no_grad(): return BD.bi_forward(model.R, x, a, s, sa, R, br, dict(ctx, mode=m), False)[0]
    def full(m, keep=()):
        gen = torch.Generator(device=dev); gen.manual_seed(TS.u32(BD.TAG, 'sample', run, int(seed))); S = BR.Sampler(model.rig, x0c, gen); x = S.eps.clone(); snap = {}; pv0 = None
        for i in range(S.steps):
            s, s2 = S.sig[i], S.sig[i + 1]; sa = S.rig.audio_sigma(s); x[:NC * P] = S.held
            if i in keep: snap[i] = (x.clone(), sa * S.na, s, sa)
            pv = F(x, sa * S.na, s, sa, m)
            if i == 0: pv0 = pv.clone()
            x[NC * P:] = x[NC * P:] + (s - s2) * pv[NC * P:]
        x[:NC * P] = x0c; fr = FM.as_uint8(model.rig.decode(x))
        return dict(frames_sha256=hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest(), x=x, pv0=pv0, snap=snap, fr=fr, noise_sha256=hashlib.sha256(S.eps.detach().cpu().numpy().tobytes()).hexdigest())
    os.makedirs(out, exist_ok=False)
    runs = {}; runs['bi_1'] = full('bi', keep=(0, 15)); runs['bi_2'] = full('bi'); runs['wrong_1'] = full('wrong'); runs['wrong_2'] = full('wrong')
    for k, v in runs.items():
        FM.write_mp4(os.path.join(out, 'floor_%s.mp4' % k), v['fr'])
    mae = lambda a, b: float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
    res = dict(full={k: dict(frames_sha256=v['frames_sha256'], noise_sha256=v['noise_sha256']) for k, v in runs.items()})
    res['bi_repeat_frames_equal'] = runs['bi_1']['frames_sha256'] == runs['bi_2']['frames_sha256']; res['wrong_repeat_frames_equal'] = runs['wrong_1']['frames_sha256'] == runs['wrong_2']['frames_sha256']
    res['bi_repeat_pv0_equal'] = bool(torch.equal(runs['bi_1']['pv0'], runs['bi_2']['pv0'])); res['bi_repeat_final_latent_equal'] = bool(torch.equal(runs['bi_1']['x'], runs['bi_2']['x']))
    res['wrong_vs_bi'] = dict(pv0_rel=rel(runs['wrong_1']['pv0'], runs['bi_1']['pv0']), final_latent_rel=rel(runs['wrong_1']['x'], runs['bi_1']['x']), rgb_mae_gen=mae(runs['wrong_1']['fr'][17:], runs['bi_1']['fr'][17:]))
    res['bi_repeat_rgb_mae_gen'] = mae(runs['bi_2']['fr'][17:], runs['bi_1']['fr'][17:])
    if ref_json and os.path.exists(ref_json):
        rj = json.load(open(ref_json)); refbi = [r for r in rj['records'] if r['mode'] == 'bi']
        res['vs_1721282_bi'] = dict(frames_sha256=refbi[0]['frames_sha256'] if refbi else None, equal=bool(refbi and refbi[0]['frames_sha256'] == runs['bi_1']['frames_sha256']), ckpt_sha_equal=bool(refbi and refbi[0]['ckpt_sha256'] == csha))
    fixed = {}
    for i, (xs, a, s, sa) in runs['bi_1']['snap'].items():
        o = {m: F(xs.clone(), a, s, sa, m) for m in ('bi', 'cut', 'noread_zero', 'noread_self', 'wrong')}; o['bi_repeat'] = F(xs.clone(), a, s, sa, 'bi')
        fixed['step%d' % i] = dict(sigma=s, **{'%s_vs_bi_rel' % m: rel(o[m], o['bi']) for m in ('bi_repeat', 'cut', 'noread_zero', 'noread_self', 'wrong')}, bi_repeat_bitwise=bool(torch.equal(o['bi_repeat'], o['bi'])))
    res['fixed_xt'] = fixed; res['diag_prefix_conditions_after_lora_switch'] = diag1; res['diag_adam_state'] = diag2
    for v in runs.values(): v.pop('fr', None)
    ra = data.take(); nofut = 'future_rows' not in json.dumps(ra)
    rec = dict(version='bidit20_floor_v1', run=run, label='train', seed=int(seed), ckpt=os.path.basename(p), ckpt_sha256=csha, base=meta['ckpt_sha'], result=res, no_future_read=nofut, read_audit=ra,
               self_sha256=BD.sha256_file(os.path.join(DW, SELF)), host=os.uname().nodename, gpu=torch.cuda.get_device_name(0), sec=round(time.time() - t0, 1), job=os.environ.get('SLURM_JOB_ID'),
               note='numerical floor only: same weights / prefix / noise / hardware; no evaluation')
    jp = os.path.join(out, 'floor.json')
    with open(jp, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    ok = nofut and res['bi_repeat_frames_equal'] is not None
    print('BRF_RESULT %s' % json.dumps(dict(bi_repeat_frames_equal=res['bi_repeat_frames_equal'], bi_repeat_pv0_equal=res['bi_repeat_pv0_equal'], wrong_repeat_frames_equal=res['wrong_repeat_frames_equal'],
          wrong_vs_bi=res['wrong_vs_bi'], fixed_xt=fixed, vs_1721282=res.get('vs_1721282_bi'))), flush=True)
    print('BRF_DONE %s sha256=%s' % ('OK' if ok else 'CHECK_FAILED', BD.sha256_file(jp)), flush=True); return ok


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'floor')); ap.add_argument('--ckpt-dir'); ap.add_argument('--step', type=int); ap.add_argument('--run'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out'); ap.add_argument('--ref-json')
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(BD.OUT_ROOT)) or os.path.lexists(a.out): print('BRF_REFUSED out must be a NEW folder under %s' % BD.OUT_ROOT); return 7
        return 0 if floor_run(a.ckpt_dir, a.step, a.run, a.seed, a.out, a.ref_json) else 8
    except Exception as e:
        traceback.print_exc(); print('BRF_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
