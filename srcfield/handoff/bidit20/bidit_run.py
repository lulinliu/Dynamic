#!/usr/bin/env python3
"""bidit20/bidit_run.py -- session 1 (2026-12-20): reusable entries around bidit.py (imported unchanged):
  train   paired bi / uni training on TRAINING clips (train_short.schedule: same clip / sigma / FM noise / rounds per step for both arms; same
          branch init; AdamW lr 1e-4 on the loaded render LoRA + PhysBranch; clip 1.0). --steps N (total), --resume <dir with arm_*_stepK.pt>
          continues from step K. Each arm's weights are saved to NEW files arm_<arm>_step<N>.pt (render LoRA by module name, branch, optimiser,
          step, base ckpt sha); an existing file is never overwritten (refused). train_log.csv per step.
  sample  the original M141 sampling loop (h3rig.Rig.sample, 30 steps, anchor None, audio 'zero'; held clean context) from a checkpoint, where
          EVERY forward is bidit.bi_forward with the same exchange block; --modes among bi / noread_self / noread_zero / cut / wrong (bi weights)
          and uni (uni weights). Same training prefix, same pure noise (seed TS.u32('bidit20/v1', 'sample', run, seed)) for every mode;
          decoded to mp4 (no lossless frames; shared scratch is nearly full). Generation only -- no evaluation.
  selftest  CPU: checkpoint round trip / refusal to overwrite / the split sampler equals h3rig.Rig.sample on a fake rig.
Never test / ho1; the H3 base, S, U_R and typ stay frozen."""
import os, sys, json, time, math, csv, hashlib, argparse, traceback
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = DW + '/srcfield/handoff/bidit20'
if HERE not in sys.path: sys.path.insert(0, HERE)
import bidit as BD
SELF = 'srcfield/handoff/bidit20/bidit_run.py'
NC, NL, P, NK = BD.NC, BD.NL, BD.P, BD.NK
STEPS_SAMPLE = 30
ARMS = ('bi', 'uni')


def save_new(obj, path):
    if os.path.lexists(path): raise FileExistsError('refusing to overwrite %s' % path)
    tmp = path + '.tmp'; torch.save(obj, tmp); os.replace(tmp, path); return BD.sha256_file(path)


class Sampler:
    """h3rig.Rig.sample (anchor None, audio 'zero') split into steps; Rf(video, audio, s, sa) -> pv"""
    def __init__(self, rig, x0_ctx, gen, steps=STEPS_SAMPLE):
        import h3rig as H3
        if getattr(rig, 'anchor', None) is not None: raise ValueError('anchor not supported')
        self.rig, self.sig = rig, H3.sigma_grid(steps); self.steps = steps; self.eps, self.na = rig.draw(gen); self.x0c = x0_ctx
        self.held = H3.CTX_T * x0_ctx + (1.0 - H3.CTX_T) * self.eps[:NC * P]

    def run(self, Rf):
        x = self.eps.clone()
        for i in range(self.steps):
            s, s2 = self.sig[i], self.sig[i + 1]; sa = self.rig.audio_sigma(s); x[:NC * P] = self.held
            pv = Rf(x, sa * self.na, s, sa); x[NC * P:] = x[NC * P:] + (s - s2) * pv[NC * P:]
        if not bool(torch.isfinite(x).all()): raise ValueError('non-finite sample')
        x[:NC * P] = self.x0c; return x


def selftest():
    import types, tempfile, h3rig as H3
    ok = []

    def case(name, good, info=''):
        ok.append((name, bool(good))); print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    td = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None); br = BD.PhysBranch(32, dh=16, d=16, heads=4, seed=3); p = os.path.join(td, 'arm_bi_step2.pt')
    save_new(dict(branch=br.state_dict(), lora={'m': dict(A=torch.ones(2, 3), B=torch.zeros(3, 2))}, step=2), p); d = torch.load(p)
    br2 = BD.PhysBranch(32, dh=16, d=16, heads=4, seed=9); br2.load_state_dict(d['branch'])
    case('checkpoint_round_trip', all(torch.equal(a, b) for a, b in zip(br.parameters(), br2.parameters())) and d['step'] == 2)
    try: save_new({}, p); case('refuses_overwrite', False)
    except FileExistsError: case('refuses_overwrite', True)
    g = torch.Generator().manual_seed(1)
    frig = types.SimpleNamespace(dev=torch.device('cpu'), anchor=None, audio_sigma=lambda s: 0.5 * s)
    frig.draw = lambda gen: (torch.randn(NL * P, 96, generator=gen), torch.randn(6, 32, generator=gen))
    frig.forward = lambda video, audio, sv, sa, grad=False: (torch.tanh(video * 0.9 + sv), None); xc = torch.randn(NC * P, 96, generator=g)
    xref = H3.Rig.sample(frig, xc, torch.Generator().manual_seed(5), 8)
    xs = Sampler(frig, xc, torch.Generator().manual_seed(5), 8).run(lambda v, a, s, sa: torch.tanh(v * 0.9 + s)); case('sampler_equals_h3rig_sample', torch.equal(xs, xref))
    bad = [n for n, gd in ok if not gd]
    print('BIDITRUN_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def setup():
    import film as FM
    TS = FM.TS
    if BD.sha256_file(os.path.join(DW, FM.SELF)) != BD.PINS['film_py']: raise RuntimeError('film.py is not the pinned file')
    flags = TS.set_flags(); nthr = TS.thread_gate()
    cfg = TS.run_config(dict(arm='V', write_mode='A', seed=0, steps=200, ckpt_steps=(50, 100, 150, 200))); bind, _ = TS.bind_check(BD.PINS['verify_json'], BD.PINS['verify'], cfg)
    FM.lock_accept(os.path.join(BD.RUN_DIR, 'accept', 'accept.json'), BD.PINS['accept'], BD.RUN_DIR); ck, ck_sha = FM.final_ckpt(BD.RUN_DIR, 'V', cfg, BD.PINS['ckpt_V'])
    ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, target_index=TS.TARGET_INDEX, target_index_sha=TS.TARGET_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
    rd = TS.RealData(ext, 'A'); data = TS.Audited(rd); model = TS.Model(TS.real_rig(ext), cfg)
    aud = TS.import_audit({'__main__': SELF, 'film': FM.SELF, 'bidit': BD.SELF}); cons = TS.audit_consistent(aud, bind['code_hashes'])
    if not cons['ok']: raise RuntimeError('loaded modules not the bound files: %s %s' % (cons['problems'], cons['sha_mismatch']))
    TS.load_calib(model, os.path.join(BD.RUN_DIR, 'calib.pt'), BD.PINS['calib']); TS.load_ckpt(model, data, ck, ck_sha)
    for p in [model.R.typ] + list(model.sp.parameters()) + list(model.inj.parameters()): p.requires_grad_(False)
    names = sorted(model.lmods); lora = [p for k in names for p in (model.lmods[k].A, model.lmods[k].B)]
    for p in lora: p.requires_grad_(True)
    ho1 = set(l.strip() for l in open(BD.PINS['ho1_list']) if l.strip())
    return FM, TS, rd, data, model, cfg, names, lora, ho1, dict(ckpt=ck, ckpt_sha=ck_sha, flags=flags, imports=aud)


def clip_state(TS, model, data, run, rounds, perm_seed):
    """the prefix-only conditions of a run: rollout (frozen S), R rows (geometry A), ctx for the branch"""
    e = TS.state_entry(model, data, run); dev = model.dev
    perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(perm_seed)))[:e['B']].to(dev)
    with torch.no_grad():
        st = TS.CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], int(rounds), perm)
        ph_ref = data.ph_ref(run, e['body_ids'], e['q_np']).to(dev); R = TS.CA.make_rows(model.inj, st, e['q'], model.geo, 'A', ph_ref, e['carrier'])
        us = model.inj.U(st['h'].float())
    ctx = dict(h_prior=st['h'].detach().float(), kin=e['kin'].float(), pos=ph_ref.float(), uself=us.detach(), perm=BD.derange(e['B'], BD.u32(BD.TAG, 'wrong', run)) if e['B'] >= 2 else None)
    return e, R, ctx


def lora_state(names, lora):
    return {k: dict(A=lora[2 * i].detach().cpu().clone(), B=lora[2 * i + 1].detach().cpu().clone()) for i, k in enumerate(names)}


def put_lora(names, lora, st):
    if sorted(st) != names: raise RuntimeError('render LoRA keys differ from the checkpoint')
    with torch.no_grad():
        for i, k in enumerate(names): lora[2 * i].copy_(st[k]['A']); lora[2 * i + 1].copy_(st[k]['B'])


def train(out, steps, resume):
    FM, TS, rd, data, model, cfg, names, lora, ho1, meta = setup(); dev = model.dev; HD = int(model.rig.HD); t0 = time.time(); train_runs = list(rd.train_runs)
    arms = {}; start = 0
    for a in ARMS:
        br = BD.PhysBranch(HD, dh=256, d=256, heads=4, nkin=10, seed=BD.u32(BD.TAG, 'branch')).to(dev)
        opt = torch.optim.AdamW([dict(params=lora, lr=1e-4, weight_decay=0.0), dict(params=list(br.parameters()), lr=1e-4, weight_decay=0.0)])
        arms[a] = dict(br=br, opt=opt, lora=lora_state(names, lora))
    if resume:
        ks = []
        for a in ARMS:
            cands = sorted(f for f in os.listdir(resume) if f.startswith('arm_%s_step' % a) and f.endswith('.pt'))
            if not cands: raise RuntimeError('no checkpoint of arm %s in %s' % (a, resume))
            d = torch.load(os.path.join(resume, cands[-1]), map_location='cpu')
            if d['base_ckpt_sha256'] != meta['ckpt_sha']: raise RuntimeError('resume checkpoint is from another base')
            arms[a]['br'].load_state_dict(d['branch']); arms[a]['lora'] = d['lora']; put_lora(names, lora, d['lora']); arms[a]['opt'].load_state_dict(d['opt']); ks.append(int(d['step']))
        if len(set(ks)) != 1: raise RuntimeError('arms resume from different steps %s' % ks)
        start = ks[0]
    if start >= steps: raise RuntimeError('resume step %d >= --steps %d' % (start, steps))
    fin = {a: os.path.join(out, 'arm_%s_step%d.pt' % (a, steps)) for a in ARMS}
    for p in fin.values():
        if os.path.lexists(p): raise FileExistsError('refusing to overwrite %s' % p)
    log = []
    for s in range(start, steps):
        sc = TS.schedule(cfg, train_runs, s); run = sc['run']
        if run not in train_runs or ('nv_' + run) in ho1 or run in ho1: raise RuntimeError('not a training run %s' % run)
        with TS.Expect(data, run):
            e, R, ctx = clip_state(TS, model, data, run, sc['rounds'], sc['perm_seed']); b = TS.batch(model, data, sc, e)
        for a in ARMS:
            A = arms[a]; put_lora(names, lora, A['lora']); A['opt'].zero_grad(set_to_none=True)
            o, stt = BD.bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, A['br'], dict(ctx, mode=a), True)
            L = (o[NC * P:] - (b['x0'] - b['eps'])[NC * P:]).float().square().mean(); L.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(lora + list(A['br'].parameters()), 1.0))
            if not (math.isfinite(float(L)) and math.isfinite(gn)): raise RuntimeError('non-finite loss / gradient at step %d arm %s' % (s, a))
            A['opt'].step(); A['lora'] = lora_state(names, lora)
            log.append(dict(step=s, arm=a, run=run, sig=sc['sig'], B=e['B'], L=float(L), grad_norm=gn, read_norm=stt.get('read_norm', 0.0), write_norm=stt.get('write_norm', 0.0)))
            print('BR_STEP %d %s %s sig %.3f L %.5f gn %.3g read %.3g write %.3g' % (s, a, run[-24:], sc['sig'], float(L), gn, log[-1]['read_norm'], log[-1]['write_norm']), flush=True); del o, L
    shas = {}
    for a in ARMS:
        shas[a] = save_new(dict(version=BD.VERSION, arm=a, step=steps, branch=arms[a]['br'].state_dict(), lora=arms[a]['lora'], opt=arms[a]['opt'].state_dict(), base_ckpt_sha256=meta['ckpt_sha'],
                                L_MID=BD.L_MID, bidit_sha256=BD.sha256_file(os.path.join(DW, BD.SELF))), fin[a])
    lp = os.path.join(out, 'train_log_%d_%d.csv' % (start, steps))
    with open(lp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys())); w.writeheader(); [w.writerow(r) for r in log]
    ra = data.take(); okf = not [m for m in ra['calls'].get('state', {}) if m in ('future_rows', 'object_loss', 'n_obj')]
    rec = dict(version=BD.VERSION, mode='train', start=start, steps=steps, ckpt_sha256=shas, log_sha256=BD.sha256_file(lp), no_future_in_state_role=okf, read_audit=ra, base=meta['ckpt_sha'],
               self_sha256=BD.sha256_file(os.path.join(DW, SELF)), bidit_sha256=BD.sha256_file(os.path.join(DW, BD.SELF)), sec=round(time.time() - t0, 1),
               peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'))
    jp = os.path.join(out, 'train_%d_%d.json' % (start, steps))
    if os.path.lexists(jp): raise FileExistsError(jp)
    with open(jp, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    print('BR_TRAIN_DONE %s steps %d-%d ckpt %s' % ('OK' if okf else 'CHECK_FAILED', start, steps, json.dumps({a: v[:16] for a, v in shas.items()})), flush=True); return okf


def sample(ckpt_dir, step, run, modes, out, seed):
    FM, TS, rd, data, model, cfg, names, lora, ho1, meta = setup(); dev = model.dev; HD = int(model.rig.HD); t0 = time.time()
    if run not in rd.train_runs or ('nv_' + run) in ho1 or run in ho1: raise RuntimeError('sampling is limited to a training run here: %s' % run)
    ck = {}
    for a in ARMS:
        p = os.path.join(ckpt_dir, 'arm_%s_step%d.pt' % (a, step))
        if os.path.exists(p): ck[a] = (torch.load(p, map_location='cpu'), BD.sha256_file(p))
    os.makedirs(out, exist_ok=True)
    with TS.Expect(data, run):
        e, R, ctx = clip_state(TS, model, data, run, int(cfg['nref']), TS.u32(FM.FILM_TAG, 'perm', run))
        x0c = TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(dev)
    recs = []
    for m in modes:
        a = 'uni' if m == 'uni' else 'bi'
        if a not in ck: raise RuntimeError('no checkpoint for arm %s' % a)
        if m == 'wrong' and ctx['perm'] is None: print('BR_SKIP wrong (fewer than 2 bodies)'); continue
        d, csha = ck[a]; put_lora(names, lora, d['lora']); br = BD.PhysBranch(HD, dh=256, d=256, heads=4, nkin=10, seed=0).to(dev); br.load_state_dict(d['branch']); br.eval()
        gen = torch.Generator(device=dev); gen.manual_seed(TS.u32(BD.TAG, 'sample', run, int(seed))); S = Sampler(model.rig, x0c, gen); calls = [0]; wn = []
        def Rf(video, audio, s, sa):
            with torch.no_grad():
                o, st = BD.bi_forward(model.R, video, audio, s, sa, R, br, dict(ctx, mode=m), False); calls[0] += 1; wn.append(st.get('write_norm', 0.0)); return o
        ts = time.time(); x = S.run(Rf); t_s = time.time() - ts
        fr = FM.as_uint8(model.rig.decode(x)); name = 'bidit_%s_%s_s%d_step%d' % (m, run, int(seed), step)
        vsha = FM.write_mp4(os.path.join(out, name + '.mp4'), fr)
        r = dict(mode=m, arm_weights=a, ckpt_sha256=csha, run=run, seed=int(seed), forwards=calls[0], write_norm_first_last=[wn[0], wn[-1]] if wn else None, mp4=name + '.mp4', mp4_sha256=vsha,
                 frames_sha256=hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest(), noise_sha256=hashlib.sha256(S.eps.detach().cpu().numpy().tobytes()).hexdigest(), sec_sample=round(t_s, 1))
        recs.append(r); print('BR_SAMPLE %s forwards %d write %s mp4 %s (%.0fs)' % (m, calls[0], r['write_norm_first_last'], vsha[:16], t_s), flush=True); fr = x = None; torch.cuda.empty_cache()
    same_noise = len({r['noise_sha256'] for r in recs}) == 1; ra = data.take(); okf = not [m_ for m_ in ra['calls'].get('state', {}) if m_ in ('future_rows', 'object_loss', 'n_obj')]
    nofut = 'future_rows' not in json.dumps(ra)
    rec = dict(version=BD.VERSION, mode='sample', run=run, label='train', modes=modes, step=step, records=recs, same_noise_all_modes=same_noise, all_30_forwards=all(r['forwards'] == STEPS_SAMPLE for r in recs),
               no_future_read=nofut, read_audit=ra, base=meta['ckpt_sha'], self_sha256=BD.sha256_file(os.path.join(DW, SELF)), sec=round(time.time() - t0, 1),
               peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'), note='generation check only; no evaluation')
    jp = os.path.join(out, 'sample_%s.json' % os.environ.get('SLURM_JOB_ID', 'local'))
    with open(jp, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    ok = same_noise and rec['all_30_forwards'] and nofut and okf
    print('BR_SAMPLE_DONE %s modes %d sha256=%s' % ('OK' if ok else 'CHECK_FAILED', len(recs), BD.sha256_file(jp)), flush=True); return ok


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'train', 'sample')); ap.add_argument('--out'); ap.add_argument('--steps', type=int)
    ap.add_argument('--resume'); ap.add_argument('--ckpt-dir'); ap.add_argument('--step', type=int); ap.add_argument('--run'); ap.add_argument('--modes', default='bi,noread_self'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(BD.OUT_ROOT)): print('BR_REFUSED out must be under %s' % BD.OUT_ROOT); return 7
        if a.mode == 'train':
            if not a.steps or a.steps < 1: print('BR_REFUSED --steps'); return 7
            os.makedirs(a.out, exist_ok=True); return 0 if train(a.out, a.steps, a.resume) else 8
        if not (a.ckpt_dir and a.step and a.run): print('BR_REFUSED sample needs --ckpt-dir --step --run'); return 7
        return 0 if sample(a.ckpt_dir, a.step, a.run, a.modes.split(','), a.out, a.seed) else 8
    except Exception as e:
        traceback.print_exc(); print('BR_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
