#!/usr/bin/env python3
"""phase2_locked20/p2_probe.py -- session 1 (2026-12-20): Phase 2 EXPLORATION probe (labelled exploration; no training, no optimiser, no model update).
M141 V step 200 (1542948; pinned ckpt) and an N spot check, on the train probe clip (run ..._1614, label train, not ho1) and the 8 old dev (val) runs.
Never test / ho1; never the future rows or labels (the audit record must show no future read).

Per run (the film-v2 state: FILM_TAG permutation, mirror noise, prefix rows, geometry A rows from ph_ref, carriers B0):
  head check     sp.head(sp.hn(st.h)) == st.o bit for bit (the 12 explicit read-outs are exactly head(LN(h)))
  lock           B = [1; W_head diag(gamma)] (13 x 256), Q its row-space basis (p2_core); the written rows' h = a + r
  variants       restricted rotation with a seeded random direction at theta 0.05 / 0.1 / 0.2 / 0.4 / 0.8 rad; the same-size FREE step along the raw
                 random direction (contrast); an UNTRAINED corrector's proposal with the read-back e of the snapshot (plumbing only, no effect claimed)
  measured       read-out drift on the real head (float32) and through pst_core.decode (dp, vel, left, ddep); |dh|/|h|; written change |dU_R|/|U_R|
                 (float32) and the bf16 carrier change that reaches the renderer (proj_in(x)[src] + typ + add); next-step difference of the renderer
                 output (future rows) at the early / mid / late snapshots (steps 6 / 15 / 24 of the 30-step grid) of a native self-sampled trajectory
                 (sample noise TS.u32('dw20p12', 'sample', run, '0'); pure noise -> no true future anywhere)
  fork plumbing  (V, the probe run and the first dev run) my fork sampler with the native rows == h3rig.Rig.sample bit for bit; the native trajectory vs
                 the random restricted rotation (theta 0.4) from the mid snapshot to step 30 -> both decoded (mp4 + lossless frames) for visibility
Outputs runs/lpd-s5/phase2_locked20/probe_v1/ (new): probe_<arm>.json, probe_rows.csv, vis/*.mp4 + .frames.npz.
Modes: selftest (CPU synthetic: p2_core + sampler; last line P2PROBE_SELFTEST_OK <n> checks) | run (GPU)."""
import os, sys, json, time, gc, csv, hashlib, argparse, traceback
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; HERE = DW + '/srcfield/handoff/phase2_locked20'
for p in (DW + '/srcfield/lpd', S5, S5 + '/clean_train_short_v1', S5 + '/clean_film_v2', DW + '/srcfield/handoff/backloss_check_v1', HERE):
    if p not in sys.path: sys.path.insert(0, p)
import p2_core as K
import backloss_check as BC
VERSION = 'phase2_locked20_probe_v1'
SELF = 'srcfield/handoff/phase2_locked20/p2_probe.py'
TAG = 'phase2_locked20/v1'; SEED_TAG = 'dw20p12'
OUT_ROOT = DW + '/runs/lpd-s5/phase2_locked20/'
NC, NL, P, NK = 5, 32, 252, 28
STEPS = 30; SNAPS = dict(early=6, mid=15, late=24); THETAS = (0.05, 0.1, 0.2, 0.4, 0.8)
RUN_DIR = DW + '/runs/lpd-s5/clean_train_short_v1/short_r1'
PINS = dict(accept='1fce3b4543b44c48a51d6c91bf89f2fce25f251aaf6c31e3e6216f502cc70986', calib='5750c10b059ff0e6004bf8702ac99f6cd109359ad9bc4708758cfbfc98da3a84',
            verify_json=DW + '/runs/lpd-s5/clean_train_short_v1/verify_1542860/verify_inputs.json', verify='33b66cc460c9c5d4e2f1949bb6518bbc09daeaae4443041ec5ce58d8bc2c32c7',
            ckpt=dict(V='c0c3e32f86facd24e92e7e754191d0be4f8e8bb77066b8cc29bad3b5b5efdbad', N='eb794a737ddf2ae7bf32ef0ea8619249006642be1919d5f5f74d71dcf9211aba'),
            film_py='5578d297692aef2e7f2f84f541c950b849d03d660f5953594bcb1fc338286061', backloss_py='af13162d', ho1_list=DW + '/data/nvsynth/nvx/lists/md5_heldout_nv.txt')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def tdig(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Sampler:
    """h3rig.Rig.sample (anchor None, audio 'zero') split into steps so a trajectory can fork: same sigma grid, same draw, same held context"""
    def __init__(self, rig, x0_ctx, gen, steps=STEPS):
        import h3rig as H3
        if getattr(rig, 'anchor', None) is not None: raise ValueError('anchor not supported')
        self.rig, self.sig = rig, H3.sigma_grid(steps); self.steps = steps; self.eps, self.na = rig.draw(gen); self.x0c = x0_ctx
        self.held = H3.CTX_T * x0_ctx + (1.0 - H3.CTX_T) * self.eps[:NC * P]

    def start(self): return self.eps.clone()

    def forward(self, Rf, x, i, R):
        """the forward of step i on state x (context rows set to held first, in place, as rig.sample does) -> pv"""
        s = self.sig[i]; sa = self.rig.audio_sigma(s); x[:NC * P] = self.held; return Rf(x, sa * self.na, s, sa, R)

    def update(self, x, i, pv):
        s, s2 = self.sig[i], self.sig[i + 1]; x[NC * P:] = x[NC * P:] + (s - s2) * pv[NC * P:]

    def run(self, Rf, x, i0, i1, R, cb=None):
        for i in range(i0, i1):
            pv = self.forward(Rf, x, i, R)
            if cb is not None: cb(i, x, pv)
            self.update(x, i, pv)
        return x

    def finish(self, x):
        if not bool(torch.isfinite(x).all()): raise ValueError('non-finite sample')
        x = x.clone(); x[:NC * P] = self.x0c; return x


def selftest():
    import types, h3rig as H3
    good = K.selftest(verbose=True); ok = [('p2_core_selftest', good)]

    def case(name, g_, info=''):
        ok.append((name, bool(g_))); print('%s %s %s' % ('ok' if g_ else 'FAIL', name, info), flush=True)
    g = torch.Generator().manual_seed(9)
    frig = types.SimpleNamespace(dev=torch.device('cpu'), anchor=None, audio_sigma=lambda s: 0.5 * s)
    frig.draw = lambda gen: (torch.randn(NL * P, 96, generator=gen), torch.randn(6, 32, generator=gen))
    frig.forward = lambda video, audio, sv, sa, grad=False: (torch.tanh(video * 0.9 + sv), None); xc = torch.randn(NC * P, 96, generator=g)
    xref = H3.Rig.sample(frig, xc, torch.Generator().manual_seed(5), 8)
    Rf = lambda video, audio, sv, sa, R: torch.tanh(video * 0.9 + sv) + (0 if R is None else R)
    S = Sampler(frig, xc, torch.Generator().manual_seed(5), 8); x = S.run(Rf, S.start(), 0, 8, None); case('sampler_equals_h3rig_sample', torch.equal(S.finish(x), xref))
    S2 = Sampler(frig, xc, torch.Generator().manual_seed(5), 8); x = S2.run(Rf, S2.start(), 0, 4, None); xa = S2.run(Rf, x.clone(), 4, 8, None); xb = S2.run(Rf, x.clone(), 4, 8, 0.01)
    case('fork_native_branch_equals_full', torch.equal(S2.finish(xa), xref) and not torch.equal(S2.finish(xb), xref))
    bad = [n for n, g_ in ok if not g_]
    print('P2PROBE_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- GPU
def EXTRA_MODS(FM):
    return {'__main__': SELF, 'film': FM.SELF, 'p2_core': 'srcfield/handoff/phase2_locked20/p2_core.py', 'backloss_check': 'srcfield/handoff/backloss_check_v1/backloss_check.py'}


def setup(arm):
    import film as FM
    TS = FM.TS
    if sha256_file(os.path.join(DW, FM.SELF)) != PINS['film_py']: raise RuntimeError('film.py is not the pinned file')
    flags = TS.set_flags(); nthr = TS.thread_gate()
    cfg = TS.run_config(dict(arm=arm, write_mode='A', seed=0, steps=200, ckpt_steps=(50, 100, 150, 200))); bind, _ = TS.bind_check(PINS['verify_json'], PINS['verify'], cfg)
    FM.lock_accept(os.path.join(RUN_DIR, 'accept', 'accept.json'), PINS['accept'], RUN_DIR); ck, ck_sha = FM.final_ckpt(RUN_DIR, arm, cfg, PINS['ckpt'][arm])
    ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, target_index=TS.TARGET_INDEX, target_index_sha=TS.TARGET_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
    rd = TS.RealData(ext, 'A'); data = TS.Audited(rd); model = TS.Model(TS.real_rig(ext), cfg)
    aud = TS.import_audit(EXTRA_MODS(FM)); cons = TS.audit_consistent(aud, bind['code_hashes'])
    if not cons['ok']: raise RuntimeError('loaded modules not the bound files: %s %s' % (cons['problems'], cons['sha_mismatch']))
    TS.load_calib(model, os.path.join(RUN_DIR, 'calib.pt'), PINS['calib']); TS.load_ckpt(model, data, ck, ck_sha)
    for p in list(model.T.parameters()) + list(model.sp.parameters()) + list(model.inj.parameters()) + list(model.R.parameters()): p.requires_grad_(False)
    return FM, TS, rd, data, model, dict(ckpt=ck, ckpt_sha=ck_sha, flags=flags, threads=nthr, imports=aud)


def isolate(TS, rd, runs):
    ho1 = set(l.strip() for l in open(PINS['ho1_list']) if l.strip()); lab = {x['run']: x['label'] for x in rd.identity}; out = {}
    for r in runs:
        idn = rd.ident(r); inho1 = ('nv_' + r) in ho1 or idn['stem'] in ho1 or r in ho1
        if lab.get(r) not in ('train', 'val') or inho1: raise RuntimeError('run isolation failed: %s label %s ho1 %s' % (r, lab.get(r), inho1))
        out[r] = dict(label=lab[r], in_ho1=inho1)
    return out


def state_rows(FM, TS, model, data, run):
    """the film-v2 state of a run -> e, st, R (geometry A), h_rows, o_rows, toks, xy"""
    import pst_render as PR
    CA = TS.CA; c = model.cfg; e = TS.state_entry(model, data, run)
    perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(TS.u32(FM.FILM_TAG, 'perm', run)))[:e['B']].to(model.dev)
    with torch.no_grad():
        st = CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], int(c['nref']), perm)
        ph_ref = data.ph_ref(run, e['body_ids'], e['q_np']).to(model.dev); R = CA.make_rows(model.inj, st, e['q'], model.geo, c['write_mode'], ph_ref, e['carrier'])
    toks = PR.body_tokens(np.full(P, -1), e['q'].detach().cpu(), torch.arange(len(e['q']))); x, y = BC.row_xy(toks, ph_ref, e['q'], R['bi'], R['ki'])
    return e, st, R, st['h'][R['bi'], R['ki']].detach().float(), x, y


def decode_drift(PC, st, q, bi, ki, o_rows_new):
    o2 = st['o'].clone(); o2[bi, ki] = o_rows_new.to(o2.dtype); d0 = PC.decode(st['o'], st['ph_in'], q); d1 = PC.decode(o2, st['ph_in'], q)
    return {n: float((a.double() - b.double()).abs().max()) for n, a, b in zip(('dp', 'vel', 'left', 'ddep', 'ph_out'), d1, d0)}


def run_arm(arm, runs, out, n_vis, rows_csv):
    import pst_core as PC
    FM, TS, rd, data, model, meta = setup(arm); t0 = time.time(); dig0 = model.digests(); sp = model.sp
    probe = TS.probe_clip(model, data)['run']; runs = [probe] + [r for r in runs if r != probe]; iso = isolate(TS, rd, runs); data.take(); vis_runs = set(runs[:n_vis])
    Bm = K.lock_matrix(sp.head.weight, sp.hn.weight); Q, rk, Ssv = K.row_basis(Bm); Qd = Q.to(model.dev); W = model.inj.U.weight.detach()
    print('P2_START arm %s step %d runs %d lock rank %d hn eps %g | probe %s' % (arm, model.step, len(runs), rk, sp.hn.eps, probe), flush=True)
    Rf = lambda video, audio, sv, sa, Rr: model.R(video, audio, sv, sa, Rr, None, False)
    recs = []
    for run in runs:
        tr = time.time()
        with torch.no_grad():
            e, st, R, h, xr, yr = state_rows(FM, TS, model, data, run); bi, ki = R['bi'], R['ki']
            o_chk = sp.head(sp.hn(st['h'])); head_exact = bool(torch.equal(o_chk, st['o'])); o_rows = st['o'][bi, ki].float()
            a, r = K.split(h, Qd); rec = dict(run=run, label=iso[run]['label'], B=int(e['B']), n_rows=int(len(bi)), head_is_head_LN_h=head_exact,
                                               r_share=float(r.norm() ** 2 / h.double().norm() ** 2), B_r_max=float((r @ Bm.to(r.device).T).abs().max()), add_native_equal=bool(torch.equal(model.inj.U(h), R['add'])))
            x0c = TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(model.dev)
            gen = torch.Generator(device=model.dev); gen.manual_seed(TS.u32(SEED_TAG, 'sample', run, '0')); S = Sampler(model.rig, x0c, gen)
            snaps = {}; x = S.start(); last = max(SNAPS.values())

            def cb(i, xx, pv):
                for nm, si in SNAPS.items():
                    if i == si: snaps[nm] = dict(x=xx.clone(), pv=pv.clone(), sigma=S.sig[i], step=i)
            S.run(Rf, x, 0, last + 1, R, cb)
            g = torch.Generator().manual_seed(TS.u32(TAG, 'rand', run)); d_rand = K.random_dirs(len(h), h.shape[1], g, model.dev)
            Kc = K.Corrector(alpha=0.1, seed=TS.u32(TAG, 'untrained')).to(model.dev)
            variants = {}
            for th in THETAS:
                hn_, inf = K.rotate(h, d_rand, Qd, theta=torch.full((len(h),), th, dtype=torch.float64)); variants['rot_rand_%g' % th] = (hn_, inf)
            h02 = variants['rot_rand_0.2'][0]; step = (h02.double() - h.double()).norm(dim=-1, keepdim=True)
            hfree = (h.double() + step * d_rand / d_rand.norm(dim=-1, keepdim=True)).float(); variants['free_rand_same_size_as_0.2'] = (hfree, None)
            xh_mid = BC.x0_hat(snaps['mid']['x'][NC * P:], snaps['mid']['pv'][NC * P:], snaps['mid']['sigma']).detach(); e_mid = BC.bilinear_read(xh_mid, ki, xr, yr)
            dK = Kc(h, e_mid, snaps['mid']['sigma']); variants['rot_untrained_corrector_mid'] = K.rotate(h, dK, Qd); variants['free_untrained_corrector_mid'] = ((h + dK).float(), None)
            c_nat = BC.carrier(model, snaps['mid']['x'], R); vr = {}
            for nm, (hn_, inf) in variants.items():
                add2 = model.inj.U(hn_.float()); R2 = BC.with_add(R, add2); o2 = sp.head(sp.hn(hn_.float()))
                v = dict(dh_rel=float((hn_.double() - h.double()).norm() / h.double().norm()), readout=K.drift(o2, o_rows), decode=decode_drift(PC, st, e['q'], bi, ki, o2),
                         B_drift_f64=float(((hn_.double() - h.double()) @ Bm.to(h.device).T).abs().max()), write_rel_f32=float((add2 - R['add']).double().norm() / R['add'].double().norm()),
                         carrier_bf16=BC.cdelta(BC.carrier(model, snaps['mid']['x'], R2), c_nat),
                         theta_mean=float(inf['theta'].mean()) if inf is not None else None, degenerate=int(inf['degenerate'].sum()) if inf is not None else None, next_step={})
                for sn, sd in snaps.items():
                    xs = sd['x'].clone(); pv2 = S.forward(Rf, xs, sd['step'], R2); v['next_step'][sn] = dict(sigma=sd['sigma'], rel=float((pv2[NC * P:] - sd['pv'][NC * P:]).double().norm() / sd['pv'][NC * P:].double().norm()))
                vr[nm] = v
                rows_csv.append(dict(arm=arm, run=run, label=iso[run]['label'], variant=nm, dh_rel=v['dh_rel'], readout_max_abs=v['readout']['max_abs'], readout_rel=v['readout']['rel'],
                                     decode_dp_max=v['decode']['dp'], write_rel=v['write_rel_f32'], carrier_bf16_changed=v['carrier_bf16']['changed_fraction'], carrier_bf16_rel=v['carrier_bf16']['rel'],
                                     next_early=v['next_step']['early']['rel'], next_mid=v['next_step']['mid']['rel'], next_late=v['next_step']['late']['rel'], theta_mean=v['theta_mean'], degenerate=v['degenerate']))
                print('P2_VAR %s %s %-30s dh %.3g | readout max %.3g (ref %.3g) dp %.3g | write %.3g bf16 rel %.3g chg %.3f | next e/m/l %.3g %.3g %.3g' % (
                    arm, run[-24:], nm, v['dh_rel'], v['readout']['max_abs'], v['readout']['max_abs_ref'], v['decode']['dp'], v['write_rel_f32'], v['carrier_bf16']['rel'],
                    v['carrier_bf16']['changed_fraction'], v['next_step']['early']['rel'], v['next_step']['mid']['rel'], v['next_step']['late']['rel']), flush=True)
            rec['variants'] = vr; rec['snap_sigma'] = {k: v['sigma'] for k, v in snaps.items()}
            if run in vis_runs:
                gen2 = torch.Generator(device=model.dev); gen2.manual_seed(TS.u32(SEED_TAG, 'sample', run, '0'))
                def fwd(video, audio, sv, sa, grad=False): return model.R(video, audio, sv, sa, R, None, False), None
                model.rig.forward = fwd
                try: xref = model.rig.sample(x0c, gen2, STEPS)
                finally: del model.rig.forward
                gen3 = torch.Generator(device=model.dev); gen3.manual_seed(TS.u32(SEED_TAG, 'sample', run, '0')); S3 = Sampler(model.rig, x0c, gen3)
                xf = S3.run(Rf, S3.start(), 0, SNAPS['mid'], R); xa = S3.finish(S3.run(Rf, xf.clone(), SNAPS['mid'], STEPS, R))
                RB = BC.with_add(R, model.inj.U(variants['rot_rand_0.4'][0].float())); xb = S3.finish(S3.run(Rf, xf.clone(), SNAPS['mid'], STEPS, RB))
                fk = dict(native_fork_equals_rig_sample=bool(torch.equal(xa, xref)), rand04_vs_native_final_rel=float((xb[NC * P:] - xa[NC * P:]).double().norm() / xa[NC * P:].double().norm()))
                os.makedirs(os.path.join(out, 'vis'), exist_ok=True); fk['files'] = {}
                for tag_, xx in (('A_native', xa), ('B_rand_rot0.4_mid', xb)):
                    fr = FM.as_uint8(model.rig.decode(xx)); nm = '%s__%s__%s' % (arm, run, tag_)
                    fk['files'][tag_] = dict(mp4=nm + '.mp4', mp4_sha256=FM.write_mp4(os.path.join(out, 'vis', nm + '.mp4'), fr), frames_sha256=hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest())
                    np.savez_compressed(os.path.join(out, 'vis', nm + '.frames.npz'), frames=fr); fr = None
                rec['fork_plumbing'] = fk; print('P2_FORK %s %s native==rig.sample %s rand0.4 final rel %.4g' % (arm, run, fk['native_fork_equals_rig_sample'], fk['rand04_vs_native_final_rel']), flush=True)
        rec['sec'] = round(time.time() - tr, 1); recs.append(rec); snaps = None; gc.collect(); torch.cuda.empty_cache()
        print('P2_RUN %s %s head_exact %s rows %d r_share %.4f |Br| %.2g add_equal %s (%.0fs)' % (arm, run, head_exact, rec['n_rows'], rec['r_share'], rec['B_r_max'], rec['add_native_equal'], rec['sec']), flush=True)
    ra = data.take(); fut = [m for d in ra['calls'].values() for m in d if m in ('future_rows', 'object_loss', 'n_obj')]
    checks = dict(head_exact_all=all(r['head_is_head_LN_h'] for r in recs), add_native_all=all(r['add_native_equal'] for r in recs), no_future_read=not fut, model_unchanged=model.digests() == dig0,
                  fork_native_equals=all(r['fork_plumbing']['native_fork_equals_rig_sample'] for r in recs if 'fork_plumbing' in r), lock_rank_13=rk == 13)
    res = dict(version=VERSION, label='EXPLORATION (no training; untrained corrector rows are plumbing only)', arm=arm, step=model.step, runs=runs, isolation=iso, lock=dict(rank=rk, sv=[float(s) for s in Ssv]),
               snaps=SNAPS, thetas=THETAS, records=recs, checks=checks, ok=all(checks.values()), read_audit=ra, ckpt=dict(path=meta['ckpt'], sha256=meta['ckpt_sha']), flags=meta['flags'],
               imports=meta['imports'], self_sha256=sha256_file(os.path.join(DW, SELF)), core_sha256=sha256_file(os.path.join(HERE, 'p2_core.py')), sec=round(time.time() - t0, 1),
               peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'))
    p = os.path.join(out, 'probe_%s.json' % arm)
    with open(p + '.tmp', 'w') as f: json.dump(res, f, indent=1, sort_keys=True)
    os.replace(p + '.tmp', p); print('P2_ARM_DONE %s ok=%s checks %s sha256=%s' % (arm, res['ok'], json.dumps(checks, sort_keys=True), sha256_file(p)), flush=True)
    del model; gc.collect(); torch.cuda.empty_cache(); return res['ok']


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'run')); ap.add_argument('--out'); ap.add_argument('--arm', choices=('V', 'N'))
    ap.add_argument('--n-runs', type=int, default=8); ap.add_argument('--n-vis', type=int, default=0)
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)): print('P2_REFUSED out must be under %s' % OUT_ROOT); return 7
        os.makedirs(a.out, exist_ok=True)
        if os.path.lexists(os.path.join(a.out, 'probe_%s.json' % a.arm)): print('P2_REFUSED probe_%s.json exists' % a.arm); return 2
        import film as FM
        TS = FM.TS; ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
        val = list(FM.FilmData(ext).val_runs)[:a.n_runs]; rows = []
        ok = run_arm(a.arm, val, a.out, a.n_vis, rows); cp = os.path.join(a.out, 'probe_rows_%s.csv' % a.arm)
        with open(cp, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
        print('P2_DONE %s arm=%s rows=%d csv_sha256=%s' % ('OK' if ok else 'CHECK_FAILED', a.arm, len(rows), sha256_file(cp)), flush=True)
        return 0 if ok else 8
    except Exception as e:
        traceback.print_exc(); print('P2_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
