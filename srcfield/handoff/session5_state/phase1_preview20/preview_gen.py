#!/usr/bin/env python3
"""phase1_preview20/preview_gen.py -- session 5 (2026-12-20, Dynamic World Phase 1: can the denoised draft x0_hat detect physical errors early?).
Inference only on M141 (clean short run 1542948, step-200 checkpoints V / N, pinned); no training, no optimiser, no model update (digests).
Reused read-only: clean_film_v2/film.py (prefix-only FilmData: every future / label reader refuses; the state path under train_short's read
audit), backloss_check_v1 (x0_hat = x_sigma + sigma v of h3rig's parameterisation; bilinear_read; the write position row_xy / rows_from_xy).

GEN (mode gen): per run of the run list (select_runs.py; only the run NAMES are read here, never its labels) and per seed index i:
  fixed across seeds   prefix rows, mirror (state) noise, permutation TS.u32(film.FILM_TAG, 'perm', run), state rollout, geometry-A rows
                       (ph_ref, prefix-only ridge), written content U_R(h)  -- checked equal by digest across the seeds of a run
  per seed             sample noise: torch.Generator(cuda).manual_seed(TS.u32('dw20p12', 'sample', run, str(i))) drawn as h3rig.Rig.draw
  sampler              h3rig.Rig.sample line for line (30 steps, official grid, context rows re-set each step); pure noise at sigma 1, no true
                       future anywhere. The loop is checked bit for bit against Rig.sample on the wiring run (an old dev run, seed 0) first.
  captures             x0_hat = x + sigma_i pv (future rows, float32) at every step i; stored in full at CAP_STEPS = {6, 15, 24} (session 1's
                       Phase-2 snapshots) and the early / mid / late steps chosen BY ACTUAL SIGMA: the grid step whose sigma is nearest to 0.9 / 0.6 /
                       0.3 (computed from h3rig.sigma_grid(30) at run time and recorded; expected 17 / 27 / 29). The read-back e of every written
                       row (bilinear, at the row's own write position) at ALL 30 steps (float16 archive; exact float32 recomputable from x0hat).
  products             final.mp4 + final.frames.npz (lossless uint8), draft_{early,mid,late}.mp4 (decoded x0_hat with the clean context rows),
                       x0hat.npz, e_steps.npz, sample.json; per run rows.npz (bi, ki, body id, write position x / y in tokens, h of the rows) and run.json
CONTROLS (mode controls; seed 0 only; separate job): from switch step s in SWITCH onward the rows change, before s they are native:
  write_off   R = None (nothing written) from s       coord_shift  every body's write positions k >= 1 moved by SHIFT tokens (rows rebuilt with
  make_rows on the shifted ph_ref; content unchanged) from s. Measured on the final frames against the native final of the same seed: per-frame
  exact MAE (uint8) in the generated frames 17..106 and inside discs around the native / shifted write positions. -> the revisable window.
  --privileged adds coord_gt (write positions = the TRUE future positions q + D from the geometry labels; PRIVILEGED, uses the future; listed
  apart, never mixed with the main results) from s in (0, early).
Modes: selftest (CPU synthetic; last line P1GEN_SELFTEST_OK <n> checks) | gen | controls (GPU)."""
import os, sys, json, time, gc, hashlib, argparse, traceback
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; BCD = DW + '/srcfield/handoff/backloss_check_v1'
for p in (DW + '/srcfield/lpd', S5, S5 + '/clean_train_short_v1', S5 + '/clean_film_v2', BCD):
    if p not in sys.path: sys.path.insert(0, p)
VERSION = 'phase1_preview20/preview_gen_v1'
SELF = 'srcfield/handoff/session5_state/phase1_preview20/preview_gen.py'
BC_SELF = 'srcfield/handoff/backloss_check_v1/backloss_check.py'
SEED_TAG = 'dw20p12'
NC, NL, P, GH, GW, NK = 5, 32, 252, 12, 21, 28
NFU = NL - NC
STEPS = 30
CAP_FIXED = (6, 15, 24)
SIG_TARGETS = dict(early=0.9, mid=0.6, late=0.3)
SWITCH = (0, 6, 15, 17, 24, 27, 29)
SHIFT = (2.0, 0.0)
PREFIX_LAST, NFRAMES, TOKPX = 16, 107, 32.0
RUN_DIR = DW + '/runs/lpd-s5/clean_train_short_v1/short_r1'
OUT_ROOT = DW + '/runs/lpd-s5/phase1_preview20/'
PINS = dict(accept='1fce3b4543b44c48a51d6c91bf89f2fce25f251aaf6c31e3e6216f502cc70986', calib='5750c10b059ff0e6004bf8702ac99f6cd109359ad9bc4708758cfbfc98da3a84',
            verify_json=DW + '/runs/lpd-s5/clean_train_short_v1/verify_1542860/verify_inputs.json', verify='33b66cc460c9c5d4e2f1949bb6518bbc09daeaae4443041ec5ce58d8bc2c32c7',
            ckpt=dict(V='c0c3e32f86facd24e92e7e754191d0be4f8e8bb77066b8cc29bad3b5b5efdbad', N='eb794a737ddf2ae7bf32ef0ea8619249006642be1919d5f5f74d71dcf9211aba'),
            film_py='5578d297692aef2e7f2f84f541c950b849d03d660f5953594bcb1fc338286061', backloss_py='af13162d9918518e2c692833ab887d42182abf9e81e63167a9332672b553e730')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def sha_bytes(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def seed_of(run, i): return u32(SEED_TAG, 'sample', run, str(int(i)))


def cap_steps(sig):
    """{name: step}: CAP_FIXED as s1_<step>, and early / mid / late = the step (< STEPS) whose sigma is nearest to the target (ties: the earlier step)"""
    out = {'s1_%02d' % s: s for s in CAP_FIXED}
    for nm, t in SIG_TARGETS.items(): out[nm] = min(range(STEPS), key=lambda i: (abs(sig[i] - t), i))
    return out


def write_new_json(path, obj):
    if os.path.lexists(path): raise FileExistsError(path)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path); return sha256_file(path)


def save_npz_new(path, **arrs):
    if os.path.lexists(path): raise FileExistsError(path)
    tmp = path[:-4] + '.tmp.npz'; np.savez_compressed(tmp, **arrs); os.replace(tmp, path); return sha256_file(path)


def mae_frames(a, b):
    if a.shape != b.shape: raise ValueError('frame shapes differ')
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).reshape(len(a), -1).mean(1)


def disc_mask(xs, ys, r, H=384, W=672):
    """union of discs (pixel radius r) around token positions (x, y) -> (H, W) bool"""
    m = np.zeros((H, W), bool)
    for x, y in zip(xs, ys):
        cx, cy = float(x) * TOKPX, float(y) * TOKPX
        x0, x1, y0, y1 = max(0, int(np.floor(cx - r))), min(W, int(np.ceil(cx + r)) + 1), max(0, int(np.floor(cy - r))), min(H, int(np.ceil(cy + r)) + 1)
        if x0 >= x1 or y0 >= y1: continue
        yy, xx = np.mgrid[y0:y1, x0:x1]; m[y0:y1, x0:x1] |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return m


def shift_ph(ph, d):
    """ph (B, NK, 2): k >= 1 moved by d tokens, k = 0 (= q) unchanged bitwise"""
    out = ph.clone(); out[:, 1:, 0] += float(d[0]); out[:, 1:, 1] += float(d[1]); return out


def loop(rig, R_fwd, x0_ctx, gen, steps, rows_at, on_step=None):
    """h3rig.Rig.sample (anchor None, audio 'zero') line for line with the renderer R_fwd(video, audio, s, sa, R); rows_at(i) gives the rows of
    step i; on_step(i, sigma, x0_hat (future rows, float32, detached)) after each forward -> final x (context rows = x0_ctx)"""
    import h3rig as H3
    if getattr(rig, 'anchor', None) is not None: raise ValueError('anchor not supported')
    sig = H3.sigma_grid(steps); eps, na_ = rig.draw(gen); x = eps.clone(); held = H3.CTX_T * x0_ctx + (1.0 - H3.CTX_T) * eps[:NC * P]
    with torch.no_grad():
        for i in range(steps):
            s, s2 = sig[i], sig[i + 1]; sa = rig.audio_sigma(s); x[:NC * P] = held
            pv = R_fwd(x, sa * na_, s, sa, rows_at(i))
            if on_step is not None: on_step(i, s, (x[NC * P:] + float(s) * pv[NC * P:]).detach().float())
            x[NC * P:] = x[NC * P:] + (s - s2) * pv[NC * P:]
        if not bool(torch.isfinite(x).all()): raise ValueError('non-finite sample')
        x[:NC * P] = x0_ctx
    return x


# ---------------------------------------------------------------- synthetic self-test (CPU)
def selftest():
    import types, h3rig as H3, backloss_check as BC, train_short as TS
    ok = []; g = torch.Generator().manual_seed(7)

    def case(name, good, info=''):
        ok.append((name, bool(good))); print('CASE %s %s %s' % (name, 'ok' if good else 'FAIL', info), flush=True)
    case('seed_convention_equals_TS_u32', seed_of('runX', 2) == TS.u32('dw20p12', 'sample', 'runX', '2') and seed_of('runX', 0) != seed_of('runX', 1), str(seed_of('runX', 2)))
    sig = H3.sigma_grid(STEPS); cs = cap_steps(sig)
    case('capture_steps_by_sigma', (cs['early'], cs['mid'], cs['late']) == (17, 27, 29) and cs['s1_06'] == 6 and abs(sig[17] - 0.9) < 0.01 and abs(sig[29] - 0.293) < 0.01,
         json.dumps({k: [v, round(sig[v], 4)] for k, v in cs.items()}))
    frig = types.SimpleNamespace(dev=torch.device('cpu'), anchor=None, na_rows=6, audio_sigma=lambda s: 0.5 * s)
    frig.draw = lambda gen: (torch.randn(NL * P, 96, generator=gen), torch.randn(6, 32, generator=gen))
    frig.forward = lambda video, audio, sv, sa, grad=False: (torch.tanh(video * 0.9 + sv), None)
    xc = torch.randn(NC * P, 96, generator=g); xref = H3.Rig.sample(frig, xc, torch.Generator().manual_seed(5), 6)
    Rf = lambda video, audio, sv, sa, R: torch.tanh(video * 0.9 + sv) + (0 if R is None else R)
    caps = {}
    xm = loop(frig, Rf, xc, torch.Generator().manual_seed(5), 6, lambda i: None, lambda i, s, xh: caps.__setitem__(i, (s, xh.clone())))
    case('loop_equals_h3rig_sample_bitwise', torch.equal(xm, xref))
    xs = {}
    def rec_x(i, s, xh): xs[i] = xh
    xprev = {}
    def Rf2(video, audio, sv, sa, R):
        xprev[sv] = video[NC * P:].clone(); return Rf(video, audio, sv, sa, R)
    loop(frig, Rf2, xc, torch.Generator().manual_seed(5), 6, lambda i: None, rec_x)
    s3 = H3.sigma_grid(6)[3]
    case('capture_is_x_plus_sigma_v', torch.equal(xs[3], xprev[s3] + float(s3) * torch.tanh(xprev[s3] * 0.9 + s3)) and torch.equal(xs[3], caps[3][1]) and caps[3][0] == s3)
    seen = []
    loop(frig, lambda v, a, sv, sa, R: (seen.append(R), Rf(v, a, sv, sa, R))[1], xc, torch.Generator().manual_seed(5), 6, lambda i: 0.0 if i < 4 else 0.01)
    case('rows_switch_at_step', seen == [0.0] * 4 + [0.01] * 2, str(seen))
    xw = loop(frig, Rf, xc, torch.Generator().manual_seed(5), 6, lambda i: 0.0 if i < 4 else 0.01)
    case('switched_rows_change_result_only_after', not torch.equal(xw, xref))
    ph = torch.rand(3, NK, 2, generator=g) * 10; ph[:, 0] = torch.rand(3, 2, generator=g); sp = shift_ph(ph, SHIFT)
    case('shift_moves_k_ge_1_only', torch.equal(sp[:, 0], ph[:, 0]) and torch.allclose(sp[:, 1:, 0] - ph[:, 1:, 0], torch.full_like(ph[:, 1:, 0], SHIFT[0])) and torch.equal(sp[:, 1:, 1], ph[:, 1:, 1]))
    a_, b_, c_ = torch.randn(3, 4, generator=g); grid = torch.zeros(NFU, GH, GW, 4)
    for k in range(NFU):
        for r in range(GH):
            for c in range(GW): grid[k, r, c] = a_ * (c + 0.5) + b_ * (r + 0.5) + c_ * k
    ki = torch.randint(1, NK, (40,), generator=g); xq = 0.5 + torch.rand(40, generator=g).double() * (GW - 1); yq = 0.5 + torch.rand(40, generator=g).double() * (GH - 1)
    want = a_[None] * xq.float()[:, None] + b_[None] * yq.float()[:, None] + c_[None] * (ki - 1).float()[:, None]
    case('reused_bilinear_read_exact_on_linear_field', float((BC.bilinear_read(grid.reshape(NFU * P, 4), ki, xq, yq) - want).abs().max()) < 1e-4)
    x0 = torch.randn(NL * P, 96, generator=g); eps = torch.randn(NL * P, 96, generator=g); fake = types.SimpleNamespace(dev=torch.device('cpu'))
    errs = [float((BC.x0_hat(H3.Rig.noised(fake, x0, eps, s)[NC * P:], (x0 - eps)[NC * P:], s) - x0[NC * P:]).abs().max()) for s in (0.9, 0.5, 0.1)]
    case('reused_x0_hat_inverts_noising', max(errs) < 1e-5, str(errs))
    m = disc_mask([1.0], [1.0], 5); m2 = disc_mask([1.0, 30.0], [1.0, 1.0], 5); case('disc_mask_centre_radius_offscreen', bool(m[32, 32]) and not bool(m[32, 38]) and int(m.sum()) == 81 and int(m2.sum()) == 81, str(int(m.sum())))
    fa = np.zeros((3, 2, 2, 3), np.uint8); fb = fa.copy(); fb[1] = 255; v = mae_frames(fa, fb); fb2 = fa.copy(); fb2[2] = 1
    case('mae_no_uint8_wrap', list(v) == [0.0, 255.0, 0.0] and list(mae_frames(fb2, fa)) == [0, 0, 1] and list(mae_frames(fa, fb2)) == [0, 0, 1])
    bad = [n for n, good in ok if not good]
    print('P1GEN_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- GPU
class Ctx:
    """model + prefix-only data of one arm (pins, bind, calibration, checkpoint, import audit, digests)"""
    def __init__(self, arm):
        import film as FM
        self.FM = FM; TS = FM.TS; self.TS = TS
        if sha256_file(os.path.join(DW, FM.SELF)) != PINS['film_py']: raise RuntimeError('film.py is not the pinned file')
        if sha256_file(os.path.join(DW, BC_SELF)) != PINS['backloss_py']: raise RuntimeError('backloss_check.py is not the pinned file')
        import backloss_check as BC
        self.BC = BC
        self.flags = TS.set_flags(); self.nthr = TS.thread_gate()
        cfg = TS.run_config(dict(arm=arm, write_mode='A', seed=0, steps=200, ckpt_steps=(50, 100, 150, 200))); bind, _ = TS.bind_check(PINS['verify_json'], PINS['verify'], cfg)
        FM.lock_accept(os.path.join(RUN_DIR, 'accept', 'accept.json'), PINS['accept'], RUN_DIR); ck, ck_sha = FM.final_ckpt(RUN_DIR, arm, cfg, PINS['ckpt'][arm])
        ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
        self.fd = FM.FilmData(ext); self.data = TS.Audited(self.fd)
        self.model = TS.Model(TS.real_rig(dict(model_dir=TS.MODEL_DIR)), cfg)
        self.aud = TS.import_audit({'__main__': SELF, 'film': FM.SELF, 'backloss_check': BC_SELF}); cons = TS.audit_consistent(self.aud, bind['code_hashes'])
        if not cons['ok']: raise RuntimeError('loaded modules are not the bound files: %s %s' % (cons['problems'], cons['sha_mismatch']))
        TS.load_calib(self.model, os.path.join(RUN_DIR, 'calib.pt'), PINS['calib']); TS.load_ckpt(self.model, self.data, ck, ck_sha)
        for p in list(self.model.T.parameters()) + list(self.model.sp.parameters()) + list(self.model.inj.parameters()) + list(self.model.R.parameters()): p.requires_grad_(False)
        self.dig0 = self.model.digests(); self.arm = arm; self.ck = dict(path=ck, sha256=ck_sha, step=self.model.step)
        self.label = {x['run']: x['label'] for x in self.fd.identity}

    def state(self, run, ph_override=None):
        """the fixed (seed-independent) part of a run: state from the prefix, geometry-A rows from ph_ref (or an override), positions, h"""
        TS, FM, BC, model, data = self.TS, self.FM, self.BC, self.model, self.data; CA = TS.CA; import pst_render as PR
        e = TS.state_entry(model, data, run)
        perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(TS.u32(FM.FILM_TAG, 'perm', run)))[:e['B']].to(model.dev)
        with torch.no_grad():
            st = CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], int(model.cfg['nref']), perm)
            if e['B'] == 0: return dict(e=e, st=st, R=None, ph=None, x=None, y=None, h_rows=None, x0=TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(model.dev), perm=perm)
            ph = data.ph_ref(run, e['body_ids'], e['q_np']).to(model.dev) if ph_override is None else ph_override.to(model.dev)
            R = CA.make_rows(model.inj, st, e['q'], model.geo, model.cfg['write_mode'], ph, e['carrier'])
            toks = PR.body_tokens(np.full(P, -1), e['q'].detach().cpu(), torch.arange(len(e['q'])))
            x, y = BC.row_xy(toks, ph, e['q'], R['bi'], R['ki'])
            geo_ok = BC.rows_from_xy(toks, ph, e['q']) == list(zip(R['bi'].tolist(), R['ki'].tolist()))
            h_rows = st['h'][R['bi'], R['ki']].detach().float(); U_ok = bool(torch.equal(model.inj.U(h_rows), R['add']))
        x0 = TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(model.dev)
        return dict(e=e, st=st, R=R, ph=ph, x=x, y=y, h_rows=h_rows, geo_ok=geo_ok, U_ok=U_ok, x0=x0, perm=perm)

    def fwd(self):
        model = self.model; return lambda video, audio, sv, sa_, Rr: model.R(video, audio, sv, sa_, Rr, None, False)

    def digests(self, S):
        FM = self.FM; R = S['R']
        return dict(mirror=FM.tdig(S['e']['eps_m']), x0=FM.tdig(S['x0']), rows=FM.rows_digest(R), add=None if R is None or R.get('add') is None else FM.tdig(R['add']), h=FM.tdig(S['st']['h']),
                    B=int(S['e']['B']), nR=0 if R is None else int(len(R['src'])))


def decode_u8(ctx, rows):
    fr = ctx.FM.as_uint8(ctx.model.rig.decode(rows)); gc.collect(); torch.cuda.empty_cache(); return fr


def wiring_check(ctx, run):
    """my loop with the native rows == h3rig.Rig.sample (film's renderer override) bit for bit, seed 0 of an old dev run"""
    S = ctx.state(run); R = S['R']; model = ctx.model
    def fwd(video, audio, sv, sa_, grad=False): return model.R(video, audio, sv, sa_, R, None, False), None
    g1 = torch.Generator(device=model.dev); g1.manual_seed(seed_of(run, 0)); model.rig.forward = fwd
    try: xref = model.rig.sample(S['x0'], g1, STEPS)
    finally: del model.rig.forward
    g2 = torch.Generator(device=model.dev); g2.manual_seed(seed_of(run, 0)); xm = loop(model.rig, ctx.fwd(), S['x0'], g2, STEPS, lambda i: R)
    return dict(run=run, label=ctx.label[run], equal=bool(torch.equal(xm, xref)), max_abs=float((xm - xref).abs().max()))


def gen_run(ctx, run, seeds, out, cs):
    FM, BC = ctx.FM, ctx.BC; rd = os.path.join(out, ctx.arm, run); os.makedirs(rd)
    S = ctx.state(run); R = S['R']; dig = ctx.digests(S)
    if R is None: raise RuntimeError('%s: no written rows' % run)
    rows_sha = save_npz_new(os.path.join(rd, 'rows.npz'), bi=R['bi'].cpu().numpy(), ki=R['ki'].cpu().numpy(), body_id=np.asarray(S['e']['body_ids'])[R['bi'].cpu().numpy()],
                            x=S['x'].detach().cpu().double().numpy(), y=S['y'].detach().cpu().double().numpy(), h=S['h_rows'].cpu().numpy(), q=np.asarray(S['e']['q_np']),
                            ph_ref=S['ph'].detach().cpu().numpy(), body_ids=np.asarray(S['e']['body_ids']))
    full_steps = sorted(set(cs.values())); recs = []
    for i in seeds:
        sd = os.path.join(rd, 's%d' % i); os.makedirs(sd); t0 = time.time(); E = np.zeros((STEPS, len(R['src']), 96), np.float16); XH = {}; first = {}

        def on_step(k, s, xh):
            e = BC.bilinear_read(xh, R['ki'], S['x'], S['y']); E[k] = e.cpu().numpy().astype(np.float16)
            if k == 0: first['x0hat0'] = FM.tdig(xh)
            if k in full_steps: XH[k] = xh.cpu().numpy()
        g = torch.Generator(device=ctx.model.dev); g.manual_seed(seed_of(run, i))
        noise = torch.Generator(device=ctx.model.dev); noise.manual_seed(seed_of(run, i)); eps0, _ = ctx.model.rig.draw(noise); nd = FM.tdig(eps0[NC * P:]); eps0 = None
        x = loop(ctx.model.rig, ctx.fwd(), S['x0'], g, STEPS, lambda k: R, on_step); t_s = time.time() - t0
        xs_sha = save_npz_new(os.path.join(sd, 'x0hat.npz'), **{'step%02d' % k: v for k, v in XH.items()}); es_sha = save_npz_new(os.path.join(sd, 'e_steps.npz'), e=E)
        td = time.time(); fr = decode_u8(ctx, x); ff, qf = FM.frame_flags(fr, x, S['x0']), FM.quality_flags(fr)
        v_sha = FM.write_mp4(os.path.join(sd, 'final.mp4'), fr); f_sha = save_npz_new(os.path.join(sd, 'final.frames.npz'), frames=fr); fsha = sha_bytes(fr)
        lat_sha = save_npz_new(os.path.join(sd, 'final_latents.npz'), x=x[NC * P:].detach().cpu().numpy()); fr = None
        drafts = {}
        for nm in ('early', 'mid', 'late'):
            k = cs[nm]; rows = torch.cat([S['x0'], torch.from_numpy(XH[k]).to(S['x0'].device)], 0); frd = decode_u8(ctx, rows)
            drafts[nm] = dict(step=k, file='draft_%s.mp4' % nm, file_sha256=FM.write_mp4(os.path.join(sd, 'draft_%s.mp4' % nm), frd), frames_sha256=sha_bytes(frd), quality_flags=FM.quality_flags(frd)); frd = None
        t_d = time.time() - td
        rec = dict(version=VERSION, arm=ctx.arm, run=run, label=ctx.label[run], seed_index=int(i), seed=seed_of(run, i), seed_rule="TS.u32('dw20p12', 'sample', run, str(i))", noise_future=nd,
                   x0hat_step0=first['x0hat0'], fixed=dig, capture_steps=cs, x0hat_npz=dict(file='x0hat.npz', sha256=xs_sha, steps=full_steps), e_steps=dict(file='e_steps.npz', sha256=es_sha, dtype='float16', shape=list(E.shape)),
                   final=dict(file='final.mp4', file_sha256=v_sha, frames_npz='final.frames.npz', frames_npz_sha256=f_sha, frames_sha256=fsha, latents_npz_sha256=lat_sha, frame_flags=ff, quality_flags=qf),
                   drafts=drafts, sec=dict(sample=round(t_s, 1), decode=round(t_d, 1)), peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        rec['sha256'] = write_new_json(os.path.join(sd, 'sample.json'), rec); recs.append(rec); E = XH = x = None; gc.collect(); torch.cuda.empty_cache()
        print('P1_SAMPLE %s %s s%d seed %d sample %.0fs decode %.0fs flags %d quality %s' % (ctx.arm, run, i, rec['seed'], t_s, t_d, len(ff), qf), flush=True)
    same = all(r['fixed'] == recs[0]['fixed'] for r in recs) and len({r['noise_future'] for r in recs}) == len(recs)
    rr = dict(version=VERSION, arm=ctx.arm, run=run, label=ctx.label[run], seeds=list(seeds), fixed=dig, geometry_matches_rows=S['geo_ok'], U_R_h_rows_reproduces_add=S['U_ok'],
              fixed_equal_across_seeds_noise_distinct=same, rows_npz_sha256=rows_sha, n_rows=int(len(R['src'])), samples=[dict(seed_index=r['seed_index'], sha256=r['sha256'], frame_flags=r['final']['frame_flags']) for r in recs],
              ok=bool(same and S['geo_ok'] and S['U_ok'] and all(not r['final']['frame_flags'] for r in recs)))
    write_new_json(os.path.join(rd, 'run.json'), rr); print('P1_RUN %s %s ok=%s rows %d B %d seeds %s' % (ctx.arm, run, rr['ok'], rr['n_rows'], dig['B'], list(seeds)), flush=True); return rr


def controls_run(ctx, run, out, cs, privileged=False):
    FM = ctx.FM; rd = os.path.join(out, ctx.arm, run); os.makedirs(rd); S = ctx.state(run); R = S['R']
    if R is None: raise RuntimeError('%s: no written rows' % run)
    Ssh = ctx.state(run, ph_override=shift_ph(S['ph'], SHIFT)); Rsh = Ssh['R']
    conds = [('native', 0, lambda k: R)] + [('write_off', s, (lambda s_: lambda k: R if k < s_ else None)(s)) for s in SWITCH] + [('coord_shift', s, (lambda s_: lambda k: R if k < s_ else Rsh)(s)) for s in SWITCH]
    priv = None
    if privileged:
        sys.path.insert(0, DW + '/srcfield/handoff/session2_A/clean_geometry_v1'); import clean_geometry_loader as GL, pst_core as PC
        L = GL.open_loss(); sup = L._idsup[run]                                                     # PRIVILEGED: the true future (labels); this control only
        pos = np.asarray(sup['loss_pos'], np.int64); D = np.asarray(sup['targets']['D'], np.float32); q = np.asarray(S['e']['q_np'], np.float32)
        if not np.array_equal(np.asarray(sup['rows'], np.int64), np.asarray(S['e']['body_ids'], np.int64)): raise RuntimeError('privileged control: label rows differ from the prefix rows')
        if len(pos) != len(q): raise RuntimeError('privileged control needs every row matched')
        ph_gt = np.repeat(q[:, None], NK, 1).copy()
        for k in range(1, NK): ph_gt[pos, k] = q[pos] + D[:, PC.F1[k] - 1]
        Sgt = ctx.state(run, ph_override=torch.from_numpy(ph_gt)); Rgt = Sgt['R']; priv = dict(rows=int(len(Rgt['src'])), source='clean_geometry_loader.open_loss D (true future, held after leaving)')
        conds += [('coord_gt_PRIVILEGED', s, (lambda s_: lambda k: R if k < s_ else Rgt)(s)) for s in (0, cs['early'])]
    pos_n = (S['x'].cpu().numpy(), S['y'].cpu().numpy(), R['ki'].cpu().numpy()); pos_s = (Ssh['x'].cpu().numpy(), Ssh['y'].cpu().numpy(), Rsh['ki'].cpu().numpy())
    import pst_core as PC

    def masks(p):
        x, y, ki = p; out_ = {}
        for f in range(PREFIX_LAST + 1, NFRAMES):
            k = int(PC.FR_ROW[f - PREFIX_LAST - 1]); sel = ki == k; out_[f] = disc_mask(x[sel], y[sel], 12) if sel.any() else None
        return out_
    Mn, Ms = masks(pos_n), masks(pos_s); res = []; native = None
    for name, s, rows_at in conds:
        g = torch.Generator(device=ctx.model.dev); g.manual_seed(seed_of(run, 0)); t0 = time.time(); x = loop(ctx.model.rig, ctx.fwd(), S['x0'], g, STEPS, rows_at)
        fr = decode_u8(ctx, x); x = None; nm = '%s_s%02d' % (name, s); v_sha = FM.write_mp4(os.path.join(rd, nm + '.mp4'), fr); r = dict(cond=name, switch_step=s, file=nm + '.mp4', file_sha256=v_sha, frames_sha256=sha_bytes(fr))
        if name == 'native': native = fr; r['frames_npz_sha256'] = save_npz_new(os.path.join(rd, 'native.frames.npz'), frames=fr)
        else:
            v = mae_frames(fr, native); g_ = v[PREFIX_LAST + 1:]
            def regional(Mx):
                vals = [float(np.abs(fr[f].astype(np.int16) - native[f].astype(np.int16))[Mx[f]].mean()) for f in range(PREFIX_LAST + 1, NFRAMES) if Mx[f] is not None and Mx[f].any()]
                return round(float(np.mean(vals)), 4) if vals else None
            r.update(gen_mae=round(float(g_.mean()), 4), gen_mae_max=round(float(g_.max()), 4), prefix_mae=round(float(v[:PREFIX_LAST + 1].mean()), 4), identical_to_native=bool(np.array_equal(fr, native)),
                     mae_in_native_write_discs=regional(Mn), mae_in_shifted_write_discs=regional(Ms), per_frame=[round(float(a), 4) for a in v])
        r['sec'] = round(time.time() - t0, 1); res.append(r); fr = None
        print('P1_CTRL %s %s %s s%02d gen_mae %s native-disc %s shifted-disc %s %.0fs' % (ctx.arm, run, name, s, r.get('gen_mae'), r.get('mae_in_native_write_discs'), r.get('mae_in_shifted_write_discs'), r['sec']), flush=True)
    rr = dict(version=VERSION, mode='controls', arm=ctx.arm, run=run, label=ctx.label[run], seed_index=0, seed=seed_of(run, 0), shift_tokens=list(SHIFT), switch_steps=list(SWITCH), capture_steps=cs,
              rows_native=int(len(R['src'])), rows_shifted=int(len(Rsh['src'])), privileged=priv, results=res, fixed=ctx.digests(S))
    write_new_json(os.path.join(rd, 'controls.json'), rr); return rr


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'gen', 'controls')); ap.add_argument('--arm', choices=('V', 'N')); ap.add_argument('--runlist')
    ap.add_argument('--runlist-sha'); ap.add_argument('--set', choices=('quick', 'rest', 'all', 'names')); ap.add_argument('--runs', nargs='*'); ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2])
    ap.add_argument('--out'); ap.add_argument('--wiring-run'); ap.add_argument('--privileged', action='store_true'); a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)) or os.path.lexists(a.out): print('P1_REFUSED out must be a new folder under %s' % OUT_ROOT); return 7
        if not a.runlist or sha256_file(a.runlist) != a.runlist_sha: print('P1_REFUSED the run list is missing or not its pinned sha256'); return 7
        RL = json.load(open(a.runlist)); chosen, quick, old = RL['chosen_runs'], RL['quick_runs'], RL['old_dev_wiring']      # names only
        runs = dict(quick=quick, rest=[r for r in chosen if r not in quick], all=chosen, names=list(a.runs or []))[a.set]
        if a.set == 'names' and any(r not in chosen + old for r in runs): print('P1_REFUSED --runs must be in the run list'); return 7
        if not runs or len(set(runs)) != len(runs) or any(s < 0 for s in a.seeds) or len(set(a.seeds)) != len(a.seeds): print('P1_REFUSED runs / seeds'); return 7
        import h3rig as H3
        os.makedirs(a.out); cs = cap_steps(H3.sigma_grid(STEPS)); t0 = time.time()
        ctx = Ctx(a.arm); TS = ctx.TS
        ho1 = set(l.strip() for l in open(DW + '/data/nvsynth/nvx/lists/md5_heldout_nv.txt') if l.strip()); test = set(l.strip() for l in open(DW + '/data/nvsynth/mt3sub30/lists/heldout_sub_nv.txt') if l.strip())
        bad = [r for r in runs + ([a.wiring_run] if a.wiring_run else []) if r in ho1 or ('nv_' + r) in ho1 or r in test or ('nv_' + r) in test or r not in ctx.label]
        if bad: print('P1_REFUSED runs in test / ho1 or unknown: %s' % bad); return 7
        print('P1_START mode %s arm %s step %d threads %d ckpt %s | captures %s sigma %s | runs %s seeds %s' % (a.mode, a.arm, ctx.model.step, ctx.nthr, ctx.ck['sha256'][:16], json.dumps(cs),
              json.dumps({k: round(H3.sigma_grid(STEPS)[v], 4) for k, v in cs.items()}), runs, a.seeds), flush=True)
        wiring = None
        if a.wiring_run:
            if ctx.label[a.wiring_run] != 'val': print('P1_REFUSED the wiring run must be an old dev (val) run'); return 7
            wiring = wiring_check(ctx, a.wiring_run); print('P1_WIRING %s' % json.dumps(wiring), flush=True)
            if not wiring['equal']: raise RuntimeError('my loop differs from h3rig.Rig.sample: %s' % wiring)
        summ = []
        for r in runs:
            rr = gen_run(ctx, r, a.seeds, a.out, cs) if a.mode == 'gen' else controls_run(ctx, r, a.out, cs, a.privileged)
            summ.append(dict(run=r, ok=rr.get('ok', True)))
        unchanged = ctx.model.digests() == ctx.dig0
        rec = dict(version=VERSION, mode=a.mode, arm=a.arm, runs=runs, seeds=a.seeds if a.mode == 'gen' else [0], capture_steps=cs, sigma_grid=H3.sigma_grid(STEPS), wiring=wiring, summary=summ,
                   runlist=dict(path=os.path.relpath(a.runlist, DW), sha256=a.runlist_sha), no_update=unchanged, future_attempts=list(ctx.fd.future_attempts), privileged=bool(a.privileged),
                   ckpt=ctx.ck, film_py_sha256=PINS['film_py'], backloss_py_sha256=PINS['backloss_py'], self_sha256=sha256_file(os.path.join(DW, SELF)), imports=ctx.aud, read_audit=ctx.data.take(),
                   flags=ctx.flags, sec=round(time.time() - t0, 1), peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'))
        rec['ok'] = bool(unchanged and not ctx.fd.future_attempts and all(s['ok'] for s in summ))
        sha = write_new_json(os.path.join(a.out, '%s_%s.json' % (a.mode, a.arm)), rec)
        print('P1_DONE %s mode=%s arm=%s runs=%d sha256=%s' % ('OK' if rec['ok'] else 'CHECK_FAILED', a.mode, a.arm, len(runs), sha), flush=True); return 0 if rec['ok'] else 8
    except Exception as e:
        traceback.print_exc(); print('P1_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
