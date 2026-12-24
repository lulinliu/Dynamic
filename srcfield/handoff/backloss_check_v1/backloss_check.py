#!/usr/bin/env python3
"""backloss_check_v1/backloss_check.py -- session 1 (2026-12-20): a MINIMAL, independent, closed-loop GRADIENT check of a "back" feedback
module B on the clean short run's V step-200 checkpoint (1542948). Not training: no optimiser, no parameter of the model changes (digests checked),
nothing is saved but this record. Read-only imports of the M141 code (train_short / arms_core / pst_render / h3rig / clean_fm_target / film v2).

Loop (one locked TRAINING run of the smoke split, the train gate's probe clip; never dev / test / ho1; ho1 checked by name):
  1. x_sigma = clean_fm_target.fm_batch at sigma = 1 (FM noise seeded (TAG, fm, run)); at sigma = 1 its future rows are the noise itself
     (checked bit for bit: the true future does not enter the input). First forward (no grad) with the NATIVE rows R (U_R(h), geometry A).
  2. Coarse clean future from the real parameterisation (h3rig: x_sigma = (1 - sigma) x0 + sigma eps, v = x0 - eps):  x0_hat = x_sigma + sigma v_hat
     (future rows). DETACHED.
  3. Observation e per written row (b, k): bilinear read of x0_hat on future latent k at the SAME ph_ref position the row is written at (token
     units, the formula of pst_render.rrows, recomputed and checked against R's rows and rotary positions). No label, no true future.
  4. B(h, e, sigma): gated residual h_new = h + alpha * sigmoid(g(f)) * delta(f), f = [LN(h), LN(e), sigma, log sigma]; written through the
     ORIGINAL U_R: add_new = U_R(h_new) on the same rows; src / pos / bi / ki / carriers / mask untouched (same objects).
  5. Second forward with the SAME x_sigma, prefix, audio and sigma (grad on): L_back = mean (pv - (x0 - eps))^2 on the future rows -- the true FM
     target exists only at the loss end (the training run's future latents); the model's own video is never a target.
Checks (record 'checks'; ok = all): only the second FM gives finite non-zero gradients to every B parameter, to h_new (retain_grad) and to e (a
detached test leaf with requires_grad); x0_hat carries no graph; no model parameter requires / receives a gradient and the digests are unchanged;
disabled B reproduces the native add and the first forward bit for bit; U_R(h[bi, ki]) reproduces R['add'] bit for bit. Descriptive: alpha = 0
(the production init: identity) gradients; a mismatched observation (e permuted among bodies of the SAME k, same run) -> forward and gradients
against the correct one; the bf16 carrier change that actually reaches the renderer (proj_in(x)[src] + typ + add, its dtype); a directional
finite-difference check of the B gradient; deployment form: the sampler loop with feedback at an intermediate sigma (disabled feedback must
reproduce h3rig.Rig.sample bit for bit; an enabled untrained B is recorded descriptively only -- no effect is claimed).
Modes: selftest (CPU synthetic; last line BACKLOSS_SELFTEST_OK <n> checks) | run (GPU)."""
import os, sys, json, time, math, hashlib, argparse, traceback
import numpy as np, torch, torch.nn as nn

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); S5 = DW + '/srcfield/handoff/session5_state'
for p in (DW + '/srcfield/lpd', S5, S5 + '/clean_train_short_v1', S5 + '/clean_film_v2'):
    if p not in sys.path: sys.path.insert(0, p)
VERSION = 'backloss_check_v1'
SELF = 'srcfield/handoff/backloss_check_v1/backloss_check.py'
TAG = 'backloss_check/v1'
NC, NL, P, GH, GW, NK = 5, 32, 252, 12, 21, 28
NFU = NL - NC
RUN_DIR = DW + '/runs/lpd-s5/clean_train_short_v1/short_r1'
PINS = dict(accept='1fce3b4543b44c48a51d6c91bf89f2fce25f251aaf6c31e3e6216f502cc70986', calib='5750c10b059ff0e6004bf8702ac99f6cd109359ad9bc4708758cfbfc98da3a84',
            verify_json=DW + '/runs/lpd-s5/clean_train_short_v1/verify_1542860/verify_inputs.json', verify='33b66cc460c9c5d4e2f1949bb6518bbc09daeaae4443041ec5ce58d8bc2c32c7',
            ckpt_V='c0c3e32f86facd24e92e7e754191d0be4f8e8bb77066b8cc29bad3b5b5efdbad', film_py='5578d297692aef2e7f2f84f541c950b849d03d660f5953594bcb1fc338286061',
            ho1_list=DW + '/data/nvsynth/nvx/lists/md5_heldout_nv.txt')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def tdig(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


# ---------------------------------------------------------------- pure parts (tested in selftest)
def x0_hat(x_sigma_fut, v_fut, sigma):
    """h3rig parameterisation: x_sigma = (1 - sigma) x0 + sigma eps, v = x0 - eps  ->  x0 = x_sigma + sigma v"""
    return x_sigma_fut + float(sigma) * v_fut


def row_xy(toks, ph, q, bi, ki):
    """token-unit write position of each written row, the formula of pst_render.rrows: x = cx + (ph - q)_x, cx = token % GW + 0.5"""
    t = torch.stack([tt[0] for tt in toks]).to(ph.device); cx = (t % GW).float() + 0.5; cy = (t // GW).float() + 0.5      # float32, as rrows
    d = (ph - q[:, None]).detach(); return cx[bi] + d[bi, ki, 0], cy[bi] + d[bi, ki, 1]


def rows_from_xy(toks, ph, q):
    """the full set of (b, k) inside the frame in rrows order (b, then k = 1..NK-1)"""
    out = []
    B = len(toks); kk = torch.arange(1, NK, device=ph.device)
    for b in range(B):
        x, y = row_xy(toks, ph, q, torch.full_like(kk, b), kk); ok = (x > 0) & (x < GW) & (y > 0) & (y < GH); out += [(b, int(k)) for k in kk[ok].tolist()]
    return out


def bilinear_read(fut, ki, x, y):
    """fut (NFU P, C) future rows; written row k (1..27) is future latent k - 1; (x, y) token units (centre of token (r, c) at (c + .5, r + .5))
    -> (M, C) float32 bilinear features"""
    g = fut.reshape(NFU, GH, GW, -1).float(); gx = (x - 0.5).clamp(0, GW - 1); gy = (y - 0.5).clamp(0, GH - 1)
    x0 = gx.floor().long().clamp(max=GW - 2); y0 = gy.floor().long().clamp(max=GH - 2); fx = (gx - x0).float()[:, None]; fy = (gy - y0).float()[:, None]; L = (ki - 1).long()
    return (1 - fx) * (1 - fy) * g[L, y0, x0] + fx * (1 - fy) * g[L, y0, x0 + 1] + (1 - fx) * fy * g[L, y0 + 1, x0] + fx * fy * g[L, y0 + 1, x0 + 1]


class Back(nn.Module):
    """B(h, e, sigma): gated residual on the 256-d h of the written rows; alpha = 0 is the identity (production init)"""
    def __init__(self, dh=256, de=96, hid=256, alpha=0.0, seed=0):
        super().__init__(); g = torch.Generator().manual_seed(int(seed))
        self.ln_h, self.ln_e = nn.LayerNorm(dh), nn.LayerNorm(de); self.fc1 = nn.Linear(dh + de + 2, hid); self.fc2 = nn.Linear(hid, dh); self.fcg = nn.Linear(hid, 1)
        with torch.no_grad():
            for lin in (self.fc1, self.fc2, self.fcg):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) / math.sqrt(lin.weight.shape[1])); lin.bias.zero_()
            for ln in (self.ln_h, self.ln_e): ln.weight.copy_(1 + 0.1 * torch.randn(ln.weight.shape, generator=g)); ln.bias.copy_(0.1 * torch.randn(ln.bias.shape, generator=g))
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def forward(self, h, e, sigma, enabled=True):
        if not enabled: return h
        s = torch.full((len(h), 1), float(sigma), device=h.device); f = torch.cat([self.ln_h(h), self.ln_e(e), s, torch.log(s.clamp_min(1e-4))], 1)
        a = torch.nn.functional.gelu(self.fc1(f)); return h + self.alpha * torch.sigmoid(self.fcg(a)) * self.fc2(a)


def with_add(R, add):
    a0 = R['add']
    if a0 is None or tuple(add.shape) != tuple(a0.shape) or add.dtype != a0.dtype or add.device != a0.device: raise ValueError('add must match the native add')
    R2 = dict(R); R2['add'] = add; return R2


def derange_within(ki, seed):
    """permutation of the rows that moves every row to ANOTHER row of the same k when its k has >= 2 rows (a cyclic shift of a seeded shuffle)
    -> (index (M,), rows left in place)"""
    g = torch.Generator().manual_seed(int(seed)); idx = torch.arange(len(ki)); kc = ki.cpu(); stay = 0
    for k in torch.unique(kc).tolist():
        r = torch.nonzero(kc == k)[:, 0]
        if len(r) < 2: stay += len(r); continue
        sh = r[torch.randperm(len(r), generator=g)]; idx[sh] = torch.roll(sh, 1)
    return idx.to(ki.device), stay


def gstats(g):
    if g is None: return dict(present=False)
    return dict(present=True, finite=bool(torch.isfinite(g).all()), nonzero=int((g != 0).sum()), numel=int(g.numel()), norm=float(g.double().norm()))


def flat(gs): return torch.cat([g.reshape(-1).double() for g in gs if g is not None])


def cos(a, b): return float(a @ b / (a.norm() * b.norm())) if float(a.norm()) > 0 and float(b.norm()) > 0 else None


def sample_loop(rig, R_fwd, x0_ctx, gen, steps, R0, feedback=None, at_step=None):
    """h3rig.Rig.sample (anchor None, audio 'zero') line for line, with the renderer R_fwd(video, audio, s, sa, R); after the forward of step
    at_step the rows switch to feedback(x0_hat.detach(), s) for the remaining steps -> (x, info)"""
    import h3rig as H3
    if getattr(rig, 'anchor', None) is not None: raise ValueError('anchor not supported')
    sig = H3.sigma_grid(steps); eps, na_ = rig.draw(gen); x = eps.clone(); held = H3.CTX_T * x0_ctx + (1.0 - H3.CTX_T) * eps[:NC * P]; R = R0; info = {}
    with torch.no_grad():
        for i in range(steps):
            s, s2 = sig[i], sig[i + 1]; sa = rig.audio_sigma(s); x[:NC * P] = held
            pv = R_fwd(x, sa * na_, s, sa, R)
            if feedback is not None and i == at_step:
                xh = x0_hat(x[NC * P:], pv[NC * P:], s).detach(); R = feedback(xh, s); info = dict(step=i, sigma=s)
            x[NC * P:] = x[NC * P:] + (s - s2) * pv[NC * P:]
        if not bool(torch.isfinite(x).all()): raise ValueError('non-finite sample')
        x[:NC * P] = x0_ctx
    return x, info


# ---------------------------------------------------------------- synthetic self-test (CPU)
def selftest():
    import types, h3rig as H3, pst_render as PR
    ok = []; g = torch.Generator().manual_seed(11)

    def case(name, good, info=''):
        ok.append((name, bool(good))); print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    fake = types.SimpleNamespace(dev=torch.device('cpu'))
    x0 = torch.randn(NL * P, 96, generator=g); eps = torch.randn(NL * P, 96, generator=g); errs = []
    for s in (1.0, 0.7, 0.3, 0.05):
        xs = H3.Rig.noised(fake, x0, eps, s); errs.append(float((x0_hat(xs[NC * P:], (x0 - eps)[NC * P:], s) - x0[NC * P:]).abs().max()))
    case('x0_hat_inverts_h3rig_noised', max(errs) < 1e-5, str(errs))
    xs1 = H3.Rig.noised(fake, x0, eps, 1.0); case('sigma1_future_rows_are_the_noise', torch.equal(xs1[NC * P:], eps[NC * P:]))
    B_ = 5; q = torch.rand(B_, 2, generator=g) * torch.tensor([GW - 1.0, GH - 1.0]) + 0.5; ph = q[:, None] + torch.randn(B_, NK, 2, generator=g) * 4; ph[:, 0] = q
    geo = dict(tt=[float(i) for i in range(NL)], h0=-1.0, w0=-2.0, uh=0.1, uw=0.1)
    toks = PR.body_tokens(np.full(P, -1), q, torch.arange(B_)); R = PR.rrows(toks, ph, q, geo, torch.randn(B_, NK, 8, generator=g))
    x, y = row_xy(toks, ph, q, R['bi'], R['ki']); pos = torch.stack([torch.tensor([geo['tt'][NC - 1 + int(k)] for k in R['ki']]), geo['h0'] + (y - 0.5) * geo['uh'], geo['w0'] + (x - 0.5) * geo['uw']], 1)
    same_set = rows_from_xy(toks, ph, q) == list(zip(R['bi'].tolist(), R['ki'].tolist()))
    case('row_positions_match_rrows', same_set and float((pos - R['pos'].double()).abs().max()) < 1e-5, 'rows %d' % len(R['bi']))
    a_, b_, c_ = torch.randn(3, 4, generator=g); grid = torch.zeros(NFU, GH, GW, 4)
    for k in range(NFU):
        for r in range(GH):
            for c in range(GW): grid[k, r, c] = a_ * (c + 0.5) + b_ * (r + 0.5) + c_ * k
    ki = torch.randint(1, NK, (50,), generator=g); xq = 0.5 + torch.rand(50, generator=g).double() * (GW - 1); yq = 0.5 + torch.rand(50, generator=g).double() * (GH - 1)
    want = a_[None] * xq.float()[:, None] + b_[None] * yq.float()[:, None] + c_[None] * (ki - 1).float()[:, None]
    case('bilinear_exact_on_linear_field', float((bilinear_read(grid.reshape(NFU * P, 4), ki, xq, yq) - want).abs().max()) < 1e-4)
    h = torch.randn(30, 256, generator=g); e = torch.randn(30, 96, generator=g)
    B0 = Back(alpha=0.0, seed=1); B1 = Back(alpha=0.1, seed=1)
    case('disabled_is_identity_object', B1(h, e, 1.0, enabled=False) is h)
    case('alpha0_bitwise_identity', torch.equal(B0(h, e, 1.0), h))
    HD = 64; U = nn.Linear(256, HD); Wp = torch.randn(96, HD, generator=g) * 0.1; Mix = torch.randn(HD, 96, generator=g) * 0.1
    for p_ in U.parameters(): p_.requires_grad_(False)
    src = torch.randint(0, NC * P, (30,), generator=g); tgt = torch.randn(NFU * P, 96, generator=g); dst = torch.randint(0, NFU * P, (30,), generator=g)

    def fake_R(video, add):                                                                        # carrier (bf16) + add -> scattered into future rows
        c = (video[src] @ Wp).to(torch.bfloat16) + add.to(torch.bfloat16); out = video[NC * P:].clone().float()
        return out.index_add(0, dst, (c.float() @ Mix))
    eL = e.detach().clone().requires_grad_(True); hn = B1(h, eL, 1.0); hn.retain_grad(); L = (fake_R(x0, U(hn)) - tgt).square().mean()
    gr = torch.autograd.grad(L, list(B1.parameters()) + [hn, eL])
    case('grad_reach_all_B_params_h_new_e', all(gstats(t)['finite'] and gstats(t)['nonzero'] > 0 for t in gr), str([gstats(t)['nonzero'] for t in gr]))
    case('frozen_U_gets_no_grad', all(p_.grad is None for p_ in U.parameters()))
    gr0 = torch.autograd.grad((fake_R(x0, U(B0(h, eL, 1.0))) - tgt).square().mean(), list(B0.parameters()), allow_unused=True)
    names = [n for n, _ in B0.named_parameters()]; nz0 = [n for n, t in zip(names, gr0) if t is not None and bool((t != 0).any())]
    case('alpha0_only_alpha_gets_grad', nz0 == ['alpha'], str(nz0))
    kk = torch.tensor([1, 1, 2, 2, 2, 3, 5, 5]); idx, stay = derange_within(kk, 3)
    case('derange_same_k_moves_all_multirow', bool((kk[idx] == kk).all()) and stay == 1 and int((idx == torch.arange(8)).sum()) == 1, str(idx.tolist()))
    Rd = dict(src=src, pos=torch.zeros(30, 3), bi=torch.zeros(30, dtype=torch.long), ki=torch.ones(30, dtype=torch.long), add=torch.zeros(30, HD))
    R2 = with_add(Rd, torch.ones(30, HD)); case('with_add_only_add', all(R2[k] is Rd[k] for k in Rd if k != 'add'))
    frig = types.SimpleNamespace(dev=torch.device('cpu'), anchor=None, na_rows=6, audio_sigma=lambda s: 0.5 * s)
    frig.draw = lambda gen: (torch.randn(NL * P, 96, generator=gen), torch.randn(6, 32, generator=gen))
    calls = []
    def fwd_ref(video, audio, sv, sa, grad=False): calls.append(sv); return torch.tanh(video * 0.9 + sv), None
    frig.forward = fwd_ref; xc = torch.randn(NC * P, 96, generator=g)
    xref = H3.Rig.sample(frig, xc, torch.Generator().manual_seed(5), 6)
    Rf = lambda video, audio, sv, sa, R: torch.tanh(video * 0.9 + sv) + (0 if R is None else R)
    xm, _ = sample_loop(frig, Rf, xc, torch.Generator().manual_seed(5), 6, None, feedback=lambda xh, s: None, at_step=2)
    case('sample_loop_disabled_feedback_equals_h3rig_sample', torch.equal(xm, xref))
    xf, inf = sample_loop(frig, Rf, xc, torch.Generator().manual_seed(5), 6, None, feedback=lambda xh, s: 0.01, at_step=2)
    case('sample_loop_feedback_switches_after_step', inf.get('step') == 2 and not torch.equal(xf, xref))
    bad = [n for n, good in ok if not good]
    print('BACKLOSS_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- GPU run
def carrier(model, video, R):
    """the R rows' carrier tokens as RenderH3 forms them, in its dtype: proj_in(video)[vs-local src] + typ + add"""
    from diffusers.models.modeling_utils import get_parameter_dtype
    T = model.rig.T
    with torch.no_grad():
        ve = T.proj_in(video[None].to(get_parameter_dtype(T.proj_in)))[0].to(get_parameter_dtype(T.token_refiner))
        return ve[R['src'].to(ve.device)] + model.R.typ.to(ve.dtype) + R['add'].detach().to(ve.dtype)


def cdelta(a, b):
    d = a.float() - b.float(); return dict(dtype=str(a.dtype), changed_fraction=float((a != b).float().mean()), rel=float(d.norm() / b.float().norm()), max_abs=float(d.abs().max()))


def out_rel(a, b):
    x, y = a[NC * P:].double(), b[NC * P:].double(); return dict(rel=float((x - y).norm() / y.norm()), equal=bool(torch.equal(a, b)))


def run(out_path, sigma, at_step):
    import film as FM
    TS = FM.TS; CA = TS.CA; import h3rig as H3, pst_render as PR
    t0 = time.time()
    if sha256_file(os.path.join(DW, FM.SELF)) != PINS['film_py']: raise RuntimeError('film.py is not the pinned file')
    flags = TS.set_flags(); nthr = TS.thread_gate()
    cfg = TS.run_config(dict(arm='V', write_mode='A', seed=0, steps=200, ckpt_steps=(50, 100, 150, 200))); bind, _ = TS.bind_check(PINS['verify_json'], PINS['verify'], cfg)
    FM.lock_accept(os.path.join(RUN_DIR, 'accept', 'accept.json'), PINS['accept'], RUN_DIR); ck, ck_sha = FM.final_ckpt(RUN_DIR, 'V', cfg, PINS['ckpt_V'])
    ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, target_index=TS.TARGET_INDEX, target_index_sha=TS.TARGET_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
    rd = TS.RealData(ext, 'A'); data = TS.Audited(rd); model = TS.Model(TS.real_rig(ext), cfg)
    aud = TS.import_audit({'__main__': SELF, 'film': FM.SELF}); cons = TS.audit_consistent(aud, bind['code_hashes'])
    if not cons['ok']: raise RuntimeError('loaded modules not the bound files: %s %s' % (cons['problems'], cons['sha_mismatch']))
    TS.load_calib(model, os.path.join(RUN_DIR, 'calib.pt'), PINS['calib']); TS.load_ckpt(model, data, ck, ck_sha)
    allp = [p for p in list(model.T.parameters()) + list(model.sp.parameters()) + list(model.inj.parameters()) + list(model.R.parameters())]
    for p in allp: p.requires_grad_(False); p.grad = None
    dig0 = model.digests()
    sc = TS.probe_clip(model, data); run_ = sc['run']; ho1 = set(l.strip() for l in open(PINS['ho1_list']) if l.strip()); idn = rd.ident(run_)
    lab = {x['run']: x['label'] for x in rd.identity}
    iso = dict(run=run_, label=lab[run_], in_train_runs=run_ in rd.train_runs, in_ho1_by_name=('nv_' + run_) in ho1 or idn['stem'] in ho1 or run_ in ho1,
               train_runs_in_ho1=sum(1 for r in rd.train_runs if ('nv_' + r) in ho1 or rd.ident(r)['stem'] in ho1))
    if iso['label'] != 'train' or not iso['in_train_runs'] or iso['in_ho1_by_name']: raise RuntimeError('run isolation failed: %s' % iso)
    print('BL_START V step %d threads %d run %s iso %s' % (model.step, nthr, run_, json.dumps(iso)), flush=True)
    data.take()
    e = TS.state_entry(model, data, run_)
    perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(TS.u32(TAG, 'perm', run_)))[:e['B']].to(model.dev)
    with torch.no_grad():
        st = CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], int(model.cfg['nref']), perm)
        ph_ref = data.ph_ref(run_, e['body_ids'], e['q_np']).to(model.dev); R = CA.make_rows(model.inj, st, e['q'], model.geo, 'A', ph_ref, e['carrier'])
    with TS.Role(data, 'fm'):
        gfm = torch.Generator(device=model.dev); gfm.manual_seed(TS.u32(TAG, 'fm', run_))
        b = TS.CFT.fm_batch(model.rig, data.prefix_rows(run_), data.future_rows(run_), gfm, float(sigma), torch)
    C = {}
    C['fm_noise_not_mirror'] = not torch.equal(b['eps'], e['eps_m'])
    C['input_future_rows_are_noise'] = bool(torch.equal(b['video'][NC * P:], b['eps'][NC * P:])) if float(sigma) == 1.0 else None
    toks = PR.body_tokens(np.full(P, -1), e['q'].detach().cpu(), torch.arange(len(e['q'])))
    x, y = row_xy(toks, ph_ref, e['q'], R['bi'], R['ki']); geo = model.geo
    pos = torch.stack([torch.tensor([geo['tt'][NC - 1 + int(k)] for k in R['ki'].tolist()], device=x.device, dtype=x.dtype), geo['h0'] + (y - 0.5) * geo['uh'], geo['w0'] + (x - 0.5) * geo['uw']], 1)
    C['row_geometry_matches_R'] = rows_from_xy(toks, ph_ref, e['q']) == list(zip(R['bi'].tolist(), R['ki'].tolist())) and float((pos - R['pos'].double()).abs().max()) < 1e-3
    h_rows = st['h'][R['bi'], R['ki']].detach().float()
    with torch.no_grad(): C['U_R_h_rows_reproduces_add'] = bool(torch.equal(model.inj.U(h_rows), R['add']))
    vid, aud_, s_, sa = b['video'], b['aud'], b['sig'], b['sa']; tgt = (b['x0'] - b['eps'])[NC * P:]
    Lfm = lambda pv: (pv[NC * P:] - tgt).float().square().mean()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(): pv1 = model.R(vid, aud_, s_, sa, R, None, False)
    C['first_forward_no_graph'] = not pv1.requires_grad
    xh = x0_hat(vid[NC * P:], pv1[NC * P:], s_).detach(); C['x0_hat_no_graph'] = not xh.requires_grad
    e_obs = bilinear_read(xh, R['ki'], x, y).detach()
    rec = dict(version=VERSION, arm='V', run=run_, isolation=iso, sigma=float(s_), n_rows=int(len(R['src'])), B=int(e['B']), L_native_first=float(Lfm(pv1)),
               x0_hat=dict(rel_to_true_future=float((xh - b['x0'][NC * P:]).double().norm() / b['x0'][NC * P:].double().norm()), note='descriptive; the true future is used only here and in the loss'),
               e_stats=dict(mean=float(e_obs.mean()), std=float(e_obs.std())))
    Bd = Back(alpha=0.1, seed=TS.u32(TAG, 'back')).to(model.dev)
    with torch.no_grad():
        add_dis = model.inj.U(Bd(h_rows, e_obs, s_, enabled=False)); pv_dis = model.R(vid, aud_, s_, sa, with_add(R, add_dis), None, False)
        B0 = Back(alpha=0.0, seed=TS.u32(TAG, 'back')).to(model.dev); add_a0 = model.inj.U(B0(h_rows, e_obs, s_)); pv_a0 = model.R(vid, aud_, s_, sa, with_add(R, add_a0), None, False)
    C['disabled_add_bitwise'] = bool(torch.equal(add_dis, R['add'])); C['disabled_forward_bitwise'] = bool(torch.equal(pv_dis, pv1))
    rec['alpha0_identity'] = dict(add_bitwise=bool(torch.equal(add_a0, R['add'])), forward_bitwise=bool(torch.equal(pv_a0, pv1)))
    names = [n for n, _ in Bd.named_parameters()]

    def back_pass(Bm, e_in, tag):
        eL = e_in.detach().clone().requires_grad_(True); hn = Bm(h_rows, eL, s_); hn.retain_grad(); Rn = with_add(R, model.inj.U(hn))
        pv2 = model.R(vid, aud_, s_, sa, Rn, None, True); L = Lfm(pv2); gs = torch.autograd.grad(L, list(Bm.parameters()) + [hn, eL], allow_unused=True)
        r = dict(L_back=float(L), grads={n: gstats(t) for n, t in zip(names, gs[:len(names)])}, grad_h_new=gstats(gs[len(names)]), grad_e=gstats(gs[len(names) + 1]),
                 forward_vs_native=out_rel(pv2.detach(), pv1), carrier_bf16_vs_native=cdelta(carrier(model, vid, Rn), carrier(model, vid, R)),
                 dh_rel=float((hn - h_rows).detach().double().norm() / h_rows.double().norm()), dadd_rel_fp32=float((Rn['add'] - R['add']).detach().double().norm() / R['add'].double().norm()),
                 peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        print('BL_PASS %s L_back %.6f |dh|/|h| %.3g carrier bf16 changed %.4f rel %.3g | grad nonzero B %s h_new %s e %s' % (tag, r['L_back'], r['dh_rel'], r['carrier_bf16_vs_native']['changed_fraction'],
              r['carrier_bf16_vs_native']['rel'], all(v['present'] and v['finite'] and v['nonzero'] > 0 for v in r['grads'].values()), r['grad_h_new'].get('nonzero'), r['grad_e'].get('nonzero')), flush=True)
        return r, gs, pv2.detach()
    rc, gc_, pvc = back_pass(Bd, e_obs, 'correct')
    midx, stay = derange_within(R['ki'], TS.u32(TAG, 'mismatch')); rm, gm, pvm = back_pass(Bd, e_obs[midx], 'mismatch')
    r0, g0, _ = back_pass(B0, e_obs, 'alpha0')
    C['grads_B_finite_nonzero'] = all(v['present'] and v['finite'] and v['nonzero'] > 0 for v in rc['grads'].values())
    C['grad_h_new_finite_nonzero'] = rc['grad_h_new']['present'] and rc['grad_h_new']['finite'] and rc['grad_h_new']['nonzero'] > 0
    C['grad_e_finite_nonzero'] = rc['grad_e']['present'] and rc['grad_e']['finite'] and rc['grad_e']['nonzero'] > 0
    C['no_model_grad'] = all(p.grad is None and not p.requires_grad for p in allp); C['model_unchanged'] = model.digests() == dig0
    gB = flat(gc_[:len(names)]); gBm = flat(gm[:len(names)])
    rec['mismatch'] = dict(rows_left_in_place=stay, n_rows=int(len(midx)), e_rel_change=float((e_obs[midx] - e_obs).norm() / e_obs.norm()), pass_=rm, forward_vs_correct=out_rel(pvm, pvc),
                           grad_B_cos_vs_correct=cos(gB, gBm), grad_B_norm_ratio=float(gBm.norm() / gB.norm()) if float(gB.norm()) > 0 else None,
                           grad_h_new_cos=cos(gc_[len(names)].reshape(-1).double(), gm[len(names)].reshape(-1).double()))
    rec['correct'] = rc; rec['alpha0'] = dict(pass_=r0, nonzero_param_grads=[n for n in names if r0['grads'][n].get('nonzero', 0) > 0])
    fd = {}
    with torch.no_grad():                                                                       # directional finite difference on B only (restored)
        d = [-(t / gB.norm()) for t in gc_[:len(names)]]; base = [p.detach().clone() for p in Bd.parameters()]; vals = {}
        for epsd in (1e-2, -1e-2):
            for p, b0, di in zip(Bd.parameters(), base, d): p.copy_(b0 + epsd * di)
            vals[epsd] = float(Lfm(model.R(vid, aud_, s_, sa, with_add(R, model.inj.U(Bd(h_rows, e_obs, s_))), None, False)))
        for p, b0 in zip(Bd.parameters(), base): p.copy_(b0)
        fd = dict(eps=1e-2, fd_slope=(vals[1e-2] - vals[-1e-2]) / 2e-2, grad_slope=-float(gB.norm()), L_plus=vals[1e-2], L_minus=vals[-1e-2], note='bf16 forward: descriptive')
    rec['directional_fd'] = fd
    dep = {}
    if at_step is not None:                                                                     # deployment form: feedback at an intermediate sigma
        x0c = TS.CFT.assert_state_input(data.prefix_rows(run_), torch).float().to(model.dev)
        Rf = lambda video, audio, sv, sa_, Rr: model.R(video, audio, sv, sa_, Rr, None, False)
        cap = {}
        def fwd(video, audio, sv, sa_, grad=False): return model.R(video, audio, sv, sa_, R, None, False), None
        g1 = torch.Generator(device=model.dev); g1.manual_seed(TS.u32(TAG, 'sample', run_)); model.rig.forward = fwd
        try: xref = model.rig.sample(x0c, g1, 30)
        finally: del model.rig.forward

        def fb(enabled):
            def f(xh_, sv):
                with torch.no_grad():
                    ee = bilinear_read(xh_, R['ki'], x, y); return with_add(R, model.inj.U(Bd(h_rows, ee, sv, enabled=enabled)))
            return f
        g2 = torch.Generator(device=model.dev); g2.manual_seed(TS.u32(TAG, 'sample', run_)); xdis, i1 = sample_loop(model.rig, Rf, x0c, g2, 30, R, fb(False), at_step)
        g3 = torch.Generator(device=model.dev); g3.manual_seed(TS.u32(TAG, 'sample', run_)); xen, i2 = sample_loop(model.rig, Rf, x0c, g3, 30, R, fb(True), at_step)
        dep = dict(at_step=at_step, sigma_at=i1.get('sigma'), disabled_equals_rig_sample=bool(torch.equal(xdis, xref)), enabled_untrained_vs_native=out_rel(xen, xref),
                   note='untrained B (alpha 0.1, seeded): a plumbing check, not an effect')
        C['deploy_disabled_equals_rig_sample'] = dep['disabled_equals_rig_sample']
    rec['deployment'] = dep; rec['checks'] = C; rec['ok'] = all(v is not False for v in C.values())
    rec.update(read_audit=data.take(), ckpt=dict(path=ck, sha256=ck_sha), self_sha256=sha256_file(os.path.join(DW, SELF)), imports=aud, flags=flags, sec=round(time.time() - t0, 1),
               peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'))
    tmp = out_path + '.tmp'
    with open(tmp, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    os.replace(tmp, out_path); return rec


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'run')); ap.add_argument('--out'); ap.add_argument('--sigma', type=float, default=1.0); ap.add_argument('--at-step', type=int, default=10)
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(DW) + '/runs/lpd-s5/backloss_check_v1/') or os.path.lexists(a.out): print('BL_REFUSED out must be a new file under runs/lpd-s5/backloss_check_v1/'); return 7
        if not 0.0 < a.sigma <= 1.0: print('BL_REFUSED sigma'); return 7
        rec = run(a.out, a.sigma, a.at_step if a.at_step >= 0 else None)
        print('BL_DONE %s checks %s sha256=%s' % ('OK' if rec['ok'] else 'CHECK_FAILED', json.dumps(rec['checks'], sort_keys=True), sha256_file(a.out)), flush=True); return 0 if rec['ok'] else 8
    except Exception as e:
        traceback.print_exc(); print('BL_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
