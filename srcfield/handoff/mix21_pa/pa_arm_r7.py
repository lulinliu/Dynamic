#!/usr/bin/env python3
"""mix21_pa/pa_arm_r7.py -- session 9 (2026-12-21): RELEASE r7 of the PA arms (pa0 / paback), formal with
six-channel Phi (picture-change version; pa_plan v3 2b62410c, pa_energy 7b4635f4, pa_read 044623ee unchanged, shared with joint), PA C1b
dedicated empty condition with a unified explicit bool flag and identity cross-check; H3's own empty prompt and the 10 % training dropout
unchanged; both arms from the same initial model and seed, the only training difference lambda_back 0 / 1; plan 30 steps, a full 8-step
video read-back on every step % 10 == 9, inference video 30 steps.
= candidate_c1/pa_arm_c1b.py (11d14f6d..., read-only, kept) with:
  text module pa_textnull_r7 (cond_c1 / check_switch refuse a non-bool drop); _prepare refuses a non-bool txt_drop in the draw or the sample
    (no coercion; the draw value must be the sample value);
  pa_stepdiag_r7.StepDiag: read-only optimisation records at global steps 9 / 19 / 29 (rank-local and post-reduction norms, direction,
    clipping, null norm, update, expected-gradient residual of the injection), emitted as diag<step>/... in the next step's logs; hooks
    removed after step 29; 'null_norm' in every step's logs;
  build_sampler builds the arm with no hooks (diag_steps=()); VERSION mix21_pa_v8 (r4 v7 and candidate c1 states refused); SELF / MODNAME pa_arm_r7.
Self-test: the 40 c1b cases (the version case updated) + r7 cases appended. Last line ARM_SELFTEST_OK <n> checks.
pa_arm_c1b docstring follows.
mix21_pa/candidate_c1/pa_arm_c1b.py -- session 9 (2026-12-21): CANDIDATE C1, revision b = candidate_c1/pa_arm_c1.py (sha 4bdc1b2c..., kept
read-only). pa_arm_c1's CPU job 1745370 FAILED 21 of 38 cases, all from one cause: the tiny test rig's prompt IS the formal empty prompt
(selftest_cpu.tiny loads empty_space_t2va.pt), so every txt_drop False draw was refused by C1's fail-closed identity check (19 refusals) --
the runtime behaved as designed, the fixture did not represent a caption. Revision b: runtime identical (SELF / MODNAME only; VERSION
mix21_pa_c1_v1 unchanged); self-test fixture: the rig prompt is a seeded caption of the same shape, the formal prompt is kept for the empty
cases; 2 cases appended (fixture check; formal-empty training step 9 with read-back, end to end). Last line ARM_SELFTEST_OK 40 checks.
pa_arm_c1 docstring follows.
mix21_pa/candidate_c1/pa_arm_c1.py -- session 9 (2026-12-21): CANDIDATE C1 (NOT ENABLED; isolated candidate tree) = pa_arm_r4.py (sealed,
unchanged) with the PlanNet text branch replaced by pa_textnull_c1.TxtMaskC1 and every plan condition built by pa_textnull_c1.cond_c1 with an
EXPLICIT drop: training = draw['txt_drop'] (must equal cond_view(x)['txt_drop']); inference (PAWindow) = True under the declared empty
protocol, cross-checked with TextSwitch.cur['key'] == 'empty'; the formal-empty identity must equal the declaration (fail closed). Same for pa0
and paback (they differ only in lambda). H3 input, lambda, dropout, protocol, pa_plan / targets unchanged. VERSION mix21_pa_c1_v1 (r4 states
refused); state keys of PlanNet unchanged except the new txt.null. Self-test: r4's 30 cases (4 condition call sites through cond_c1(drop=False),
the version case renamed) + C1 cases appended.
r4 docstring follows.
mix21_pa/pa_arm_r4.py -- session 9 (2026-12-21): RELEASE r4 of pa_arm = r3 (pa_arm_r3.py ada21a46..., read-only, kept; its CPU self-test
1743624 FAILED one new case: the case built a real Arm with the 50-block LoRA spec on the 3-block test H3 and check_lora refused it -- a test
bug, the CUBLAS refusal itself passed) with that case fixed (the Arm constructor is stubbed to show make_arm passes the CUBLAS gate);
VERSION mix21_pa_v7, SELF / MODNAME pa_arm_r4. Runtime code identical to r3.
r3 docstring follows.
mix21_pa/pa_arm_r3.py -- session 9 (2026-12-21): RELEASE r3 of pa_arm (r2 = pa_arm_r2.py 166f2afe..., read-only, kept). Changes vs r2, nothing else:
  readback() runs inside pa_repro.reproducible(dev): strict deterministic kernels (flash / memory-efficient attention backward deterministic,
    cudnn deterministic) and pa_repro's grid_sample (native forward, i.e. bitwise-identical plan values; deterministic backward), so the
    read-back gradient repeats bitwise run to run (r1 / r2 GPU dry runs 1743154 / 1743400: 2-7 % rel L2 run-to-run noise without it);
    flags and grid_sample restored afterwards; logs['reproducible'] = 1.0. The FM part of the step is unchanged (default kernels).
  make_arm refuses on CUDA unless CUBLAS_WORKSPACE_CONFIG is ':4096:8' / ':16:8' (strict mode needs it before CUDA starts);
  VERSION mix21_pa_v6 (v5 states refused), SELF / MODNAME pa_arm_r3, own_mods + pa_repro; self-test: the 26 r2 cases + r3 cases appended.
r2 docstring follows.
mix21_pa/pa_arm_r2.py -- session 9 (2026-12-21): RELEASE r2 of pa_arm.py (r1 = pa_arm.py 7ba37aa8..., read-only, kept). Changes vs r1, nothing else:
  build_sampler(handoff, dev=None, main_self=None, extra_mods=None)  (session 1, eval API r4 / session 4's pre-check 1743163: bidit_run.setup's import
    audit refused the eval build because the caller's __main__ and the API module were not allowed). main_self -> os.environ['MIX21_MAIN_SELF'];
    extra_mods = the caller's map + this arm's own modules (a conflicting caller entry for one of them is refused) -> mix21_env.build_env(dev, extra_mods)
  VERSION mix21_pa_v5 (a v4 state_dict is refused: train and evaluate with r2), SELF / code_shas / sampler_spec entry name this file;
  self-test: the 21 r1 cases (c_spec's entry-prefix test now reads the module name from SELF) + forwarding cases appended.
r1 docstring follows.
mix21_pa/pa_arm.py -- session 9 (2026-12-20): the mix21 plan arms pa0 / paback. Spec: runs/mix21/pa/INTERFACE.md v1 (05dd1ae7...a54d)
+ its ADDs; object API of TRAIN_CONTRACT ADD1 / ADD2 section B and session 1's mix21_env (make_arm(E, name), sample_step -> step_loss(x, draw),
'pred' returned) and mix21_data (conditions from cond_view(x) only; future rows only through x['loss'].future_rows(role)). Session 1 accepted
autograd.grad inside step_loss (2026-12-20) under: no .grad written, no optimizer, no all-reduce, deterministic given x['draw'], surrogate on
PlanNet only with an asserted zero gradient into LoRA / PlanWrite.

Video path = the fm arm's: arm_fm.render_forward (RenderH3 with R None, the render LoRA of arm_bi_step200, rank 16, all 50 blocks) and
clean_fm_target.fm_batch + arm_fm.fm_loss; with PlanWrite's zero-initialised output the video output at step 0 equals fm's bitwise. Added
(pa_plan.py):
  PlanNet   plan head, prefix-only condition (prefix rows + prompt rows of cond_view), trained by plan FM (lambda_p = 1) [+ read-back in paback]
  PlanWrite zero-init in-place add of the SAMPLED plan to the future video rows at block inputs 8 / 16 / 24 / 32 (forward pre-hooks, AddExact)
Per step (INTERFACE section 5): cond -> [read-back on step % 10 == 9, grad mode only] -> plan sample p_D (30 steps, no grad) -> PlanWrite(p_D)
-> fm forward + FM loss -> plan FM loss (target p*, w* = pa_plan.plan_target(x): the cache of the real RGB, by id). Read-back (both arms compute it;
lambda_back 1.0 paback / 0.0 pa0): plan rollout WITH graph -> 8-step pure-noise video rollout (no grad, rows kept) -> D(plan_from_phi(
phi(decode_diff(x_hat0))), p*; w*) (frozen VAE, clip-wise checkpointed decode; PHI of pa_energy = the plan operator)
-> reverse pass one sampler step at a time (recompute + VJP w.r.t. the step input and the plan leaf; video parameters not differentiated) ->
g_theta = d p_hat / d theta . g_p -> surrogate lambda_back sum <stopgrad(g_theta), theta> added to the loss.
Evaluation: build_sampler(handoff, dev).window(frames17, prefix_rows, gen, key) -> (rows, frames), session 1's mix21_eval_api signature.
Modes: selftest (CPU, session 3's tiny real-class H3; last line ARM_SELFTEST_OK <n> checks)."""
import os, sys, json, time, math, hashlib, traceback, weakref

import torch
import torch.nn.functional as F

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = os.path.dirname(os.path.abspath(__file__))
FMDIR = DW + '/srcfield/handoff/mix21_fm'; MXDIR = DW + '/srcfield/handoff/mix21'
for _p in (DW + '/srcfield/lpd', DW + '/srcfield/handoff/session5_state', DW + '/srcfield/handoff/session3_B/clean_fm_target_v1',
           DW + '/srcfield/handoff/bidit20', FMDIR, MXDIR, HERE):
    if _p not in sys.path: sys.path.insert(0, _p)
import arm_fm as AF                                    # session 3, read-only: render_forward, fm_loss, check_lora, check_frozen, tensor_digest, lora_state, put_lora
import mix21_data as D                                 # session 1: cond_view, LossSide, empty_prompt
import pa_plan as PP                                   # plan v2 (CP 5, pixel reader on the real RGB)
import pa_read as PR                                   # frozen-VAE decode (decode_diff) + frame windows
import pa_energy as EN                                 # PHI: the plan operator (identical on the real target and the decoded video)
import pa_repro as PRP                                 # r3: reproducible read-back (strict kernels + deterministic grid_sample backward)
import pa_textnull_r7 as TC                            # r7: C1 explicit missing-text branch, explicit bool (shared with joint v2)
import pa_stepdiag_r7 as SD                            # r7: read-only optimisation records at global steps 9 / 19 / 29

VERSION = 'mix21_pa_v8'
SELF = 'srcfield/handoff/mix21_pa/pa_arm_r7.py'; MODNAME = 'pa_arm_r7'
ARMS = ('pa0', 'paback')
NC, NL, P, NFU, CP = PP.NC, PP.NL, PP.P, PP.NFU, PP.CP
LAM_P = 1.0
LAM_BACK = dict(pa0=0.0, paback=1.0)
BACK_EVERY, BACK_PHASE = 10, 9                         # read-back on global steps with step % 10 == 9
SHUF_EVERY, SHUF_PHASE = 50, 49                        # shuffle control on step % 50 == 49 (a read-back step)
N_BACK = 8                                             # sampler steps of the read-back video rollout (inference: 30)
PLAN_STEPS = 30
WRITE_BLOCKS = (8, 16, 24, 32)
LR_LORA = LR_PLAN = LR_WRITE = 1e-4
TAG = 'mix21/pa_v1'; PTAG = 'mix21/plan_noise_v1'
DRAW_KEYS = ('step', 'rank', 'id', 'sig', 'fm_seed', 'aux_seed')


Refused = TC.Refused                                   # C1: one refusal class for the arm and its text branch (fail-closed refusals are catchable as pa_arm_c1.Refused)


def u32(*a): return PP.u32(*a)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def code_shas():
    fs = dict(pa_arm=os.path.join(DW, SELF), pa_plan=os.path.join(HERE, 'pa_plan.py'), arm_fm=os.path.join(FMDIR, 'arm_fm.py'), mix21_data=os.path.join(MXDIR, 'mix21_data.py'))
    return {k: sha256_file(v) for k, v in fs.items()}


def _cos(a, b):
    a = torch.cat([t.reshape(-1).float() for t in a]); b = torch.cat([t.reshape(-1).float() for t in b])
    na, nb = float(a.norm()), float(b.norm()); return float((a * b).sum()) / (na * nb) if na > 0 and nb > 0 else float('nan')


def _norm(ts): return float(torch.sqrt(sum((t.float() ** 2).sum() for t in ts))) if ts else 0.0


class Arm:
    """pa0 / paback. E = mix21_env.build_env() dict (model, rig, TS, names, lora, HD, dev, rank, world, ...); the trainer has put the LoRA of
    arm_bi_step200.pt. spec / write_blocks / plan_kw: test overrides (tiny H3) only."""
    SPEC = AF.LORA

    def __init__(self, E, arm='paback', write_blocks=WRITE_BLOCKS, plan_kw=None, spec=None, vae=None, k_read=None, diag_steps=SD.DIAG_STEPS):
        if arm not in ARMS: raise Refused('arm %r (one of %s)' % (arm, ARMS))
        self.arm = self.name = arm; self.version = VERSION; self.inference_noop = False; self.tap_blocks = ()
        self.model, self.rig, self.TS = E['model'], E['rig'], E['TS']; self.CFT = self.TS.CFT; self.R3 = self.model.R
        self.names, self.lora, self.dev, self.HD = list(E['names']), list(E['lora']), E['dev'], int(E['HD'])
        self.world, self.rank = int(E.get('world', 1)), int(E.get('rank', 0)); self.lam_back = LAM_BACK[arm]
        if self.R3.rig[0] is not self.rig: raise Refused('RenderH3 is bound to another rig')
        AF.check_lora(self.rig.T, self.names, self.lora, spec or self.SPEC)
        nb = len(self.rig.T.transformer_blocks)
        if any(not 1 <= b <= nb for b in write_blocks): raise Refused('write blocks %s outside 1..%d' % (write_blocks, nb))
        self.plan = PP.PlanNet(**(plan_kw or {})).to(self.dev).float(); TC.install(self.plan)      # C1: txt -> TxtMaskC1 (keys txt.weight / txt.bias kept, + txt.null)
        self.write = PP.PlanWrite(self.HD, write_blocks).to(self.dev).float()
        core = {id(p) for p in self.rig.T.parameters()} | {id(p) for p in self.R3.parameters()}
        if any(id(p) in core for p in list(self.plan.parameters()) + list(self.write.parameters())): raise Refused('plan modules share parameters with H3')
        AF.check_frozen(self.model, self.rig, self.lora)
        self.write.install(self.rig.T.transformer_blocks, lambda: self.rig.vs)
        self._vae = vae; self.k_read = None if k_read is None else tuple(int(k) for k in k_read)      # vae / k_read: test overrides only
        self._prep = None; self.init_digest = self.digest()
        wr = weakref.ref(self)
        self.diag = SD.StepDiag(self, diag_steps, null_fn=lambda: (wr().plan.txt.null if wr() is not None else None))      # r7 (inert unless armed)

    def vae(self):
        """the frozen base VAE (fp32, as h3e_core / cache_lat) + (lmean, lstd, pmean, pstd); loaded on the first read-back"""
        if self._vae is None:
            sys.path.insert(0, DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx'); import h3e_core
            from diffusers import AutoencoderKLMiniMaxH3
            v = AutoencoderKLMiniMaxH3.from_pretrained(DW + '/models/MiniMaxAI__MiniMax-H3', subfolder='vae', torch_dtype=torch.float32).to(self.dev).eval()
            v.requires_grad_(False); v.enable_gradient_checkpointing(); c = v.config
            lm = torch.tensor(c.latents_mean, device=self.dev).view(1, -1, 1, 1, 1); ls = torch.tensor(c.latents_std, device=self.dev).view(1, -1, 1, 1, 1)
            pm = torch.tensor(h3e_core.PIX_MEAN, device=self.dev).view(1, -1, 1, 1, 1); ps = torch.tensor(h3e_core.PIX_STD, device=self.dev).view(1, -1, 1, 1, 1)
            self._vae = (v, lm, ls, pm, ps)
        return self._vae

    def read_plan(self, rows):
        """rows (NL*P, 96) -> plan (K, 252, CP) of the decoded video: frozen-VAE decode (clip-wise checkpointed) + PHI (pa_energy), the same operator
        as the real target;
        reads output rows only (never a PlanWrite token, a hidden state, a condition or the plan)"""
        v, lm, ls, pm, ps = self.vae(); fr = PR.decode_diff(v, rows, lm, ls, pm, ps)
        ph = EN.phi(fr) if self.k_read is None else EN.phi_pairs(fr[[PR.FRAME_B[k] for k in self.k_read]], fr[[PR.FRAME_A[k] for k in self.k_read]])
        return PP.plan_from_phi(ph)

    def dist(self, a, p_star, w_star):
        """plan distance on the read latents (all 27 in production; the test subset k_read otherwise)"""
        if self.k_read is None: return PP.plan_distance(a, p_star, w_star)
        ks = list(self.k_read); b, w = p_star[ks], w_star[ks].detach()
        return (w[..., None] * (a - b).square()).sum() / (PP.CP * w.sum())

    # ---------------------------------------------------------------- API
    def param_groups(self):
        return [dict(name='render_lora', params=list(self.lora), lr=LR_LORA, clip_group='lora'),
                dict(name='pa_plan', params=list(self.plan.parameters()), lr=LR_PLAN, clip_group='pa_plan'),
                dict(name='pa_write', params=list(self.write.parameters()), lr=LR_WRITE, clip_group='pa_write')]

    def extra_rows(self, x, draw):
        """ADD2 call shape: prepare the plan (and the read-back, if scheduled) BEFORE the trainer's forward; no rows are appended"""
        self._prepare(x, draw); return None

    def forward(self, ctx, video, audio, sig, sa, extra, grad):
        if extra is not None: raise Refused('the PA arms append no rows')
        if self._prep is None: raise Refused('forward before extra_rows / step_loss prepared the plan of this sample')
        out, _ = AF.render_forward(self.R3, video, audio, sig, sa, (), grad=grad); return out, dict(taps={}, video=video)

    def batch(self, x, draw):
        """the FM batch of (x, draw), as ADD1 section B / mix21_env.BiArm: fm_batch(rig, prefix rows, x['loss'].future_rows('fm_target'), ...)"""
        g = torch.Generator(device=self.dev); g.manual_seed(int(draw['fm_seed']) % (2 ** 63))
        return self.CFT.fm_batch(self.rig, D.cond_view(x)['prefix_rows'], x['loss'].future_rows('fm_target'), g, float(draw['sig']), torch)

    def step_loss(self, x, draw=None, fm_out=None, aux=None, taps=None):
        draw = draw if draw is not None else x.get('draw')
        if draw is None: raise Refused('no draw (argument or x[draw])')
        key = (int(draw['step']), int(draw['rank']), str(draw['id']))
        self.diag.arm_step(int(draw['step']))                                         # r7: arms the read-only records at 9 / 19 / 29 only
        try:
            if fm_out is None: self._prepare(x, draw)
            elif self._prep is None or self._prep['key'] != key: raise Refused('fm_out given but the plan was not prepared for this (step, rank, id)')
            pr = self._prep; b = self.batch(x, draw)
            if fm_out is None: o = AF.render_forward(self.R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=torch.is_grad_enabled())[0]
            else:
                o = fm_out
                if aux is not None and 'video' in aux and not torch.equal(aux['video'], b['video']): raise Refused('the forward input is not the FM batch of this (x, draw)')
            L_fm = AF.fm_loss(o, b)
            p_star, w_star = pr['p_star'], pr['w_star']
            s_p = PP.sig_of_u(min(max(u32(TAG, 's_plan', int(draw['aux_seed'])) / 2.0 ** 32, 0.02), 0.98))
            eps_p = PP.plan_eps(self.dev, u32(PTAG, 'train', int(draw['aux_seed'])))
            L_plan = PP.plan_fm_loss(self.plan, p_star, w_star, pr['cond'], s_p, eps_p)
            loss = L_fm + LAM_P * L_plan
            extra = dict(plan_fm=float(L_plan.detach()))
            logs = dict(fm=float(L_fm.detach()), plan_fm=float(L_plan.detach()), s_plan=float(s_p), sig=float(draw['sig']), lam_back=self.lam_back,
                        readback=float(pr['rb'] is not None), readback_skipped_no_grad=float(pr.get('rb_skipped', False)))
            rb = pr.get('rb')
            if rb is not None:
                params = list(self.plan.parameters())
                g_fm = torch.autograd.grad(L_plan, params, retain_graph=True, allow_unused=True)
                g_fm = [torch.zeros_like(p) if g is None else g for g, p in zip(g_fm, params)]
                logs.update({'back/' + k: v for k, v in rb['logs'].items()})
                logs['back/cos_gback_gplanfm'] = _cos(rb['g_theta'], g_fm); logs['back/norm_gplanfm'] = _norm(g_fm)
                self.diag.set_expect(params, [LAM_P * g for g in g_fm], [self.lam_back * t for t in rb['g_theta']])      # r7: expected PlanNet gradient
                logs['back/norm_ratio_back_over_planfm'] = rb['logs']['norm_g_theta'] / max(_norm(g_fm), 1e-30)
                extra['back'] = rb['logs']['L_back']
                if self.lam_back != 0.0:
                    sur = sum((g.detach() * p).sum() for g, p in zip(rb['g_theta'], params))
                    loss = loss + self.lam_back * sur
            logs['null_norm'] = float(self.plan.txt.null.detach().norm()); logs.update(self.diag.emit())                   # r7
            return dict(loss=loss, fm=float(L_fm.detach()), extra=extra, extra_total=float(L_plan.detach()), logs=logs, taps_used=(), pred=o[NC * P:].detach())
        finally:
            self.write.clear(); self._prep = None

    # ---------------------------------------------------------------- internals
    def _check(self, xc, draw):
        miss = [k for k in DRAW_KEYS if k not in draw]
        if miss: raise Refused('draw lacks %s' % miss)
        if int(draw['rank']) != self.rank or str(draw['id']) != str(xc['id']): raise Refused('draw (rank %r, id %r) is not this rank / sample (%d, %r)' % (draw['rank'], draw['id'], self.rank, xc['id']))
        p = torch.as_tensor(xc['prm']); p = p[0] if p.dim() == 3 else p; rp = self.rig.prm[0]
        if tuple(rp.shape) != tuple(p.shape) or not torch.equal(rp, p.to(rp.device, rp.dtype)): raise Refused('the rig text is not this sample\'s prompt: TextSwitch.set(x) must come first')

    def _prepare(self, x, draw):
        """cond (cond_view only) -> read-back if scheduled (grad mode) -> p_D (no grad) -> PlanWrite(p_D) with the write layers' graph"""
        xc = D.cond_view(x); self._check(xc, draw)
        key = (int(draw['step']), int(draw['rank']), str(draw['id'])); aux = int(draw['aux_seed'])
        pre = torch.as_tensor(xc['prefix_rows']).to(self.dev).float()
        if 'txt_drop' not in draw: raise Refused('C1: the draw must declare txt_drop explicitly')
        drop = draw['txt_drop']; xdrop = xc.get('txt_drop')
        if not isinstance(drop, bool) or not isinstance(xdrop, bool):
            raise Refused('r7: txt_drop must be an explicit bool in the draw and in the sample (got %s / %s)' % (type(drop).__name__, type(xdrop).__name__))
        if xdrop is not drop: raise Refused('C1: draw txt_drop %s differs from the sample txt_drop %s' % (drop, xdrop))
        cond = TC.cond_c1(pre, self.rig.prm, drop)                                      # fail closed unless the prompt identity matches
        p_star, w_star = [t.to(self.dev) for t in PP.plan_target(x)]            # loss side: the target cache by id (never a condition)
        rb = None; skipped = False
        if int(draw['step']) % BACK_EVERY == BACK_PHASE:
            if torch.is_grad_enabled():
                rb = self.readback(pre, p_star, w_star, cond, aux, shuffle=(int(draw['step']) % SHUF_EVERY == SHUF_PHASE))
            else: skipped = True                                                  # no-grad callers (sigma-1 invariance test, evaluation): no read-back
        with torch.no_grad():
            p_D = PP.plan_sample(self.plan, cond, PP.plan_eps(self.dev, u32(PTAG, 'cond', aux)), PLAN_STEPS, grad=False)
        with torch.enable_grad(): self.write.set_plan(p_D.detach())
        self._prep = dict(key=key, pre=pre, cond=cond, p_D=p_D.detach(), rb=rb, rb_skipped=skipped, p_star=p_star, w_star=w_star)

    def _video_step(self, xcur, held, na, s, s2, grad):
        sa = self.rig.audio_sigma(s); v = torch.cat([held, xcur], 0)
        pv = AF.render_forward(self.R3, v, sa * na, s, sa, (), grad=grad)[0]
        return xcur + (s - s2) * pv[NC * P:]

    def video_rollout(self, pre, p, eps, na, steps, keep=True):
        """pure-noise video rollout (no grad) with PlanWrite(p) held; context rows held at CTX_T x0 + (1 - CTX_T) eps (bidit_run.Sampler);
        -> list of the future rows before each step and after the last (len steps + 1) if keep, else [final]"""
        sig = PP.sigma_grid(steps); held = PP.CTX_T * pre + (1.0 - PP.CTX_T) * eps[:NC * P]; xcur = eps[NC * P:].clone(); xs = []
        with torch.no_grad():
            self.write.set_plan(p.detach())
            for i in range(steps):
                if keep: xs.append(xcur.clone())
                xcur = self._video_step(xcur, held, na, sig[i], sig[i + 1], grad=False)
        xs.append(xcur.clone()); return xs, held, sig

    def readback(self, pre, p_star, w_star, cond, aux, shuffle=False, n_back=N_BACK):
        """r3: the r2 read-back (F1-F5, _readback_impl) inside pa_repro.reproducible(dev) -> bitwise repeatable gradient"""
        with PRP.reproducible(self.dev): out = self._readback_impl(pre, p_star, w_star, cond, aux, shuffle=shuffle, n_back=n_back)
        out['logs']['reproducible'] = 1.0; return out

    def _readback_impl(self, pre, p_star, w_star, cond, aux, shuffle=False, n_back=N_BACK):
        """F1-F5 of INTERFACE section 5 (ADD1: the read is frozen-VAE decode + pixel reader). -> dict(g_theta (list, PlanNet order), logs)"""
        t0 = time.time(); dev = self.dev; m0 = torch.cuda.max_memory_allocated() if dev.type == 'cuda' else 0
        params = list(self.plan.parameters())
        p_hat = PP.plan_sample(self.plan, cond, PP.plan_eps(dev, u32(PTAG, 'back', aux)), PLAN_STEPS, grad=True, ckpt=True)       # F1
        g = torch.Generator(device=dev); g.manual_seed(u32(TAG, 'back_video', aux)); eps, na = self.rig.draw(g)                      # F2
        xs, held, sig = self.video_rollout(pre, p_hat, eps, na, n_back, keep=True)
        xN = xs[-1].detach().requires_grad_(True)                                                                                    # F3
        L_back = self.dist(self.read_plan(torch.cat([pre, xN], 0)), p_star, w_star); t_read = time.time()
        (g_x,) = torch.autograd.grad(L_back, xN); t_read = time.time() - t_read
        p_leaf = p_hat.detach().clone().requires_grad_(True); g_p = torch.zeros_like(p_leaf); prof = []; parts = []                 # F4
        for i in reversed(range(n_back)):
            xi = xs[i].detach().requires_grad_(True)
            with torch.enable_grad():
                self.write.set_plan(p_leaf)
                x_next = self._video_step(xi, held, na, sig[i], sig[i + 1], grad=True)
                gxi, gpi = torch.autograd.grad(x_next, [xi, p_leaf], grad_outputs=g_x)
            parts.append(gpi.detach()); g_p = g_p + gpi.detach(); g_x = gxi.detach()
            prof.append(dict(i=i, gx=float(g_x.norm()), gp=float(gpi.norm())))
        self.write.clear()
        g_theta = torch.autograd.grad(p_hat, params, grad_outputs=g_p, allow_unused=True)                                          # F5
        g_theta = [torch.zeros_like(p) if t is None else t.detach() for t, p in zip(g_theta, params)]
        corr = _cos([-g_p], [p_star - p_hat.detach()])
        trunc = {('cos_trunc_last%d' % j): _cos([sum(parts[:j])], [g_p]) for j in (1, 2, 4) if j <= len(parts)}
        logs = dict(L_back=float(L_back.detach()), norm_g_p=float(g_p.norm()), norm_g_theta=_norm(g_theta), corr_cos=corr,
                    plan_dist_phat_pstar=float(PP.plan_distance(p_hat.detach(), p_star, w_star)), n_back=float(n_back), sec_decode_read_bwd=round(t_read, 3),
                    **{'prof_gx_%d' % r['i']: r['gx'] for r in prof}, **{'prof_gp_%d' % r['i']: r['gp'] for r in prof}, **trunc)     # floats only (trainer log)
        if shuffle:                                                                                      # does the video follow the plan?
            gs = torch.Generator(device='cpu'); gs.manual_seed(u32(TAG, 'shuffle', aux)); perm = torch.randperm(P, generator=gs).to(dev)
            xs2, _, _ = self.video_rollout(pre, p_hat.detach()[:, perm], eps, na, n_back, keep=False); self.write.clear()
            with torch.no_grad(): logs['L_back_shuf'] = float(self.dist(self.read_plan(torch.cat([pre, xs2[-1]], 0)), p_star, w_star))
        logs['sec'] = round(time.time() - t0, 3)
        if dev.type == 'cuda': logs['peak_gib_during'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2); logs['peak_gib_before'] = round(m0 / 2 ** 30, 2)
        return dict(g_theta=g_theta, logs=logs, p_hat=p_hat.detach(), L_back=L_back.detach())

    # ---------------------------------------------------------------- state
    def _items(self):
        it = [(k + s, self.lora[2 * i + j]) for i, k in enumerate(self.names) for j, s in enumerate(('.A', '.B'))]
        return it + [('plan.' + k, v) for k, v in sorted(self.plan.state_dict().items())] + [('write.' + k, v) for k, v in sorted(self.write.state_dict().items())]

    def digest(self): return AF.tensor_digest(self._items())

    def state_dict(self):
        return dict(arm=self.arm, version=VERSION, names=list(self.names), lora=AF.lora_state(self.names, self.lora),
                    plan={k: v.detach().cpu().clone() for k, v in self.plan.state_dict().items()}, write={k: v.detach().cpu().clone() for k, v in self.write.state_dict().items()},
                    write_blocks=list(self.write.blocks), plan_scales=dict(PHI_SCALES=list(PP.PHI_SCALES), pinned=PP.PINNED), lam=dict(p=LAM_P, back=self.lam_back))

    def load_state_dict(self, d):
        if d.get('arm') != self.arm or d.get('version') != VERSION or list(d.get('names') or []) != self.names: raise Refused('state is for %r %r, not %r %r' % (d.get('arm'), d.get('version'), self.arm, VERSION))
        if list(d.get('write_blocks') or []) != list(self.write.blocks): raise Refused('write blocks differ')
        if d.get('plan_scales') != dict(PHI_SCALES=list(PP.PHI_SCALES), pinned=PP.PINNED): raise Refused('plan scales differ from pa_plan constants')
        AF.put_lora(self.names, self.lora, d['lora']); self.plan.load_state_dict(d['plan']); self.write.load_state_dict(d['write'])

    def sampler_spec(self):
        return dict(arm=self.arm, version=VERSION, code=SELF, entry=MODNAME + '.build_sampler(handoff, dev, main_self, extra_mods)', inference_noop=False,
                    plan_scales=dict(PHI_SCALES=list(PP.PHI_SCALES), pinned=PP.PINNED),
                    plan='pa_plan.plan_sample(PlanNet with C1 text branch, cond_c1(prefix_rows, rig.prm = formal empty prompt via TextSwitch, drop=True), eps = plan_eps(dev, u32("mix21/plan_noise_v1", key)), 30 steps, shift-12 grid, no grad)',
                    video='bidit_run.Sampler(rig, x0c, gen).run(Rf), Rf = arm_fm.render_forward (R None, no taps) with PlanWrite(plan) at block inputs %s; video eps = rig.draw(gen)' % (list(self.write.blocks),),
                    training_only=['read', 'read-back loss', 'plan FM'], lora=dict(AF.LORA, n_modules=AF.LORA['n_blocks'] * len(AF.LORA['kinds'])))


def make_arm(E, name):
    """mix21_env.make_arm entry"""
    if not PP.PINNED: raise Refused('plan scales not pinned (pa_plan.PINNED False): INTERFACE_ADD1 / check C1 first')
    if PRP.needs_cublas(E['dev']) and not PRP.cublas_ok(): raise Refused('r3: CUBLAS_WORKSPACE_CONFIG must be one of %s in the training job env (reproducible read-back)' % (PRP.CUBLAS_OK,))
    return Arm(E, name)


# ------------------------------------------------------------------ evaluation (session 4 through mix21_eval_api.build_sampler)
class PAWindow:
    def __init__(self, E, arm):
        self.E, self.arm = E, arm; p, t = D.empty_prompt(); E['sw'].set(p, t, key='empty')
        self.prm_sha256 = sha256_file(D.EMPTY); self.last_diag = None

    def cond(self, x0c, rig):
        """C1 inference condition: the declared empty protocol (drop=True), cross-checked with the TextSwitch key and the formal identity (fail closed)"""
        TC.check_switch(self.E.get('sw'), True); return TC.cond_c1(x0c, rig.prm, True)

    @torch.no_grad()
    def window(self, frames17, prefix_rows, gen, key):
        """frames17 unused (no DIS state); prefix_rows (1260, 96) -> (rows (8064, 96) float32 CPU, frames (107, 384, 672, 3) uint8)"""
        import bidit_run as BR
        import numpy as np
        E, arm = self.E, self.arm; rig = E['model'].rig; dev = E['dev']
        x0c = E['TS'].CFT.assert_state_input(prefix_rows, torch).float().to(dev)
        cond = self.cond(x0c, rig); pk = u32(PTAG, key)                                  # C1: declared empty protocol (Verified), fail closed
        p = PP.plan_sample(arm.plan, cond, PP.plan_eps(dev, pk), PLAN_STEPS, grad=False); arm.write.set_plan(p)
        try:
            Rf = lambda v, a, sv, sa: AF.render_forward(E['model'].R, v, a, sv, sa, (), grad=False)[0]
            S = BR.Sampler(rig, x0c, gen); x = S.run(Rf)
        finally: arm.write.clear()
        fr = rig.decode(x)
        self.last_diag = dict(key=key, plan_noise_seed=pk, prm_sha256=self.prm_sha256, S=int(rig.S), vs=int(rig.vs), plan_rms=[float(p[..., c].square().mean().sqrt()) for c in range(CP)],
                              write_calls=arm.write.calls)
        return x.detach().cpu(), (fr if isinstance(fr, np.ndarray) else np.asarray(fr))


def own_mods():
    """the project modules this arm loads (name -> project-relative path) for the callers' import audit"""
    return {MODNAME: SELF, 'pa_plan': PP.SELF, 'pa_read': PR.SELF, 'pa_energy': 'srcfield/handoff/mix21_pa/pa_energy.py', 'arm_fm': AF.SELF, 'pa_repro': PRP.SELF, 'pa_textnull_r7': TC.SELF, 'pa_stepdiag_r7': SD.SELF,
            'h3e_core': 'mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx/h3e_core.py'}


def sampler_env_args(main_self=None, extra_mods=None):
    """r2: the caller's audit inputs -> build_env kwargs; sets MIX21_MAIN_SELF when main_self is given; refuses a caller entry that maps one of
    this arm's modules elsewhere"""
    mods = dict(extra_mods or {})
    for k, v in own_mods().items():
        if k in mods and mods[k] != v: raise Refused('extra_mods maps %s to %r, this arm loads %r' % (k, mods[k], v))
        mods[k] = v
    if main_self is not None:
        if not isinstance(main_self, str) or not main_self or main_self.startswith('/'): raise Refused('main_self must be a project-relative path: %r' % (main_self,))
        os.environ['MIX21_MAIN_SELF'] = main_self
    return dict(extra_mods=mods)


def build_sampler(handoff, dev=None, main_self=None, extra_mods=None):
    """handoff = mix21_eval_api.load_handoff(...) (step 2500 only, sha checked there): lora = ckpt['lora'], arm_state = this arm's state_dict.
    r2: main_self (the caller's __main__, project-relative) and extra_mods (V.MODS + API + caller extras) are forwarded to mix21_env.build_env"""
    import mix21_env as V
    H = handoff
    if H.get('arm') not in ARMS: raise Refused('not a PA handoff: %r' % H.get('arm'))
    if int(H.get('step', -1)) != 2500: raise Refused('only step 2500 is evaluated')
    kw = sampler_env_args(main_self, extra_mods)
    E = V.build_env(dev=dev, **kw) if dev is not None else V.build_env(**kw); E['BR'].put_lora(E['names'], E['lora'], H['lora'])
    arm = Arm(E, H['arm'], diag_steps=()); arm.load_state_dict(H['arm_state'])                     # r7: no optimisation hooks at evaluation
    st = AF.lora_state(arm.names, arm.lora)
    if any(not torch.equal(st[k][s], H['lora'][k][s].detach().cpu()) for k in arm.names for s in ('A', 'B')): raise Refused('checkpoint lora and arm_state lora differ')
    arm.plan.eval(); return PAWindow(E, arm)


# ------------------------------------------------------------------ self-test (CPU; session 3's tiny real-class H3)
def selftest():
    import arm_fm_selftest as AST
    assert __debug__ and sys.flags.optimize == 0 and not os.environ.get('PYTHONOPTIMIZE'), 'assertions must be live'
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    n = [0]; fails = []
    def case(name, fn):
        n[0] += 1
        try: ok, info = fn()
        except Exception: ok, info = False, traceback.format_exc()[-1500:]
        print('%-4s %-70s %s' % ('ok' if ok else 'FAIL', name, info), flush=True)
        if not ok: fails.append(name)
    case('threads read back', lambda: (torch.get_num_threads() == int(os.environ.get('SLURM_CPUS_PER_TASK', '4')), str(torch.get_num_threads())))
    E, H3, CFT = AST.tiny_setup(0)
    # C1b fixture: selftest_cpu.tiny's prompt is the formal empty prompt; ordinary (txt_drop False) cases need a caption -> seeded caption, same shape
    _PRM_EMPTY = E['rig'].prm
    E['rig'].prm = (3.0 * torch.randn(_PRM_EMPTY.shape, generator=torch.Generator().manual_seed(u32('mix21_pa/c1_v1', 'tiny_caption')))).to(_PRM_EMPTY.dtype)
    class FakeVAE(torch.nn.Module):                     # stand-in for the frozen base VAE with the real one's clip loop (pa_read selftest): 1x1x1 conv to RGB, nearest upsampling
        def __init__(s):
            super().__init__(); s.lin = torch.nn.Conv3d(24, 3, 1)
            with torch.no_grad(): s.lin.weight.normal_(0, 0.3, generator=torch.Generator().manual_seed(5)); s.lin.bias.zero_()
            s.requires_grad_(False)
        def _decode_clip(s, z): return F.interpolate(s.lin(z), scale_factor=(4, 16, 16), mode='nearest')
        def decode(s, z, return_dict=False):
            outs = [s._decode_clip(z[:, :, i:i + 5]) for i in range(0, z.shape[2], 5)]; return (torch.cat(outs, 2)[:, :, 3:3 + PR.NF],)
    one = lambda c: torch.ones(1, c, 1, 1, 1)
    VAE = (FakeVAE(), 0 * one(24), one(24), 0.5 * one(3), 0.25 * one(3))
    TB = dict(write_blocks=(2, 3), plan_kw=dict(d=32, heads=2, depth=2), spec=dict(AF.LORA, rank=4, alpha=4.0, n_blocks=3), vae=VAE, k_read=(2, 11))
    PP.plan_target = lambda x: PP.fake_target(x['id'])          # TEST ONLY: the documented fake with the cache layout (no cache on CPU)
    def mk(arm='paback'): return Arm(E, arm, **TB)
    def sample_draw(step=9, seed=0, sig=0.6, fut=None):
        """a sample in mix21_data.load_sample's form (future rows only in x['loss'])"""
        rig = E['rig']; g = torch.Generator().manual_seed(500 + seed); N = int(rig.prm.shape[1])
        pre = torch.randn(NC * P, 96, generator=g); f = torch.randn(NFU * P, 96, generator=g) if fut is None else fut
        d = dict(step=step, rank=3, epoch=0, id='nv_%06d' % seed, domain='nv', sig=sig, fm_seed=12345, txt_drop=False, mirror_seed=11, perm_seed=13, aux_seed=4242 + step, rounds=1)
        x = dict(id=d['id'], domain='nv', source_id='src', group_id='grp', prefix_rows=pre, prm=rig.prm[0].clone(), tags=torch.zeros(N, dtype=torch.long),
                 state=dict(B=0), clip_fps=29.97, stride=1, source_fps=29.97, draw=d, txt_drop=False, loss=D.LossSide(f))
        return x, d
    def grads(loss, ps): return torch.autograd.grad(loss, ps, allow_unused=True, retain_graph=True)
    A1 = mk('paback')
    def c_bitwise():
        x, d = sample_draw(step=3); A1._prepare(x, d); b = A1.batch(x, d)
        o_pa = AF.render_forward(A1.R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=False)[0]; A1.write.clear(); A1._prep = None
        o_fm = AF.render_forward(A1.R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=False)[0]        # = the fm arm's forward (no PlanWrite)
        return torch.equal(o_pa, o_fm), 'max |diff| %.3e' % float((o_pa - o_fm).abs().max())
    case('step 0: video output with PlanWrite(p_D) == fm forward bitwise', c_bitwise)
    def c_groups():
        g = A1.param_groups(); names = [x['name'] for x in g]; cg = [x['clip_group'] for x in g]; ids = [id(p) for x in g for p in x['params']]
        return names == ['render_lora', 'pa_plan', 'pa_write'] and cg == ['lora', 'pa_plan', 'pa_write'] and len(ids) == len(set(ids)) and all(x['lr'] == 1e-4 for x in g), str(list(zip(names, cg)))
    case('param groups: render_lora / pa_plan / pa_write, disjoint, lr 1e-4', c_groups)
    def c_ordinary():
        x, d = sample_draw(step=3); out = A1.step_loss(x, d)
        L = out['loss']; ok = L.dim() == 0 and bool(torch.isfinite(L)) and 'back' not in out['extra'] and 'plan_fm' in out['extra'] and out['pred'].shape == (NFU * P, 96) and not out['pred'].requires_grad
        gp = grads(L, list(A1.plan.parameters())); gw = grads(L, list(A1.write.parameters())); gl = grads(L, A1.lora)
        nz = lambda gs: sum(float(t.abs().sum()) for t in gs if t is not None)
        zero_w_only = all((t is None or float(t.abs().sum()) == 0) for t in gw[:4]) and all(float(gw[4 + 2 * k].abs().sum()) > 0 for k in range(len(A1.write.outs)))
        return ok and nz(gp) > 0 and nz(gl) > 0 and zero_w_only, 'L %.4f plan %.2e lora %.2e write-out %s roles %s' % (float(L.detach()), nz(gp), nz(gl), ['%.1e' % float(gw[4 + 2 * k].abs().sum()) for k in range(len(A1.write.outs))], x['loss'].accessed)
    case('ordinary step: loss, pred; grads plan + lora; write: only the zero layers', c_ordinary)
    def c_roles():
        x, d = sample_draw(step=9); A1.step_loss(x, d); acc = list(x['loss'].accessed)
        return acc == ['fm_target'] * len(acc) and len(acc) >= 1, str(acc)
    case('future rows reached only as the FM target (plan target from the cache by id)', c_roles)
    def c_nograd_written():
        x, d = sample_draw(step=9); allp = lambda: list(A1.plan.parameters()) + list(A1.write.parameters()) + A1.lora
        before = [p.grad for p in allp()]; out = A1.step_loss(x, d); after = [p.grad for p in allp()]
        return all(a is None for a in before) and all(a is None for a in after) and 'back' in out['extra'], 'read-back step, .grad untouched'
    case('read-back step writes no .grad anywhere', c_nograd_written)
    def c_closed():
        x, d = sample_draw(step=9); out = A1.step_loss(x, d); lg = out['logs']
        return lg['back/norm_g_theta'] == 0.0 and lg['back/norm_g_p'] == 0.0, 'norm g_p %.3e g_theta %.3e' % (lg['back/norm_g_p'], lg['back/norm_g_theta'])
    case('real init: read-back gradient exactly zero (zero PlanWrite)', c_closed)
    A2 = mk('paback'); A0 = mk('pa0')
    with torch.no_grad():
        gg = torch.Generator().manual_seed(31)
        for o in A2.write.outs: o.weight.copy_(0.05 * torch.randn(o.weight.shape, generator=gg))
        for b in A2.plan.blocks: b.mod.weight.copy_(0.05 * torch.randn(b.mod.weight.shape, generator=gg))
        A2.plan.out.weight.copy_(0.1 * torch.randn(A2.plan.out.weight.shape, generator=gg))
        for pa, pb in zip(list(A2.plan.parameters()) + list(A2.write.parameters()), list(A0.plan.parameters()) + list(A0.write.parameters())): pb.copy_(pa)
    def c_open():
        x, d = sample_draw(step=9); out = A2.step_loss(x, d); lg = out['logs']
        return lg['back/norm_g_theta'] > 0 and lg['back/norm_g_p'] > 0 and math.isfinite(lg['back/L_back']), 'L_back %.4f |g_p| %.3e |g_theta| %.3e cos(gback, gplanfm) %.3f corr %.3f' % (
            lg['back/L_back'], lg['back/norm_g_p'], lg['back/norm_g_theta'], lg['back/cos_gback_gplanfm'], lg['back/corr_cos'])
    case('non-degenerate weights: read-back gradient reaches PlanNet', c_open)
    def c_surrogate():
        x, d = sample_draw(step=9); out2 = A2.step_loss(x, d); x0_, d0_ = sample_draw(step=9); out0 = A0.step_loss(x0_, d0_)
        ps2 = list(A2.plan.parameters()); others2 = list(A2.write.parameters()) + A2.lora
        g2 = grads(out2['loss'], ps2); g0 = grads(out0['loss'], list(A0.plan.parameters()))
        pre = x['prefix_rows'].float(); p_star, w_star = PP.plan_target(x)
        rb = A2.readback(pre, p_star, w_star, TC.cond_c1(pre, A2.rig.prm, False), int(d['aux_seed']))
        diff = max(float((a - b - LAM_BACK['paback'] * t).abs().max()) for a, b, t in zip(g2, g0, rb['g_theta'])); scale = max(float(t.abs().max()) for t in rb['g_theta'])
        ow2 = grads(out2['loss'], others2); ow0 = grads(out0['loss'], list(A0.write.parameters()) + A0.lora)
        d_other = max(float((a - b).abs().max()) for a, b in zip(ow2, ow0) if a is not None and b is not None)
        sur = sum((t * p).sum() for t, p in zip(rb['g_theta'], ps2)); gs = torch.autograd.grad(sur, others2, allow_unused=True)
        iso = all(t is None or float(t.abs().max()) == 0.0 for t in gs)
        return diff <= 1e-5 * max(1.0, scale) and d_other == 0.0 and iso, 'plan diff %.2e (scale %.2e); LoRA/PlanWrite diff %.2e; surrogate grad on LoRA/PlanWrite zero %s' % (diff, scale, d_other, iso)
    case('surrogate: paback - pa0 = lambda g_theta on PlanNet, exactly 0 on LoRA / PlanWrite', c_surrogate)
    def c_vjp():
        x, d = sample_draw(step=9); pre = x['prefix_rows'].float(); p_star, w_star = PP.plan_target(x)
        cond = TC.cond_c1(pre, A2.rig.prm, False); aux = int(d['aux_seed'])
        rb = A2.readback(pre, p_star, w_star, cond, aux, n_back=2)
        params = list(A2.plan.parameters())
        p_hat = PP.plan_sample(A2.plan, cond, PP.plan_eps(A2.dev, u32(PTAG, 'back', aux)), PLAN_STEPS, grad=True, ckpt=False)
        g = torch.Generator(); g.manual_seed(u32(TAG, 'back_video', aux)); eps, na = A2.rig.draw(g)
        sig = PP.sigma_grid(2); held = PP.CTX_T * pre + (1 - PP.CTX_T) * eps[:NC * P]; xcur = eps[NC * P:].clone()
        with torch.enable_grad():
            A2.write.set_plan(p_hat)
            for i in range(2): xcur = A2._video_step(xcur, held, na, sig[i], sig[i + 1], grad=True)
            L = A2.dist(A2.read_plan(torch.cat([pre, xcur], 0)), p_star, w_star)
            gd = torch.autograd.grad(L, params, allow_unused=True)
        A2.write.clear()
        gd = [torch.zeros_like(p) if t is None else t for t, p in zip(gd, params)]
        diff = max(float((a - b).abs().max()) for a, b in zip(rb['g_theta'], gd)); scale = max(float(t.abs().max()) for t in gd)
        rel = math.sqrt(sum(float(((a - b) ** 2).sum()) for a, b in zip(rb['g_theta'], gd))) / max(_norm(gd), 1e-30); cs = _cos(rb['g_theta'], gd)
        with torch.no_grad(): A2.write.set_plan(p_hat.detach()); x1n = A2._video_step(eps[NC * P:].clone(), held, na, sig[0], sig[1], grad=False)
        with torch.enable_grad(): A2.write.set_plan(p_hat.detach()); x1g = A2._video_step(eps[NC * P:].clone(), held, na, sig[0], sig[1], grad=True).detach()
        A2.write.clear(); fwd = float((x1n - x1g).abs().max())
        return cs >= 0.999 and rel <= 1e-2 and abs(float(L) - rb['logs']['L_back']) < 1e-5, 'cos %.6f rel L2 %.2e max-elem %.2e (scale %.2e) fwd no-grad vs grad %.2e L %.6f vs %.6f' % (
            cs, rel, diff / max(scale, 1e-30), scale, fwd, float(L), rb['logs']['L_back'])
    case('F4 reverse VJP == direct autograd through a 2-step rollout (cos >= 0.999, rel L2 <= 1e-2)', c_vjp)
    def c_determinism():
        x, d = sample_draw(step=9); a = A2.step_loss(x, d); x2, d2 = sample_draw(step=9); b = A2.step_loss(x2, d2)
        return torch.equal(a['loss'].detach(), b['loss'].detach()) and a['logs']['back/L_back'] == b['logs']['back/L_back'], 'loss %.6f' % float(a['loss'].detach())
    case('deterministic given x[draw] (two calls equal)', c_determinism)
    def c_shuffle_logged():
        x, d = sample_draw(step=49); out = A2.step_loss(x, d); lg = out['logs']
        return 'back/L_back_shuf' in lg and math.isfinite(lg['back/L_back_shuf']) and 'back/cos_trunc_last1' in lg, 'L_back %.4f shuf %.4f trunc1 %.3f' % (lg['back/L_back'], lg['back/L_back_shuf'], lg['back/cos_trunc_last1'])
    case('step 49: shuffle control + truncation profile logged', c_shuffle_logged)
    def c_pa0_same_except_lam():
        x, d = sample_draw(step=9); o2 = A2.step_loss(x, d); x0_, d0_ = sample_draw(step=9); o0 = A0.step_loss(x0_, d0_)
        same = o2['logs']['back/L_back'] == o0['logs']['back/L_back'] and o2['extra']['plan_fm'] == o0['extra']['plan_fm'] and o2['fm'] == o0['fm']
        return same and o0['logs']['lam_back'] == 0.0 and o2['logs']['lam_back'] == 1.0, 'pa0 logs the same read-back, lambda 0'
    case('pa0 = paback except lambda_back (same read-back values logged)', c_pa0_same_except_lam)
    def c_no_future_in_cond():
        x, d = sample_draw(step=3); A1._prepare(x, d); c1 = A1._prep['cond']; pD1 = A1._prep['p_D']; A1.write.clear(); A1._prep = None
        x2, _ = sample_draw(step=3, fut=torch.full((NFU * P, 96), 7.0)); A1._prepare(x2, d); c2 = A1._prep['cond']; pD2 = A1._prep['p_D']; A1.write.clear(); A1._prep = None
        return torch.equal(c1['ctx'], c2['ctx']) and torch.equal(c1['txt'], c2['txt']) and torch.equal(pD1, pD2) and x2['loss'].accessed == [], 'cond / sampled plan unchanged; x[loss] not opened by _prepare'
    case('condition + sampled plan independent of future rows; x[loss] unread', c_no_future_in_cond)
    def c_sigma1_invariance():
        # session 1's mix21_env.sigma1_future_invariance, here on a read-back step (step 9) and under no_grad: pred bitwise equal
        xa, da = sample_draw(step=9, sig=1.0); xb, db = sample_draw(step=9, sig=1.0, fut=torch.randn(NFU * P, 96, generator=torch.Generator().manual_seed(123)))
        with torch.no_grad(): pa = A2.step_loss(xa, da); pb = A2.step_loss(xb, db)
        return torch.equal(pa['pred'], pb['pred']) and pa['logs']['readback_skipped_no_grad'] == 1.0, 'max |diff| %.2e; read-back skipped under no_grad' % float((pa['pred'] - pb['pred']).abs().max())
    case('sigma 1: pred bitwise invariant to future rows (no_grad, read-back skipped)', c_sigma1_invariance)
    def c_refuse_unprepared():
        x, d = sample_draw(step=3); b = A1.batch(x, d)
        try: A1.step_loss(x, d, fm_out=torch.zeros(NL * P, 96), aux=dict(video=b['video'], taps={}), taps={}); return False, 'not refused'
        except Refused as e: return True, str(e)[:60]
    case('ADD2 shape: fm_out without a prepared plan is refused', c_refuse_unprepared)
    def c_add2_shape():
        x, d = sample_draw(step=3); A2.extra_rows(x, d); b = A2.batch(x, d)
        o, aux = A2.forward(None, b['video'], b['aud'], b['sig'], b['sa'], None, True); out = A2.step_loss(x, d, o, aux, aux['taps'])
        x2, d2 = sample_draw(step=3); ref = A2.step_loss(x2, d2)
        return abs(float(out['loss'].detach()) - float(ref['loss'].detach())) < 1e-6, '%.6f vs %.6f' % (float(out['loss'].detach()), float(ref['loss'].detach()))
    case('ADD2 call shape (extra_rows, forward, step_loss) == ADD1 shape', c_add2_shape)
    def c_refuse_prompt():
        x, d = sample_draw(step=3); x['prm'] = x['prm'] + 1.0
        try: A1.step_loss(x, d); return False, 'not refused'
        except Refused as e: return True, str(e)[:50]
    case('a sample whose prompt is not the rig text is refused', c_refuse_prompt)
    def c_state():
        sd = A2.state_dict(); A3 = mk('paback'); A3.load_state_dict(sd); ok = A3.digest() == A2.digest() and A3.digest() != A3.init_digest; A3.write.uninstall()
        return ok, A2.digest()[:12]
    case('state_dict round trip; digest changes with weights', c_state)
    def c_refuse():
        r = []
        try: mk('pa1'); r.append(False)
        except Refused: r.append(True)
        if not PP.PINNED:
            try: make_arm(E, 'paback'); r.append(False)
            except Refused: r.append(True)
        return all(r), 'unknown arm refused; make_arm refuses while scales are not pinned (%s)' % (not PP.PINNED)
    case('unknown arm refused; make_arm refuses unpinned scales', c_refuse)
    def c_spec():
        s = A2.sampler_spec(); return s['inference_noop'] is False and 'plan_noise_v1' in s['plan'] and 'rig.draw(gen)' in s['video'] and s['entry'].startswith(os.path.basename(SELF)[:-3] + '.build_sampler'), s['entry']
    case('sampler_spec: plan from the prefix, video eps rig.draw(gen), entry build_sampler', c_spec)
    # ---- r2 cases (appended): build_sampler forwards main_self / extra_mods to mix21_env.build_env (a fake mix21_env records the call)
    class _Stop(Exception): pass
    def _fake_env(rec):
        import types
        m = types.ModuleType('mix21_env')
        def build_env(dev=None, rank=0, world=1, extra_mods=None): rec.append(dict(dev=dev, extra_mods=extra_mods, main=os.environ.get('MIX21_MAIN_SELF'))); raise _Stop()
        m.build_env = build_env; return m
    def _with_fake(fn):
        rec = []; old_m = sys.modules.get('mix21_env'); old_e = os.environ.get('MIX21_MAIN_SELF'); sys.modules['mix21_env'] = _fake_env(rec)
        try: out = fn(rec)
        finally:
            if old_m is None: sys.modules.pop('mix21_env', None)
            else: sys.modules['mix21_env'] = old_m
            if old_e is None: os.environ.pop('MIX21_MAIN_SELF', None)
            else: os.environ['MIX21_MAIN_SELF'] = old_e
        return out
    HS = dict(arm='paback', step=2500, lora={}, arm_state={})
    def c_fwd(rec):
        try: build_sampler(HS, None, main_self='srcfield/x/eval_main.py', extra_mods={'mix21_eval_api_r4': 'srcfield/handoff/mix21/mix21_eval_api_r4.py'}); return False, 'no call'
        except _Stop: pass
        r = rec[-1]; em = r['extra_mods'] or {}
        ok = (r['main'] == 'srcfield/x/eval_main.py' and em.get('mix21_eval_api_r4') == 'srcfield/handoff/mix21/mix21_eval_api_r4.py' and all(em.get(k) == v for k, v in own_mods().items())
              and r['dev'] is None and em.get(MODNAME) == SELF)
        return ok, 'main %s, %d mods' % (r['main'], len(em))
    case('r2 build_sampler forwards main_self (env) and extra_mods (caller + own modules) to build_env', lambda: _with_fake(c_fwd))
    def c_conflict(rec):
        try: build_sampler(HS, None, main_self='srcfield/x/eval_main.py', extra_mods={'pa_plan': 'srcfield/elsewhere/pa_plan.py'}); return False, 'not refused'
        except Refused as e: return len(rec) == 0, str(e)[:80]
        except _Stop: return False, 'build_env called'
    case('r2 a caller entry mapping an arm module elsewhere is refused before build_env', lambda: _with_fake(c_conflict))
    def c_refuse_first(rec):
        r = []
        for h_ in (dict(HS, arm='bi'), dict(HS, step=2499)):
            try: build_sampler(h_, None, main_self='srcfield/x/eval_main.py'); r.append(False)
            except Refused: r.append(True)
            except _Stop: r.append(False)
        return all(r) and len(rec) == 0 and os.environ.get('MIX21_MAIN_SELF') != 'srcfield/x/eval_main.py', str(r)
    case('r2 a non-PA or non-2500 handoff is refused before the env is touched', lambda: _with_fake(c_refuse_first))
    def c_dev_none(rec):
        os.environ['MIX21_MAIN_SELF'] = 'srcfield/x/previous_main.py'
        try: build_sampler(HS, torch.device('cpu'))
        except _Stop: pass
        r = rec[-1]; em = r['extra_mods'] or {}
        return str(r['dev']) == 'cpu' and set(em) == set(own_mods()) and r['main'] == 'srcfield/x/previous_main.py', str(sorted(em))[:120]
    case('r2 without caller extras: own modules only, dev passed through, MIX21_MAIN_SELF untouched', lambda: _with_fake(c_dev_none))
    def c_abs(rec):
        try: build_sampler(HS, None, main_self='/abs/eval_main.py'); return False, 'not refused'
        except Refused: return len(rec) == 0, 'absolute main_self refused'
        except _Stop: return False, 'build_env called'
    case('r2 an absolute main_self is refused', lambda: _with_fake(c_abs))
    # ---- r3 cases (appended): the read-back runs inside pa_repro.reproducible()
    def c_r3_inside():
        x, d = sample_draw(step=9); pre = x['prefix_rows'].float(); p_star, w_star = PP.plan_target(x); cond = TC.cond_c1(pre, A2.rig.prm, False); aux = int(d['aux_seed'])
        c0 = PRP.det_grid_sample.calls; f0 = (torch.are_deterministic_algorithms_enabled(), F.grid_sample)
        rb = A2.readback(pre, p_star, w_star, cond, aux, n_back=2)
        used = PRP.det_grid_sample.calls > c0; f1 = (torch.are_deterministic_algorithms_enabled(), F.grid_sample)
        return used and f1 == f0 and f1[1] is PRP._NATIVE and rb['logs'].get('reproducible') == 1.0, 'det grid_sample calls %d; flags restored %s' % (PRP.det_grid_sample.calls - c0, f1 == f0)
    case('r3 read-back runs inside reproducible() (det grid_sample used; flags and grid_sample restored; logged)', c_r3_inside)
    def c_r3_repeat():
        x, d = sample_draw(step=9); pre = x['prefix_rows'].float(); p_star, w_star = PP.plan_target(x); cond = TC.cond_c1(pre, A2.rig.prm, False); aux = int(d['aux_seed'])
        a = A2.readback(pre, p_star, w_star, cond, aux, n_back=2); b = A2.readback(pre, p_star, w_star, cond, aux, n_back=2)
        return a['logs']['L_back'] == b['logs']['L_back'] and all(torch.equal(t, u) for t, u in zip(a['g_theta'], b['g_theta'])), 'L %.6f, g_theta bitwise' % a['logs']['L_back']
    case('r3 read-back repeats bitwise (L_back and g_theta)', c_r3_repeat)
    def c_r3_cublas():
        o_n, o_c = PRP.needs_cublas, PRP.cublas_ok
        try:
            PRP.needs_cublas = lambda dev=None: True; PRP.cublas_ok = lambda env=None: False
            try: make_arm(E, 'paback'); r1 = False
            except Refused as e: r1 = 'CUBLAS' in str(e)
            PRP.cublas_ok = lambda env=None: True; g_ = globals(); oA = g_['Arm']; calls = []
            g_['Arm'] = lambda E_, name_: calls.append(name_) or 'stub'                          # r4: stub constructor (the real one needs the 50-block H3)
            try: r2 = make_arm(E, 'paback') == 'stub' and calls == ['paback']
            finally: g_['Arm'] = oA
        finally: PRP.needs_cublas, PRP.cublas_ok = o_n, o_c
        return r1 and r2, 'refused without, built with CUBLAS_WORKSPACE_CONFIG (simulated CUDA)'
    case('r3 make_arm refuses on CUDA without CUBLAS_WORKSPACE_CONFIG', c_r3_cublas)
    def c_r3_mods():
        m = own_mods(); return m.get('pa_repro') == PRP.SELF and m.get(MODNAME) == SELF and m.get('pa_textnull_r7') == TC.SELF and m.get('pa_stepdiag_r7') == SD.SELF and VERSION == 'mix21_pa_v8', str(sorted(m))
    case('r3 own_mods includes pa_repro (+ pa_textnull_c1); VERSION mix21_pa_c1_v1 (C1)', c_r3_mods)
    # ---- C1 cases (appended); A3 = a fresh paback arm with seeded opened PlanNet / PlanWrite (zero-init gates closed would make gradients vanish)
    A3 = mk('paback')
    with torch.no_grad():
        go = torch.Generator().manual_seed(u32('mix21_pa/c1_v1', 'selftest_open'))
        for o in A3.write.outs: o.weight.copy_(0.02 * torch.randn(o.weight.shape, generator=go))
        for bl in A3.plan.blocks: bl.mod.weight.copy_(0.05 * torch.randn(bl.mod.weight.shape, generator=go))
        A3.plan.out.weight.copy_(0.1 * torch.randn(A3.plan.out.weight.shape, generator=go))
    def c_c1_unit():
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): rc = TC.selftest()
        return rc == 0, buf.getvalue().strip().splitlines()[-1]
    case('C1 pa_textnull_c1 unit selftest passes', c_c1_unit)
    def c_c1_struct():
        keys = sorted(k for k in A2.plan.state_dict() if k.startswith('txt.'))
        sd = A2.state_dict(); sd_old = dict(sd, version='mix21_pa_v7')
        try: mk('paback').load_state_dict(sd_old); r_old = False
        except Refused: r_old = True
        return isinstance(A2.plan.txt, TC.TxtMaskC1) and keys == ['txt.bias', 'txt.null', 'txt.weight'] and r_old, 'keys %s; r4 state refused %s' % (keys, r_old)
    case('C1 arm: TxtMaskC1 installed, state keys txt.weight / txt.bias / txt.null, r4 state refused', c_c1_struct)
    def c_c1_caption_grads():
        x, d = sample_draw(step=3); out = A3.step_loss(x, d); ps = list(A3.plan.parameters()); nm = [n_ for n_, _ in A3.plan.named_parameters()]
        g = torch.autograd.grad(out['loss'], ps, allow_unused=False)
        null = g[nm.index('txt.null')]; w = g[nm.index('txt.weight')]
        return (not bool((null != 0).any())) and bool((w != 0).any()) and all(bool(torch.isfinite(t).all()) for t in g), 'materialised; caption: null exactly 0, txt.weight live'
    case('C1 caption step: all PlanNet gradients materialised, null exactly 0', c_c1_caption_grads)
    def c_c1_failclosed():
        r = []
        x, d = sample_draw(step=3); x2 = dict(x, txt_drop=True); d2 = dict(d, txt_drop=True); x2['draw'] = d2
        try: A3.step_loss(x2, d2); r.append(False)
        except Refused: r.append(True)
        d3 = dict(d, txt_drop=True)
        try: A3.step_loss(x, d3); r.append(False)
        except Refused: r.append(True)
        d4 = {k: v for k, v in d.items() if k != 'txt_drop'}
        try: A3.step_loss(x, d4); r.append(False)
        except Refused: r.append(True)
        return all(r), 'drop with a caption / draw-vs-sample mismatch / undeclared drop: refused %s' % r
    case('C1 fail closed in the arm (declared drop without the formal prompt, mismatch, undeclared)', c_c1_failclosed)
    def c_c1_caption_identity():
        x, d = sample_draw(step=3); pre = x['prefix_rows'].float(); cond_c = TC.cond_c1(pre, A3.rig.prm, False); cond_a = PP.plan_inputs(pre, A3.rig.prm)
        eps = PP.plan_eps(A3.dev, 77); W_ = A3.plan.txt; lin = torch.nn.Linear(W_.in_features, W_.out_features)
        with torch.no_grad(): lin.weight.copy_(W_.weight); lin.bias.copy_(W_.bias)
        pc = PP.plan_sample(A3.plan, cond_c, eps, 30, grad=False); A3.plan.txt = lin
        try: pa = PP.plan_sample(A3.plan, cond_a, eps, 30, grad=False)
        finally: A3.plan.txt = W_
        return torch.equal(pc.view(torch.int32), pa.view(torch.int32)), 'caption plan byte-identical to the original text Linear'
    case('C1 caption plan byte-identical to the original (30 steps)', c_c1_caption_identity)
    def c_c1_empty_plannet():
        e = TC.empty_rows(); x, d = sample_draw(step=3); pre = x['prefix_rows'].float(); cond = TC.cond_c1(pre, e, True)
        with torch.no_grad(): A3.plan.txt.null.normal_(0, 0.05, generator=torch.Generator().manual_seed(9))
        try:
            ps = list(A3.plan.parameters()); nm = [n_ for n_, _ in A3.plan.named_parameters()]
            p_s = PP.plan_eps(A3.dev, 5); L = PP.plan_fm_loss(A3.plan, *PP.fake_target(x['id']), cond, 0.4, p_s)
            g = torch.autograd.grad(L, ps, allow_unused=False)
            iso = (not bool((g[nm.index('txt.weight')] != 0).any())) and (not bool((g[nm.index('txt.bias')] != 0).any())) and bool((g[nm.index('txt.null')] != 0).any())
            fin_ = all(bool(torch.isfinite(t).all()) for t in g)
        finally:
            with torch.no_grad(): A3.plan.txt.null.zero_()
        return iso and fin_, 'formal empty: txt.weight / txt.bias exactly 0, null live (opened null), finite'
    case('C1 formal empty at PlanNet level: text weights exactly 0, null live, finite', c_c1_empty_plannet)
    def c_c1_parity():
        e = TC.empty_rows(); xs = [sample_draw(step=3, seed=r)[0] for r in range(8)]; ps = list(A3.plan.parameters())
        conds = [TC.cond_c1(xs[r]['prefix_rows'].float(), e if r in (1, 4, 6) else A3.rig.prm, r in (1, 4, 6)) for r in range(8)]
        loss_r = lambda r: PP.plan_fm_loss(A3.plan, *PP.fake_target(xs[r]['id']), conds[r], 0.3 + 0.05 * r, PP.plan_eps(A3.dev, 100 + r))
        per = [torch.autograd.grad(loss_r(r), ps, allow_unused=False) for r in range(8)]
        red = [sum(per[r][q].double() for r in range(8)) / 8 for q in range(len(ps))]
        one = torch.autograd.grad(sum(loss_r(r) for r in range(8)) / 8, ps, allow_unused=False)
        rel = math.sqrt(sum(float((a - b.double()).square().sum()) for a, b in zip(red, one))) / math.sqrt(sum(float(b.double().square().sum()) for b in one))
        return rel <= 1e-6 and all(t is not None for pr in per for t in pr), 'rank-order reduction vs one graph rel %.1e; 8/8 ranks materialised' % rel
    case('C1 mixed 8-rank reduction parity at PlanNet level (ranks 1/4/6 formal empty)', c_c1_parity)
    def c_c1_infer_cond():
        rig = E['rig']; prm0 = rig.prm
        class SW:
            cur = None
            def set(self, p_, t_, key=None):
                p_ = torch.as_tensor(p_); p_ = p_[0] if p_.dim() == 3 else p_; rig.prm = p_.to(torch.bfloat16)[None]; self.cur = dict(key=key)
        E2 = dict(E, sw=SW())
        try:
            win = PAWindow(E2, A3); x, d = sample_draw(step=3); pre = x['prefix_rows'].float()
            c = win.cond(pre, rig); ok_e = float(c['txt'][-1]) == 1.0 and not bool((c['txt'][:-1] != 0).any())
            r = []
            E2['sw'].set(prm0[0], torch.zeros(prm0.shape[1], dtype=torch.long), key='nv_000000')         # a caption on the rig: refused (switch key and identity)
            try: win.cond(pre, rig); r.append(False)
            except Refused: r.append(True)
            E2['sw'].set(prm0[0], torch.zeros(prm0.shape[1], dtype=torch.long), key='empty')             # key says empty but the prompt is a caption: refused (identity)
            try: win.cond(pre, rig); r.append(False)
            except Refused: r.append(True)
            p_e, t_e = D.empty_prompt(); E2['sw'].set(p_e, t_e, key='nv_000000')                          # formal prompt but the key is a caption: refused (switch)
            try: win.cond(pre, rig); r.append(False)
            except Refused: r.append(True)
        finally: rig.prm = prm0
        return ok_e and all(r), 'declared empty -> mask 1 / sanitised; caption, key-only, identity-only refused %s' % r
    case('C1 inference condition (PAWindow.cond): declared empty, fail closed on switch key / identity', c_c1_infer_cond)
    # ---- C1b cases (appended)
    case('C1b fixture: the tiny rig prompt is a seeded caption, the kept prompt is the formal empty prompt',
         lambda: (not TC.formal_empty(E['rig'].prm) and TC.formal_empty(_PRM_EMPTY), 'caption formal %s; kept formal %s' % (TC.formal_empty(E['rig'].prm), TC.formal_empty(_PRM_EMPTY))))
    def c_c1b_empty_step():
        rig = E['rig']; prm_c = rig.prm; info = 'not run'
        try:
            rig.prm = _PRM_EMPTY
            x, d = sample_draw(step=9); d = dict(d, txt_drop=True); x = dict(x, txt_drop=True, draw=d)
            out = A3.step_loss(x, d); ps = list(A3.plan.parameters()); nm = [n_ for n_, _ in A3.plan.named_parameters()]
            g = torch.autograd.grad(out['loss'], ps, allow_unused=False)
            iso = (not bool((g[nm.index('txt.weight')] != 0).any())) and (not bool((g[nm.index('txt.bias')] != 0).any())) and bool((g[nm.index('txt.null')] != 0).any())
            fin_ = all(bool(torch.isfinite(t).all()) for t in g) and math.isfinite(float(out['loss'].detach())); rb = out['logs'].get('readback')
            ok = iso and fin_ and rb == 1.0 and math.isfinite(out['logs'].get('back/norm_g_theta', float('nan')))
            info = 'iso %s finite %s readback %s norm_g_theta %s' % (iso, fin_, rb, out['logs'].get('back/norm_g_theta'))
        finally: rig.prm = prm_c
        return ok, info
    case('C1b formal-empty training step 9 (read-back + surrogate): materialised, txt.weight / txt.bias exactly 0, null live, finite', c_c1b_empty_step)
    # ---- r7 cases (appended)
    def c_r7_bool():
        r = []
        x, d = sample_draw(step=3)
        for dd, xx in ((dict(d, txt_drop=0), x), (d, dict(x, txt_drop=0)), (dict(d, txt_drop=1), dict(x, txt_drop=1))):
            try: A3.step_loss(xx, dd); r.append(False)
            except Refused: r.append(True)
        return all(r), 'non-bool txt_drop in the draw / the sample / both refused %s' % r
    case('r7: txt_drop must be an explicit bool in the draw and the sample (no coercion)', c_r7_bool)
    case('r7: pa0 and paback start from the same initial model (digest, init_digest)',
         lambda: (mk('pa0').digest() == mk('paback').digest() and mk('pa0').init_digest == mk('paback').init_digest, mk('pa0').digest()[:16]))
    case('r7: diag_steps=() installs no hook; the default arms 9 / 19 / 29 with hooks on every trainable',
         lambda: (Arm(E, 'paback', diag_steps=(), **TB).diag.removed and len(Arm(E, 'paback', diag_steps=(), **TB).diag.handles) == 0
                  and A3.diag.steps == (9, 19, 29) and len(A3.diag.handles) == sum(len(g['params']) for g in A3.param_groups()) + 2, 'handles %d' % len(A3.diag.handles)))
    sys.path.insert(0, DW + '/srcfield/handoff/mix21_ddp_core'); import ddp_core_r3 as DC
    LORA0 = [p.detach().clone() for p in E['lora']]
    def reset_lora():
        with torch.no_grad():
            for p_, v_ in zip(E['lora'], LORA0): p_.copy_(v_)
    def opened(name='paback', diag=SD.DIAG_STEPS):
        reset_lora(); A_ = Arm(E, name, diag_steps=diag, **TB)
        with torch.no_grad():
            go = torch.Generator().manual_seed(u32('mix21_pa/c1_v1', 'selftest_open'))
            for o in A_.write.outs: o.weight.copy_(0.02 * torch.randn(o.weight.shape, generator=go))
            for bl in A_.plan.blocks: bl.mod.weight.copy_(0.05 * torch.randn(bl.mod.weight.shape, generator=go))
            A_.plan.out.weight.copy_(0.1 * torch.randn(A_.plan.out.weight.shape, generator=go))
        return A_
    class _C: world = 1
    def ddp_loop(A_, steps, opt_state=None, empty_at=()):
        """ddp_core_r3's own step sequence at world 1 (gloo): zero_grad -> step_loss -> backward -> sync_grads -> clip_groups -> lr -> AdamW step"""
        groups = A_.param_groups(); params = [p_ for g in groups for p_ in g['params']]
        opt = torch.optim.AdamW([dict(params=g['params'], lr=g['lr'], base_lr=g['lr'], name=g['name']) for g in groups], lr=groups[0]['lr'], betas=DC.BETAS, eps=DC.EPS,
                                weight_decay=DC.WD, foreach=False, fused=False)
        if opt_state is not None: opt.load_state_dict(opt_state)
        out = []
        for s_ in steps:
            opt.zero_grad(set_to_none=True); x, d = sample_draw(step=s_, seed=s_ % 3)
            if s_ in empty_at:
                E['rig'].prm = _PRM_EMPTY; x, d = sample_draw(step=s_, seed=s_ % 3); d = dict(d, txt_drop=True); x = dict(x, txt_drop=True, draw=d)
            try:
                o = A_.step_loss(x, d); L = o['loss']; L.backward()
            finally: E['rig'].prm = PRM_CAP
            miss = DC.sync_grads(_C, params); norms, coefs = DC.clip_groups(groups)
            for g in opt.param_groups: g['lr'] = g['base_lr'] * DC.lr_mult(s_)
            opt.step(); opt.zero_grad(set_to_none=True)
            out.append(dict(loss=float(L.detach()), logs=dict(o['logs']), miss=miss, norms=norms, coefs=coefs))
        return out, opt
    import torch.distributed as dist, tempfile
    PRM_CAP = E['rig'].prm
    _pg_file = tempfile.NamedTemporaryFile(prefix='pa_r7_pg_', delete=False); _pg_file.close(); os.unlink(_pg_file.name)
    dist.init_process_group('gloo', init_method='file://' + _pg_file.name, rank=0, world_size=1)
    R7 = {}
    def c_r7_diag_loop():
        A_ = opened('paback', (3, 9)); out, _ = ddp_loop(A_, range(11), empty_at=(9,))
        R7['with'] = (out, [p_.detach().clone() for p_ in A_.param_groups()[1]['params']] + [p_.detach().clone() for p_ in E['lora']])
        r3 = {k[6:]: v for k, v in out[4]['logs'].items() if k.startswith('diag3/')}; r9 = {k[6:]: v for k, v in out[10]['logs'].items() if k.startswith('diag9/')}
        only = all(not any(k.startswith('diag') for k in out[i]['logs']) for i in range(11) if i not in (4, 10))
        cons = all(abs(r3[g + '/post_norm'] - r3[g + '/local_norm'] * out[3]['coefs'][cg]) <= 1e-5 * max(1.0, r3[g + '/local_norm']) for g, cg in (('render_lora', 'lora'), ('pa_plan', 'pa_plan'), ('pa_write', 'pa_write')))
        inj = r9['inj/inj_norm'] > 0 and r9['inj/resid_ulp_max'] <= 1.0 and r9['null/post_grad_norm'] > 0 and r9['pa_plan/n_local_missing'] == 0.0
        miss = all(o_['miss'] == 0 for o_ in out)
        ok = only and cons and inj and miss and A_.diag.removed and not A_.diag.handles and all('null_norm' in o_['logs'] for o_ in out)
        return ok, 'records at 3 -> step 4, 9 -> step 10 only %s; post == local x coef %s; step 9 (formal empty): inj %.3g resid_ulp %.2f null post %.3g; 0 missing %s; removed %s' % (
            only, cons, r9['inj/inj_norm'], r9['inj/resid_ulp_max'], r9['null/post_grad_norm'], miss, A_.diag.removed)
    case('r7 records in ddp_core_r3 step order (world 1, gloo): only at armed steps, consistent with clip_coef, injection residual, removed after', c_r7_diag_loop)
    def c_r7_no_effect():
        A_ = opened('paback', ()); out, _ = ddp_loop(A_, range(11), empty_at=(9,))
        w_out, w_par = R7['with']; par = [p_.detach().clone() for p_ in A_.param_groups()[1]['params']] + [p_.detach().clone() for p_ in E['lora']]
        same_l = [a['loss'] for a in out] == [a['loss'] for a in w_out]
        same_p = all(torch.equal(a.reshape(-1).view(torch.int32), b.reshape(-1).view(torch.int32)) for a, b in zip(par, w_par))
        same_n = all(a['norms'] == b['norms'] and a['coefs'] == b['coefs'] for a, b in zip(out, w_out))
        return same_l and same_p and same_n, 'losses equal %s, PlanNet + LoRA after 11 updates byte-equal %s, reduced norms / clip equal %s (hooks vs none)' % (same_l, same_p, same_n)
    case('r7 hooks have no effect: losses, reduced norms, clip and updated parameters byte-equal with vs without', c_r7_no_effect)
    def c_r7_resume():
        A_ = opened('paback', ()); full, _ = ddp_loop(A_, range(6)); fin_ = [p_.detach().clone() for g in A_.param_groups() for p_ in g['params']]
        B_ = opened('paback', ()); head, opt = ddp_loop(B_, range(3)); st = B_.state_dict(); os_ = opt.state_dict()
        C_ = opened('paback', ()); reset_lora(); C_.load_state_dict(st); tail, _ = ddp_loop(C_, range(3, 6), opt_state=os_)
        got = [p_.detach().clone() for g in C_.param_groups() for p_ in g['params']]
        same = all(torch.equal(a.reshape(-1).view(torch.int32), b.reshape(-1).view(torch.int32)) for a, b in zip(fin_, got))
        null_in = 'txt.null' in st['plan'] and st['version'] == 'mix21_pa_v8'
        return same and [o_['loss'] for o_ in full] == [o_['loss'] for o_ in head + tail] and null_in, 'resume at 3 == uninterrupted (params byte-equal, losses equal); state carries txt.null, v8'
    case('r7 resume: state_dict + AdamW state at step 3, fresh arm, continue -> byte-equal to the uninterrupted run', c_r7_resume)
    dist.destroy_process_group(); reset_lora()

    for A_ in (A1, A2, A0): A_.write.uninstall()
    print('ARM_SELFTEST_%s %d checks%s' % ('OK' if not fails else 'FAIL', n[0], '' if not fails else ' failed: %s' % fails), flush=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']: sys.exit(selftest())
    print(__doc__); sys.exit(2)
