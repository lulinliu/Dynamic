#!/usr/bin/env python3
"""arms_core.py (clean_arms_v3 = clean_arms_v2 with only the fm_grad_probe docstring corrected: its gate needs every block) -- session 5, clean training: the three-arm core V / N / E (PLAN_clean_training_evolving_h_ADD1.md, adopted by the user).
v2 = v1 (clean_arms_v1/, kept as evidence) + session 1's review and the lead's notes: (1) three explicit R states (R = None; the same R rows with
add = 0, content='zero'; full content); (2) the production gate needs EVERY LoRA_S B matrix of the designed blocks non-zero (missing ones are
named), the read-out and U_R non-zero, and the detached control all zero; (3) check_config refuses unknown keys and step_losses / fm_grad_probe
call it at the entry; (4) the gradient policy is recorded in every rollout; (5) the documentation below is corrected.
A minimal increment on the existing modules; no old file is edited, and nothing here is a training loop.
Real call points used unchanged:
  pst_render.SPathKV  the state class train_p builds (train_p.py:58); s_input / run_blocks / readout / s_pass (both the plain and the ret_kv path)
  train_p.PS.rollout  nref refinement rounds (train_p.py:118-125), called through a shim with .sp / .geo; train_p.W the state-loss weights
  pst_core.decode / clip_loss / mirror (memory, built by the caller) ; pst_render.body_tokens / rrows / explicit_prior ; RenderH3.forward(video,
                      audio, sig_v, sig_a, R, skv, grad) with R = dict(src, pos, add) and skv = None
What is new:
  arm_mask    every S row (body b, physical time k) sees all memory rows M, all bodies' k = 0 anchors and all bodies' rows of the SAME k (N);
              V and E also see the strictly past positive rows 1 <= k' < k with k - k' < win (the short window). 'leak' (all S rows) is only the
              self-test's positive control. Row order b * NK + k as pst_core.s_mask
  ArmSPath    SPathKV with the arm mask: s_pass swaps pst_core.s_mask for the arm's mask for the duration of the call (both s_pass paths look the
              name up at call time; checkpoint keeps the mask tensor, so the backward recompute uses the same mask); always restored
  Injector    the content on the R rows: V / N -> U_R(h), h (B, NK, 256); E -> U_R(explicit_prior(decode)) (B, NK, 12): E has the same evolving
              state pathway (mask 'past') and only its 12 explicit numbers pass U_R. U_R is zero-initialised (train_p.py:62). Its comment "step 0
              renders as without rows" is WRONG: with add = 0 the R rows are still there (copies of the carrier tokens + typ_R, at their own
              rotary positions) and every video row attends to them. Three states are distinct: R = None (no rows); the same rows with add = 0
              (make_rows(content='zero'); what a zero U_R gives, bias included); the full content. The 12 numbers of E are a read-out
              bottleneck of the same learned pathway, trained by the object supervision -- not simulator physics truth
  make_rows   write geometry A = a shared, frozen, DETACHED ph_ref supplied from outside (checked: shape, finite, k = 0 equal to q); B = the arm's own
              ph. Carriers always B0 (the centre token of q; no frame-16 mask). pst_render.rrows detaches the positions, so only content carries a
              gradient. No state K/V into the render (skv is always None): the only write channel is U_R on the R rows, the same for the three arms
  gradient    the same policy for E / N / V: the LAST refinement round keeps its graph (H3 state layers with LoRA_S, the read-out, and for E the
              head, then U_R); rounds 0..R-2 run without gradient and h / ph are detached between rounds (train_p.PS.rollout; recorded in
              st['grad_policy']). Inside the last round nothing is cut: V's cross-k attention keeps its gradient. Row positions are detached in
              pst_render.rrows for A and B alike. The old train_pm.PM.state_all (taps detached under no_grad, h_render recomputing only the
              read-out) stopped the video gradient before LoRA_S; that is not inherited. Supervision (object loss) and calibration (SPath
              statics, calibrated once with N's mask and copied) are separate from this path
  step_losses ONE rollout per step whose last round keeps its graph: the object loss (a caller-bound obj_loss on preds_of(st), i.e. session 2's
              identity-checked clean_geometry_idcheck.object_loss with train_p.W; the core never slices targets) and the flow-matching loss through
              the R rows both use it, so the render signal reaches LoRA_S through the last round's content (the old P / PM trainers took the render
              state from a no-grad state_all, which cut that path at the read-out)
  fm_grad_probe  the gate for that path: LoRA_S gradients of the FM loss with the content attached (non-zero, finite) and detached (zero)
Interpretation (ADD1): N vs V measures the increment of the DIRECT cross-time read / write paths between future rows. N still predicts along k
from its anchors, time encoding, memory and refinement: N is not 'without dynamics'. Physical time k (1..27 future latents) is neither the
denoising step nor the refinement round.
Left to integration (needs the real H3 / GPU / data): mirror on real latents, RenderH3 with real weights, the real FM loss scale, GPU memory,
SPath.calibrate on real taps (shared: calibrate arm N, copy_static to V and E), the training loop (optimiser, schedules, p_none, round sampling)."""
import os, sys, types, contextlib
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); S5 = os.path.dirname(HERE); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, S5)
import pst_core as PC, pst_render as PR, train_p as TP
from pst_core import NK, NC, P, GH, GW

VERSION = 'clean_arms_v1'
ARMS = ('V', 'N', 'E')
MASK_OF = {'V': 'past', 'N': 'base', 'E': 'past'}
STATIC = ('emb_rms', 'ch_mu', 'ch_sd', 'kin_mu', 'kin_sd', 'calibrated')
DEFAULTS = dict(p_post=0.0, init_render=None, init_state=None, teacher=False, full_clip_inputs=False, state_kv_into_render=False, dh=256, win=3,
                nref=4, read=(36, 42), rank_s=16, alpha_s=16.0, ur_init='zero', ur_std=0.0, seed=0, write_mode='B')
GRAD_POLICY = dict(last_round='graph kept (LoRA_S, read-out, head for E, U_R)', earlier_rounds='no gradient; h and ph detached between rounds (train_p.PS.rollout)',
                   within_round='nothing cut (V cross-k attention keeps its gradient)', positions='detached in pst_render.rrows (A and B)', skv=None)


def check_config(cfg):
    """the clean-training guards -> the completed config; one ValueError naming every violation"""
    unknown = sorted(set(cfg) - set(DEFAULTS) - {'arm'}); c = dict(DEFAULTS, **cfg); bad = ['unknown config keys %s' % unknown] if unknown else []
    if c.get('arm') not in ARMS: bad.append('arm %r not in %s' % (c.get('arm'), ARMS))
    if float(c['p_post']) != 0.0: bad.append('p_post must be 0 (no posterior / teacher render step)')
    if c['init_render'] or c['init_state']: bad.append('no old weights (init_render / init_state must be empty)')
    if c['teacher']: bad.append('no teacher (EPhys / explicit_true / h* / teacher caches)')
    if c['full_clip_inputs']: bad.append('no full-clip inputs (prefix only)')
    if c['state_kv_into_render']: bad.append('no state K/V into the render (the write channel is U_R on the R rows only)')
    if int(c['dh']) != 256: bad.append('dh must be 256')
    if int(c['win']) < 2: bad.append('win must be >= 2 (win 1 makes V identical to N)')
    if int(c['nref']) < 1: bad.append('nref must be >= 1')
    if c['write_mode'] not in ('A', 'B'): bad.append('write_mode must be A (shared frozen ph_ref) or B (own ph)')
    if c['ur_init'] not in ('zero', 'normal'): bad.append('ur_init must be zero or normal')
    if bad: raise ValueError('; '.join(bad))
    return c


def arm_mask(nb, nm, kind, win=3, dev='cpu'):
    """(nb NK, nm + nb NK) bool, True = may attend; S row order b * NK + k. kind: 'base' (N), 'past' (V / E), 'leak' (self-test control only)"""
    k = torch.arange(NK, device=dev).repeat(nb); kq, kk = k[:, None], k[None, :]
    if kind == 'leak': ss = torch.ones(nb * NK, nb * NK, dtype=torch.bool, device=dev)
    elif kind in ('base', 'past'):
        ss = (kk == kq) | (kk == 0)
        if kind == 'past': ss = ss | ((kk >= 1) & (kk < kq) & (kq - kk < win))
    else: raise ValueError('mask kind %r' % (kind,))
    return torch.cat([torch.ones(nb * NK, nm, dtype=torch.bool, device=dev), ss], 1)


@contextlib.contextmanager
def mask_swap(fn):
    """pst_core.s_mask -> fn while the block runs; always restored"""
    old = PC.s_mask; PC.s_mask = fn
    try: yield
    finally: PC.s_mask = old


class ArmSPath(PR.SPathKV):
    """SPathKV (constructor, parameters, read-out, both s_pass paths) with the arm's mask. mask_kind overrides only for the self-test's leak control"""
    def __init__(self, T, arm, mask_kind=None, **kw):
        if arm not in ARMS: raise ValueError('arm %r' % (arm,))
        super().__init__(T, causal='markov', **kw); self.arm = arm; self.mask_kind = mask_kind or MASK_OF[arm]
        if self.mask_kind not in ('base', 'past', 'leak'): raise ValueError('mask kind %r' % (self.mask_kind,))

    def arm_mask(self, nb, nm, win=None, causal=None, dev='cpu'): return arm_mask(nb, nm, self.mask_kind, self.win, dev)

    def s_pass(self, *a, **k):
        with mask_swap(self.arm_mask): return super().s_pass(*a, **k)


def build_state(T, cfg):
    """the state pathway of one arm; the same seed gives V, N and E identical parameters and buffers"""
    c = check_config(cfg); torch.manual_seed(int(c['seed']))
    return ArmSPath(T, c['arm'], read=tuple(c['read']), r=int(c['rank_s']), alpha=float(c['alpha_s']), dh=int(c['dh']), win=int(c['win']), seed=int(c['seed']))


@torch.no_grad()
def copy_static(src, dst):
    """shared calibration: the normalisation buffers of src (calibrated once, as arm N) into dst, so the arms keep identical initial state"""
    for n in STATIC: getattr(dst, n).copy_(getattr(src, n))


class Injector(nn.Module):
    """U_R: V / N 256 -> HD on h; E 12 -> HD on explicit_prior. init 'zero' (train_p.py:62) or 'normal' (seeded std, e.g. a pre-registered --ur-std)"""
    def __init__(self, arm, HD, dh=256, init='zero', std=0.0, seed=0):
        super().__init__(); self.arm = arm; self.cin = PR.NR if arm == 'E' else dh; self.U = nn.Linear(self.cin, HD)
        with torch.no_grad():
            if init == 'zero': self.U.weight.zero_(); self.U.bias.zero_()
            else:
                g = torch.Generator().manual_seed(int(seed)); self.U.weight.copy_(torch.randn(self.U.weight.shape, generator=g) * float(std)); self.U.bias.zero_()

    def content(self, st):
        """st: rollout() output -> (B, NK, cin): E the 12 explicit numbers of the decoded rows, V / N the 256-d h; the graph is kept"""
        return PR.explicit_prior(*st['dec'][:4]) if self.arm == 'E' else st['h']


def base_b0(m, q):
    """the appearance input of each body: the mirror's block-0 input at the centre token of q on the last context latent (train_p.py:115)"""
    tok = (q[:, 1].clamp(0, GH - 1e-3).floor() * GW + q[:, 0].clamp(0, GW - 1e-3).floor()).long(); return m['h0'][(NC - 1) * P + tok]


def rollout(sp, geo, m, base, kin, q, rounds, perm=None, grad_last=False):
    """`rounds` refinement rounds of the real train_p.PS.rollout (h and ph carried per row; earlier rounds detached there), then decode ->
    dict(h (B, NK, dh), o (B, NK, NOUT), ph_in (B, NK, 2), dec = (dp, vel, left, ddep, ph_out), ph = ph_out; k = 0 at q)"""
    perm = perm if perm is not None else torch.arange(len(q), device=q.device)
    h, o, ph_in = TP.PS.rollout(types.SimpleNamespace(sp=sp, geo=geo), m, base, kin, q, perm, rounds, grad_last=grad_last)
    dec = PC.decode(o, ph_in, q)
    return dict(h=h, o=o, ph_in=ph_in, dec=dec, ph=dec[4], grad_policy=dict(GRAD_POLICY, rounds=int(rounds), grad_last=bool(grad_last)))


def detach_content(st):
    """the control of the gradient gate: the same values with no graph"""
    return dict(st, h=st['h'].detach(), o=st['o'].detach(), dec=tuple(t.detach() for t in st['dec']), ph=st['ph'].detach())


def check_ph_ref(ph_ref, q):
    """write mode A's external geometry: (B, NK, 2) float32, finite, row k = 0 exactly q (the body order of the arm)"""
    if not isinstance(ph_ref, torch.Tensor) or tuple(ph_ref.shape) != (len(q), NK, 2) or ph_ref.dtype != torch.float32:
        raise ValueError('ph_ref must be float32 (B, %d, 2) for B = %d bodies, got %s' % (NK, len(q), getattr(ph_ref, 'shape', type(ph_ref))))
    if not bool(torch.isfinite(ph_ref).all()): raise ValueError('ph_ref is not finite')
    if not torch.equal(ph_ref[:, 0].detach(), q.detach().to(ph_ref.dtype)): raise ValueError('ph_ref row k = 0 differs from q (body order or source differs)')


def make_rows(inj, st, q, geo, mode, ph_ref=None, carrier=None, content='full'):
    """RenderH3's R rows: geometry A (ph_ref, detached) or B (the arm's own ph), carriers B0, content inj.content(st) through U_R ->
    dict(src (M,), pos (M, 3), bi (M,), ki (M,), inj_rows (M, cin), add (M, HD) or None). carrier: the loader's carrier_b0 of these bodies (checked).
    content 'zero': the same rows, positions and order with add = 0 (bias included), the state a zero U_R gives -- NOT the same as R = None"""
    if content not in ('full', 'zero'): raise ValueError('content %r (full or zero)' % (content,))
    if mode == 'A':
        if ph_ref is None: raise ValueError('write mode A needs the shared ph_ref')
        check_ph_ref(ph_ref, q); ph = ph_ref.detach()
    elif mode == 'B': ph = st['ph']
    else: raise ValueError('write mode %r' % (mode,))
    toks = PR.body_tokens(np.full(P, -1), q.detach().cpu(), torch.arange(len(q)))
    if carrier is not None:
        c = torch.as_tensor(carrier).long().cpu(); mine = torch.stack([t[0] for t in toks]) if toks else torch.zeros(0, dtype=torch.long)
        if tuple(c.shape) != (len(q),) or any(len(t) != 1 for t in toks) or not torch.equal(c, mine): raise ValueError('carrier differs from B0 (centre token of q)')
    R = PR.rrows(toks, ph, q, geo, inj.content(st)); R['add'] = inj.U(R['inj_rows'].float()) if R['inj_rows'] is not None else None
    if content == 'zero' and R['add'] is not None: R['add'] = torch.zeros_like(R['add'])
    R['content'] = content; return R


def fm_err(render, video, aud, sig, sa, R, x0, eps, grad=True):
    """train_p.fm with skv None: squared velocity error per future token (27 P,)"""
    pv = render(video, aud, sig, sa, R, None, grad)
    return (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean(-1)


PRED_KEYS = ('dp', 'vel', 'left', 'ddep')


def preds_of(st):
    """the object predictions of EVERY row in body order, graph kept: dict(dp (B, NK, 4, 2), vel (B, NK, 2), left (B, NK), ddep (B, NK)) -- the
    `preds` of clean_geometry_idcheck.object_loss(run, body_ids, preds, idsup, w), which selects the matched rows by identity (no slicing here)"""
    return dict(zip(PRED_KEYS, st['dec'][:4]))


def entry_config(sp, inj, write_mode, cfg=None):
    """check_config at the entry of step_losses / fm_grad_probe on the configuration the objects actually carry; an explicit cfg must agree"""
    have = dict(arm=sp.arm, write_mode=write_mode, dh=int(sp.dh), win=int(sp.win))
    if (inj.arm == 'E') != (sp.arm == 'E') or inj.cin != (PR.NR if sp.arm == 'E' else int(sp.dh)): raise ValueError('injector content (arm %r, %d inputs) does not match the state arm %r' % (inj.arm, inj.cin, sp.arm))
    if cfg is not None:
        diff = sorted(k for k in have if k in cfg and cfg[k] != have[k])
        if diff: raise ValueError('config differs from the objects in %s' % diff)
    return check_config(dict(cfg or {}, **have))


def step_losses(sp, inj, render, geo, m, base, kin, q, perm, rounds, video, aud, sig, sa, x0, eps, obj_loss=None, mode='prior', write_mode='B',
                ph_ref=None, carrier=None, cfg=None):
    """the two losses of one training step from ONE rollout (last round with graph). obj_loss(preds) -> (total or None, info): the object term,
    bound by the caller, e.g. lambda p: clean_geometry_idcheck.object_loss(run, body_ids, p, idsup, train_p.W) (the same for every arm); None ->
    no object term this clip. mode 'prior' (the arm's R rows) or 'none' (no rows, as p_none); no posterior mode (p_post = 0).
    -> dict(st, preds, R, L_state, state_info, L_fm, nR)"""
    if mode not in ('prior', 'none'): raise ValueError('mode %r: only prior / none (p_post = 0)' % (mode,))
    entry_config(sp, inj, write_mode, cfg)
    st = rollout(sp, geo, m, base, kin, q, rounds, perm, grad_last=True); pr = preds_of(st)
    Ls, info = obj_loss(pr) if obj_loss is not None else (None, dict(n_obj=0, note='no object loss bound'))
    R = make_rows(inj, st, q, geo, write_mode, ph_ref, carrier) if mode == 'prior' else None
    e = fm_err(render, video, aud, sig, sa, R, x0, eps, grad=True)
    return dict(st=st, preds=pr, R=R, L_state=Ls, state_info=info, L_fm=e.mean(), nR=0 if R is None else len(R['src']))


def _stats(gs):
    nz = [g is not None and bool((g != 0).any()) for g in gs]
    return dict(n=len(gs), n_nonzero=int(sum(nz)), finite=all(g is None or bool(torch.isfinite(g).all()) for g in gs), max_abs=max([float(g.abs().max()) for g in gs if g is not None] or [0.0]))


def readout_params(sp): return list(sp.proj.parameters()) + list(sp.rln.parameters()) + list(sp.mlp.parameters())


def fm_grad_probe(sp, inj, render, geo, m, base, kin, q, perm, rounds, video, aud, sig, sa, x0, eps, write_mode='B', ph_ref=None, cfg=None):
    """the FM -> LoRA_S gate (no optimiser step, no .grad written): the FM loss of one rollout with the R-row content attached and detached;
    torch.autograd.grad over LoRA_S's B matrices, U_R, the head and the read-out. gate_ok (v2 / v3) = attached: EVERY designed LoRA_S B matrix non-zero
    (missing ones named), all finite, the read-out and U_R non-zero; detached: LoRA_S and read-out all zero.
    At the real zero-initialised U_R the attached path is zero by construction (run the gate after U_R, and for E the head, have moved)"""
    entry_config(sp, inj, write_mode, cfg); ro = readout_params(sp)
    named = [('lora_B.%d' % i, p) for i, p in enumerate(sp.lora.B)] + [('U_R.weight', inj.U.weight), ('head.weight', sp.head.weight)] + [('readout.%d' % i, p) for i, p in enumerate(ro)]
    nl = len(sp.lora.B); st = rollout(sp, geo, m, base, kin, q, rounds, perm, grad_last=True); out = {}
    for tag, s in (('attached', st), ('detached', detach_content(st))):
        R = make_rows(inj, s, q, geo, write_mode, ph_ref); L = fm_err(render, video, aud, sig, sa, R, x0, eps, grad=True).mean()
        gs = torch.autograd.grad(L, [p for _, p in named], allow_unused=True)
        out[tag] = dict(loss=float(L), lora_s=_stats(gs[:nl]), U_R=_stats(gs[nl:nl + 1]), head=_stats(gs[nl + 1:nl + 2]), readout=_stats(gs[nl + 2:]),
                        lora_s_zero=['%d.%s' % (i // len(PC.LoRAS.PROJ), PC.LoRAS.PROJ[i % len(PC.LoRAS.PROJ)]) for i, g in enumerate(gs[:nl]) if g is None or not bool((g != 0).any())])
        if tag == 'attached': out['grads'] = {n: g for (n, _), g in zip(named, gs)}
    a, d, A, D = out['attached']['lora_s'], out['detached']['lora_s'], out['attached'], out['detached']
    out['expected_lora_s'] = nl; out['missing_lora_s'] = list(A['lora_s_zero'])                       # v2: every designed block, named
    out['gate_ok'] = (nl > 0 and a['n_nonzero'] == nl and a['finite'] and A['readout']['n_nonzero'] >= 1 and A['readout']['finite'] and A['U_R']['n_nonzero'] == 1
                      and d['n_nonzero'] == 0 and d['finite'] and D['readout']['n_nonzero'] == 0)
    return out


def param_report(sp, inj, render=None):
    n = lambda ps: int(sum(p.numel() for p in ps))
    r = dict(state_pathway=n(sp.parameters()), lora_s=n(sp.lora.parameters()), injector=n(inj.parameters()), injector_in=inj.cin)
    if render is not None: r['typ_R'] = n(render.parameters())
    r['total'] = r['state_pathway'] + r['injector'] + r.get('typ_R', 0); return r
