#!/usr/bin/env python3
"""mix21_joint/arm_joint_v2.py -- session 10 (2026-12-21): arm 'joint' VERSION mix21_joint_v2_c1 (formal training with
the shared six-channel PHI; PA C1b / Joint C1 empty condition with a unified explicit bool flag and identity cross-check; H3's own empty prompt and
the training text dropout unchanged).
v2 = the FROZEN v1 (arm_joint.py 4a337dc9, imported, never edited; sha checked at import) + C1 + in-training diagnostics:
  * plan + video co-denoised exactly as v1: own noisy states and velocities, the plan stream reads the video hidden at block inputs
    8/16/24/32/40/48 (6 reads) and writes the future rows at 8/16/24/32 (4 writes, zero-init W_out, AddExact); 30-step sync sampler from noise;
    plan noise on its own generator ('mix21/plan_noise_v1'), independent of the video noise; PHI / targets / distance from session 9's pa_plan v3.
  * C1 (session 9's shared text-null module, imported; ONE implementation for PA and joint): the plan text input is
    [pooled text (5120), sanitised | mask (1)]; mask = 1 only for the formal empty prompt; PlanStream.txt -> TxtMaskC1:
    where(mask, null, Linear(t)), null = state key txt.null (384,), zero-initialised, in the joint_plan group. Training: drop =
    draw['txt_drop'] (must be a bool, equal to the sample's bool txt_drop) and the identity (formal empty rows, bitwise, AND the pooled vector)
    must hold iff drop; inference: drop declared (True under the Verified empty-prompt protocol) and cross-checked with TextSwitch.cur['key'].
    Anything else -> Refused (fail closed; the pending plan side is cleared).
  * in-training diagnostics: at draw['step'] % 250 == 0 (steps 0, 250, ..., 2250) step_loss first runs train_diag on THIS rank's training
    sample at the CURRENT weights (no update, own generator, global RNG verified unchanged, no .grad left) and adds logs['diag'] (~20 JSON
    floats): video->plan and plan->video interventions, plan-prefix sensitivity, gradient reach (plan loss into the shared LoRA and the video
    input, FM loss into the plan stream / W_out / the plan input), the null's gradient. A diagnostic error is recorded in logs['diag']['error']
    and never stops training. Standard (non-strict) kernels: values carry the usual CUDA run-to-run variation; strict-determinism checks are run
    separately (joint_v2_precheck.py), never in training.
API (TRAIN_CONTRACT ADD1 / ADD2 section B): make_arm(E, name='joint') / Arm(E); param_groups, extra_rows, forward, step_loss, state_dict,
load_state_dict, digest, sampler_spec, inference_noop (False); eval: build_sampler(handoff, dev, main_self=, extra_mods=, ...) -> JointWindowV2."""
import os, sys, time, hashlib, importlib.util

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import arm_joint as AJ                                                                                   # noqa: E402  the frozen v1

SELF = 'srcfield/handoff/mix21_joint/arm_joint_v2.py'
NAME = AJ.NAME
VERSION = 'mix21_joint_v2_c1'
V1_SHA = '4a337dc976580f7f109775a3084f178e56418fa8b5a0a2383ac64e42875a416d'
TN_REL = 'srcfield/handoff/mix21_pa/pa_textnull_r7.py'                                                    # session 9's shared text-null module, release r7 (frozen)
TN_SHA = '32e537638900bd987b41995e8d54924162190dfa10fa705cb86839ec828963c5'
DIAG_EVERY = 250
DIAG_TAG = 'mix21/joint_v2_diag'
NC, NL, P, NFU = AJ.NC, AJ.NL, AJ.P, AJ.NFU
Refused = AJ.Refused


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


if _sha(os.path.join(AJ.DW, 'srcfield/handoff/mix21_joint/arm_joint.py')) != V1_SHA or os.path.realpath(AJ.__file__) != os.path.realpath(os.path.join(AJ.DW, 'srcfield/handoff/mix21_joint/arm_joint.py')):
    raise Refused('arm_joint_v2 needs the frozen v1 arm_joint.py %s… from the main tree' % V1_SHA[:12])
_tp = os.path.join(AJ.DW, TN_REL)
if _sha(_tp) != TN_SHA: raise Refused('the shared text-null module is not the pinned file %s…' % TN_SHA[:12])
TN_NAME = os.path.basename(_tp)[:-3]
if TN_NAME in sys.modules and os.path.realpath(getattr(sys.modules[TN_NAME], '__file__', '')) == os.path.realpath(_tp): TN = sys.modules[TN_NAME]
else:
    _sp = importlib.util.spec_from_file_location(TN_NAME, _tp); TN = importlib.util.module_from_spec(_sp); sys.modules[TN_NAME] = TN; _sp.loader.exec_module(TN)


def _cond(prefix_rows, prm, drop):
    """the C1 plan condition (ctx, txt (5121,)) from the shared module; refusals become arm_joint.Refused"""
    if not isinstance(drop, bool): raise Refused('C1: drop must be an explicit bool (got %r)' % (drop,))
    try: c = TN.cond_c1(prefix_rows, prm, drop)
    except TN.Refused as e: raise Refused('C1: %s' % e)
    return c['ctx'], c['txt']


def _install(stream):
    if not isinstance(stream.txt, TN.TxtMaskC1):
        try: TN.install(stream)
        except TN.Refused as e: raise Refused('C1: %s' % e)
    return stream


def _rel(a, b):
    d = float(b.detach().float().norm())
    return float((a.detach().float() - b.detach().float()).norm()) / d if d > 0 else None


def _gn(ts):
    return float(sum(float(t.detach().double().square().sum()) for t in ts if t is not None) ** 0.5)


def text_null_spec():
    return dict(module=TN_REL, sha256=TN_SHA, state_key='txt.null', input='[pooled text (5120) sanitised | mask (1)]', select='where(mask, null, Linear(t))')


class Arm(AJ.Arm):
    name = NAME; version = VERSION; tap_blocks = (); inference_noop = False

    def __init__(self, E, codec=None, stream=None, **kw):
        codec = codec or AJ.ReadCodec()
        st = stream if stream is not None else AJ.PlanStream(int(E['HD']), cp=codec.Cp)
        super().__init__(E, codec=codec, stream=_install(st), **kw)
        if not isinstance(self.stream.txt, TN.TxtMaskC1): raise Refused('C1 text branch not installed')
        self.init_digest = self.digest()

    def extra_rows(self, x, draw):
        """v1's plan side, then the C1 condition: drop = draw['txt_drop'] (bool) == the sample's bool txt_drop; identity iff drop (shared module)"""
        r = super().extra_rows(x, draw)
        try:
            import mix21_data as MD
            drop = draw.get('txt_drop') if isinstance(draw, dict) else None
            if not isinstance(drop, bool): raise Refused('C1: draw txt_drop must be a bool (got %r)' % (drop,))
            cv = MD.cond_view(x)
            if not isinstance(cv.get('txt_drop'), bool) or cv['txt_drop'] != drop: raise Refused('C1: draw txt_drop %r != sample txt_drop %r' % (drop, cv.get('txt_drop')))
            ctx0, _ = self._pend['cond']; ctx, txt = _cond(cv['prefix_rows'], self.rig.prm, drop)
            if not torch.equal(torch.as_tensor(ctx0).cpu(), torch.as_tensor(ctx).cpu()): raise Refused('C1: prefix condition differs from v1\'s')
            self._pend['cond'] = (ctx, txt)
        except Exception:
            self._pend = None; raise
        return r

    def step_loss(self, x, draw, fm_out=None, aux=None, taps=None):
        diag = None
        if fm_out is None and isinstance(draw, dict) and int(draw.get('step', -1)) % DIAG_EVERY == 0: diag = self.train_diag(x, draw)
        r = super().step_loss(x, draw, fm_out, aux, taps)
        if diag is not None: r['logs'] = dict(r['logs'], diag=diag)
        return r

    def train_diag(self, x, draw):
        """no-update diagnostics on this training sample at the current weights (see the module docstring); never raises"""
        t0 = time.time(); out = dict(step=int(draw.get('step', -1)), sig=float(draw.get('sig', float('nan'))), txt_drop=float(bool(draw.get('txt_drop'))))
        cuda = self.dev.type == 'cuda'; r_cpu = torch.get_rng_state(); r_gpu = torch.cuda.get_rng_state_all() if cuda else None
        try:
            cv = self._check(x, draw); g = torch.Generator(device=self.dev); g.manual_seed(int(draw['fm_seed']))
            b = self.CFT.fm_batch(self.rig, torch.as_tensor(cv['prefix_rows']), AJ.future_rows_of(x, 'fm_target'), g, float(draw['sig']), torch)
            self.extra_rows(x, draw); pd = self._pend; ctx, txt = pd['cond']; st = self.stream; sig = float(draw['sig'])
            F = lambda v_in, p_in, cnd, grad: AJ.joint_forward(self.R3, v_in, b['aud'], b['sig'], b['sa'], p_in, pd['tau'], st, cnd, grad)
            fu = slice(NC * P, None)
            with torch.no_grad():
                o0, v0, s0 = F(b['video'], pd['p_tau'], (ctx, txt), False)
                x0 = b['x0']; last = x0[(NC - 1) * P:NC * P].float(); vs = b['video'].clone()                 # video -> plan: static-future counterfactual
                vs[fu] = (vs[fu].float() + (1.0 - sig) * (last.repeat(NFU, 1) - x0[fu].float())).to(vs.dtype)
                _, v1, _ = F(vs, pd['p_tau'], (ctx, txt), False)
                p_nt = (pd['tau'] * pd['eps_p']).to(pd['p_tau'].dtype)                                    # plan -> video: plan target removed
                o2, _, _ = F(b['video'], p_nt, (ctx, txt), False)
                ctx_r = torch.roll(torch.as_tensor(ctx), shifts=int(torch.as_tensor(ctx).shape[0]) // 2, dims=0)  # plan-prefix sensitivity
                o3, v3, _ = F(b['video'], pd['p_tau'], (ctx_r, txt), False)
            out.update(tau=float(pd['tau']), video_to_plan_rel=_rel(v1, v0), plan_to_video_rel=_rel(o2[fu], o0[fu]), plan_to_video_maxabs=float((o2[fu] - o0[fu]).abs().max()),
                       prefix_to_plan_rel=_rel(v3, v0), prefix_to_video_rel=_rel(o3[fu], o0[fu]), write_norm=float(sum(s0['write_norm'])), read_norm=float(sum(s0['read_norm'])))
            del o0, v0, v1, o2, o3, v3, vs
            v_in = b['video'].clone().requires_grad_(True); p_in = pd['p_tau'].clone().requires_grad_(True)
            o, vp, _ = F(v_in, p_in, (ctx, txt), True)
            Lfm = AJ.fm_loss(o, b); Lp = self.codec.distance(vp, pd['p0'] - pd['eps_p'], pd['w0'])
            nm = [n for n, _ in st.named_parameters()]; ps = [p for _, p in st.named_parameters()]; L = len(self.lora); S_ = len(ps)
            gf = torch.autograd.grad(Lfm, list(self.lora) + ps + [p_in], allow_unused=True, retain_graph=True)
            gp = torch.autograd.grad(AJ.LAMBDA_PLAN * Lp, list(self.lora) + ps + [v_in], allow_unused=True)
            out.update(fm=float(Lfm.detach()), plan=float(Lp.detach()), g_lora_fm=_gn(gf[:L]), g_lora_plan=_gn(gp[:L]), g_stream_plan=_gn(gp[L:L + S_]),
                       g_stream_fm_readback=_gn([t for n, t in zip(nm, gf[L:L + S_]) if '.w_out.' not in n]), g_wout_fm=_gn([t for n, t in zip(nm, gf[L:L + S_]) if '.w_out.' in n]),
                       g_plan_input_fm=_gn([gf[-1]]), g_video_future_plan=_gn([gp[-1][fu]] if gp[-1] is not None else []), g_null_plan=_gn([gp[L + nm.index('txt.null')]]))
            out['g_lora_plan_over_fm'] = out['g_lora_plan'] / out['g_lora_fm'] if out['g_lora_fm'] > 0 else None
            del o, vp, Lfm, Lp, gf, gp, v_in, p_in
        except Exception as e:
            out['error'] = ('%s: %s' % (type(e).__name__, e))[:300]
        finally:
            self._pend = None
            same = torch.equal(torch.get_rng_state(), r_cpu) and (not cuda or all(torch.equal(a, b_) for a, b_ in zip(torch.cuda.get_rng_state_all(), r_gpu)))
            if not same:
                torch.set_rng_state(r_cpu)
                if cuda: torch.cuda.set_rng_state_all(r_gpu)
            out['rng_unchanged'] = float(same)
        out['sec'] = round(time.time() - t0, 3)
        return out

    def state_dict(self):
        d = super().state_dict(); d.update(version=VERSION, text_null=text_null_spec(), v1_base=dict(code='srcfield/handoff/mix21_joint/arm_joint.py', sha256=V1_SHA), diag_every=DIAG_EVERY)
        return d

    def load_state_dict(self, d):
        if d.get('arm') != NAME or d.get('version') != VERSION or list(d.get('names') or []) != self.names: raise Refused('state is for %r %r (need %r %r)' % (d.get('arm'), d.get('version'), NAME, VERSION))
        if d.get('text_null') != text_null_spec(): raise Refused('state was made with another text-null module: %r' % (d.get('text_null'),))
        if list(d.get('read_at') or []) != list(self.stream.read_at) or list(d.get('write_at') or []) != list(self.stream.write_at) or int(d.get('d', -1)) != self.stream.d \
                or int(d.get('heads', -1)) != self.stream.heads or int(d.get('ntxt', -1)) != self.stream.ntxt or int(d.get('cp', -1)) != self.stream.cp:
            raise Refused('plan stream layout differs from the state')
        if d.get('codec') != self.codec.spec(): raise Refused('plan codec differs from the state')
        self.AF.put_lora(self.names, self.lora, d['lora']); self.stream.load_state_dict(d['plan_stream'])

    def sampler_spec(self):
        s = super().sampler_spec(); s.update(version=VERSION, code=SELF, text_null=text_null_spec(), v1_base_sha256=V1_SHA,
                                            conditions='prefix_rows + the rig prompt rows; plan text = C1 [pooled text sanitised | mask] (shared module); Verified protocol: empty prompt, drop declared True, TextSwitch key "empty"',
                                            diagnostics='training only: logs["diag"] every %d steps; none in sampling' % DIAG_EVERY)
        return s


def make_arm(E, name=NAME):
    """mix21_env.REGISTRY factory"""
    if name != NAME: raise Refused('make_arm: arm %r (joint only)' % (name,))
    return Arm(E)


# ------------------------------------------------------------------ evaluation (session 4 through session 1's eval API r5)
class CodecV2:
    """inference plan condition: the base codec's constants / targets, the C1 cond with the DECLARED drop, the TextSwitch key cross-check"""
    def __init__(self, codec, drop, sw=None):
        if not isinstance(drop, bool): raise Refused('C1: the inference drop must be declared as a bool')
        self.base, self.drop, self.sw = codec, drop, sw

    def spec(self): return self.base.spec()

    def inputs(self, prefix_rows, prm):
        if self.sw is not None:
            try: TN.check_switch(self.sw, self.drop)
            except TN.Refused as e: raise Refused('C1: %s' % e)
        return _cond(prefix_rows, prm, self.drop)

    def __getattr__(self, k):
        if k in ('base', 'drop', 'sw'): raise AttributeError(k)
        return getattr(self.base, k)


class JointWindowV2(AJ.JointWindow):
    """arm_joint.JointWindow for a v2 state: TxtMaskC1 installed BEFORE the strict state load (txt.null required); window() unchanged (v1)"""
    def __init__(self, base, arm_state, codec_v2):
        if not isinstance(codec_v2, CodecV2): raise Refused('JointWindowV2 needs a CodecV2 (declared drop)')
        if arm_state.get('version') != VERSION or arm_state.get('text_null') != text_null_spec(): raise Refused('not a %s state with the pinned text-null module' % VERSION)
        self.rig, self.R3, self.codec = base['rig'], base['R3'], codec_v2
        if arm_state['codec'] != codec_v2.spec(): raise Refused('the plan codec of the state differs from the loaded pa_plan (%s vs %s)' % (arm_state['codec'], codec_v2.spec()))
        self.stream = AJ.PlanStream(int(self.rig.HD), d=int(arm_state['d']), heads=int(arm_state['heads']), read_at=tuple(arm_state['read_at']), write_at=tuple(arm_state['write_at']),
                                    ntxt=int(arm_state['ntxt']), cp=int(arm_state['cp'])).to(self.rig.dev).float().eval()
        _install(self.stream)
        if self.stream.cp != codec_v2.Cp: raise Refused('state plan channels %d != pa_plan CP %d' % (self.stream.cp, codec_v2.Cp))
        self.stream.load_state_dict(arm_state['plan_stream'])


def build_sampler(handoff, dev=None, base=None, codec=None, main_self=None, extra_mods=None, drop=True, sw=None):
    """-> JointWindowV2 for session 1's eval API (handoff with 'arm_state' + 'lora' from ckpt_step2500.pt, or 'ckpt' / 'ckpt_path').
    base None -> arm_fm_v2.build_E(main_self=main_self, extra_mods=extra_mods + this module's dependencies) and the empty prompt set on a new
    TextSwitch with key 'empty' (the Verified protocol; drop must then be True). With a caller's base, the caller passes its TextSwitch (sw) and
    the declared drop explicitly."""
    H = handoff; st = H.get('arm_state') if isinstance(H.get('arm_state'), dict) else None
    if st is None:
        ck = H.get('ckpt_path') or H.get('ckpt'); ck = ck if os.path.isabs(ck) else os.path.join(AJ.DW, ck)
        st = torch.load(ck, map_location='cpu', weights_only=False)
    st = AJ.arm_state_from_ckpt(st)
    if st.get('version') != VERSION: raise Refused('checkpoint is not a %s %s state' % (NAME, VERSION))
    if H.get('lora') is not None and not AJ._lora_equal(H['lora'], st['lora']): raise Refused('handoff lora differs from arm_state lora')
    meta = None
    if base is None:
        if not main_self: raise Refused('build_sampler(base=None) needs main_self (the caller __main__ path relative to the project)')
        if drop is not True: raise Refused('the evaluation base path is the empty-prompt protocol: drop must be True')
        import arm_fm_v2 as AF2
        mods = dict(extra_mods or {}); mods.setdefault('arm_joint_v2', SELF); mods.setdefault('arm_joint', AJ.SELF); mods.setdefault(TN_NAME, TN_REL)
        E, meta = AF2.build_E(main_self=main_self, extra_mods=mods)
        base = dict(rig=E['rig'], R3=E['model'].R, names=E['names'], lora=E['lora'])
        import mix21_text as MT, mix21_data as MD
        pr, tg = MD.empty_prompt(); sw = MT.TextSwitch(E['rig'], E['model'], E['TS'].PC); sw.set(pr, tg, key='empty')
    if sw is None: raise Refused('build_sampler needs the TextSwitch that set the text (key cross-check)')
    AJ._put_lora(list(base['names']), list(base['lora']), st['lora'])
    w = JointWindowV2(base, st, CodecV2(codec or AJ.ReadCodec(), drop, sw=sw)); w.build_meta = meta; w.sw = sw; return w


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        import arm_joint_v2_selftest as ST_; sys.exit(ST_.main())
    print(__doc__); sys.exit(2)
