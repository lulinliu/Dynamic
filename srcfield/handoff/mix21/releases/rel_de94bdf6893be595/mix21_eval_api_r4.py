#!/usr/bin/env python3
"""mix21_eval_api_r4.py -- session 1 (2026-12-21): r3 (kept) with build_sampler(handoff, dev, main_self, extra_mods) per session 4's GPU pre-check (jobs 1743161-4: r3 failed bidit_run.setup's import audit for every arm; fm also unpacked build_E wrongly). load_handoff / eval_seeds / _Window unchanged. r3 docstring follows.
mix21_eval_api_r3.py -- session 1 (2026-12-21): r2 (kept, pinned by older session-4 scripts) with load_handoff reading ck['ident']['env_meta'] / ['core_sha256'] and cross-checking every HANDOFF provenance field against them (user cross-check of the ddp_core_r3 schema).
mix21/mix21_eval_api_r2.py -- session 1 (2026-12-20): r2 of mix21_eval_api.py (v1 56c811a9... kept unchanged): fm-type arms load session 3's
arm_fm_v2.py (5c5ed28f...); load_handoff takes the checkpoint path from 'ckpt' or 'ckpt_path'; the rest is v1.
(v1 header) the single evaluation entry for all mix21 final checkpoints (session 4).
load_handoff(path) -> dict; refuses any step other than 2500, segment / step-0 / step-1250 files and any sha mismatch.
build_sampler(handoff, dev) -> obj with obj.window(frames17, prefix_rows, gen, key) -> (rows (8064, 96) float32, frames (107, 384, 672, 3) uint8):
  the video noise is the rig.draw(gen) draw inside bidit_run.Sampler (h3rig 30-step grid, audio 'zero', held clean context);
  text = the fixed empty-space prompt (trained through the 10 % text dropout); arm-specific noise keyed by key = 'piqv_%04d_w1|w2':
  bi: DIS prefix bodies from frames17 (prefix_dis.state_of, head 94ec6e4d...), mirror noise seed u32('mix21/mirror_v1', key), perm seed
      u32('mix21/train_v1', 'perm', 'eval', key), rounds 4; B = 0 -> R None + zero-body branch context;
  fm / fm1k / fmalign: RenderH3 with R None (typ unused) + the LoRA; the plugin is not used (inference_noop asserted at training);
  pa0 / paback / joint: the owner's build_sampler(handoff, dev) in its arm module (same window signature).
  fm / fm1k / fmalign are built with session 3's arm_fm.build_E() + arm_fm.eval_forward (the training base).
eval_seeds(key) -> dict(mirror, perm, rounds)."""
import os, sys, json, hashlib, importlib.util
import torch, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))
if HERE not in sys.path: sys.path.insert(0, HERE)
import mix21_data as D
ARMS = ('bi', 'fm', 'fmalign', 'fm1k', 'pa0', 'paback', 'joint')
PHREF_SHA = '94ec6e4d9c6a5096cddfa58c1cd01f039d632014a5417c047a50ec597a3938ad'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def eval_seeds(key): return dict(mirror=D.u32('mix21/mirror_v1', key), perm=D.u32('mix21/train_v1', 'perm', 'eval', key), rounds=4)


def load_handoff(path):
    H = json.load(open(path))
    if H.get('arm') not in ARMS: raise ValueError('unknown arm %r' % H.get('arm'))
    if int(H.get('step', -1)) != 2500: raise ValueError('only step 2500 is evaluated')
    ck0 = H.get('ckpt') or H.get('ckpt_path')
    if not isinstance(H.get('step'), int) or isinstance(H.get('step'), bool): raise ValueError('step must be a JSON integer')
    ck = ck0 if os.path.isabs(ck0) else os.path.join(DW, ck0)
    if not os.path.basename(ck) == 'ckpt_step2500.pt': raise ValueError('not the final checkpoint file: %s' % ck)
    if sha(ck) != H['ckpt_sha256']: raise ValueError('checkpoint sha differs')
    d = torch.load(ck, map_location='cpu', weights_only=False)
    if int(d.get('step', -1)) != 2500 or d.get('arm') != H['arm']: raise ValueError('checkpoint content step / arm differs')
    idn = d.get('ident') or {}; em = idn.get('env_meta') or {}                                     # r3: where ddp_core_r3 stores them (r2 read top-level keys: all None)
    bad = [k for k in ('whitelist_sha256', 'gate_sha256', 'schedule_digest', 'stream_digest', 'arm_version', 'base_ckpt_sha256', 'parent_sha256') if H.get(k) != em.get(k)]
    if H.get('core_sha256') != idn.get('core_sha256'): bad.append('core_sha256')
    if em.get('arm') != H['arm'] or not d.get('lora'): bad.append('env_meta arm / lora')
    if bad: raise ValueError('HANDOFF fields differ from the checkpoint ident: %s' % bad)
    return dict(H, path=ck, ckpt_path=ck, lora=d['lora'], arm_state=d.get('arm_state'), meta=dict(em, core_sha256=idn.get('core_sha256'), segment_parent_sha256=d.get('parent_sha256')))


class _Window:
    def __init__(self, E, kind, arm=None):
        self.E, self.kind, self.arm = E, kind, arm
        import prefix_dis as PD
        self.PD = PD; self.par, _ = PD.load_head(sha=PHREF_SHA)
        p, t = D.empty_prompt(); E['sw'].set(p, t, key='empty')

    @torch.no_grad()
    def window(self, frames17, prefix_rows, gen, key):
        import bidit_run as BR, bidit as BD
        E = self.E; model = E['model']; rig = model.rig; x0c = E['TS'].CFT.assert_state_input(prefix_rows, torch).float().to(E['dev'])
        if self.kind == 'bi':
            st = self.PD.state_of(np.ascontiguousarray(frames17), self.par); s = eval_seeds(key)
            xc = dict(id=key, prefix_rows=prefix_rows, state=dict(q=st['q'], kin_raw=st['kin_raw'], carrier_b0=st['carrier_b0'], ph_ref=st['ph_ref'], B=st['B']))
            R, ctx, _, _ = self.arm.cond_state(xc, s['mirror'], s['perm'], s['rounds'])
            Rf = lambda v, a, sv, sa: BD.bi_forward(model.R, v, a, sv, sa, R, self.arm.br, dict(ctx, mode='bi'), False)[0]
        else:
            Rf = self.arm                                                                               # arm_fm.eval_forward(model) (session 3's training base)
        S = BR.Sampler(rig, x0c, gen); x = S.run(Rf); fr = rig.decode(x)
        return x.detach().cpu(), (fr if isinstance(fr, np.ndarray) else np.asarray(fr))


def _load(rel):
    p = os.path.join(DW, rel); d_ = os.path.dirname(p)
    if d_ not in sys.path: sys.path.insert(0, d_)
    spec = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p); mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod); return mod


API_SELF = ('mix21_eval_api_r4', 'srcfield/handoff/mix21/mix21_eval_api_r4.py')


def build_sampler(handoff, dev=None, main_self=None, extra_mods=None):
    """main_self: the caller's __main__ file relative to the project (required: bidit_run.setup checks __main__ against it); extra_mods: the
    caller's own pre-loaded project modules {name: relative path}. bi: mix21_env.build_env with MIX21_MAIN_SELF = main_self; fm-type:
    arm_fm_v2.build_E(main_self, extra_mods = mix21_env.MODS + this API + caller extras) unpacked (E, meta); joint / pa0 / paback: the owner's
    build_sampler(handoff, dev, main_self=, extra_mods=) (owners must accept both)."""
    import mix21_env as V, mix21_text as MT
    if not main_self: raise ValueError('build_sampler needs main_self (the caller __main__ path relative to the project)')
    H = handoff; extra = dict(extra_mods or {}); extra[API_SELF[0]] = API_SELF[1]
    os.environ['MIX21_MAIN_SELF'] = main_self
    if H['arm'] == 'bi':
        E = V.build_env(extra_mods=extra); E['BR'].put_lora(E['names'], E['lora'], H['lora'])
        arm = V.BiArm(E); arm.load_state_dict(H['arm_state']); arm.br.eval(); return _Window(E, 'bi', arm)
    if H['arm'] in ('fm', 'fm1k', 'fmalign'):                                                           # session 3's build (training base), eval_forward, bidit_run.Sampler
        AF = _load('srcfield/handoff/mix21_fm/arm_fm_v2.py'); E, _meta = AF.build_E(main_self=main_self, extra_mods=dict(V.MODS, **extra))
        E['BR'].put_lora(E['names'], E['lora'], H['lora'])
        E.setdefault('sw', MT.TextSwitch(E['model'].rig, E['model'], E['TS'].PC)); E.setdefault('dev', E['model'].dev)
        return _Window(E, 'fm', AF.eval_forward(E['model']))
    rel = 'srcfield/handoff/mix21_joint/arm_joint.py' if H['arm'] == 'joint' else V.REGISTRY[H['arm']][0]
    return _load(rel).build_sampler(H, dev, main_self=main_self, extra_mods=dict(V.MODS, **extra))     # owners: forward both to their H3 build
