#!/usr/bin/env python3
"""mix21/mix21_env.py -- session 1 (2026-12-20): environment, arm registry and per-sample step for the 8-GPU loop (DDP_INTERFACE v1 section 2).
build_env: bidit_run.setup (H3 + M141 V step 200, frozen) + the render LoRA of arm_bi_step200.pt (sha 75c7db93...) + TextSwitch; the import
audit allows every mix21 module. make_arm: 'bi' here; the other arms from their owners' modules (ADD3 registry). sample_step: text layout of
the sample, then arm.step_loss(x, draw). Conditions: arms build conditions from mix21_data.cond_view(x) only; the FM target is reached through
x['loss'].future_rows('fm_target'). Tests: sigma1_future_invariance (at sigma = 1 the prediction must not change when the future rows are
replaced), used by the dry run."""
import os, sys, json, math, hashlib, importlib.util
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))
for _p in (HERE, DW + '/srcfield/handoff/bidit20', DW + '/srcfield/lpd'):
    if _p not in sys.path: sys.path.insert(0, _p)
import bidit as BD
import mix21_text as MT
import mix21_data as D
CODE_REL = os.path.relpath(HERE, DW); SELF = CODE_REL + '/mix21_env.py'                              # canonical or a frozen release
PARENT = DW + '/runs/lpd-s5/bidit20/train_formal_v2/arm_bi_step200.pt'
PARENT_SHA = '75c7db9364b107a8b1c593094583e5e531229459f1c4c97e031cb43e5e245c5a'
CAP, KEEP = 10 ** 12, 700 * 10 ** 9
NC, NL, P = BD.NC, BD.NL, BD.P
REGISTRY = {   # arm -> (module file relative to the project, factory name); owners per TRAIN_CONTRACT ADD1 / ADD2
    'fm': ('srcfield/handoff/mix21_fm/arm_fm_v2.py', 'make_arm'), 'fm1k': ('srcfield/handoff/mix21_fm/arm_fm_v2.py', 'make_arm'),
    'fmalign': ('srcfield/handoff/mix21_align/fmalign.py', 'make_arm'), 'pa0': ('srcfield/handoff/mix21_pa/pa_arm_r7.py', 'make_arm'),
    'paback': ('srcfield/handoff/mix21_pa/pa_arm_r7.py', 'make_arm'), 'joint': ('srcfield/handoff/mix21_joint/arm_joint_v2.py', 'make_arm')}   # pa: session 9 release r5 (pa_arm_r4, v7); joint: class Arm(E) (e2e r4 1743307 found no make_arm)
MODS = {m: 'srcfield/handoff/bidit20/%s.py' % m for m in ('bidit', 'bidit_run', 'bidit_run_r1', 'bidit_cli', 'bidit_cli_r1', 'bidit_cli_r2')}
MODS.update({'arm_fm': 'srcfield/handoff/mix21_fm/arm_fm.py', 'arm_fm_v2': 'srcfield/handoff/mix21_fm/arm_fm_v2.py', 'fmalign': 'srcfield/handoff/mix21_align/fmalign.py', 'align_targets': 'srcfield/handoff/mix21_align/align_targets.py',
             'arm_joint': 'srcfield/handoff/mix21_joint/arm_joint.py', 'pa_arm': 'srcfield/handoff/mix21_pa/pa_arm.py', 'pa_arm_r2': 'srcfield/handoff/mix21_pa/pa_arm_r2.py', 'pa_arm_r4': 'srcfield/handoff/mix21_pa/pa_arm_r4.py', 'pa_repro': 'srcfield/handoff/mix21_pa/pa_repro.py', 'pa_plan': 'srcfield/handoff/mix21_pa/pa_plan.py',
             'pa_read': 'srcfield/handoff/mix21_pa/pa_read.py', 'pa_energy': 'srcfield/handoff/mix21_pa/pa_energy.py', 'arm_joint_selftest': 'srcfield/handoff/mix21_joint/arm_joint_selftest.py'})   # owners' arm modules (ADD1 / ADD2)
MODS.update({m: 'srcfield/handoff/mix21_pa/%s.py' % m for m in ('pa_arm_r7', 'pa_textnull_r7', 'pa_stepdiag_r7', 'pa_ctl_r7')})
MODS.update({'arm_joint_v2_openctl': 'srcfield/handoff/mix21_joint/arm_joint_v2_openctl.py'})   # session 10 joint open-write control (control process only)   # integration 2026-12-21: PA r7c (manifest 376d87f1)
MODS.update({'arm_joint_v2': 'srcfield/handoff/mix21_joint/arm_joint_v2.py'})                                                          # Joint v2 (manifest d81df8e0)
# control arms (session 9, pa_ctl_r7.py 20614158...): ONLY for the 8-GPU acceptance's open-door controls; never in REGISTRY, never in launch ARMS
CONTROL_REGISTRY = {'pa0_openctl': ('srcfield/handoff/mix21_pa/pa_ctl_r7.py', 'make_arm'), 'paback_openctl': ('srcfield/handoff/mix21_pa/pa_ctl_r7.py', 'make_arm'),
                    'joint_openctl': ('srcfield/handoff/mix21_joint/arm_joint_v2_openctl.py', 'make_arm')}   # session 10 (f6962d1a)
CONTROL_FLAG = {'pa0_openctl': 'MIX21_PA_CONTROL', 'paback_openctl': 'MIX21_PA_CONTROL', 'joint_openctl': 'MIX21_JOINT_CONTROL'}   # a control builds only under its OWN flag
MODS.update({m: CODE_REL + '/%s.py' % m for m in ('mix21_text', 'mix21_data', 'mix21_env', 'mix21_train', 'prefix_pack', 'prefix_dis', 'data_gate', 'mix21_ddp', 'mix21_eval_api', 'mix21_eval_api_r2')})


def build_env(dev=None, rank=0, world=1, extra_mods=None):
    import bidit_run as BR, bidit_cli as C, film as FM
    TS = FM.TS; _imp = TS.import_audit; allow = dict(MODS, **(extra_mods or {})); TS.import_audit = lambda extra=None: _imp(dict(extra or {}, **allow))
    BR.SELF = os.environ.get('MIX21_MAIN_SELF', SELF)
    FM_, TS, rd, data_old, model, cfg, names, lora, ho1, meta = BR.setup()
    d, arm, sn = C.ckpt_meta(PARENT); C.check_full(d, 'bi', sn, 200)
    if BD.sha256_file(PARENT) != PARENT_SHA: raise RuntimeError('parent checkpoint sha differs')
    BR.put_lora(names, lora, d['lora'])
    sw = MT.TextSwitch(model.rig, model, TS.PC)
    return dict(TS=TS, BR=BR, model=model, rig=model.rig, names=names, lora=lora, HD=int(model.rig.HD), dev=model.dev, rank=rank, world=world, sw=sw, parent=d, meta=meta)


class BiArm:
    """the bidit20 'bi' arm on mix21 data: render LoRA + PhysBranch (from arm_bi_step200), S / U_R / typ frozen; R rows from the DIS prefix
    bodies (B = 0 -> no rows, zero-body branch context; no sample is filtered by B)"""
    name, version, tap_blocks, inference_noop = 'bi', 'mix21_bi_v1', (), False

    def __init__(self, E):
        import bidit_run_r1 as G
        self.E = E; self.br = G.GuardedBranch(E['HD'], dh=256, d=256, heads=4, nkin=10, seed=0).to(E['dev']); self.br.load_state_dict(E['parent']['branch']); self.br.train()

    def param_groups(self):
        return [dict(name='lora', params=list(self.E['lora']), lr=1e-4, clip_group='lora'), dict(name='bi_branch', params=list(self.br.parameters()), lr=1e-4, clip_group='bi_branch')]

    def cond_state(self, xc, mirror_seed, perm_seed, rounds):
        """condition construction from the cond view only"""
        import bidit_cli_r2 as C2
        E = self.E; TS, model, dev = E['TS'], E['model'], E['dev']; PC, CA, CFT = TS.PC, TS.CA, TS.CFT
        x0p = CFT.assert_state_input(xc['prefix_rows'], torch).to(dev); eps_m, na_m = TS.PD.mirror_noise(model.rig, int(mirror_seed) % (2 ** 31))
        E['sw'].check_mirror_inputs(); old = PC.render_lora_scale(model.T, 0.0)
        try: m = PC.mirror(model.T, model.lay, x0p, eps_m, na_m, model.rig.prm, 's1', model.sp.nblk)
        finally: PC.restore_scale(old)
        st_ = xc['state']; B = int(st_['B'])
        if B == 0: return None, C2.zero_ctx(dev, HD=E['HD']), eps_m, 0
        q = torch.from_numpy(st_['q']).to(dev); kin = torch.from_numpy(st_['kin_raw']).to(dev)
        perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(perm_seed) % (2 ** 63)))[:B].to(dev)
        with torch.no_grad():
            st = CA.rollout(model.sp, model.geo, m, CA.base_b0(m, q), kin, q, int(rounds), perm)
            ph_ref = torch.from_numpy(st_['ph_ref']).to(dev); R = CA.make_rows(model.inj, st, q, model.geo, 'A', ph_ref, torch.from_numpy(st_['carrier_b0']))
            us = model.inj.U(st['h'].float())
        nR = MT.check_R_clock(R, model.rig)
        ctx = dict(h_prior=st['h'].detach().float(), kin=kin.float(), pos=ph_ref.float(), uself=us.detach(), perm=BD.derange(B, D.u32('mix21/train_v1', 'wrong', xc['id'])) if B >= 2 else None)
        return R, ctx, eps_m, nR

    def step_loss(self, x, draw):
        E = self.E; TS, model, dev = E['TS'], E['model'], E['dev']; xc = D.cond_view(x)
        R, ctx, eps_m, nR = self.cond_state(xc, draw['mirror_seed'], draw['perm_seed'], draw['rounds'])
        g = torch.Generator(device=dev); g.manual_seed(int(draw['fm_seed']) % (2 ** 63))
        b = TS.CFT.fm_batch(model.rig, xc['prefix_rows'], x['loss'].future_rows('fm_target'), g, draw['sig'], torch)
        if torch.equal(b['eps'], eps_m): raise RuntimeError('FM noise equals mirror noise')
        o, stt = BD.bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, self.br, dict(ctx, mode='bi'), torch.is_grad_enabled())
        L = (o[NC * P:] - (b['x0'] - b['eps'])[NC * P:]).float().square().mean()
        return dict(loss=L, fm=float(L), extra={}, logs=dict(B=int(xc['state']['B']), nR=nR, write_norm=float(stt.get('write_norm', 0.0)), read_norm=float(stt.get('read_norm', 0.0))),
                    taps_used=(), pred=o[NC * P:].detach())

    def state_dict(self): return dict(branch=self.br.state_dict())
    def load_state_dict(self, d): self.br.load_state_dict(d['branch'])
    def digest(self):
        h = hashlib.sha256()
        for t in list(self.E['lora']) + list(self.br.parameters()): h.update(t.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()
    def sampler_spec(self): return dict(entry='mix21_eval_api.build_sampler', kind='bi', branch=True, R='DIS prefix bodies, geometry A', text='per-clip T2VA or empty-space')


def make_control_arm(name, E):
    """an open-door PA control arm (pa_ctl_r7.make_arm(E, name)); refused unless MIX21_PA_CONTROL=1 (exported only in the control process)"""
    if name not in CONTROL_REGISTRY: raise ValueError('unknown control arm %r' % name)
    if os.environ.get(CONTROL_FLAG[name]) != '1': raise PermissionError('control arm %r refused: %s is not 1' % (name, CONTROL_FLAG[name]))
    rel, fn = CONTROL_REGISTRY[name]; p = os.path.join(DW, rel)
    spec = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p); mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return getattr(mod, fn)(E, name)


def make_arm(name, E):
    if name in CONTROL_REGISTRY: raise PermissionError('control arm %r is not a formal arm' % name)
    if name == 'bi': return BiArm(E)
    if name not in REGISTRY: raise ValueError('unknown arm %r' % name)
    rel, fn = REGISTRY[name]; p = os.path.join(DW, rel)
    if not os.path.exists(p): raise FileNotFoundError('arm %s not delivered yet: %s' % (name, rel))
    spec = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p); mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    arm = getattr(mod, fn)(E, name) if fn == 'make_arm' and 'name' in getattr(mod, fn).__code__.co_varnames else getattr(mod, fn)(E)
    for k in ('param_groups', 'step_loss', 'state_dict', 'load_state_dict', 'digest', 'sampler_spec'):
        if not callable(getattr(arm, k, None)): raise TypeError('arm %s lacks %s()' % (name, k))
    return arm


def arm_ready(name):
    """cheap readiness test before any H3 load (session 11 calls it): the arm's module file exists; owners that pin constants expose PINNED"""
    if name == 'bi': return True
    rel, _ = REGISTRY.get(name, (None, None))
    if not (bool(rel) and os.path.exists(os.path.join(DW, rel))): return False
    flag_file = READY_FLAG.get(name, rel)                                                           # where the owner's PINNED constant lives
    return _static_flag(os.path.join(DW, flag_file), 'PINNED') is not False


READY_FLAG = {'pa0': 'srcfield/handoff/mix21_pa/pa_plan.py', 'paback': 'srcfield/handoff/mix21_pa/pa_plan.py'}


def _static_flag(path, var):
    """module-level `var = <literal>` or `a, var = x, <literal>` read by AST (no import); None when absent or not a literal"""
    import ast
    for n in ast.parse(open(path).read()).body:
        if not isinstance(n, ast.Assign): continue
        for t in n.targets:
            if isinstance(t, ast.Name) and t.id == var: return n.value.value if isinstance(n.value, ast.Constant) else None
            if isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple) and len(t.elts) == len(n.value.elts):
                for a, b in zip(t.elts, n.value.elts):
                    if isinstance(a, ast.Name) and a.id == var: return b.value if isinstance(b, ast.Constant) else None
    return None


def sample_step(E, arm, x):
    E['sw'].set(x['prm'], x['tags'], key=x['id'])
    out = arm.step_loss(x, x['draw']); out.setdefault('tokens', int(len(x['tags']))); out.setdefault('B', int(x['state']['B'])); return out


def sigma1_future_invariance(E, arm, x):
    """at sigma = 1 the video input carries no future information: the prediction must be bitwise the same when the future rows are replaced"""
    d = dict(x['draw'], sig=1.0); xa = dict(x, draw=d); g = torch.Generator().manual_seed(123)
    xb = dict(x, draw=d, loss=D.LossSide(torch.randn(x['loss']._f.shape, generator=g)))
    with torch.no_grad():
        pa = sample_step(E, arm, xa)['pred']; pb = sample_step(E, arm, xb)['pred']
    return bool(torch.equal(pa, pb)), float((pa - pb).abs().max())


def verify_gate(gate, gate_sha, W):
    import data_gate as DG
    return DG.verify(gate, gate_sha, W)


def ckpt_meta(E, arm, W, S, gate_sha):
    import data_gate as DG
    code = {c: h for c, h in DG.arm_code(arm.name).items() if h is not None}                    # common code + this arm's own dependencies only
    return dict(arm=arm.name, arm_version=getattr(arm, 'version', None), whitelist_sha256=W.sha, gate_sha256=gate_sha, schedule_digest=S.digest, stream_digest=S.stream_digest,
                base_ckpt_sha256=E['meta']['ckpt_sha'], parent_sha256=PARENT_SHA, code_sha256=code)


def storage_ok(need):
    import prefix_pack as PK
    free, used = PK.project_free(), PK.tree_bytes(DW + '/runs/mix21')
    return (free - need >= KEEP and used + need <= CAP), dict(project_free=free, mix21_bytes=used, need=need)
