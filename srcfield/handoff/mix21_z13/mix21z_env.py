#!/usr/bin/env python3
"""mix21_z13/mix21z_env.py -- session 13: the `_V` module handed to session 11's ddp_core_r5.run for the Z arms (never the release REGISTRY, never
launch ARMS). Everything is the PINNED release's mix21_env (Z13_RELEASE, explicit, set by the job script) except make_arm / arm_ready / ckpt_meta:
  build_env     release mix21_env.build_env (H3 + M141 V step 200 frozen + the arm_bi_step200 render LoRA + TextSwitch), import audit extended by
                session 13's modules
  sample_step   release (TextSwitch.set, then arm.step_loss(x, x['draw']))
  verify_gate   release (data_gate.verify of the frozen whitelist / gate);  storage_ok  release (the mix21 1e12 cap + free space)
  make_arm      arm_z.make_arm(E, name) for zcarry / zrebuild; in CHECK runs only (Z13_MODE=check) the pilot snapshot's clip shas are registered
                with pa_plan (Z13_SNAP / Z13_SNAP_SHA) so that pilot ids get their PHI targets; a train run refuses Z13_SNAP
  ckpt_meta     the release common code + session 13's files + the arm's dependencies, each with its sha256"""
import os, sys, hashlib

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
HERE = os.path.dirname(os.path.abspath(__file__)); SELF = os.path.relpath(os.path.abspath(__file__), DW)
REL = os.environ.get('Z13_RELEASE')
if not REL or not os.path.isdir(os.path.join(DW, REL)): raise RuntimeError('mix21z_env: Z13_RELEASE (project-relative release folder) must be set explicitly')
REL_ABS = os.path.join(DW, REL)
if REL_ABS not in sys.path: sys.path.insert(0, REL_ABS)
import mix21_env as BASE                                                                                  # noqa: E402  the pinned release's
if os.path.realpath(os.path.dirname(BASE.__file__)) != os.path.realpath(REL_ABS): raise RuntimeError('mix21_env was not imported from Z13_RELEASE (%s)' % BASE.__file__)
NAMES = ('zcarry', 'zrebuild')
OWN = {m: os.path.relpath(os.path.join(HERE, m + '.py'), DW) for m in ('mix21z_env', 'arm_z', 'z_ddp')}
ARM_DEPS = ['srcfield/handoff/mix21_joint/arm_joint.py', 'srcfield/handoff/mix21_pa/pa_textnull_r7.py', 'srcfield/handoff/mix21_pa/pa_plan.py',
            'srcfield/handoff/mix21_pa/pa_energy.py', 'srcfield/handoff/mix21_pa/pa_read.py', 'srcfield/handoff/mix21_fm/arm_fm.py']


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


def build_env(dev=None, rank=0, world=1, extra_mods=None):
    return BASE.build_env(dev, rank, world, extra_mods=dict(extra_mods or {}, **OWN))


def import_arm_modules():
    """the arm's import sequence: arm_z FIRST (it imports the frozen arm_joint, which puts mix21_pa / mix21_fm on sys.path), THEN, in check runs only,
    pa_plan's pilot-snapshot registration (pa_plan resolves through that path; importing it first failed: no mix21_pa on sys.path yet)"""
    mode = os.environ.get('Z13_MODE')
    if mode not in ('check', 'train'): raise RuntimeError('Z13_MODE must be check or train')
    if HERE not in sys.path: sys.path.insert(0, HERE)
    import arm_z
    if os.path.realpath(arm_z.__file__) != os.path.realpath(os.path.join(HERE, 'arm_z.py')): raise RuntimeError('arm_z imported from %s' % arm_z.__file__)
    if os.environ.get('Z13_SNAP'):
        if mode != 'check': raise RuntimeError('Z13_SNAP (pilot snapshot targets) is for check runs only')
        import pa_plan as PAP; PAP.register_snapshot(os.environ['Z13_SNAP'], os.environ['Z13_SNAP_SHA'])
    return arm_z


def preload_train_modules():
    """the release modules training touches only later (data_gate in ckpt_meta / verify_gate, prefix_pack in storage_ok -> prefix_dis -> lpd/wisa_tracks):
    imported here, AFTER bidit_run.setup's import audit (exactly when the seven arms first load them), so that a check run's module manifest is
    the complete pin set of the formal run; importing prefix_pack before setup put wisa_tracks under the audit (regress 1788155)"""
    import data_gate, prefix_pack, prefix_dis                                                            # noqa: F401
    bad = [m.__name__ for m in (data_gate, prefix_pack, prefix_dis) if os.path.realpath(os.path.dirname(m.__file__)) != os.path.realpath(REL_ABS)]
    if bad: raise RuntimeError('train-only release modules not loaded from Z13_RELEASE: %s (call before arm_z: the frozen arm_joint puts the canonical mix21 folder first on sys.path)' % bad)
    return [m.__name__ for m in (data_gate, prefix_pack, prefix_dis)]


def make_arm(name, E):
    if name not in NAMES: raise ValueError('mix21z_env: arm %r (zcarry / zrebuild only)' % (name,))
    preload_train_modules(); return import_arm_modules().make_arm(E, name)                               # order matters (regress 1788188): release modules BEFORE arm_z / arm_joint


def arm_ready(name): return name in NAMES and os.path.exists(os.path.join(HERE, 'arm_z.py'))


sample_step, verify_gate, storage_ok = BASE.sample_step, BASE.verify_gate, BASE.storage_ok


def ckpt_meta(E, arm, W, S, gate_sha):
    import data_gate as DG
    files = list(DG.COMMON_CODE) + sorted(OWN.values()) + ARM_DEPS
    code = {c: sha_file(os.path.join(DW, c)) for c in files if os.path.exists(os.path.join(DW, c))}
    return dict(arm=arm.name, arm_version=getattr(arm, 'version', None), whitelist_sha256=W.sha, gate_sha256=gate_sha, schedule_digest=S.digest, stream_digest=S.stream_digest,
                base_ckpt_sha256=E['meta']['ckpt_sha'], parent_sha256=BASE.PARENT_SHA, code_sha256=code, release=REL, z13=dict(owner='session 13', shim=SELF))
