#!/usr/bin/env python3
"""mix21_z13/z_ddp.py -- session 13: the 8-GPU entry of the Z arms (torchrun --nproc_per_node 8). Calls session 11's ddp_core_r5.run UNCHANGED (sha
pinned by --core-sha) with _D = the pinned release's mix21_data and _V = mix21z_env (session 13's shim). Modes:
  check  no update (core mode 'check', check_steps 4) on any whitelist / snapshot; pins optional; writes MODULES_rank<r>.json after the run = every
         project module loaded + sha256 (becomes the pin set of the formal run)
  train  the formal run: the frozen whitelist + gate (data_gate.verify inside the core), pins REQUIRED (--pins JSON {path: sha256}, every entry
         re-hashed here before the core starts; the core sweeps them again at start / setup / audits / saves / end)
Usage: z_ddp.py --arm A --mode check|train --out DIR --whitelist W --whitelist-sha H [--gate G --gate-sha GH] [--time-budget S] [--pins F] --core-sha C"""
import os, sys, json, argparse, hashlib, importlib.util

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
HERE = os.path.dirname(os.path.abspath(__file__))
CORE = DW + '/srcfield/handoff/mix21_ddp_core/ddp_core_r5.py'
# as the release's mix21_ddp.py: bidit_run.setup audits __main__ against BR.SELF = MIX21_MAIN_SELF (else the release mix21_env.py); this file is __main__
os.environ.setdefault('MIX21_MAIN_SELF', os.path.relpath(os.path.abspath(__file__), DW))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


def module_manifest():
    out = {}
    for m, mod in list(sys.modules.items()):
        p = getattr(mod, '__file__', None)
        if p and os.path.realpath(p).startswith(DW + '/srcfield/'): rp = os.path.realpath(p); out[m] = [os.path.relpath(rp, DW), sha_file(rp)]
    return out


def import_audit(out_json):
    """--import-audit (CPU, clean process, launched like the 8-GPU job: this file is __main__): the same imports in the same order as main(), the
    same allow list as mix21_env.build_env (release MODS + session 13's modules + the core), BR.SELF set as build_env sets it, then the SAME
    film.TS.import_audit call bidit_run.setup makes; once at setup time and once after the arm's import sequence (mix21z_env.import_arm_modules).
    Nothing is bypassed or monkey-patched; H3 is not loaded (the audit is the part that can fail before a GPU is useful)."""
    if HERE not in sys.path: sys.path.insert(0, HERE)
    import mix21z_env as V, mix21_data as D
    sp = importlib.util.spec_from_file_location('ddp_core_r5', CORE); core = importlib.util.module_from_spec(sp); sys.modules['ddp_core_r5'] = core; sp.loader.exec_module(core)
    if os.environ.get('Z13_MODE') == 'train': import data_gate                                         # noqa: F401  the core's 'data gate' phase (V.verify_gate) runs before build_env
    import bidit_run as BR, bidit_cli, bidit as BD, film as FM                                         # noqa: F401  (as mix21_env.build_env)
    allow = dict(V.BASE.MODS, **dict(V.OWN, ddp_core_r5=os.path.relpath(os.path.realpath(CORE), os.path.realpath(DW))))
    BR.SELF = os.environ.get('MIX21_MAIN_SELF', V.BASE.SELF)                                             # = mix21_env.build_env
    req = lambda: FM.TS.import_audit(dict({'__main__': BR.SELF, 'film': FM.SELF, 'bidit': BD.SELF}, **allow))
    a1 = req(); before = set(a1['modules']); V.preload_train_modules(); a_p = req()                     # = make_arm: post-setup preload of release modules FIRST ...
    added = {m: a_p['modules'][m]['path'] for m in sorted(set(a_p['modules']) - before)}
    V.import_arm_modules(); import arm_fm                                                                # noqa: F401  ... then the arm (Arm.__init__ imports arm_fm)
    a2 = req(); a2 = dict(a2, problems=[p for p in a2['problems'] if not any(('module %s ' % m) in p for m in added)], ok=not [p for p in a2['problems'] if not any(('module %s ' % m) in p for m in added)])
    src = {m: os.path.relpath(os.path.realpath(sys.modules[m].__file__), DW) for m in sorted(sys.modules) if m.startswith(('mix21_', 'data_gate', 'prefix_', 'restore')) and getattr(sys.modules[m], '__file__', None)}
    canon = [m for m, p in src.items() if not p.startswith(V.REL + '/')]
    main_ok = os.path.relpath(os.path.realpath(sys.modules['__main__'].__file__), os.path.realpath(DW)) == BR.SELF
    rec = dict(main_self=BR.SELF, main_file_equals_self=main_ok, audit_setup=dict(ok=a1['ok'], problems=a1['problems'], n=len(a1['modules'])), audit_after_arm=dict(ok=a2['ok'], problems=a2['problems'], n=len(a2['modules'])),
               release=V.REL, mix21_module_sources=src, outside_release=canon, mode=os.environ.get('Z13_MODE'), snap=bool(os.environ.get('Z13_SNAP')), modules_after_arm=a2['modules'],
               post_setup_preload_added=added, post_setup_preload_note='loaded only after setup (as the seven arms load them at save time); never seen by the setup audit; pinned from the check manifest')
    json.dump(rec, open(out_json, 'w'), indent=1); ok = main_ok and a1['ok'] and a2['ok'] and not canon
    print('Z13_IMPORT_AUDIT_%s main %s setup %s/%d after-arm %s/%d outside-release %s problems %s' % ('OK' if ok else 'FAIL', main_ok, a1['ok'], len(a1['modules']), a2['ok'], len(a2['modules']), canon, (a1['problems'] + a2['problems'])[:6]), flush=True)
    return 0 if ok else 3


def main():
    if sys.argv[1:2] == ['--import-audit']: return import_audit(sys.argv[2])
    ap = argparse.ArgumentParser()
    for k in ('arm', 'mode', 'out', 'whitelist', 'whitelist-sha', 'core-sha'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--gate', default=''); ap.add_argument('--gate-sha', default=''); ap.add_argument('--time-budget', type=float, default=None); ap.add_argument('--pins', default='')
    a = ap.parse_args()
    if a.mode not in ('check', 'train') or os.environ.get('Z13_MODE') != a.mode: raise SystemExit('mode %r / Z13_MODE %r' % (a.mode, os.environ.get('Z13_MODE')))
    if sha_file(CORE) != a.core_sha: raise SystemExit('ddp_core_r5.py sha differs from --core-sha')
    pins = None
    if a.mode == 'train':
        if not a.pins or not a.gate or not a.gate_sha: raise SystemExit('train needs --pins, --gate, --gate-sha')
        pins = json.load(open(a.pins)); bad = [p for p, h in pins.items() if sha_file(p if os.path.isabs(p) else os.path.join(DW, p)) != h]
        if bad: raise SystemExit('pins differ from the current bytes: %s' % bad[:5])
        if os.path.realpath(CORE) not in {os.path.realpath(p if os.path.isabs(p) else os.path.join(DW, p)) for p in pins}: raise SystemExit('the core is not pinned')
    if HERE not in sys.path: sys.path.insert(0, HERE)
    import mix21z_env as V                                                                                # imports the release mix21_env first (Z13_RELEASE)
    import mix21_data as D                                                                               # (train-only modules are preloaded in make_arm, AFTER setup's import audit:
    if os.path.realpath(os.path.dirname(D.__file__)) != os.path.realpath(V.REL_ABS): raise SystemExit('mix21_data not from the release: %s' % D.__file__)   #  prefix_pack -> prefix_dis -> lpd/wisa_tracks, regress 1788155)
    sp = importlib.util.spec_from_file_location('ddp_core_r5', CORE); core = importlib.util.module_from_spec(sp); sys.modules['ddp_core_r5'] = core; sp.loader.exec_module(core)
    rank = int(os.environ.get('RANK', '0'))
    print('Z13DDP arm %s mode %s out %s whitelist %s core %s release %s pins %s' % (a.arm, a.mode, a.out, a.whitelist_sha[:16], a.core_sha[:16], V.REL, 'none' if pins is None else len(pins)), flush=True)
    code = core.run(a.arm, os.path.join(DW, a.out), os.path.join(DW, a.whitelist), a.whitelist_sha, os.path.join(DW, a.gate) if a.gate else None, a.gate_sha or None,
                    seed=0, steps=2500, keep=(0, 1250, 2500), time_budget_s=a.time_budget, audit_every=50, mode=a.mode, check_steps=4, world_expect=8,
                    extra_mods=dict(V.OWN), _D=D, _V=V, pins=pins)
    try:
        json.dump(dict(arm=a.arm, mode=a.mode, code=code, release=V.REL, modules=module_manifest()), open(os.path.join(DW, a.out, 'MODULES_rank%d.json' % rank), 'w'), indent=1)
    except Exception as e: print('Z13DDP module manifest not written: %s' % e, flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
