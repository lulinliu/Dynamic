#!/usr/bin/env python3
"""mix21/mix21_ddp.py -- session 1 (2026-12-20): the 8-GPU training entry (DDP_INTERFACE v1 section 4). Checks the arm, the whitelist and the
data-ready gate record (data_gate.verify -- an environment variable is never accepted), then hands over to session 11's loop
(srcfield/handoff/mix21_ddp_core/, entry run(...)). Launched only by session 1's job scripts through torchrun --nproc_per_node 8.
Usage: mix21_ddp.py --arm A --out runs/mix21/train_A --whitelist W --whitelist-sha H --gate G --gate-sha GH [--time-budget S] [--subset F]"""
import os, sys, json, argparse, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))
if HERE not in sys.path: sys.path.insert(0, HERE)
os.environ.setdefault('MIX21_MAIN_SELF', os.path.relpath(os.path.abspath(__file__), os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))))   # canonical or a frozen release
CORE_DIR = DW + '/srcfield/handoff/mix21_ddp_core'
ARMS = ('bi', 'fm', 'fmalign', 'fm1k', 'pa0', 'paback', 'joint')


def load_core():
    for name in ('ddp_core_r5.py',):                                                   # session 11 core r5 (self-test 1757670 241; GlobalScheduleV3); r3 kept on disk
        p = os.path.join(CORE_DIR, name)
        if os.path.exists(p):
            if CORE_DIR not in sys.path: sys.path.insert(0, CORE_DIR)
            spec = importlib.util.spec_from_file_location(name[:-3], p); m = importlib.util.module_from_spec(spec); sys.modules[name[:-3]] = m; spec.loader.exec_module(m); return m, p
    raise FileNotFoundError('session 11 loop not delivered in %s' % CORE_DIR)


def probe(arm, out_rel):
    """--probe: the real worker entry up to the arm build, per rank, no whitelist / data / forward / optimizer: imports D, V, the gate module and the
    core exactly as training does, builds the env and the arm (arm modules load), writes MODULES_rank<r>.json and refuses any project module that
    is outside this code root or the arm's pinned owner folder"""
    import torch, torch.distributed as dist
    lr = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(lr); dev = torch.device('cuda', lr)          # as ddp_core.dist_ctx: one GPU per rank
    if not dist.is_initialized(): dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    import mix21_data as D, data_gate as DG, mix21_env as V
    core, cp = load_core(); RH = os.path.realpath(HERE)
    extra = {core.__name__: os.path.relpath(os.path.realpath(cp), DW)}                                    # as ddp_core's build(): the core module on the import allow list
    E = V.build_env(dev, rank, world, extra_mods=extra); A = V.make_arm(arm, E)
    man = module_manifest()
    pinned = {os.path.realpath(os.path.join(DW, c)) for c in list(DG.COMMON_CODE) + list(DG.ARM_DEPS.get(arm, []))} | {os.path.realpath(cp), os.path.realpath(__file__)}
    stray = sorted(m for m, (p, _) in man.items() if p not in pinned)                                         # loaded project modules outside the arm's pin set
    canon = sorted(m for m, (p, _) in man.items() if p.startswith(os.path.realpath(DW + '/srcfield/handoff/mix21') + '/') and not p.startswith(RH + '/'))
    rank = int(os.environ.get('RANK', '0')); mp = os.path.join(DW, out_rel, arm, 'MODULES_rank%d.json' % rank); os.makedirs(os.path.dirname(mp), exist_ok=True)
    rec = dict(arm=arm, rank_env=int(os.environ.get('RANK', '0')), code_root=os.path.relpath(RH, DW), core=os.path.relpath(cp, DW), D=os.path.relpath(os.path.realpath(D.__file__), DW), V=os.path.relpath(os.path.realpath(V.__file__), DW),
               DG=os.path.relpath(os.path.realpath(DG.__file__), DW), canonical_mix21_modules=canon, stray=stray, sys_path_head=[os.path.relpath(p, DW) if p.startswith(DW) else '<other>' for p in sys.path[:4]],
               modules={m: [os.path.relpath(p, DW), h] for m, (p, h) in sorted(man.items())})
    rec['device'] = str(dev); rec['rank_world'] = [rank, world]
    json.dump(rec, open(mp, 'w'), indent=1); ok = not stray and not canon
    dist.barrier(); dist.destroy_process_group()
    print('M21DDP_PROBE arm %s rank %d modules %d canonical %s stray %s %s' % (arm, rank, len(man), canon, stray, 'OK' if ok else 'FAIL'), flush=True); return 0 if ok else 3


def main(argv=None):
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == '--probe': return probe(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    for k in ('arm', 'out', 'whitelist', 'whitelist-sha', 'gate', 'gate-sha'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--time-budget', type=float, default=None); ap.add_argument('--subset'); ap.add_argument('--steps', type=int, default=2500)
    a = ap.parse_args(argv)
    if a.arm not in ARMS: raise SystemExit('unknown arm %s' % a.arm)
    if (a.arm == 'fm1k') != bool(a.subset): raise SystemExit('fm1k needs --subset (FM1K list) and only fm1k takes one')
    import mix21_data as D, data_gate as DG
    W = D.Whitelist(os.path.join(DW, a.whitelist), a.whitelist_sha); DG.verify(os.path.join(DW, a.gate), a.gate_sha, W)
    sub = None
    if a.subset:                                                                                        # FM-1k: the frozen list, exactly 500 + 500, rows identical to the whitelist's
        Z = json.load(open(DG.FROZEN)); sp = os.path.join(DW, a.subset)
        if os.path.relpath(sp, DW) != Z['fm1k_path'] or D.sha_file(sp) != Z['fm1k_sha256']: raise SystemExit('FM1K list is not the frozen one')
        rows = [json.loads(l) for l in open(sp) if l.strip()]; ids = [r['id'] for r in rows]
        if len(set(ids)) != len(ids) or len({r['source_id'] for r in rows}) != len(rows): raise SystemExit('FM1K list repeats an id or a source')
        for d in ('nv', 'wisa'):
            if sum(1 for r in rows if r['domain'] == d) != 500: raise SystemExit('FM1K list does not hold exactly 500 %s rows' % d)
        bad = [(r['id'], DG.fm1k_row_problem(r, W.items.get(r['id']))) for r in rows]; bad = [x for x in bad if x[1]]   # only the pair-member conversion is allowed (user 2026-12-21)
        if bad: raise SystemExit('FM1K rows differ from the whitelist rows: %d (e.g. %s)' % (len(bad), bad[:3]))
        sub = ids
    core, cp = load_core()
    import mix21_env as V                                                                               # v5 audit: D and V from THIS folder, passed explicitly (else the core prepends
    manifest = module_manifest()                                                                        # the canonical folder and imports mix21_env from there)
    RH = os.path.realpath(HERE); stray = [m for m, (p, _) in manifest.items() if m.startswith(('mix21_', 'data_gate', 'restore', 'write_handoff', 'prefix_')) and not p.startswith(RH + '/')]
    rank = int(os.environ.get('RANK', '0')); mp = os.path.join(DW, a.out, 'MODULES_rank%d.json' % rank); os.makedirs(os.path.dirname(mp), exist_ok=True)
    json.dump(dict(code_root=os.path.relpath(HERE, DW), stray=stray, modules={m: [os.path.relpath(p, DW), h] for m, (p, h) in manifest.items()}), open(mp, 'w'), indent=1)
    if stray or not os.path.realpath(D.__file__).startswith(RH + '/') or not os.path.realpath(V.__file__).startswith(RH + '/'):
        raise SystemExit('M21DDP refused: modules outside the code root %s: %s' % (os.path.relpath(HERE, DW), stray))
    print('M21DDP arm %s whitelist %s gate %s core %s code %s modules %d (manifest %s)' % (a.arm, W.sha[:16], a.gate_sha[:16], os.path.relpath(cp, DW), os.path.relpath(HERE, DW), len(manifest), os.path.relpath(mp, DW)), flush=True)
    return core.run(a.arm, os.path.join(DW, a.out), os.path.join(DW, a.whitelist), a.whitelist_sha, os.path.join(DW, a.gate), a.gate_sha, seed=0, steps=a.steps,
                    keep=(0, 1250, 2500), time_budget_s=a.time_budget, audit_every=50, subset=sub, subset_tag=('fm1k' if a.subset else None), mode=os.environ.get('MIX21_DDP_MODE', 'train') if os.environ.get('MIX21_DDP_MODE') in ('train', 'check') else 'train',
                    _D=D, _V=V)


def module_manifest():
    import hashlib
    out = {}
    for m, mod in list(sys.modules.items()):
        p = getattr(mod, '__file__', None)
        if p and os.path.realpath(p).startswith(DW + '/srcfield/'):
            rp = os.path.realpath(p); out[m] = (rp, hashlib.sha256(open(rp, 'rb').read()).hexdigest())
    return out


if __name__ == '__main__': sys.exit(main())
