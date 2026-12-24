#!/usr/bin/env python3
"""mix21_eval_api_r5.py -- r5.1 (2026-12-21, from real e2e prechecks; release r5 9e9aba07 kept): (1) state_digest takes the bytes of a 0-dim
tensor from a 1-element reshape (bi's real arm_state has 0-dim float32 branch.gate / branch.log_s; r5 raised "cannot be 0 to view Float as Byte",
control job 1750712); (2) check_v4 binds the hand-over release to the TRAINING release: env_meta.code_sha256 must list <code_root>/mix21_env.py
and <code_root>/mix21_data.py with this release's manifest shas. Module name and interface unchanged.
-- session 4 (2026-12-21; agreed with session 1: session 4 owns r5, session 1 reviews / pins / wires it). r4
(srcfield/handoff/mix21/mix21_eval_api_r4.py, session 1) is unchanged. Same public interface: load_handoff(path), build_sampler(handoff, dev,
main_self, extra_mods) -> window object with .window(frames17, prefix_rows, gen, key) -> (rows (8064, 96) float32, frames (107, 384, 672, 3) uint8),
eval_seeds(key).

What r5 changes (inference assembly == training assembly):
  * hand-over v4 is REQUIRED: registry_entry = {arm, module, factory, module_sha256} and release = {code_root, code_manifest_sha256} (session 1's v4 names). load_handoff checks the
    release MANIFEST.sha256 sha, the release mix21_env.py sha against that manifest, the release REGISTRY (parsed by AST, no import) entry of the
    arm == (module, factory) (bi: the release mix21_env.py, factory 'BiArm'), the module file sha, and env_meta.code_sha256 wherever it records the
    module. No hard-coded arm table; a v3 hand-over is refused.
  * ONE base for all 7 arms, the one training uses: the release mix21_env.py is installed as sys.modules['mix21_env'] and its build_env() builds
    E (owners that `import mix21_env` get the same module). bi: make_arm('bi'); fm / fm1k / fmalign: make_arm(name) for the state round trip and
    arm_fm_v2.eval_forward(E['model']) as the forward (r4 used arm_fm_v2.build_E); pa0 / paback: the owner build_sampler (it uses mix21_env.build_env);
    joint (v2): the owner build_sampler with base = the build_env E and the 'empty' TextSwitch (its own default base is arm_fm_v2.build_E).
  * cross-path digest (window.assembly, refused on mismatch): loaded project modules {rel: sha} vs the release manifest / registry module /
    env_meta.code_sha256 (same path or name recorded with another sha -> refuse); ckpt LoRA == LoRA read back from the model; arm state_dict()
    after load == ckpt arm_state (tensor-exact) where the arm object is reachable; arm.digest() / sampler_spec() when exposed; prompt key + file sha.
No path literal: the project root is derived from this file's location."""
import os, sys, json, ast, hashlib, importlib.util, re

def _project_root(start):
    """the nearest ancestor holding srcfield/handoff and runs (a fixed '../../..' broke the release copy one level deeper: job 1748765)"""
    p = os.path.dirname(os.path.realpath(start))
    while True:
        if os.path.isdir(os.path.join(p, 'srcfield', 'handoff')) and os.path.isdir(os.path.join(p, 'runs')): return p
        q = os.path.dirname(p)
        if q == p: raise RuntimeError('project root not found above %s' % start)
        p = q


HERE = os.path.dirname(os.path.realpath(__file__)); DW = _project_root(__file__)
ARMS = ('bi', 'fm', 'fmalign', 'fm1k', 'pa0', 'paback', 'joint')
FM_ARMS = ('fm', 'fm1k', 'fmalign')
API_SELF = ('mix21_eval_api_r5', os.path.relpath(os.path.realpath(__file__), DW))
HEX64 = re.compile(r'^[0-9a-f]{64}$')
ARM_FM_V2 = 'srcfield/handoff/mix21_fm/arm_fm_v2.py'


class Refused(RuntimeError):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def _abs(rel): return rel if os.path.isabs(rel) else os.path.join(DW, rel)


def eval_seeds(key):
    import mix21_data as D
    return dict(mirror=D.u32('mix21/mirror_v1', key), perm=D.u32('mix21/train_v1', 'perm', 'eval', key), rounds=4)


def read_manifest(code_root):
    """{file name: sha256} of <code_root>/MANIFEST.sha256 (comment lines skipped)"""
    M = {}
    for l in open(os.path.join(_abs(code_root), 'MANIFEST.sha256')):
        l = l.strip()
        if not l or l.startswith('#'): continue
        h, n = l.split(None, 1); M[n.strip().lstrip('*')] = h
    return M


def read_registry(env_py):
    """the module-level REGISTRY dict literal of a mix21_env.py, by AST (no import)"""
    for node in ast.parse(open(env_py).read()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'REGISTRY' for t in node.targets):
            return {k: tuple(v) for k, v in ast.literal_eval(node.value).items()}
    raise Refused('no REGISTRY literal in %s' % env_py)


def code_key_ok(k):
    """an env_meta.code_sha256 key must be a project-relative path of a .py file (no bare module name, no absolute path, no '..')"""
    return isinstance(k, str) and k.endswith('.py') and '/' in k and not os.path.isabs(k) and '..' not in k.split('/')


def check_v4(H, em=None):
    """registry_entry / release of a hand-over v4 -> dict of verified facts; raises Refused on anything missing or different"""
    re_, rl = H.get('registry_entry'), H.get('release')
    if not isinstance(re_, dict) or not isinstance(rl, dict): raise Refused('hand-over v4 required: registry_entry and release (got %s)' % sorted(H))
    for k in ('arm', 'module', 'factory', 'module_sha256'):
        if not isinstance(re_.get(k), str) or not re_.get(k): raise Refused('registry_entry.%s missing' % k)
    for k in ('code_root', 'code_manifest_sha256'):
        if not isinstance(rl.get(k), str) or not rl.get(k): raise Refused('release.%s missing' % k)
    if not HEX64.match(re_['module_sha256']) or not HEX64.match(rl['code_manifest_sha256']): raise Refused('registry_entry / release sha is not 64 hex')
    if os.path.isabs(re_['module']) or os.path.isabs(rl['code_root']) or '..' in re_['module'].split('/') + rl['code_root'].split('/'): raise Refused('paths must be project-relative')
    mp = os.path.join(_abs(rl['code_root']), 'MANIFEST.sha256')
    if not os.path.isfile(mp) or sha(mp) != rl['code_manifest_sha256']: raise Refused('release MANIFEST.sha256 missing or sha differs')
    M = read_manifest(rl['code_root']); envp = os.path.join(_abs(rl['code_root']), 'mix21_env.py')
    if not os.path.isfile(envp) or M.get('mix21_env.py') != sha(envp): raise Refused('release mix21_env.py missing or not the manifest file')
    REG = read_registry(envp); arm = H['arm']
    if re_['arm'] != arm: raise Refused('registry_entry.arm %r != hand-over arm %r' % (re_['arm'], arm))
    if arm == 'bi':
        if (re_['module'], re_['factory']) != (os.path.join(rl['code_root'], 'mix21_env.py'), 'BiArm'): raise Refused('bi registry_entry must be <code_root>/mix21_env.py BiArm')
    elif REG.get(arm) != (re_['module'], re_['factory']): raise Refused('registry_entry %s differs from the release REGISTRY[%s] = %s' % ((re_['module'], re_['factory']), arm, REG.get(arm)))
    modp = _abs(re_['module'])
    if not os.path.isfile(modp) or sha(modp) != re_['module_sha256']: raise Refused('arm module missing or sha differs from registry_entry')
    cs = dict((em or {}).get('code_sha256') or {})
    badk = [k for k in cs if not code_key_ok(k) or not (isinstance(cs[k], str) and HEX64.match(cs[k]))]
    if badk: raise Refused('env_meta.code_sha256 key not a project-relative .py path or value not 64 hex (session 1 rule: refuse, report the key): %s' % sorted(map(str, badk)))
    clash = [k for k, v in cs.items() if k == re_['module'] and v != re_['module_sha256']]   # exact project-relative path only (session 1, 2026-12-21)
    if clash: raise Refused('env_meta.code_sha256 records the arm module with another sha: %s' % clash)
    # r5.1 release binding (session 1 agreed 2026-12-21): the hand-over release must be the TRAINING release. The trainer records its own
    # release copies of mix21_env.py / mix21_data.py in env_meta.code_sha256 (data_gate.COMMON_CODE under its CODE_REL); both must be listed
    # under this release's code_root with this release's manifest shas.
    unbound = [n for n in ('mix21_env.py', 'mix21_data.py') if cs.get('%s/%s' % (rl['code_root'].rstrip('/'), n)) != M.get(n) or not M.get(n)]
    if unbound: raise Refused('checkpoint was not trained from release %s: env_meta.code_sha256 lacks or differs for %s' % (rl['code_root'], unbound))
    return dict(registry_entry=dict(re_), release=dict(rl), manifest=M, registry=REG, env_py=envp)


def load_handoff(path):
    import torch
    H = json.load(open(path))
    if H.get('arm') not in ARMS: raise Refused('unknown arm %r' % H.get('arm'))
    if not isinstance(H.get('step'), int) or isinstance(H.get('step'), bool) or H['step'] != 2500: raise Refused('only step 2500 (a JSON integer) is evaluated')
    ck = _abs(H.get('ckpt') or H.get('ckpt_path') or '')
    if os.path.basename(ck) != 'ckpt_step2500.pt': raise Refused('not the final checkpoint file: %s' % ck)
    if not HEX64.match(str(H.get('ckpt_sha256', ''))) or sha(ck) != H['ckpt_sha256']: raise Refused('checkpoint sha differs')
    d = torch.load(ck, map_location='cpu', weights_only=False)
    if int(d.get('step', -1)) != 2500 or d.get('arm') != H['arm']: raise Refused('checkpoint content step / arm differs')
    idn = d.get('ident') or {}; em = idn.get('env_meta') or {}
    bad = [k for k in ('whitelist_sha256', 'gate_sha256', 'schedule_digest', 'stream_digest', 'arm_version', 'base_ckpt_sha256', 'parent_sha256') if H.get(k) != em.get(k)]
    if H.get('core_sha256') != idn.get('core_sha256'): bad.append('core_sha256')
    if em.get('arm') != H['arm'] or not d.get('lora'): bad.append('env_meta arm / lora')
    if d.get('arm_state') is None: bad.append('arm_state missing')
    if bad: raise Refused('HANDOFF fields differ from the checkpoint ident: %s' % bad)
    V4 = check_v4(H, em)
    return dict(H, path=ck, ckpt_path=ck, lora=d['lora'], arm_state=d.get('arm_state'), v4=V4,
                meta=dict(em, core_sha256=idn.get('core_sha256'), segment_parent_sha256=d.get('parent_sha256')))


def _load(rel, name=None):
    p = _abs(rel); d_ = os.path.dirname(p)
    if d_ not in sys.path: sys.path.insert(0, d_)
    nm = name or os.path.basename(p)[:-3]
    spec = importlib.util.spec_from_file_location(nm, p); mod = importlib.util.module_from_spec(spec); sys.modules[nm] = mod; spec.loader.exec_module(mod); return mod


def install_release_env(code_root):
    """the release mix21_env.py as sys.modules['mix21_env'] (its own directory first on sys.path, so its mix21_data / mix21_text are the release ones)"""
    envp = os.path.join(_abs(code_root), 'mix21_env.py'); have = sys.modules.get('mix21_env')
    if have is not None:
        if os.path.realpath(getattr(have, '__file__', '')) != os.path.realpath(envp): raise Refused('another mix21_env is already imported: %s' % getattr(have, '__file__', None))
        return have
    d_ = os.path.dirname(envp)
    if d_ in sys.path: sys.path.remove(d_)
    sys.path.insert(0, d_)
    for m in ('mix21_data', 'mix21_text'):
        if m in sys.modules and os.path.dirname(os.path.realpath(sys.modules[m].__file__)) != os.path.realpath(d_): raise Refused('%s already imported from elsewhere' % m)
    return _load(envp, 'mix21_env')


def _tensor_items(obj, prefix=''):
    """flatten nested dicts / lists of tensors into sorted (name, tensor) items; non-tensors as their repr (exactness of the round trip)"""
    import torch
    out = []
    if isinstance(obj, dict):
        for k in sorted(obj, key=str): out += _tensor_items(obj[k], '%s%s.' % (prefix, k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj): out += _tensor_items(v, '%s%d.' % (prefix, i))
    elif isinstance(obj, torch.Tensor): out.append((prefix.rstrip('.'), obj))
    else: out.append((prefix.rstrip('.'), repr(obj)))
    return out


def state_digest(obj):
    import torch
    h = hashlib.sha256()
    for n, t in _tensor_items(obj):
        h.update(n.encode() + b'|')
        if isinstance(t, torch.Tensor):
            a = t.detach().to('cpu').contiguous(); h.update(('%s|%s|' % (a.dtype, tuple(a.shape))).encode())   # header keeps the ORIGINAL shape
            # r5.1: a 0-dim tensor with element size > 1 cannot be viewed as bytes (real e2e bi arm_state branch.gate / branch.log_s, control job
            # 1750712: "self.dim() cannot be 0 to view Float as Byte"); its bytes are taken from a 1-element reshape (same bytes, shape stays in the header)
            h.update((a.reshape(1) if a.dim() == 0 else a).view(torch.uint8).numpy().tobytes() if a.numel() else b'')
        else: h.update(t.encode())
    return h.hexdigest()


def _states_equal(a, b, cast_live=False):
    """tensor-exact equality of two nested states. cast_live: a = a live module state that the owner cast (e.g. .float()) BEFORE loading b; then
    a is compared after casting it to b's dtype (exact when b's dtype is the cast target), and the dtype pairs are returned for the record"""
    import torch
    A, B = _tensor_items(a), _tensor_items(b); pairs = set()
    if [n for n, _ in A] != [n for n, _ in B]: return False, 'keys differ'
    for (n, x), (_, y) in zip(A, B):
        if isinstance(x, torch.Tensor) != isinstance(y, torch.Tensor): return False, 'type differs at %s' % n
        if isinstance(x, torch.Tensor):
            if cast_live:
                pairs.add('%s<-%s' % (x.dtype, y.dtype))
                if tuple(x.shape) != tuple(y.shape) or not torch.equal(x.detach().cpu().to(y.dtype), y.detach().cpu()): return False, 'tensor differs at %s' % n
                continue
            if x.dtype != y.dtype or tuple(x.shape) != tuple(y.shape) or not torch.equal(x.detach().cpu(), y.detach().cpu()): return False, 'tensor differs at %s' % n
        elif x != y: return False, 'value differs at %s' % n
    return True, (sorted(pairs) if cast_live else '')


def loaded_project_modules():
    """{project-relative path: sha256} of every module in sys.modules loaded from a .py file under the project. Only ABSOLUTE __file__ values of
    existing files count (torch.ops reports the relative '_ops.py', which realpath would resolve against the cwd: job 1748600)."""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if isinstance(f, str) and f.endswith('.py') and os.path.isabs(f) and os.path.isfile(f) and os.path.realpath(f).startswith(DW + os.sep):
            r = os.path.relpath(os.path.realpath(f), DW); out[r] = sha(os.path.realpath(f))
    return dict(sorted(out.items()))


def assembly_digest(H, E, arm=None, window=None):
    """cross-path digest of the assembled sampler; raises Refused on a mismatch with the hand-over / release / training record"""
    import torch
    V4 = H['v4']; M = V4['manifest']; cr = V4['release']['code_root']; cs = dict(H.get('meta', {}).get('code_sha256') or {})
    AFm = sys.modules.get('arm_fm_v2') or _load(ARM_FM_V2)               # imported BEFORE the module listing, so its sha is in the digest too
    mods = loaded_project_modules(); clash, unrec = [], []
    for r, h in mods.items():
        rec = []
        if os.path.dirname(r) == cr.rstrip('/') and os.path.basename(r) in M: rec.append(('release', M[os.path.basename(r)]))
        if r == V4['registry_entry']['module']: rec.append(('registry', V4['registry_entry']['module_sha256']))
        for k, v in cs.items():
            if k == r: rec.append(('env_meta:' + k, v))                    # exact path only; check_v4 already refused non-path keys
        if any(v != h for _, v in rec): clash.append(dict(module=r, loaded=h, recorded=rec))
        if not rec: unrec.append(r)
    if clash: raise Refused('loaded modules differ from the recorded shas: %s' % clash[:5])
    ck_lora = H['lora']; names = list(E['names']); live = AFm.lora_state(names, E['lora'])
    if sorted(ck_lora) != names or any(not torch.equal(live[k][s], ck_lora[k][s].detach().cpu()) for k in names for s in ('A', 'B')): raise Refused('model LoRA != checkpoint LoRA after loading')
    D = dict(api=dict(name=API_SELF[0], path=API_SELF[1], sha256=sha(os.path.abspath(__file__))), arm=H['arm'], ckpt_sha256=H['ckpt_sha256'],
             registry_entry=V4['registry_entry'], release=V4['release'], modules_loaded=mods, modules_unrecorded=unrec,
             lora_digest=AFm.tensor_digest([(k + s, ck_lora[k][s[1]]) for k in names for s in ('.A', '.B')]), lora_equal_model=True,
             arm_state_digest=state_digest(H['arm_state']), base='release mix21_env.build_env', base_sha256=sha(V4['env_py']))
    if arm is not None:
        ok, why = _states_equal(arm.state_dict(), H['arm_state'])
        if not ok: raise Refused('arm state_dict() after load != checkpoint arm_state: ' + why)
        D['arm_state_round_trip'] = True; D['arm_class'] = type(arm).__module__ + '.' + type(arm).__name__
        if callable(getattr(arm, 'digest', None)): D['arm_digest'] = arm.digest()
        if callable(getattr(arm, 'sampler_spec', None)):
            try: D['sampler_spec'] = json.loads(json.dumps(arm.sampler_spec(), default=str))
            except Exception as e: D['sampler_spec'] = 'unserializable: %s' % type(e).__name__
    elif window is not None and getattr(window, 'stream', None) is not None and isinstance(H['arm_state'], dict) and 'plan_stream' in H['arm_state']:
        if getattr(window, 'build_meta', None) is not None: raise Refused('joint window built its own base (build_meta set): not the training base')
        ok, why = _states_equal(window.stream.state_dict(), H['arm_state']['plan_stream'], cast_live=True)
        if not ok: raise Refused('joint plan stream after load != checkpoint arm_state.plan_stream: ' + str(why))
        D['arm_state_round_trip'] = dict(part='plan_stream', dtypes_live_from_ckpt=why); D['arm_class'] = type(window).__module__ + '.' + type(window).__name__
    else: raise Refused('cannot check the arm state round trip of this window (no arm object, no plan stream)')
    import mix21_data as MD
    cur = getattr(E.get('sw'), 'cur', None)                            # mix21_text.TextSwitch.set -> dict(key, N, S, vs, prm_sha)
    if not isinstance(cur, dict) or cur.get('key') != 'empty': raise Refused('the text set on the rig is not the empty prompt (TextSwitch.cur = %r)' % (cur,))
    D['prompt'] = dict(textswitch=json.loads(json.dumps(cur, default=str)), file=os.path.relpath(MD.EMPTY, DW), file_sha256=sha(MD.EMPTY))
    return D


class _Window:
    """bi / fm-type window (r4 _Window logic) on the release build_env E"""
    def __init__(self, E, kind, arm=None):
        import mix21_data as D, prefix_dis as PD
        self.E, self.kind, self.arm, self.D = E, kind, arm, D
        self.PD = PD; self.par, _ = PD.load_head(sha='94ec6e4d9c6a5096cddfa58c1cd01f039d632014a5417c047a50ec597a3938ad')
        p, t = D.empty_prompt(); E['sw'].set(p, t, key='empty')

    def window(self, frames17, prefix_rows, gen, key):
        import torch, numpy as np, bidit_run as BR, bidit as BD
        with torch.no_grad():
            E = self.E; model = E['model']; rig = model.rig; x0c = E['TS'].CFT.assert_state_input(prefix_rows, torch).float().to(E['dev'])
            if self.kind == 'bi':
                st = self.PD.state_of(np.ascontiguousarray(frames17), self.par); s = eval_seeds(key)
                xc = dict(id=key, prefix_rows=prefix_rows, state=dict(q=st['q'], kin_raw=st['kin_raw'], carrier_b0=st['carrier_b0'], ph_ref=st['ph_ref'], B=st['B']))
                R, ctx, _, _ = self.arm.cond_state(xc, s['mirror'], s['perm'], s['rounds'])
                Rf = lambda v, a, sv, sa: BD.bi_forward(model.R, v, a, sv, sa, R, self.arm.br, dict(ctx, mode='bi'), False)[0]
            else:
                Rf = self.fwd
            S = BR.Sampler(rig, x0c, gen); x = S.run(Rf); fr = rig.decode(x)
            return x.detach().cpu(), (fr if isinstance(fr, np.ndarray) else np.asarray(fr))


def build_sampler(handoff, dev=None, main_self=None, extra_mods=None):
    """main_self: the caller __main__ (project-relative; bidit_run.setup audits it); extra_mods: the caller's own project modules {name: rel}."""
    H = handoff
    if 'v4' not in H: raise Refused('build_sampler needs the dict returned by mix21_eval_api_r5.load_handoff')
    if not main_self or os.path.isabs(main_self): raise Refused('main_self must be the caller __main__ path relative to the project')
    V4 = check_v4(H, H.get('meta'))                                    # re-check right before any import (files may have changed since load_handoff)
    V = install_release_env(V4['release']['code_root'])
    extra = dict(extra_mods or {}); extra[API_SELF[0]] = API_SELF[1]; mods = dict(V.MODS, **extra); os.environ['MIX21_MAIN_SELF'] = main_self
    arm_name = H['arm']; rel = V4['registry_entry']['module']
    if arm_name == 'bi':
        E = V.build_env(dev=dev, extra_mods=extra) if dev is not None else V.build_env(extra_mods=extra); E['BR'].put_lora(E['names'], E['lora'], H['lora'])
        arm = V.make_arm('bi', E); arm.load_state_dict(H['arm_state']); arm.br.eval()
        w = _Window(E, 'bi', arm); w.assembly = assembly_digest(H, E, arm); w.assembly['eval_mode'] = 'release make_arm(bi) + PhysBranch forward'; return w
    if arm_name in FM_ARMS:
        E = V.build_env(dev=dev, extra_mods=extra) if dev is not None else V.build_env(extra_mods=extra); E['BR'].put_lora(E['names'], E['lora'], H['lora'])
        arm = V.make_arm(arm_name, E); arm.load_state_dict(H['arm_state'])
        AFm = sys.modules.get('arm_fm_v2') or _load(ARM_FM_V2)
        w = _Window(E, 'fm', arm); w.fwd = AFm.eval_forward(E['model']); w.assembly = assembly_digest(H, E, arm); w.assembly['eval_mode'] = 'release make_arm(%s) state + arm_fm_v2.eval_forward (no plugin)' % arm_name; return w
    # owner arms (pa0 / paback / joint): the arm's own eval entry on the release build_env base. A second make_arm() arm is NOT built on the same
    # model (PA's training Arm installs step-diagnostic hooks and Joint's window installs its plan stream: two installs would corrupt sampling).
    own = sys.modules.get(os.path.basename(rel)[:-3])
    if own is None or os.path.realpath(own.__file__) != os.path.realpath(_abs(rel)): own = _load(rel)
    import inspect
    params = inspect.signature(own.build_sampler).parameters
    if 'base' in params and 'sw' in params:                            # joint v2: inject the training base (build_env) + the 'empty' TextSwitch
        import mix21_data as MD
        E = V.build_env(dev=dev, extra_mods=extra) if dev is not None else V.build_env(extra_mods=extra)
        p, t = MD.empty_prompt(); E['sw'].set(p, t, key='empty')
        base = dict(rig=E['rig'], R3=E['model'].R, names=E['names'], lora=E['lora'])
        w = own.build_sampler(H, dev, base=base, sw=E['sw'], drop=True, main_self=main_self, extra_mods=mods)
        arm = None; mode = 'owner build_sampler(base=release build_env E, sw=empty, drop=True)'
    else:                                                              # pa0 / paback: owner build_sampler = the training class Arm on mix21_env.build_env
        w = own.build_sampler(H, dev, main_self=main_self, extra_mods=mods); E = getattr(w, 'E', None); arm = getattr(w, 'arm', None)
        if E is None or arm is None: raise Refused('owner window exposes no E / arm: cannot check the assembly')
        fac = getattr(own, V4['registry_entry']['factory'], None)
        if not callable(fac) or os.path.realpath(sys.modules[type(arm).__module__].__file__) != os.path.realpath(_abs(rel)):
            raise Refused('owner window arm class is not from the registry module')
        mode = 'owner build_sampler (training class %s on release build_env; evaluation without training hooks)' % type(arm).__name__
    if sys.modules.get('mix21_env') is not V: raise Refused('mix21_env was replaced during the owner build')
    w.assembly = assembly_digest(H, E, arm, window=w); w.assembly['eval_mode'] = mode; return w
