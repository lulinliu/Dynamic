#!/usr/bin/env python3
"""ddp_core_r5.py -- the mix21 8-GPU synchronous data-parallel training loop, revision 5 (session 11, 2026-12-21; user rule 16:49 PST).
Revision 5 of ddp_core_r4.py (r4 sha256 36f25573b526b0fc..., kept unchanged; its records r4 .. r4f untouched). Training semantics are r4's,
unchanged (None -> zeros, bucketed all-reduce / world, per clip_group clipping, AdamW, warm-up, checkpoints incl. the fixed keep step 1250,
exit codes, pins, bytecode rule, seeds). Changes in r5 (user 2026-12-21 16:49 PST: if WISA stays below 5,000 after the closed supplement
screen, all qualified WISA + 5,000 NV, 4 + 4 per step, 2,500 steps, repeats reported; no truncation of either domain):
  * the schedule is session 1's GlobalScheduleV3 (mix21_sched_v3.py next to the data module, or D.GlobalScheduleV3, or _SCHED for tests):
    per domain an independent ring of n_d ids, T = steps x world/2 draws, position p = half*step + rank%half, (epoch, pos) = divmod(p, n_d);
    the r4 rule '(steps x world) % len(ids) == 0, one global epoch count' is gone (r4 :665-669);
  * schedule_check_r5 (replaces the r4 equal-count verify, r4 :528-547, for run(); r4's schedule_check is kept for the old unit cases) over
    ALL (step, rank) draws: identity / domain halves / whitelist ids as r4; epoch == p // n_d and pos == p % n_d; one id per ring position and
    one position per id, identical in every cycle; inside a step no two draws of a domain share an id or an event / source / group key
    (D._conflict_keys), including steps that straddle a cycle boundary; per id exactly T // n_d + (pos < T % n_d) draws (NV 5,000 -> 2 each;
    WISA n -> floor / ceil(10,000 / n); fm1k 500 -> 20 each); n_d >= world/2 and n_d <= T (no id left untrained); 'epochs', if given, must
    equal the exact equal count of every domain (an assertion, not an input); the sampler's own stream_digest (if any) == the recomputation;
  * per (step, rank) at run time: the draw's sha256 must equal the one the schedule check computed (a nondeterministic sampler stops the run);
  * logs (r4 :698 / :759 / :826): the identity and schedule.json carry the per-domain plan (n, T, floor, ceil, n_ceil, cycles) and the stream
    sha (draws without id / epoch / pos: the six big arms and fm1k must agree on it); every per-rank row adds pos and the 4 seeds actually
    handed to the arm (fm_seed, mirror_seed, perm_seed, aux_seed) plus rounds next to step, rank, id, epoch, sig, txt_drop, draw_sha; every
    step record adds stream_sha; EXPOSURE_PLAN.json (write-once, before step 0): per id and per event draw counts, repeats, distributions;
    resume compares schedule digest, draws sha and stream sha (an incomplete last WISA cycle resumes exactly: draws depend on (step, rank) only);
  * run(..., subset_tag=None): passed to the sampler ('full' / 'fm1k' order seeds) and part of the run identity.
ddp_exposure_audit_r5.py checks the ACTUAL logs against EXPOSURE_PLAN.json (counts per id / event, repeats, seeds, draw_sha, pairing).

ddp_core_r4.py -- the mix21 8-GPU synchronous data-parallel training loop, revision 4 (session 11, 2026-12-21; user authorisation 05:54 PST).
Revision 4 of ddp_core_r3.py (r3 sha256 3d420dfe1dcb888792d7a49d15f64316b78c6d151802cf1fd7c1503a2883f188, kept unchanged; CPU self-test 1741711
OK 108, 8-GPU check 1741853 OK). The training semantics are r3's, unchanged (None -> zeros, fixed-order bucketed all-reduce / world, per
clip_group clipping, AdamW steps every trainable on every rank, warm-up rule, checkpoints, exit codes). Changes in r4:
  * pins (TOCTOU, sessions 1 / 8): run(..., pins={path: sha256}) -- session 1 passes its arm_<arm>_code.json content plus the core's own
    path / sha. On every rank, agreed by all ranks, exit 7 on any problem: the core's bytes read at import (and, when loaded by the
    hash-then-exec loader ddp_pinload_r4.pinned_import, the sha of the bytes it executed) equal its pin; every loaded module whose file is a
    project .py (realpath under the project, not site-packages) is pinned, the sha256 of its current bytes equals the pin and its
    __spec__.origin is that file. Swept at start, after build_env + make_arm + param_groups, at every audit, at every save and at the end,
    so lazy imports are covered. A pinned module never imported is not an error. Training needs pins (allow_unpinned only for tests).
    The pin set is part of the checkpoint identity (a code change between segments refuses the resume).
  * bytecode: with pins, sys.flags.dont_write_bytecode must be set and sys.pycache_prefix must point at an existing directory holding no
    .pyc (run with -B and PYTHONPYCACHEPREFIX=<fresh per-job dir>), so every module is compiled from the verified source.
  * seeds: init / rank seeds keep r3's derivation (SEED_TAG 'mix21_ddp_core_r3'), so env / arm construction and the per-rank RNG streams
    are identical to r3 runs (VERSION still names the checkpoint format).
  * matched logs (session 9): every per-rank row carries draw_sha (sha256 of the full draw dict); every step record carries draws_sha
    (rank-ordered) and txt_drop_count. ddp_log_match_r4.py compares two runs (pa0 / paback) on these.
Revision 3 of ddp_core_r2.py (r2 sha256 7a5aab8d..., kept unchanged; its CPU self-test 1741598 passed 105 of 107 checks). Changes in r3:
  * agree() keeps the head AND the tail of each rank's reason (it kept the last 1500 characters, which cut away 'resume from ... refused,
    identity differs' when the identity diff was long; the refusal itself and its exit code 7 were right);
  * the storage need of a save is estimated as 5 x the trainable bytes (trainables + lora copy + optimizer moments + arm state), not 3.6 x.
Revision 2 of ddp_core.py (v1, sha256 9dd5c586..., kept unchanged; its CPU self-test 1741461 passed 102 of 105 checks). Changes in r2:
  * build_env gets extra_mods={<this module's name>: <its path>}: bidit_run.setup's import audit refuses unlisted project modules.
  * Check mode no longer writes the warm-up lr into the real optimizer. The lr field changed its digest, a false 'state changed'.
  * The exit record keeps the head AND the tail of a long reason; the head ('identity differs ...') had been cut away.

Interface: runs/mix21/DDP_INTERFACE.md v1 §3 (session 1 <-> session 11), with the folders the user assigned to session 11
(srcfield/handoff/mix21_ddp_core/, runs/mix21/ddp_core/). Binding texts: TRAIN_CONTRACT v1 §2 / §5, ADD1 §B / §C, ADD2 §B.
Imported by session 1's wrapper srcfield/handoff/mix21/mix21_ddp.py (torchrun --nproc_per_node 8, one node):

    ddp_core = ddp_pinload_r4.pinned_import('ddp_core_r4', <path>, <sha256>)       # or: import ddp_core_r4 as ddp_core
    rc = ddp_core.run(arm, out_dir, whitelist, whitelist_sha, gate, gate_sha, seed=0, steps=2500, keep=(0, 1250, 2500),
                      time_budget_s=None, audit_every=50, subset=None, mode='train', seg_every=0, epochs=None, pins={path: sha256})

What the loop does (every rank holds one whole copy of H3 + the arm; one sample per rank per step; no accumulation):
  * No DistributedDataParallel and no broadcast of the frozen H3. Each rank builds the env and the arm itself (V.build_env /
    V.make_arm) after the same seed. The trainables are then proven equal across ranks, or the run is refused (exit 7): names, shapes,
    dtypes, lr, clip group, sha256 of the values, plus V.ckpt_meta.
  * Every requires_grad leaf tensor reachable from the env, the arm and its state_dict must be in arm.param_groups(), each one exactly
    once and float32; otherwise refused.
  * Per step s:
      d = S.draw(s, rank) -> x = D.load_sample(W, d) -> out = V.sample_step(E, arm, x) -> out['loss'].backward()
      -> status all-reduce: if any rank raised or produced a non-finite loss, EVERY rank stops (exit 5); nothing is skipped.
      -> every trainable's gradient (None counts as zeros) is summed over the ranks in fixed-order float32 buckets and divided by the world
         size -> per-step gradient fingerprint compared across ranks -> clip at 1.0 per distinct clip_group (torch clip_grad_norm_)
      -> lr = base_lr * min(1, (s + 1) / 50) -> AdamW(betas 0.9 / 0.999, eps 1e-8, weight decay 0) step.
    The update needs a data gate verified by V.verify_gate in this process; mode 'check' runs the same path without updates.
  * Audits: every audit_every steps and at every save, sha256 of all trainables and of the optimizer state on every rank,
    all-gathered, must be equal (exit 7).
  * Checkpoints, never overwritten:
      ckpt_step%04d.pt   at the keep steps and at the final step;
      seg_step%04d.pt    at the time budget or on SIGTERM / SIGUSR1 (exit 3), and every seg_every steps if > 0.
    Write order: tmp + fsync -> sha256 sidecar (hard link) -> hard link of the .pt (refuses an existing name) -> remove tmp.
    A checkpoint is complete only with a matching sidecar. Resume takes the newest complete checkpoint: identity checked field by field
    (exit 7 on any difference), per-rank RNG restored, digests re-checked against the ones it recorded.
  * One run per out_dir: RUN.lock carries the Slurm job id. A finished run (DONE.json) returns 0 without loading anything.
Exit codes:
  0  done (or already done)
  3  time budget / SIGTERM; a segment was saved
  5  a rank failed a step (exception / non-finite); every rank stops
  7  refused: identity, gate, coverage, cross-rank mismatch, audit, lock, existing file, schedule invariant
  8  check mode found a changed state
  9  storage
torchrun turns any non-zero worker exit into its own exit code 1. The authoritative code is rank 0's out_dir/EXIT_<job>.json and the
'DDP_EXIT' line.
Self-tests: ddp_core_selftest_r4.py (CPU, gloo, worlds 2 / 4 / 8, toy env / arm / data; all r3 cases kept plus pins, seeds, C1 null
parameter, mixed dropout, segmented resume at 8 ranks, matched logs)."""
import os, sys, re, json, time, math, types, random, signal, socket, hashlib, datetime, subprocess, traceback
import numpy as np, torch
import torch.distributed as dist

VERSION = 'mix21_ddp_core_r5'
SEED_TAG = 'mix21_ddp_core_r3'                 # r4 keeps r3's init / rank seeds (identical construction and RNG streams)
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
DW_REAL = os.path.realpath(DW)
MIX = DW + '/srcfield/handoff/mix21'
SELF = os.path.abspath(__file__)
with open(SELF, 'rb') as _f: CORE_SHA_AT_IMPORT = hashlib.sha256(_f.read()).hexdigest()   # the bytes as they were when this module was imported
PINNED_STAMP = globals().get('__pinned_sha__')  # set by ddp_pinload_r4.pinned_import: sha256 of the bytes actually executed
OK, BUDGET, RANKFAIL, REFUSED, CHECKFAIL, STORAGE = 0, 3, 5, 7, 8, 9
WARMUP, BETAS, EPS, WD, MAXNORM = 50, (0.9, 0.999), 1e-8, 0.0, 1.0
DOMAINS = ('nv', 'wisa')                       # TRAIN_CONTRACT v1 §2: ranks 0 .. world/2-1 take NV, the others WISA
BUCKET_ELEMS = 64 * 2 ** 20                    # float32 elements per all-reduce bucket (256 MiB)
CK_RE = re.compile(r'^(ckpt|seg)_step(\d{4,})\.pt$')
GIB = float(2 ** 30)


class Stop(Exception):
    def __init__(self, code, why):
        super().__init__(why); self.code = int(code); self.why = str(why)


# ------------------------------------------------------------------ small helpers
def now_iso(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def clip_text(s, n):
    """head AND tail of a long reason (the head names what was refused, the tail where)"""
    s = str(s)
    return s if len(s) <= n else s[:n // 2] + ' ... [%d chars cut] ... ' % (len(s) - n) + s[-(n // 2):]


def lr_mult(step): return min(1.0, (int(step) + 1) / float(WARMUP))


def u64(*parts): return int.from_bytes(hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).digest()[:8], 'little')


def init_seed(seed): return u64(SEED_TAG, 'init', seed)          # identical on every rank: env / arm construction (= r3)


def rank_seed(seed, rank): return u64(SEED_TAG, 'rank', seed, rank)   # per rank: the training stream of the global RNGs (= r3)


def seed_all(s):
    random.seed(s); np.random.seed(s % 2 ** 32); torch.manual_seed(s)   # torch.manual_seed also seeds every CUDA device


def rng_get(dev):
    d = dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state())
    if dev.type == 'cuda': d['cuda'] = torch.cuda.get_rng_state(dev)
    return d


def rng_set(d, dev):
    random.setstate(d['py']); np.random.set_state(d['np']); torch.set_rng_state(d['torch'])
    if dev.type == 'cuda': torch.cuda.set_rng_state(d['cuda'], dev)


def sha256_file(p, bs=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(bs), b''): h.update(b)
    return h.hexdigest()


def sha256_obj(o): return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def t_bytes(t):
    a = t.detach()
    if a.device.type != 'cpu': a = a.cpu()
    return a.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def digest_state(obj):
    """sha256 of a nested dict / list of tensors, arrays and plain values (arm state, optimizer state, named trainables)"""
    h = hashlib.sha256()
    def rec(o, path):
        if isinstance(o, torch.Tensor):
            h.update(('T%s|%s|%s|' % (path, tuple(o.shape), o.dtype)).encode()); h.update(t_bytes(o))
        elif isinstance(o, np.ndarray):
            h.update(('A%s|%s|%s|' % (path, o.shape, o.dtype)).encode()); h.update(np.ascontiguousarray(o).tobytes())
        elif isinstance(o, dict):
            for k in sorted(o, key=lambda k: str(k)): rec(o[k], path + '/' + str(k))
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o): rec(v, '%s[%d]' % (path, i))
        else: h.update(('V%s|%r|' % (path, o)).encode())
    rec(obj, ''); return h.hexdigest()


def js(o):
    """JSON-safe copy of a log payload"""
    if isinstance(o, dict): return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [js(v) for v in o]
    if isinstance(o, torch.Tensor): return js(o.detach().cpu().tolist()) if o.numel() != 1 else float(o.detach().cpu().reshape(-1)[0])
    if isinstance(o, (np.generic,)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if o is None or isinstance(o, (str, int, float, bool)): return o
    return repr(o)


def fsync_dir(d):
    try:
        fd = os.open(d, os.O_RDONLY); os.fsync(fd); os.close(fd)
    except OSError: pass


def write_once(path, data):
    """bytes -> path atomically; refuses an existing name (tmp + fsync + hard link)"""
    if os.path.lexists(path): raise Stop(REFUSED, 'refusing to overwrite %s' % path)
    tmp = '%s.tmp.%d' % (path, os.getpid())
    with open(tmp, 'xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    try: os.link(tmp, path)
    except FileExistsError: os.unlink(tmp); raise Stop(REFUSED, 'refusing to overwrite %s' % path)
    os.unlink(tmp); fsync_dir(os.path.dirname(path))


def replace_json(path, obj):
    """status files only (LAST.json, progress.json): atomic replace is allowed there"""
    tmp = '%s.tmp.%d' % (path, os.getpid())
    with open(tmp, 'w') as f: json.dump(js(obj), f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def append_line(path, obj, sync=False):
    with open(path, 'a') as f:
        f.write(json.dumps(js(obj)) + '\n'); f.flush()
        if sync: os.fsync(f.fileno())


# ------------------------------------------------------------------ pins (r4): the code that runs is the code that was pinned
def rel(rp):
    """project-relative path for records (absolute outside the project)"""
    return os.path.relpath(rp, DW_REAL) if rp.startswith(DW_REAL + os.sep) else rp


def norm_pins(pins):
    """{path (project-relative or absolute): sha256} -> {realpath: sha256}; refuses malformed or conflicting pins"""
    if pins is None: return None
    if not isinstance(pins, dict) or not pins: raise Stop(REFUSED, 'pins must be a non-empty {path: sha256} dict')
    out = {}
    for p, h in pins.items():
        h = str(h).strip().lower()
        if not re.fullmatch(r'[0-9a-f]{64}', h): raise Stop(REFUSED, 'pin of %s is not a sha256: %r' % (p, h))
        rp = os.path.realpath(p if os.path.isabs(str(p)) else os.path.join(DW, str(p)))
        if rp in out and out[rp] != h: raise Stop(REFUSED, 'two different pins for %s' % rel(rp))
        out[rp] = h
    return out


def bytecode_check():
    """with pins: no .pyc may be read or written (-B plus an empty PYTHONPYCACHEPREFIX), so every module is compiled from its verified source"""
    if not sys.flags.dont_write_bytecode: raise Stop(REFUSED, 'bytecode: run with -B / PYTHONDONTWRITEBYTECODE=1 (pinned runs compile every module from its verified source)')
    pre = getattr(sys, 'pycache_prefix', None)
    if not pre: raise Stop(REFUSED, 'bytecode: sys.pycache_prefix is not set; point PYTHONPYCACHEPREFIX at a fresh empty per-job directory')
    pr = os.path.realpath(pre)
    if not os.path.isdir(pr): raise Stop(REFUSED, 'bytecode: pycache prefix %s is not a directory' % pre)
    pyc = []
    for d, _, fs in os.walk(pr):
        pyc += [os.path.join(d, f) for f in fs if f.endswith('.pyc')]
        if len(pyc) >= 3: break
    if pyc: raise Stop(REFUSED, 'bytecode: pycache prefix %s holds .pyc files (e.g. %s); it must stay empty' % (pre, [rel(x) for x in pyc[:3]]))
    return pr


def _site_dirs():
    s = set()
    for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        if p: s.add(os.path.realpath(p))
    return s


def project_modules():
    """[(name, realpath of the file, realpath of __spec__.origin or None, loader stamp)] of loaded modules whose file is a project .py
    (under the project, not in site-packages / dist-packages / the interpreter's prefix)"""
    out, sites = [], _site_dirs()
    for name, m in list(sys.modules.items()):
        if m is None: continue
        f = getattr(m, '__file__', None); spec = getattr(m, '__spec__', None); org = getattr(spec, 'origin', None) if spec is not None else None
        cand = f if isinstance(f, str) else (org if isinstance(org, str) else None)
        if not cand or not cand.endswith('.py'): continue
        if not os.path.isabs(cand): continue                                    # pseudo-modules (e.g. torch.classes / torch.ops: __file__ '_classes.py') are not files
        rp = os.path.realpath(cand)
        if not os.path.isfile(rp): continue
        if not rp.startswith(DW_REAL + os.sep) or '/site-packages/' in rp or '/dist-packages/' in rp or any(rp.startswith(sd + os.sep) for sd in sites): continue
        orp = os.path.realpath(org) if isinstance(org, str) and org not in ('built-in', 'frozen') else None
        out.append((str(name), rp, orp, getattr(m, '__pinned_sha__', None)))
    return sorted(out)


def pin_sweep(pins, label):
    """LOCAL (no collectives; run inside phase): the core and every loaded project module against the pins; returns a JSON-able report"""
    bytecode_check(); mods = project_modules(); bad, seen = [], {}
    me = os.path.realpath(SELF)
    if me not in pins: bad.append('the core %s is not pinned' % rel(me))
    else:
        if CORE_SHA_AT_IMPORT != pins[me]: bad.append('the core read at import has sha256 %s, pin %s' % (CORE_SHA_AT_IMPORT, pins[me]))
        if PINNED_STAMP is not None and PINNED_STAMP != pins[me]: bad.append('the core bytes executed have sha256 %s, pin %s' % (PINNED_STAMP, pins[me]))
        if not any(rp == me for _, rp, _, _ in mods): bad.append('the core %s is not among the loaded modules' % rel(me))
    for name, rp, orp, stamp in mods:
        if rp not in pins: bad.append('%s (module %s): imported but not pinned' % (rel(rp), name)); continue
        if orp is not None and orp != rp: bad.append('%s (module %s): __spec__.origin is %s' % (rel(rp), name, rel(orp)))
        h = seen.get(rp)
        if h is None: h = seen[rp] = sha256_file(rp)
        if h != pins[rp]: bad.append('%s: sha256 of the current bytes %s, pin %s' % (rel(rp), h, pins[rp]))
        if stamp is not None and stamp != pins[rp]: bad.append('%s: bytes executed sha256 %s, pin %s' % (rel(rp), stamp, pins[rp]))
    if bad: raise Stop(REFUSED, 'pins (%s): %d problem(s): %s' % (label, len(bad), '; '.join(bad[:25])))
    return dict(label=label, n_pins=len(pins), n_project_modules=len(mods), loaded=sorted([rel(rp), h] for rp, h in seen.items()),
                core=[rel(me), CORE_SHA_AT_IMPORT], core_loader_stamp=PINNED_STAMP)


def draw_sha(d): return hashlib.sha256(json.dumps(js(d), sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ distributed context
class Ctx:
    pass


def dist_ctx(backend, world_expect, timeout_s):
    c = Ctx(); c.created = False
    if not dist.is_initialized():
        for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
            if k not in os.environ: raise Stop(REFUSED, 'torchrun environment missing %s' % k)
        lr_ = int(os.environ['LOCAL_RANK'])
        backend = backend or ('nccl' if torch.cuda.is_available() else 'gloo')
        if backend == 'nccl': torch.cuda.set_device(lr_)
        dist.init_process_group(backend, timeout=datetime.timedelta(seconds=float(timeout_s))); c.created = True
    c.rank, c.world = dist.get_rank(), dist.get_world_size(); c.backend = dist.get_backend()
    c.local_rank = int(os.environ.get('LOCAL_RANK', c.rank)); c.local_world = int(os.environ.get('LOCAL_WORLD_SIZE', c.world))
    c.dev = torch.device('cuda', c.local_rank) if c.backend == 'nccl' else torch.device('cpu'); c.cdev = c.dev
    if world_expect is not None and (c.world != int(world_expect) or c.local_world != c.world):
        raise Stop(REFUSED, 'world %d (local %d), expected %d ranks on ONE node' % (c.world, c.local_world, int(world_expect)))
    if c.dev.type == 'cuda' and torch.cuda.device_count() < c.local_world:
        raise Stop(REFUSED, '%d visible GPUs for %d local ranks' % (torch.cuda.device_count(), c.local_world))
    c.job = os.environ.get('SLURM_JOB_ID') or 'nojob'; c.host = socket.gethostname()
    return c


def gather(c, obj):
    out = [None] * c.world; dist.all_gather_object(out, obj); return out


def agree(c, ok, why='', code=RANKFAIL, label=''):
    """collective: every rank calls it; if any rank is not ok, every rank raises the same Stop"""
    t = torch.tensor([1 if ok else 0], dtype=torch.int64, device=c.cdev); dist.all_reduce(t, op=dist.ReduceOp.MIN)
    if int(t.item()) == 1: return
    bad = [(r, w) for r, w in enumerate(gather(c, None if ok else (int(code), str(why)))) if w is not None]
    raise Stop(bad[0][1][0], '%s: %s' % (label, '; '.join('rank %d: %s' % (r, clip_text(w[1], 3000)) for r, w in bad)))


def phase(c, label, fn, code=RANKFAIL):
    """run a LOCAL function (no collectives inside) on every rank, then agree; exceptions become a common Stop"""
    res, ok, why, cd = None, True, '', code
    try: res = fn()
    except Stop as e: ok, why, cd = False, e.why, e.code
    except Exception as e: ok, why = False, '%s: %s | %s' % (type(e).__name__, e, traceback.format_exc()[-2000:].replace('\n', ' / '))
    agree(c, ok, why, cd, label); return res


def same_everywhere(c, label, value):
    """value (JSON-able / comparable) must be equal on every rank; refuses otherwise"""
    allv = gather(c, value)
    bad = [r for r in range(c.world) if allv[r] != allv[0]]
    if bad: raise Stop(REFUSED, '%s differs across ranks: rank 0 %s vs rank %d %s' % (label, str(allv[0])[:400], bad[0], str(allv[bad[0]])[:400]))
    return allv[0]


# ------------------------------------------------------------------ trainables
SKIP = (str, bytes, bytearray, int, float, complex, bool, type(None), types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
        types.MethodType, types.BuiltinMethodType, type, np.ndarray, np.generic, torch.Generator, torch.device, torch.dtype, range, slice)


def reachable_trainables(roots):
    """{id: (path, tensor)} of every requires_grad leaf tensor reachable from roots [(name, obj)] through module parameters, dict values,
    list / tuple items and object attributes (deterministic order: sorted keys)"""
    found, seen = {}, set()
    def add(t, path):
        if t.requires_grad and t.is_leaf and id(t) not in found: found[id(t)] = (path, t)
    def visit(o, path, depth):
        if isinstance(o, torch.Tensor): add(o, path); return
        if isinstance(o, SKIP) or depth > 60 or id(o) in seen: return
        seen.add(id(o))
        if isinstance(o, torch.nn.Module):
            for n, p in o.named_parameters(remove_duplicate=True): add(p, path + '.' + n)
            for mn, m in o.named_modules(remove_duplicate=True):
                seen.add(id(m))
                for k, v in sorted(vars(m).items()):
                    if k not in ('_parameters', '_modules'): visit(v, '%s.%s%s' % (path, mn + '.' if mn else '', k), depth + 1)
            return
        if isinstance(o, dict): items = sorted(o.items(), key=lambda kv: str(kv[0]))
        elif isinstance(o, (list, tuple)): items = list(enumerate(o))
        elif isinstance(o, (set, frozenset)): items = list(enumerate(sorted(o, key=repr)))
        elif hasattr(o, '__dict__'): items = sorted(vars(o).items())
        else: return
        for k, v in items: visit(v, '%s.%s' % (path, k), depth + 1)
    for n, o in roots: visit(o, n, 0)
    return found


def check_groups(groups, dev):
    """arm.param_groups() -> validated list of dict(name, params, lr, clip_group)"""
    if not isinstance(groups, (list, tuple)) or not groups: raise Stop(REFUSED, 'param_groups() must return a non-empty list')
    out, ids, names = [], {}, set()
    for gi, g in enumerate(groups):
        for k in ('name', 'params', 'lr', 'clip_group'):
            if k not in g: raise Stop(REFUSED, 'param group %d lacks %r' % (gi, k))
        nm = str(g['name']); ps = list(g['params']); lr = float(g['lr']); cg = str(g['clip_group'])
        if nm in names: raise Stop(REFUSED, 'param group name %r twice' % nm)
        names.add(nm)
        if not ps: raise Stop(REFUSED, 'param group %r is empty' % nm)
        if not (math.isfinite(lr) and lr > 0): raise Stop(REFUSED, 'param group %r lr %r' % (nm, g['lr']))
        for j, p in enumerate(ps):
            where = '%s[%d]' % (nm, j)
            if not isinstance(p, torch.Tensor) or not p.requires_grad or not p.is_leaf: raise Stop(REFUSED, '%s is not a requires_grad leaf tensor' % where)
            if p.dtype != torch.float32: raise Stop(REFUSED, '%s is %s; trainables must be float32 (TRAIN_CONTRACT v1 §1)' % (where, p.dtype))
            if p.device != dev: raise Stop(REFUSED, '%s is on %s, the rank device is %s' % (where, p.device, dev))
            if id(p) in ids: raise Stop(REFUSED, '%s is also %s: a tensor may be in one group only' % (where, ids[id(p)]))
            ids[id(p)] = where
        out.append(dict(name=nm, params=ps, lr=lr, clip_group=cg))
    return out


def name_and_cover(groups, roots):
    """names of the group parameters (paths from the reachability walk) and the refusal of any trainable outside the groups"""
    found = reachable_trainables(roots); inside = {id(p) for g in groups for p in g['params']}
    stray = [path for i, (path, t) in found.items() if i not in inside]
    if stray: raise Stop(REFUSED, '%d requires_grad tensor(s) outside arm.param_groups(), e.g. %s' % (len(stray), stray[:5]))
    names = []
    for g in groups:
        for j, p in enumerate(g['params']): names.append(found[id(p)][0] if id(p) in found else '%s[%d]' % (g['name'], j))
    spec = []; k = 0
    for g in groups:
        spec.append(dict(name=g['name'], clip_group=g['clip_group'], lr=g['lr'],
                         params=[[names[k + j], list(p.shape), str(p.dtype)] for j, p in enumerate(g['params'])])); k += len(g['params'])
    return names, spec


def trainables_digest(names, params): return digest_state([[n, p] for n, p in zip(names, params)])


# ------------------------------------------------------------------ gradients
def sync_grads(c, params):
    """None -> zeros (TRAIN_CONTRACT v1 §5: a missing gradient counts as zero), then sum over ranks / world in fixed-order buckets"""
    miss = 0
    for p in params:
        if p.grad is None: p.grad = torch.zeros_like(p, memory_format=torch.contiguous_format); miss += 1
    i, n = 0, len(params)
    while i < n:
        j, size = i, 0
        while j < n and (j == i or size + params[j].numel() <= BUCKET_ELEMS): size += params[j].numel(); j += 1
        flat = torch.cat([params[k].grad.reshape(-1) for k in range(i, j)])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM); flat.div_(c.world)
        o = 0
        for k in range(i, j):
            m = params[k].numel(); params[k].grad.copy_(flat[o:o + m].view(params[k].grad.shape)); o += m
        del flat; i = j
    return miss


def grad_fingerprint(groups):
    """per group: float64 sum and sum of squares of the synced gradient (deterministic reductions); compared across ranks every step"""
    v = []
    for g in groups:
        s = q = None
        for p in g['params']:
            gd = p.grad.detach().double(); a, b = gd.sum(), (gd * gd).sum()
            s = a if s is None else s + a; q = b if q is None else q + b
        v += [float(s), float(q)]
    return v


def clip_groups(groups):
    by = {}
    for g in groups: by.setdefault(g['clip_group'], []).extend(g['params'])
    norms, coefs = {}, {}
    for cg, ps in by.items():
        tn = float(torch.nn.utils.clip_grad_norm_(ps, MAXNORM, norm_type=2.0, error_if_nonfinite=False, foreach=False))
        norms[cg] = tn; coefs[cg] = min(1.0, MAXNORM / (tn + 1e-6)) if math.isfinite(tn) else float('nan')
    return norms, coefs


# ------------------------------------------------------------------ checkpoints, lock, status files
def ck_name(kind, step): return '%s_step%04d.pt' % (kind, int(step))


def complete_checkpoints(out):
    """[(step, kind, name)] of checkpoints with a matching-name sidecar, newest last (ckpt before seg at an equal step)"""
    r = []
    for f in sorted(os.listdir(out)) if os.path.isdir(out) else []:
        m = CK_RE.match(f)
        if m and os.path.isfile(os.path.join(out, f + '.sha256')): r.append((int(m.group(2)), 0 if m.group(1) == 'seg' else 1, f))
    return [(s, 'ckpt' if k else 'seg', f) for s, k, f in sorted(r)]


def read_sidecar(path):
    t = open(path + '.sha256').read().split()
    if len(t) != 2 or t[1] != os.path.basename(path) or len(t[0]) != 64: raise Stop(REFUSED, 'malformed sidecar %s.sha256' % path)
    return t[0]


def save_checkpoint(path, obj):
    """atomic, never overwrites: tmp + fsync, sha256, sidecar (write_once), hard link of the .pt; returns (sha, bytes, seconds)"""
    t0 = time.time(); side = path + '.sha256'
    if os.path.lexists(path): raise Stop(REFUSED, 'refusing to overwrite %s' % path)
    if os.path.lexists(side): os.rename(side, '%s.orphan.%d' % (side, int(time.time())))    # sidecar of an unfinished earlier save
    tmp = '%s.tmp.%d' % (path, os.getpid())
    try:
        with open(tmp, 'xb') as f: torch.save(obj, f); f.flush(); os.fsync(f.fileno())
        sha = sha256_file(tmp); nb = os.path.getsize(tmp)
        write_once(side, ('%s  %s\n' % (sha, os.path.basename(path))).encode())
        try: os.link(tmp, path)
        except FileExistsError: raise Stop(REFUSED, 'refusing to overwrite %s' % path)
    finally:
        if os.path.lexists(tmp): os.unlink(tmp)
    fsync_dir(os.path.dirname(path)); return sha, nb, time.time() - t0


def job_alive(job, squeue):
    """True / False from squeue; None if it cannot be asked"""
    try: r = subprocess.run([squeue, '-h', '-j', str(job), '-o', '%T'], capture_output=True, text=True, timeout=60)
    except Exception: return None
    if r.returncode != 0: return False if 'Invalid job id' in (r.stderr + r.stdout) else None
    return bool(r.stdout.strip())


def lock_acquire(out, c, squeue):
    p = os.path.join(out, 'RUN.lock'); me = dict(job=c.job, host=c.host, pid=os.getpid(), t=now_iso(), version=VERSION)
    for _ in range(3):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664); os.write(fd, json.dumps(me).encode()); os.fsync(fd); os.close(fd)
            return me, 'new'
        except FileExistsError:
            try: other = json.load(open(p))
            except Exception: raise Stop(REFUSED, 'RUN.lock exists and cannot be read: look at %s' % p)
            if c.job != 'nojob' and str(other.get('job')) == c.job:                                  # the same Slurm job (requeue)
                replace_json(p, me); return me, 'requeue of job %s' % c.job
            if str(other.get('job')) == 'nojob': raise Stop(REFUSED, 'RUN.lock held by a run without a Slurm job id (%s): look at it' % other)
            alive = job_alive(other.get('job'), squeue)
            if alive is None: raise Stop(REFUSED, 'RUN.lock held by job %s, whose state cannot be read with %s' % (other.get('job'), squeue))
            if alive: raise Stop(REFUSED, 'RUN.lock held by the live job %s: a second run in %s is refused' % (other.get('job'), out))
            os.rename(p, '%s.stale.%s.%d' % (p, other.get('job'), int(time.time())))                  # keep the record; retry
    raise Stop(REFUSED, 'could not take RUN.lock in %s' % out)


def lock_release(out, me):
    p = os.path.join(out, 'RUN.lock')
    try:
        o = json.load(open(p))
        if o.get('job') == me['job'] and o.get('pid') == me['pid']: os.unlink(p)
    except Exception: pass


# ------------------------------------------------------------------ schedule pre-flight
def schedule_check(S, ids_ok, steps, world, epochs):
    """invariants of TRAIN_CONTRACT v1 §2 / ADD1 §C over ALL (step, rank) draws; returns (sha256 of the draws, counts)"""
    h = hashlib.sha256(); half = world // 2; cnt = {}; per_epoch = {}
    for s in range(steps):
        step_ids = set()
        for r in range(world):
            d = S.draw(s, r)
            if int(d['step']) != s or int(d['rank']) != r: raise Stop(REFUSED, 'draw(%d, %d) says step %s rank %s' % (s, r, d['step'], d['rank']))
            dom = d['domain']; i = d['id']; e = int(d['epoch'])
            if dom not in DOMAINS: raise Stop(REFUSED, 'draw(%d, %d) has domain %r: only %s may train' % (s, r, dom, DOMAINS))
            if dom != DOMAINS[0 if r < half else 1]: raise Stop(REFUSED, 'draw(%d, %d) is %s; ranks 0..%d take %s, the others %s' % (s, r, dom, half - 1, DOMAINS[0], DOMAINS[1]))
            if ids_ok.get(i) != dom: raise Stop(REFUSED, 'draw(%d, %d) id %r is not a %s id of the whitelist / subset' % (s, r, i, dom))
            if i in step_ids: raise Stop(REFUSED, 'id %r twice in step %d' % (i, s))
            step_ids.add(i); key = (e, i)
            if key in per_epoch: raise Stop(REFUSED, 'id %r twice in epoch %d (steps %d and %d)' % (i, e, per_epoch[key], s))
            per_epoch[key] = s; cnt[i] = cnt.get(i, 0) + 1
            h.update(json.dumps(js(d), sort_keys=True).encode())
    if epochs is not None:
        bad = [i for i in ids_ok if cnt.get(i, 0) != int(epochs)]
        if bad: raise Stop(REFUSED, '%d ids are not drawn exactly %d times (e.g. %s: %d)' % (len(bad), epochs, bad[0], cnt.get(bad[0], 0)))
    return h.hexdigest(), dict(n_ids=len(ids_ok), n_draws=steps * world, epochs=epochs)


def sched_class(D, _SCHED=None):
    """r5: the GlobalScheduleV3 class -- _SCHED (tests), else D.GlobalScheduleV3, else mix21_sched_v3.py next to the data module's file"""
    if _SCHED is not None: return _SCHED
    if getattr(D, 'GlobalScheduleV3', None) is not None: return D.GlobalScheduleV3
    f = getattr(D, '__file__', None)
    if not f: raise Stop(REFUSED, 'no GlobalScheduleV3: the data module has no file to locate mix21_sched_v3.py next to')
    d_ = os.path.dirname(os.path.abspath(f)); p = os.path.join(d_, 'mix21_sched_v3.py')
    if not os.path.isfile(p): raise Stop(REFUSED, 'no %s next to the data module' % p)
    if d_ not in sys.path: sys.path.insert(0, d_)
    import importlib
    m = importlib.import_module('mix21_sched_v3')
    if os.path.realpath(m.__file__) != os.path.realpath(p): raise Stop(REFUSED, 'mix21_sched_v3 is loaded from %s, expected %s' % (m.__file__, p))
    return m.GlobalScheduleV3


STREAM_DROP = ('id', 'epoch', 'pos')


def stream_part(d): return {k: v for k, v in d.items() if k not in STREAM_DROP}


def schedule_check_r5(S, ids_ok, items, steps, world, ck, epochs=None):
    """r5 invariants over ALL (step, rank) draws (see the module docstring); returns (draws sha256, plan)"""
    if ck is None: raise Stop(REFUSED, 'the data module has no _conflict_keys (event / source / group keys of a row)')
    half = world // 2; T = steps * half
    dom_ids = {d: sorted(i for i, dd in ids_ok.items() if dd == d) for d in DOMAINS}
    for d in DOMAINS:
        n = len(dom_ids[d])
        if n < half: raise Stop(REFUSED, 'domain %s has %d ids < %d per step' % (d, n, half))
        if n > T: raise Stop(REFUSED, 'domain %s has %d ids but only %d draws: some ids would never train' % (d, n, T))
    h = hashlib.sha256(); shas = []; stream = []; cnt = {}; pos_id = {}; id_pos = {}; seen = set()
    for s in range(steps):
        keys = {d: set() for d in DOMAINS}
        for r in range(world):
            d = S.draw(s, r)
            if int(d['step']) != s or int(d['rank']) != r: raise Stop(REFUSED, 'draw(%d, %d) says step %s rank %s' % (s, r, d['step'], d['rank']))
            dom = d['domain']; i = d['id']
            if dom not in DOMAINS: raise Stop(REFUSED, 'draw(%d, %d) has domain %r: only %s may train' % (s, r, dom, DOMAINS))
            if dom != DOMAINS[0 if r < half else 1]: raise Stop(REFUSED, 'draw(%d, %d) is %s; ranks 0..%d take %s, the others %s' % (s, r, dom, half - 1, DOMAINS[0], DOMAINS[1]))
            if ids_ok.get(i) != dom: raise Stop(REFUSED, 'draw(%d, %d) id %r is not a %s id of the whitelist / subset' % (s, r, i, dom))
            n = len(dom_ids[dom]); p = half * s + r % half; e_x, j_x = divmod(p, n)
            if (e_x, i) in seen: raise Stop(REFUSED, 'id %r twice in cycle %d (step %d rank %d)' % (i, e_x, s, r))
            seen.add((e_x, i))
            if 'pos' not in d or 'epoch' not in d: raise Stop(REFUSED, 'draw(%d, %d) lacks epoch / pos' % (s, r))
            if int(d['epoch']) != e_x or int(d['pos']) != j_x: raise Stop(REFUSED, 'draw(%d, %d): epoch %s pos %s != cycle %d position %d of %s position %d (n %d)' % (s, r, d['epoch'], d['pos'], e_x, j_x, dom, p, n))
            if pos_id.setdefault((dom, j_x), i) != i: raise Stop(REFUSED, '%s ring position %d holds %r in cycle %d but %r before: the cycles differ' % (dom, j_x, i, e_x, pos_id[(dom, j_x)]))
            if id_pos.setdefault(i, j_x) != j_x: raise Stop(REFUSED, 'id %r sits at ring positions %d and %d' % (i, id_pos[i], j_x))
            k = set(ck(items[i])) | {('id', i)}
            if k & keys[dom]: raise Stop(REFUSED, 'step %d: two %s draws share %s (an id / event / source / group in one step)' % (s, dom, sorted(map(str, k & keys[dom]))[:3]))
            keys[dom] |= k; cnt[i] = cnt.get(i, 0) + 1
            h.update(json.dumps(js(d), sort_keys=True).encode()); shas.append(draw_sha(d)); stream.append(stream_part(d))
    per, ev_all = {}, {}
    for d in DOMAINS:
        n = len(dom_ids[d]); lo, rem = divmod(T, n)
        if sorted(i for (dd, _), i in pos_id.items() if dd == d) != dom_ids[d]: raise Stop(REFUSED, 'domain %s: the ring positions do not hold every id exactly once' % d)
        bad = [(i, cnt.get(i, 0), lo + (id_pos[i] < rem)) for i in dom_ids[d] if cnt.get(i, 0) != lo + (id_pos[i] < rem)]
        if bad: raise Stop(REFUSED, 'domain %s: %d ids not drawn T // n + (pos < T %% n) times (e.g. %s)' % (d, len(bad), bad[0]))
        if epochs is not None and (rem or lo != int(epochs)): raise Stop(REFUSED, 'epochs %s given, but domain %s has %d draws over %d ids (not an exact equal count)' % (epochs, d, T, n))
        ev = {}
        for i in dom_ids[d]:
            r_ = items[i]; e_ = r_.get('event_id') or r_.get('source_id') or i; ev[e_] = ev.get(e_, 0) + cnt[i]
        dist_ = {}
        for i in dom_ids[d]: dist_[cnt[i]] = dist_.get(cnt[i], 0) + 1
        evd = {}
        for v in ev.values(): evd[v] = evd.get(v, 0) + 1
        per[d] = dict(n=n, T=T, floor=lo, ceil=lo + (1 if rem else 0), n_ceil=rem, cycles=-(-T // n), repeats_total=T - n,
                      count_distribution={str(k): v for k, v in sorted(dist_.items())}, events=len(ev),
                      event_count_distribution={str(k): v for k, v in sorted(evd.items())}, max_event_draws=max(ev.values()))
        ev_all[d] = ev
    stream_sha = hashlib.sha256(json.dumps(stream, sort_keys=True).encode()).hexdigest()
    sd = getattr(S, 'stream_digest', None)
    if sd is not None and sd != stream_sha: raise Stop(REFUSED, 'sampler stream_digest %s != recomputed %s' % (sd, stream_sha))
    eq = {per[d]['floor'] for d in DOMAINS} if all(per[d]['n_ceil'] == 0 for d in DOMAINS) else set()
    summary = dict(rule='r5 per-domain rings (user 2026-12-21 16:49 PST)', T=T, half=half, steps=steps, stream_sha=stream_sha,
                   domains={d: {k: per[d][k] for k in ('n', 'floor', 'ceil', 'n_ceil', 'cycles')} for d in DOMAINS},
                   equal_count=(eq.pop() if len(eq) == 1 else None))
    return h.hexdigest(), dict(summary=summary, per_domain=per, draw_shas=shas, counts={d: {i: cnt[i] for i in dom_ids[d]} for d in DOMAINS},
                               positions={d: {i: id_pos[i] for i in dom_ids[d]} for d in DOMAINS}, events=ev_all)


# ------------------------------------------------------------------ the loop
def run(arm_name, out_dir, whitelist, whitelist_sha, gate, gate_sha, seed=0, steps=2500, keep=(0, 1250, 2500), time_budget_s=None,
        audit_every=50, subset=None, *, mode='train', seg_every=0, epochs=None, check_steps=4, backend=None, world_expect=8,
        comm_timeout_s=3600, readback=True, extra_mods=None, _D=None, _V=None, _budget_stop_at=None, pins=None, allow_unpinned=False,
        subset_tag=None, _SCHED=None):
    """returns the exit code (identical on every rank); see the module docstring. r4: pins={path: sha256} (training needs them unless
    allow_unpinned, which is for tests only)"""
    t_start = time.time(); c = None; out = os.path.abspath(out_dir); lock_box = {}; code, why = OK, ''
    flags = dict(sig=0); old_h = {}
    def on_signal(signum, frame): flags['sig'] = int(signum)
    try:
        c = dist_ctx(backend, world_expect, comm_timeout_s)
        for s_ in (signal.SIGTERM, signal.SIGUSR1):
            try: old_h[s_] = signal.signal(s_, on_signal)
            except ValueError: pass
        code, why = _run(c, t_start, flags, arm_name, out, whitelist, whitelist_sha, gate, gate_sha, int(seed), int(steps), keep, time_budget_s,
                         int(audit_every), subset, mode, int(seg_every), epochs, int(check_steps), readback, _D, _V, _budget_stop_at, lock_box, extra_mods,
                         pins, bool(allow_unpinned), subset_tag=subset_tag, _SCHED=_SCHED)
    except Stop as e:
        code, why = e.code, e.why
    except Exception as e:
        code, why = RANKFAIL, 'unhandled %s: %s | %s' % (type(e).__name__, e, traceback.format_exc()[-3000:].replace('\n', ' / '))
    finally:
        for s_, h_ in old_h.items():
            try: signal.signal(s_, h_)
            except Exception: pass
    rank = c.rank if c is not None else int(os.environ.get('RANK', 0))
    if rank == 0:
        rec = dict(code=code, why=clip_text(why, 12000), job=os.environ.get('SLURM_JOB_ID'), host=socket.gethostname(), t=now_iso(),
                   sec=round(time.time() - t_start, 1), version=VERSION, mode=mode, arm=arm_name)
        try:
            os.makedirs(out, exist_ok=True); base = os.path.join(out, 'EXIT_%s' % (os.environ.get('SLURM_JOB_ID') or 'nojob')); p, k = base + '.json', 1
            while os.path.lexists(p): p = '%s.%d.json' % (base, k); k += 1
            write_once(p, json.dumps(rec, indent=1).encode()); replace_json(os.path.join(out, 'LAST_EXIT.json'), rec)
            if os.path.isfile(os.path.join(out, 'milestones.jsonl')): append_line(os.path.join(out, 'milestones.jsonl'), dict(event='exit', **rec), True)
        except Exception as e: print('DDP_EXIT_RECORD_FAILED %s' % e, flush=True)
        if lock_box.get('lock'): lock_release(out, lock_box['lock'])
        print('DDP_EXIT %d %s' % (code, clip_text(why, 4000).replace('\n', ' ')), flush=True)
    if c is not None and c.created:
        try: dist.destroy_process_group()
        except Exception: pass
    return code


def _run(c, t_start, flags, arm_name, out, whitelist, whitelist_sha, gate, gate_sha, seed, steps, keep, time_budget_s, audit_every, subset,
         mode, seg_every, epochs, check_steps, readback, D, V, budget_stop_at, lock_box, extra_mods, pins=None, allow_unpinned=False,
         subset_tag=None, _SCHED=None):
    R0 = c.rank == 0; dev = c.dev
    if mode not in ('train', 'check'): raise Stop(REFUSED, 'mode %r' % mode)
    # --- 0. pins (r4): before anything is built or written; every rank checks, all agree
    def pins_start():
        p_ = norm_pins(pins)
        if p_ is None:
            if mode == 'train' and not allow_unpinned: raise Stop(REFUSED, 'training needs pins={path: sha256} (the arm code pin of session 1 plus the core)')
            return None, None
        return p_, pin_sweep(p_, 'start')
    pins_n, pin_rep0 = phase(c, 'pins (start)', pins_start, REFUSED)
    def sweep(label):
        if pins_n is not None: return phase(c, 'pins (%s)' % label, lambda: pin_sweep(pins_n, label), REFUSED)
    if D is None or V is None:
        if MIX not in sys.path: sys.path.insert(0, MIX)
        import mix21_data as D_, mix21_env as V_
        D, V = D or D_, V or V_
    keep_set = sorted({int(k) for k in keep} | {0, steps})
    if steps < 1 or audit_every < 1 or seg_every < 0 or any(k < 0 or k > steps for k in keep_set): raise Stop(REFUSED, 'bad steps / keep / audit_every / seg_every')
    core_sha = sha256_file(SELF)
    if subset is not None and (isinstance(subset, (str, bytes)) or not all(isinstance(i, str) for i in subset)):
        raise Stop(REFUSED, 'subset must be a list of whitelist ids (GlobalSchedule tests membership with set(subset))')
    subset = None if subset is None else list(subset)
    subset_digest = None if subset is None else sha256_obj(subset)
    if subset_tag is not None and not isinstance(subset_tag, str): raise Stop(REFUSED, 'subset_tag must be a string')
    args_ident = dict(arm=arm_name, whitelist_sha=whitelist_sha, gate_sha=gate_sha, seed=seed, steps=steps, subset_digest=subset_digest, world=c.world,
                      subset_tag=subset_tag)
    mile = os.path.join(out, 'milestones.jsonl'); logp = os.path.join(out, 'log.jsonl')

    # --- 1. out_dir, idempotence, lock (rank 0 file work; every rank gets the same verdict)
    def fs_start():
        os.makedirs(out, exist_ok=True)
        if mode == 'check':
            if complete_checkpoints(out) or os.path.exists(os.path.join(out, 'DONE.json')): raise Stop(REFUSED, 'check mode needs an out_dir without training checkpoints')
            return None
        dp = os.path.join(out, 'DONE.json')
        if os.path.exists(dp):
            d = json.load(open(dp)); diff = {k: (d.get('args', {}).get(k), v) for k, v in args_ident.items() if d.get('args', {}).get(k) != v}
            if diff: raise Stop(REFUSED, 'DONE.json of %s belongs to another run: %s' % (out, diff))
            fp = os.path.join(out, d['final']); sha = read_sidecar(fp)
            if sha != d['final_sha256'] or not os.path.isfile(fp): raise Stop(REFUSED, 'DONE.json final checkpoint / sidecar disagree')
            return 'done'
        return None
    verdict = phase(c, 'out_dir', fs_start if R0 else (lambda: None), REFUSED)
    verdict = gather(c, verdict)[0]
    if verdict == 'done':
        if R0: print('DDP_ALREADY_DONE %s: nothing to do' % out, flush=True)
        return OK, 'already done'
    def take_lock():
        lk, how = lock_acquire(out, c, os.environ.get('DDP_CORE_SQUEUE', 'squeue')); lock_box['lock'] = lk
        append_line(mile, dict(event='start', t=now_iso(), job=c.job, host=c.host, mode=mode, arm=arm_name, world=c.world, lock=how, version=VERSION, core_sha=core_sha,
                               pins=None if pin_rep0 is None else dict(n_pins=pin_rep0['n_pins'], n_project_modules=pin_rep0['n_project_modules'], core=pin_rep0['core'],
                                                                         core_loader_stamp=pin_rep0['core_loader_stamp'])), True)
        return how
    phase(c, 'lock', take_lock if R0 else (lambda: None), REFUSED)

    # --- 2. data, gate, schedule
    W = phase(c, 'whitelist', lambda: D.Whitelist(whitelist, whitelist_sha), REFUSED)
    if W.sha != whitelist_sha: raise Stop(REFUSED, 'whitelist sha %s != %s' % (W.sha, whitelist_sha))
    gate_ok = False
    if mode == 'train':
        def vg():
            if not gate or not gate_sha: raise Stop(REFUSED, 'training needs a data-ready gate record (gate, gate_sha); none given')
            V.verify_gate(gate, gate_sha, W); return True
        gate_ok = bool(phase(c, 'data gate', vg, REFUSED))
    ids_all = {i: d for i, d in W.ids}
    if subset is None: ids_ok = ids_all
    else:
        sub = list(subset)
        if len(set(sub)) != len(sub): raise Stop(REFUSED, 'subset repeats ids')
        miss = [i for i in sub if i not in ids_all]
        if miss: raise Stop(REFUSED, '%d subset ids are not in the whitelist (e.g. %s)' % (len(miss), miss[:3]))
        ids_ok = {i: ids_all[i] for i in sub}
    SC = phase(c, 'schedule class', lambda: sched_class(D, _SCHED), REFUSED)                               # r5: per-domain rings (no global epoch)
    S = phase(c, 'schedule', lambda: SC(W, seed=seed, world=c.world, steps=steps, subset=subset, subset_tag=subset_tag), REFUSED)
    sched = phase(c, 'schedule check', lambda: schedule_check_r5(S, ids_ok, W.items, steps, c.world, getattr(D, '_conflict_keys', None), epochs), REFUSED)
    draws_sha = same_everywhere(c, 'schedule draws sha256', sched[0]); same_everywhere(c, 'S.digest', S.digest)
    plan = sched[1]; same_everywhere(c, 'schedule plan', plan['summary']); stream_sha = plan['summary']['stream_sha']; sched_shas = plan['draw_shas']
    if epochs is None: epochs = plan['summary']['equal_count']                                                # r4 field kept: the equal count, or None

    # --- 3. env, arm, trainables (each rank builds its own copy; nothing is broadcast)
    if hasattr(V, 'arm_ready'): phase(c, 'arm %s ready' % arm_name, lambda: V.arm_ready(arm_name), REFUSED)   # optional cheap pre-check, before H3 is loaded
    t_env = time.time()
    def build():
        seed_all(init_seed(seed)); kw = {}
        if _accepts(V.build_env, 'extra_mods'):   # bidit_run.setup's import audit refuses any project module not on its allow list: this file is one
            kw['extra_mods'] = dict(extra_mods or {}, **{__name__: os.path.relpath(os.path.realpath(SELF), os.path.realpath(DW))})   # the name sys.modules knows
        return V.build_env(dev, c.rank, c.world, **kw)
    E = phase(c, 'build_env', build)
    arm = phase(c, 'make_arm %s' % arm_name, lambda: V.make_arm(arm_name, E), REFUSED)                     # an arm that cannot be built: exit 7
    groups = phase(c, 'param_groups', lambda: check_groups(arm.param_groups(), dev), REFUSED)
    names, spec = phase(c, 'trainable coverage', lambda: name_and_cover(groups, [('E', E), ('arm', arm), ('arm_state', arm.state_dict(keep_vars=True) if _kv(arm) else arm.state_dict())]), REFUSED)
    pin_rep = sweep('setup')                                                                                 # r4: after build_env + make_arm + param_groups (lazy imports)
    if pin_rep is not None: same_everywhere(c, 'loaded project modules and their sha256', pin_rep['loaded'])
    def lora_state():   # session 1's eval hand-over reads 'lora' in bidit_run.lora_state layout {module: {A, B}} (E['names'], E['lora'])
        nm_, lo_ = E.get('names'), E.get('lora')
        if nm_ is None or lo_ is None: return None
        if len(lo_) != 2 * len(nm_): raise Stop(REFUSED, "E['lora'] has %d tensors for %d names" % (len(lo_), len(nm_)))
        return {k: dict(A=lo_[2 * i].detach().cpu().clone(), B=lo_[2 * i + 1].detach().cpu().clone()) for i, k in enumerate(nm_)}
    params = [p for g in groups for p in g['params']]
    same_everywhere(c, 'trainable names / shapes / dtypes / lr / clip groups', spec)
    env_meta = phase(c, 'ckpt_meta', lambda: js(V.ckpt_meta(E, arm, W, S, gate_sha)))
    same_everywhere(c, 'V.ckpt_meta', env_meta)
    same_everywhere(c, 'initial trainable values (sha256)', trainables_digest(names, params))     # built, not broadcast: must already be equal
    opt = torch.optim.AdamW([dict(params=g['params'], lr=g['lr'], base_lr=g['lr'], name=g['name'], clip_group=g['clip_group']) for g in groups],
                            lr=groups[0]['lr'], betas=BETAS, eps=EPS, weight_decay=WD, foreach=False, fused=False)
    ident = dict(format=VERSION, args=args_ident, epochs=epochs, keep=keep_set, schedule_digest=S.digest, draws_sha256=draws_sha,
                 schedule_plan=plan['summary'], stream_sha256=stream_sha,
                 groups=spec, hyper=dict(warmup=WARMUP, betas=list(BETAS), eps=EPS, wd=WD, maxnorm=MAXNORM, lr_rule='base*min(1,(s+1)/50)'),
                 env_meta=env_meta, core_sha256=core_sha,
                 code_pins=sorted([rel(p_), h_] for p_, h_ in pins_n.items()) if pins_n is not None else None)    # r4: a code change refuses the resume
    n_train = sum(p.numel() for p in params)
    if R0:
        print('DDP_SETUP world %d backend %s arm %s groups %s trainables %d (%.1f MiB) env %.0fs' % (c.world, c.backend, arm_name,
              [(g['name'], g['clip_group'], g['lr'], len(g['params'])) for g in groups], n_train, n_train * 4 / 2 ** 20, time.time() - t_env), flush=True)
        append_line(mile, dict(event='setup', t=now_iso(), sec=round(time.time() - t_start, 1), env_sec=round(time.time() - t_env, 1), trainables=n_train,
                               groups=[(g['name'], g['clip_group'], g['lr'], len(g['params'])) for g in groups], draws_sha256=draws_sha, schedule_digest=S.digest,
                               schedule_plan=plan['summary'], stream_sha256=stream_sha), True)
        append_line(mile, dict(event='pins', t=now_iso(), pinned=pins_n is not None, report=pin_rep), True)

    def digests():
        return dict(trainables=trainables_digest(names, params), optimizer=digest_state(opt.state_dict()))

    def audit(label):
        sweep(label)                                                                                         # r4: lazy imports / changed files
        dg = digests(); allv = gather(c, dg)
        if any(a != allv[0] for a in allv): raise Stop(REFUSED, 'audit %s: trainables / optimizer differ across ranks: %s' % (label, allv))
        return dg

    # --- 4. fresh start or resume
    step, parent, found = 0, None, None
    if mode == 'train':
        def find():
            ck = complete_checkpoints(out)
            if not ck: return None
            s_, kind, f = ck[-1]; p = os.path.join(out, f); sha = read_sidecar(p)
            got = sha256_file(p)
            if got != sha: raise Stop(REFUSED, '%s sha256 %s != its sidecar %s' % (f, got, sha))
            return [s_, kind, f, sha]
        found = gather(c, phase(c, 'find checkpoint', find if R0 else (lambda: None), REFUSED))[0]
        if found is not None:
            s_, kind, f, sha = found; p = os.path.join(out, f)
            ck = phase(c, 'load %s' % f, lambda: torch.load(p, map_location='cpu', weights_only=False), REFUSED)
            def check_ident():
                diff = sorted(k for k in set(ident) | set(ck.get('ident', {})) if ck.get('ident', {}).get(k) != ident.get(k))
                if diff: raise Stop(REFUSED, 'resume from %s refused, identity differs in %s: %s' % (f, diff, {k: (str(ck.get('ident', {}).get(k))[:300], str(ident.get(k))[:300]) for k in diff}))
                if int(ck['step']) != s_ or ck['world'] != c.world: raise Stop(REFUSED, '%s step / world inconsistent' % f)
                if [n for n, _ in ck['trainables']] != names: raise Stop(REFUSED, '%s trainable names differ' % f)
                if ck.get('arm') != arm_name: raise Stop(REFUSED, '%s is a checkpoint of arm %r' % (f, ck.get('arm')))
                arm.load_state_dict(ck['arm_state'])                               # the arm's own state (e.g. bi: PhysBranch) ...
                with torch.no_grad():                                              # ... then EVERY trainable by name (bi: render LoRA lives in E, not in arm.state_dict)
                    for p_, (n_, t_) in zip(params, ck['trainables']):
                        if tuple(t_.shape) != tuple(p_.shape) or t_.dtype != p_.dtype: raise Stop(REFUSED, '%s: %s shape / dtype differs' % (f, n_))
                        p_.copy_(t_)
                opt.load_state_dict(ck['opt']); rng_set(ck['rng'][c.rank], dev)
                return True
            phase(c, 'restore %s' % f, check_ident, REFUSED)
            dg = audit('after resume')
            if dg != ck['digests']: raise Stop(REFUSED, 'restored state digests %s != recorded %s' % (dg, ck['digests']))
            step, parent = s_, sha; del ck
            def resume_rec():
                append_line(logp, dict(event='resume', from_step=step, ckpt=f, sha256=sha, job=c.job, t=now_iso()), True)
                append_line(mile, dict(event='resume', from_step=step, ckpt=f, sha256=sha, t=now_iso()), True)
                print('DDP_RESUME step %d from %s (%s)' % (step, f, sha[:16]), flush=True)
            phase(c, 'resume record', resume_rec if R0 else (lambda: None), REFUSED)
        else:
            seed_all(rank_seed(seed, c.rank))
            if R0:
                def sched_rec():
                    write_once(os.path.join(out, 'schedule.json'), json.dumps(dict(schedule_digest=S.digest, draws_sha256=draws_sha, steps=steps, epochs=epochs,
                                                                                       world=c.world, seed=seed, subset_digest=subset_digest, t=now_iso(),
                                                                                       subset_tag=subset_tag, stream_sha256=stream_sha, plan=plan['summary'],
                                                                                       sampler='%s.%s' % (type(S).__module__, type(S).__name__),
                                                                                       sampler_file=os.path.relpath(os.path.realpath(sys.modules[type(S).__module__].__file__), os.path.realpath(DW))
                                                                                       if getattr(sys.modules.get(type(S).__module__), '__file__', None) else None), indent=1).encode())
                    write_once(os.path.join(out, 'EXPOSURE_PLAN.json'), json.dumps(dict(format='exposure_plan_r5', schedule_digest=S.digest, draws_sha256=draws_sha,
                                                                                            stream_sha256=stream_sha, summary=plan['summary'], per_domain=plan['per_domain'],
                                                                                            counts=plan['counts'], positions=plan['positions'], event_counts=plan['events'],
                                                                                            t=now_iso()), sort_keys=True).encode())
                    append_line(logp, dict(event='start', step=0, job=c.job, t=now_iso(), schedule_digest=S.digest, draws_sha256=draws_sha), True)
            phase(c, 'schedule record', sched_rec if R0 else (lambda: None), REFUSED)
    else:
        seed_all(rank_seed(seed, c.rank))
    def sched_same():
        sp_ = os.path.join(out, 'schedule.json')
        if not os.path.isfile(sp_): raise Stop(REFUSED, 'schedule.json missing in %s (written before step 0)' % out)
        sj = json.load(open(sp_))
        if sj.get('schedule_digest') != S.digest or sj.get('draws_sha256') != draws_sha or sj.get('stream_sha256') != stream_sha:
            raise Stop(REFUSED, 'schedule.json of %s differs from this schedule' % out)
    if mode == 'train': phase(c, 'schedule.json', sched_same if R0 else (lambda: None), REFUSED)
    dg0 = audit('start')

    tim = dict(est_save=None, steps=[])
    def save(kind, at):
        """collective: audit, gather RNG, rank 0 writes; returns sha"""
        dg = audit('save %s %d' % (kind, at)); rngs = gather(c, rng_get(dev)); nonlocal parent
        def write():
            need = 5 * sum(p.numel() * 4 for p in params) + (64 << 20)   # trainables + lora copy + 2 Adam moments + arm state
            ok, ev = V.storage_ok(need)
            if not ok: raise Stop(STORAGE, 'storage_ok(%d) false: %s' % (need, ev))
            name = ck_name(kind, at); p = os.path.join(out, name)
            obj = dict(format=VERSION, arm=arm_name, kind=kind, step=at, world=c.world, ident=ident, trainables=[(n_, p_.detach().cpu().clone()) for n_, p_ in zip(names, params)],
                       arm_state=arm.state_dict(), lora=lora_state(), opt=opt.state_dict(), rng=rngs, digests=dg,
                       next_draws=[js(S.draw(at, r)) for r in range(c.world)] if at < steps else None, parent_sha256=parent, job=c.job, host=c.host,
                       t=now_iso(), lr_next=[g['base_lr'] * lr_mult(at) for g in opt.param_groups] if at < steps else None)
            sha, nb, sec = save_checkpoint(p, obj)
            if readback:
                d2 = torch.load(p, map_location='cpu', weights_only=False)
                if (trainables_digest([n_ for n_, _ in d2['trainables']], [t_ for _, t_ in d2['trainables']]) != dg['trainables'] or
                        digest_state(d2['arm_state']) != digest_state(arm.state_dict()) or digest_state(d2['opt']) != dg['optimizer'] or
                        digest_state(d2['lora']) != digest_state(lora_state()) or d2['arm'] != arm_name or int(d2['step']) != at): raise Stop(REFUSED, 'read-back of %s differs' % name)
                del d2
            rec = dict(event='save', kind=kind, step=at, file=name, sha256=sha, bytes=nb, sec=round(sec, 1), parent_sha256=parent, digests=dg, job=c.job, t=now_iso())
            append_line(os.path.join(out, 'index.jsonl'), rec, True); append_line(mile, rec, True)
            replace_json(os.path.join(out, 'LAST.json'), rec)
            segs = [f for s_, k_, f in complete_checkpoints(out) if k_ == 'seg' and s_ < at]
            if segs:
                cl = os.path.join(out, 'cleanable_segments.tsv'); have = set(l.split('\t')[0] for l in open(cl)) if os.path.isfile(cl) else set()
                for f in segs:
                    if f not in have: append_line_raw(cl, '%s\t%s\tsuperseded by %s\n' % (f, now_iso(), name))
            print('DDP_SAVE %s step %d %s %.2f GiB %.1fs' % (kind, at, sha[:16], nb / GIB, sec), flush=True)
            return sha
        t0 = time.time(); sha = phase(c, 'save %s %d' % (kind, at), write if R0 else (lambda: None))
        sha = gather(c, sha)[0]; parent = sha; tim['est_save'] = max(tim['est_save'] or 0.0, time.time() - t0); return sha

    if mode == 'train' and found is None: save('ckpt', 0)

    # --- 5. steps
    last = steps if mode == 'train' else min(steps, check_steps)
    upd = mode == 'train'
    shadow = sh_opt = None
    if mode == 'check':   # no update of the real trainables; a detached SHADOW copy takes the AdamW step with the synced gradients, and its
        shadow, k = [], 0  # digest must be equal on every rank after every step (identical post-step parameters, proven without training)
        for g in groups: shadow.append([p.detach().clone().requires_grad_(True) for p in g['params']])
        sh_opt = torch.optim.AdamW([dict(params=sp, lr=g['lr'], base_lr=g['lr'], name=g['name']) for sp, g in zip(shadow, groups)], lr=groups[0]['lr'],
                                   betas=BETAS, eps=EPS, weight_decay=WD, foreach=False, fused=False)
        shadow = [p for sp in shadow for p in sp]
    if R0: print('DDP_LOOP %s steps %d..%d of %d (update %s, gate %s)' % (mode, step, last, steps, upd, gate_ok), flush=True)
    for s in range(step, last):
        t0 = time.time()
        if c.dev.type == 'cuda': torch.cuda.reset_peak_memory_stats(dev)
        opt.zero_grad(set_to_none=True); info = dict(rank=c.rank); loss_v = float('nan')
        try:
            d = S.draw(s, c.rank)
            if int(d['step']) != s or int(d['rank']) != c.rank: raise RuntimeError('draw identity')
            info.update(id=d['id'], domain=d['domain'], epoch=d.get('epoch'), sig=d.get('sig'), txt_drop=d.get('txt_drop'), draw_sha=draw_sha(d),
                        pos=d.get('pos'), fm_seed=d.get('fm_seed'), mirror_seed=d.get('mirror_seed'), perm_seed=d.get('perm_seed'), aux_seed=d.get('aux_seed'),
                        rounds=d.get('rounds'))                                                       # r5: the seeds actually handed to the arm
            if info['draw_sha'] != sched_shas[s * c.world + c.rank]: raise RuntimeError('draw(%d, %d) differs from the schedule check (nondeterministic sampler)' % (s, c.rank))
            x = D.load_sample(W, d); t1 = time.time()
            o = V.sample_step(E, arm, x); L = o['loss']
            if not isinstance(L, torch.Tensor) or L.numel() != 1: raise RuntimeError('sample_step loss is not a scalar tensor')
            if not L.requires_grad: raise RuntimeError('sample_step loss has no graph (nothing would train)')
            loss_v = float(L.detach())
            if not math.isfinite(loss_v): raise RuntimeError('non-finite loss %r' % loss_v)
            L.backward(); del L
            bad = [j for j, p in enumerate(params) if p.grad is not None and (p.grad.dtype != torch.float32 or p.grad.shape != p.shape)]
            if bad: raise RuntimeError('gradient dtype / shape differs from its parameter for %s' % [names[j] for j in bad[:3]])
            info.update(loss=loss_v, fm=o.get('fm'), extra=o.get('extra'), logs=o.get('logs'), tokens=o.get('tokens'), B=o.get('B'),
                        t_load=round(t1 - t0, 3), t_fb=round(time.time() - t1, 3)); del o, x
            ok, why = True, ''
        except Stop as e: ok, why = False, e.why
        except Exception as e: ok, why = False, 'step %d %s: %s | %s' % (s, type(e).__name__, e, traceback.format_exc()[-2000:].replace('\n', ' / '))
        agree(c, ok, why, RANKFAIL, 'step %d' % s)
        t2 = time.time(); miss = sync_grads(c, params); t3 = time.time()
        fp = grad_fingerprint(groups); fpa = gather(c, fp)
        if any(f != fpa[0] for f in fpa): raise Stop(REFUSED, 'step %d: synced gradients differ across ranks: %s' % (s, fpa))
        norms, coefs = clip_groups(groups)
        if not all(math.isfinite(v) for v in norms.values()): raise Stop(RANKFAIL, 'step %d: non-finite gradient norm %s' % (s, norms))
        lrs = {g['name']: g['base_lr'] * lr_mult(s) for g in opt.param_groups}
        if upd:                                                                  # check mode leaves the real optimizer untouched, lr field included
            for g in opt.param_groups: g['lr'] = lrs[g['name']]
            if not gate_ok: raise Stop(REFUSED, 'optimizer update without a verified data gate')
            opt.step()
        sh_dg = None
        if shadow is not None:
            for sp, p in zip(shadow, params): sp.grad = p.grad.detach().clone()
            for g in sh_opt.param_groups: g['lr'] = g['base_lr'] * lr_mult(s)
            sh_opt.step(); sh_opt.zero_grad(set_to_none=True)
            sh_dg = same_everywhere(c, 'step %d shadow parameters after the synced AdamW step' % s, trainables_digest(names, shadow))
        opt.zero_grad(set_to_none=True); t4 = time.time()
        info.update(n_missing=miss, peak_GiB=round(torch.cuda.max_memory_allocated(dev) / GIB, 2) if dev.type == 'cuda' else None)
        rows = gather(c, info); done = s + 1; wall = time.time() - t0; tim['steps'].append(wall)
        def write_log():
            toks = sum(int(r.get('tokens') or 0) for r in rows)
            rec = dict(step=s, update=upd, loss=sum(r['loss'] for r in rows) / c.world, grad_norm=norms, clip_coef=coefs, lr=lrs, shadow_digest=sh_dg,
                       gfp=hashlib.sha256(json.dumps(fp).encode()).hexdigest()[:16], sec=round(wall, 3), t_sync=round(t3 - t2, 3), t_opt=round(t4 - t3, 3),
                       samples_per_s=round(c.world / wall, 4), tokens_per_s=round(toks / wall, 1), peak_GiB=max([r['peak_GiB'] or 0 for r in rows]),
                       draws_sha=hashlib.sha256('|'.join(str(r.get('draw_sha')) for r in rows).encode()).hexdigest(),     # r4: matched logs (pa0 / paback)
                       txt_drop_count=sum(1 for r in rows if r.get('txt_drop') is True), ranks=rows, t=now_iso(),
                       stream_sha=hashlib.sha256(json.dumps([{k: r.get(k) for k in ('rank', 'sig', 'txt_drop', 'fm_seed', 'mirror_seed', 'perm_seed', 'aux_seed', 'rounds')}
                                                             for r in rows], sort_keys=True).encode()).hexdigest())
            append_line(logp if mode == 'train' else os.path.join(out, 'check_log.jsonl'), rec)
            if done % 10 == 0 or done == last:
                rec_s = tim['steps'][-50:]; mean = sum(rec_s) / len(rec_s)
                replace_json(os.path.join(out, 'progress.json' if mode == 'train' else 'check_progress.json'),
                             dict(step=done, steps=steps, mode=mode, s_per_step=round(mean, 3), samples_per_s=round(c.world / mean, 4),
                                  eta_s=round(mean * (last - done)), elapsed_s=round(time.time() - t_start), peak_GiB=rec['peak_GiB'], t=now_iso()))
            if mode == 'train' and (done in keep_set or done % max(1, steps // 10) == 0):
                append_line(mile, dict(event='milestone', step=done, t=now_iso(), elapsed_s=round(time.time() - t_start), loss=rec['loss']), True)
            print('DDP_STEP %d loss %.5f gn %s coef %s lr %.3g %.1fs miss %s' % (s, rec['loss'], {k: round(v, 4) for k, v in norms.items()},
                  {k: round(v, 4) for k, v in coefs.items()}, list(lrs.values())[0], wall, [r['n_missing'] for r in rows]), flush=True)
        phase(c, 'log step %d' % s, write_log if R0 else (lambda: None), REFUSED)
        if done % audit_every == 0: audit('step %d' % done)
        if mode != 'train': continue
        saved = False
        if done in keep_set: save('ckpt', done); saved = True
        elif seg_every and done % seg_every == 0: save('seg', done); saved = True
        if done < steps:
            mean = max(tim['steps'][-20:]); el = time.time() - t_start
            bud = int((budget_stop_at is not None and done >= budget_stop_at) or
                      (time_budget_s is not None and el + mean + 1.5 * (tim['est_save'] or 120.0) > float(time_budget_s)))
            t = torch.tensor([bud if R0 else 0, flags['sig']], dtype=torch.int64, device=c.cdev); dist.all_reduce(t, op=dist.ReduceOp.MAX)
            if int(t[0]) or int(t[1]):
                if not saved: save('seg', done)
                why = 'time budget' if int(t[0]) else 'signal %d' % int(t[1])
                phase(c, 'stop record', (lambda: append_line(mile, dict(event='stop', reason=why, step=done, t=now_iso()), True)) if R0 else (lambda: None), REFUSED)
                return BUDGET, '%s at step %d (segment saved)' % (why, done)
    if mode == 'check':
        dg = audit('check end')
        phase(c, 'check record', (lambda: write_once(os.path.join(out, 'check_%s.json' % c.job), json.dumps(dict(ok=dg == dg0, start=dg0, end=dg, steps=last,
              t=now_iso()), indent=1).encode())) if R0 else (lambda: None), REFUSED)
        return (OK, 'check: %d no-update steps, state unchanged' % last) if dg == dg0 else (CHECKFAIL, 'check: state changed without updates')
    sweep('end')
    def done_rec():
        fin = ck_name('ckpt', steps); sha = read_sidecar(os.path.join(out, fin)); ts = tim['steps']
        write_once(os.path.join(out, 'DONE.json'), json.dumps(dict(args=args_ident, final=fin, final_sha256=sha, steps=steps, job=c.job, t=now_iso(),
                   s_per_step_this_job=round(sum(ts) / len(ts), 3) if ts else None), indent=1).encode())
        append_line(mile, dict(event='done', step=steps, final=fin, sha256=sha, t=now_iso()), True)
    phase(c, 'DONE record', done_rec if R0 else (lambda: None), REFUSED)
    return OK, 'done: %d steps' % steps


def _accepts(fn, kw):
    try:
        import inspect
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError): return False


def _kv(arm):
    """does arm.state_dict accept keep_vars (nn.Module style)?"""
    return _accepts(arm.state_dict, 'keep_vars')


def append_line_raw(path, text):
    with open(path, 'a') as f: f.write(text); f.flush(); os.fsync(f.fileno())


# ------------------------------------------------------------------ status (cheap; for job scripts / resume guards)
def status(out):
    ck = complete_checkpoints(out); done = os.path.isfile(os.path.join(out, 'DONE.json'))
    ex = json.load(open(os.path.join(out, 'LAST_EXIT.json'))) if os.path.isfile(os.path.join(out, 'LAST_EXIT.json')) else None
    return dict(newest=ck[-1] if ck else None, n_complete=len(ck), done=done, last_exit=ex, lock=os.path.exists(os.path.join(out, 'RUN.lock')))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'status': print(json.dumps(status(sys.argv[2]), indent=1)); sys.exit(0)
    print(__doc__); sys.exit(2)
