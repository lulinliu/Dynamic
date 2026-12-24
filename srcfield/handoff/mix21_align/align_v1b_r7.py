#!/usr/bin/env python3
"""mix21_align/align_v1b_r7.py -- session 11 for the offline session 8 (r7, 2026-12-22; user assignment, session 1 approval): align_v1b_r6.py
(kept unchanged, frozen in FROZEN a87fb12e3c31) with the two defects of accept 1788479 / retry 1788767 fixed. Nothing else changed (TAG and
u32 picks, check, part build, index, ROWS, gpu smoke, READY keys and version mix21_align_ready_v1).
  1. registration gate. r6 required >= 95 % of 128 picked ids to have their best latent shift at 0 (+ order > transposed). fma_diag_r1 (job
     1789004) showed that premise is wrong: the teacher window tf(k)-4 -> tf(k) lies exactly between the centres of the latent differences k
     and k+1; on a paired in-chunk support (each lag against 0 on the same k, both differences inside a VAE chunk) lag +1 beats 0 for 50/64 NV
     and 47/56 passing WISA rows; r6's own support has 21/21/21/20/20 pairs with 5/6/0/5/5 chunk-crossing differences; a known -4 frame teacher
     shift was detected in only 9/64 NV rows. Identity was proven directly instead (fma_diag_r1 128/128, fma_ident_all_r1 1789052 7,236/7,236,
     session 9 timebase 1788962 24/24). r7 gates, none weaker than r6:
       identity  (every whitelist row, 100 %): L1 caption-batch keys clip_sha256 == whitelist (latent_encode verified it before decoding),
                 L2 candidates prefix_sha256 == whitelist, L3 latent shard newer than the clip, L4 encode record d0 <= 0.05 and d0 < d_shift1,
                 L5 the shard lists the id at the latent_ref row, L6 the ROWS.jsonl row is ok
       time index (the same 128 picked ids, 100 %): the clip decoded again (sha256 of 107 frames == the part record), an independent numpy
                 channel-10 teacher at frame offsets d in DELTAS: max |teacher(0) - stored| <= TI_TOL (one float16 ulp at the top of the lnE
                 range, 2^-8) and d = 0 the unique minimum of the mean difference
       layout    (the same ids, >= 95 % as in r6): order > transposed
     The r6 statistic (registration_r6, incl. its 95 % verdict) and the paired lag diagnostic are computed and recorded, never gates.
  2. write-once conflict. A FAIL acceptance is written to v1b7_<tag>/ACCEPT_FAIL_a<attempt>.json (write-once per attempt); ACCEPT.json only
     ever holds an OK record (r6's KEPT rule unchanged). v1b_job_r7.sbatch does not run attempt 2 after a deterministic acceptance failure
     (ACCEPT_FAIL_a1.json present): it writes the report directly.
  Namespace: records in <ALIGN_ROOT>/v1b7_<tag>/, READY at <ALIGN_ROOT>/READY_r7_<tag> (the frozen launcher's READY_<tag> and session 8's
  v1b_<tag>/ records are never touched); read by fmalign_ready_check_v2.verify. The final stage never ticks a launcher.
r6 text:
mix21_align/align_v1b_r6.py -- session 8 (r6, 2026-12-21): align_v1b_r3.py (kept unchanged) for user rule 2026-12-21 16:49 PST: if strict WISA
stays below 5,000 after the closed supplement screen, the formal whitelist is ALL qualified WISA (N < 5,000) + 5,000 NV. r3 refused that list
(MIN_PER_DOMAIN 5000 at check). r6 changes, nothing else (TAG / u32 picks, part build, registration, gpu smoke, recovery and READY version unchanged):
  * counts come only from the frozen identity: GATE.json status OK (+ every check), WHITELIST.jsonl sha256 == GATE's, FROZEN (production:
    runs/mix21/launch/FROZEN.json; tests: V1B_FROZEN when given) names this tag, gate sha and whitelist sha; the per-domain row counts of the
    whitelist must equal GATE.json evidence.count_nv.n / count_wisa.n exactly; NV must be exactly NEED_NV = 5000 (never relaxed together with
    WISA); WISA must be in [WISA_MIN, NEED_NV] (WISA_MIN 4: the gpu smoke and session 1's pick8 take 4 ids per domain); only domains nv / wisa.
    WISA < NEED_NV additionally needs the sealed supply close (session 1, 2026-12-21): FROZEN.supply_close = {path, sha256, wisa_strict_n}
    non-null, the close file's sha256 == supply_close.sha256 (production path runs/mix21/close/SUPPLY_CLOSE_v<N>.json), wisa_strict_n == the
    WISA rows, and GATE.json evidence.close names the same path and count; WISA == NEED_NV needs supply_close null and no evidence.close path.
    No count knob: MIN_PER_DOMAIN is refused everywhere; V1B_TEST_NEED_NV (synthetic tests only) is refused in production.
  * no reuse across versions: CHECK / ACCEPT records of another chain (no 'chain': 'v1b_r6') are refused; a finished part is kept only when it
    was built from this whitelist with this align_targets.py (self_sha256 and VERSION too, else rebuilt); INDEX / ROWS are write-once.
  * accept compares EVERY whitelist row with its teacher by clip id: index row and part record exist; domain and clip sha256 equal across
    whitelist / index / part record; clip path and prefix sha256 equal the whitelist; index row == part record (file, row, z / typ sha256); the
    row bytes re-hash (TargetStore.get); the teacher is finite; typ values in {0, 1, 2}; the effective mask (typ > 0, the tokens of the moving
    loss term and the monitors) gets its own digest and count. -> v1b_<tag>/ROWS.jsonl (one line per id, sorted), its sha256 in ACCEPT and
    READY; any bad row -> ACCEPT FAIL (no READY). 'finite' is computed (r3 wrote True).
  * READY (version mix21_align_ready_v1, the trainer's fmalign.resolve_binding ignores added fields) adds chain, n_per_domain {nv, wisa},
    need_nv, frozen_tag, supply_close_sha256 (null when WISA == NEED_NV) and rows_sha256; final re-verifies ROWS, the counts, FROZEN and the
    close file.
  * a refusal raised by align_targets inside check / accept / gpu / final / report (e.g. the index: missing / extra ids, an INDEX of other
    content) exits rc 8 like the stage's own refusals (r3: rc 9, "error"); the part stage already did this.
r3 text:
mix21_align/align_v1b_r3.py -- session 8 (r3, 2026-12-21): align_v1b_r2.py (unchanged) + RECOVERY of an attempt 2 (record reuse); nothing else.
r3 difference (found by r2's 1-GPU preflight 1745908: re-runs of accept and gpu after they had written their records were refused, "exists with
different content", because ACCEPT.json / GPU.json are write-once and carry per-run fields -- so after e.g. a crash of the gpu stage the retry's
accept, or after a failed final the retry's gpu, could never pass and READY was never written; v1b had the same defect):
  * accept: an existing ACCEPT.json with status OK whose content equals the recomputed one apart from the per-run fields (sec, job) is KEPT
    (S8_V1B_RECORD_KEPT); any other difference (or a FAIL record) is refused as before.
  * gpu: an existing GPU.json with status OK, bound, no_update, both spectrum samples, and the same READY.pending sha256, code root and code
    manifest is KEPT without recomputation (S8_V1B_GPU_KEPT; the smoke is not re-run, and nothing is imported or put on the GPU first); any
    other existing GPU.json (a FAIL record, another pending or code) is refused as before. Without a GPU.json the stage runs exactly as r2.
  * the r2 file names inside the chain are r3 (entry / job / this file); everything else is byte-for-byte r2 behaviour.
r2 differences (audit 2026-12-21; v1b imported session 1's modules from the mutable canonical srcfield/handoff/mix21 and its final job ticked the
canonical launch.py):
  * code root = the sealed release that froze the gate: the directory of the ONE launch.py pinned in runs/mix21/launch/FROZEN.json code_sha256
    (session 1's data_gate TRAIN_CODE is relative to the root that ran the gate); MIX21_CODE_ROOT (set by the r2 job script) must be the same.
    Every file of USED must equal its release MANIFEST entry and (production) its FROZEN pin. The canonical folder is removed from sys.path;
    session 1's modules are imported from the release only; the part stage loads the release prefix_pack before align_targets.build (which
    inserts the canonical folder); after every stage every loaded session 1 module must come from the release (else refused, rc 8).
  * CHECK / ACCEPT / READY record code_root, code_manifest_sha256 and the tick target (code_root/launch.py and its sha256); accept and final
    refuse a different root. GPU.json also records the loaded session 1 modules (path, sha256) and the seconds per smoke sample.
  * gpu smoke (collapse instrumentation on the formal index): the first id of each domain is drawn at step 0, a spectrum step, so variance /
    effective rank / PC shares / temporal-spatial shares of the tap and head features and mu_var are computed and must be finite (v1b drew step 1
    only, so the spectra were never exercised there); every sample must show the init identity of the wrong-pair discriminability
    (zero-initialised head output: mu = 0, so rel_time == rel_time_null and rel_cross == rel_cross_null exactly); the values of share_mov,
    L_mov / L_sta, rel_* and the spectra are recorded per sample (smoke_monitors).
  * TAG (the u32 salt of the registration / GPU picks) and READY version are unchanged; the training side (fmalign.resolve_binding) ignores the
    added READY fields.
  * importcheck [env] [canonical_first]: self-test only (imports, then the canonical insertion of align_targets.build, then the audit).
Original description (v1b), still valid: the one-shot formal v1b of arm fmalign, run by the job chain of v1b_entry_r3.sh after session
1's data gate is OK. Data only: no code changes after the gate. Stages:
  check  <tag>   gate folder: GATE.json status OK (+ every check true), WHITELIST.jsonl sha256 == GATE.json whitelist_sha256, >= 5000 ids per domain;
                 production: runs/mix21/launch/FROZEN.json must exist and name this tag, gate sha and whitelist sha (the formally frozen whitelist)
                 -> v1b_<tag>/CHECK.json
  accept <tag>   after the build parts: INDEX (align_targets.index on the whitelist), then acceptance: index ids == whitelist ids, every row's clip
                 sha256 == the whitelist's, every part built from this whitelist (sha) with this align_targets.py, registration (token order and
                 latent shift 0) on 64 nv + 64 wisa ids picked by u32 against session 1's latent rows (read through mix21_data.Whitelist, the
                 producer's reader; >= 95 % of the picked ids must pass), target sanity, bytes -> v1b_<tag>/ACCEPT.json + READY.pending
  gpu    <tag>   1 GPU, no update: session 1's mix21_env.build_env + make_arm('fmalign') (production REGISTRY path) with the trainer's environment
                 (GATE, GATESHA, WL, WLSHA) and MIX21_ALIGN_READY = READY.pending -> the plugin must bind the formal index (n ids); 8 formal ids
                 (4 nv + 4 wisa): mix21_data.load_sample -> step_loss -> gradients of the arm's trainables (torch.autograd.grad, no step): finite,
                 plugin logs present, LossSide accessed only as 'fm_target', LoRA and head gradients non-zero, sigma-1 future invariance of the
                 prediction, digests unchanged -> v1b_<tag>/GPU.json
  final  <tag>   re-verifies GATE / WHITELIST / INDEX / code sha256 and the two records, then writes <ALIGN_ROOT>/READY_<tag> atomically (one-line
                 JSON; refuses a different existing one) -> prints S8_READY <tag> <sha256>
  part   <tag> <k> <n>   resumable build part (keeps a verified finished part, removes stale files of an interrupted attempt)
  report <tag>   after the last attempt failed: <ALIGN_ROOT>/V1B_FAILED_<tag>.json (READY is never written then)
Roots (env): ALIGN_ROOT (default runs/mix21/align), GATE_ROOT (default runs/mix21/gate); r6: no MIN_PER_DOMAIN (see above; tests: V1B_TEST_NEED_NV).
The bound code is THIS folder's fmalign.py / align_targets.py (the trainer imports the main-tree copies; in production this folder is the main tree)."""
import os, sys, re, json, math, time, hashlib, traceback

import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = os.path.dirname(os.path.abspath(__file__))
CANON = DW + '/srcfield/handoff/mix21'                                                # session 1's MUTABLE canonical folder: never on sys.path in r2
for _p in (HERE, DW + '/srcfield/handoff/mix21_fm'):                                   # the release root is added by setup_code_root() (main)
    if _p not in sys.path: sys.path.insert(0, _p)
while CANON in sys.path: sys.path.remove(CANON)
import align_targets as AT

SELF_REL = os.path.relpath(os.path.abspath(__file__), DW)
TAG = 'mix21_align/v1b'                                                                # unchanged from v1b: the same u32 picks
RELEASE_RE = re.compile(r'srcfield/handoff/mix21/releases/rel_[0-9a-f]{16}')
USED = ('launch.py', 'mix21_env.py', 'mix21_data.py', 'mix21_text.py', 'prefix_pack.py', 'prefix_dis.py', 'data_gate.py', 'restore.py')   # session 1 files imported / ticked
FROZEN = DW + '/runs/mix21/launch/FROZEN.json'
CODE = {}                                                                              # root, manifest_sha256, used: set by setup_code_root()


def _abs(p): return p if p.startswith('/') else os.path.join(DW, p)


ALIGN_ROOT = _abs(os.environ.get('ALIGN_ROOT') or 'runs/mix21/align'); GATE_ROOT = _abs(os.environ.get('GATE_ROOT') or 'runs/mix21/gate')
NEED_NV = 5000                                                                        # r6: NV exactly 5000 (user 2026-12-21 16:49 PST), never relaxed
WISA_MIN = 4                                                                          # the gpu smoke and session 1's pick8 take 4 ids per domain
CHAIN = 'v1b_r7'
DELTAS = (-8, -4, -2, -1, 0, 1, 2, 4, 8)                                         # r7: frame offsets of the time-index check
TI_TOL = 2.0 ** -8                                                               # r7: one float16 ulp for lnE in [4, 8) (lnE <= log1p(85))
LAG_BOOT = 500                                                                   # r7: token bootstrap draws of the (recorded) lag diagnostic
CLOSE_RE = re.compile(r'runs/mix21/close/SUPPLY_CLOSE_v[0-9]+\.json')


class Refused(Exception):
    pass


def is_production(env=None):
    env = os.environ if env is None else env
    return _abs(env.get('GATE_ROOT') or 'runs/mix21/gate') == _abs('runs/mix21/gate')


def need_nv(env=None):
    """r6: the exact NV count. Production: 5000, and any count knob in the environment is refused; MIN_PER_DOMAIN (r3) is refused everywhere;
    synthetic tests (GATE_ROOT other than runs/mix21/gate) may set V1B_TEST_NEED_NV."""
    env = os.environ if env is None else env
    if 'MIN_PER_DOMAIN' in env: raise Refused('MIN_PER_DOMAIN is an r3 knob; r6 counts come only from the frozen gate / whitelist')
    if is_production(env):
        if 'V1B_TEST_NEED_NV' in env: raise Refused('V1B_TEST_NEED_NV set in a production run (NV is exactly %d)' % NEED_NV)
        return NEED_NV
    v = env.get('V1B_TEST_NEED_NV')
    if v is None: return NEED_NV
    if not re.fullmatch(r'[1-9][0-9]{0,4}', v): raise Refused('V1B_TEST_NEED_NV %r is not a positive integer' % v)
    return int(v)


def _count(x): return x if isinstance(x, int) and not isinstance(x, bool) else None


def u32(*a): return int.from_bytes(hashlib.sha256(json.dumps(list(a), separators=(',', ':')).encode()).digest()[:4], 'big')


def paths(tag):
    gd = os.path.join(GATE_ROOT, tag); vd = os.path.join(ALIGN_ROOT, 'v1b7_' + tag)
    return dict(gate=os.path.join(gd, 'GATE.json'), wl=os.path.join(gd, 'WHITELIST.jsonl'), vdir=vd, check=os.path.join(vd, 'CHECK.json'), accept=os.path.join(vd, 'ACCEPT.json'),
                pending=os.path.join(vd, 'READY.pending'), gpu=os.path.join(vd, 'GPU.json'), ready=os.path.join(ALIGN_ROOT, 'READY_r7_' + tag), accept_fail=os.path.join(vd, 'ACCEPT_FAIL_a%d.json'), name='formal_' + tag,
                rows=os.path.join(vd, 'ROWS.jsonl'))


def rel(p): return os.path.relpath(p, DW) if p.startswith(DW + '/') else p


def frozen_root(F):
    """the sealed release that froze the gate = the directory of the ONE launch.py pinned in FROZEN.json code_sha256 (session 1's data_gate
    TRAIN_CODE is relative to the code root that ran the gate; launch.py freezes only from a root whose inputs digest equals the gate's)"""
    code = F.get('code_sha256') or {}
    la = sorted(k for k in code if k.endswith('/launch.py'))
    if len(la) != 1: raise Refused('FROZEN.json pins %d launch.py files (exactly 1 needed): %s' % (len(la), la))
    root = os.path.dirname(la[0])
    if not RELEASE_RE.fullmatch(root): raise Refused('the frozen launcher %s is not in a sealed release' % la[0])
    mixed = sorted(k for k in code if k.startswith('srcfield/handoff/mix21/') and os.path.dirname(k) != root)
    if mixed: raise Refused('FROZEN.json pins session 1 code from more than one root: %s' % mixed[:3])
    if F.get('code_root') is not None and str(F['code_root']).rstrip('/') != root:
        raise Refused('FROZEN.json code_root %s differs from its pinned launcher root %s' % (F['code_root'], root))
    return root


def resolve_code_root(env=None):
    """-> (root, sha256 of the release MANIFEST.sha256, {root/file: sha256} of USED). Production (GATE_ROOT = runs/mix21/gate): the frozen release
    of FROZEN.json, never a fallback; MIX21_CODE_ROOT, if set, must equal it. Tests: V1B_FROZEN (a test FROZEN file) or MIX21_CODE_ROOT. The root
    must be a read-only release whose MANIFEST lists every USED file with its current sha256; with a FROZEN file every USED file must also
    equal its FROZEN pin."""
    env = os.environ if env is None else env
    prod = _abs(env.get('GATE_ROOT') or 'runs/mix21/gate') == _abs('runs/mix21/gate')
    given = env.get('MIX21_CODE_ROOT') or None
    if given: given = rel(_abs(given)).rstrip('/')
    fp = FROZEN if prod else (env.get('V1B_FROZEN') or None); pins = None
    if fp:
        if not os.path.isfile(fp): raise Refused('no %s: the gate is not frozen' % rel(fp))
        F = json.load(open(fp)); root = frozen_root(F); pins = F['code_sha256']
        if given is not None and given != root: raise Refused('MIX21_CODE_ROOT %s is not the frozen release %s' % (given, root))
    else:
        if given is None: raise Refused('a test run without V1B_FROZEN needs MIX21_CODE_ROOT (a sealed release)')
        root = given
    if not RELEASE_RE.fullmatch(root): raise Refused('code root %s is not a sealed release' % root)
    d = _abs(root); mp = os.path.join(d, 'MANIFEST.sha256')
    if not os.path.isfile(mp): raise Refused('no MANIFEST.sha256 in %s' % root)
    if os.access(d, os.W_OK): raise Refused('release %s is writable (not sealed)' % root)
    M = {}
    for l in open(mp):
        if l.strip() and not l.startswith('#'): h, b = l.rstrip('\n').split('  ', 1); M[b] = h
    used = {}
    for b in USED:
        p = os.path.join(d, b); h = AT.sha256_file(p) if os.path.isfile(p) else None
        if h is None or M.get(b) != h: raise Refused('%s/%s differs from its release MANIFEST' % (root, b))
        if pins is not None and pins.get(root + '/' + b) != h: raise Refused('%s/%s differs from its FROZEN pin' % (root, b))
        used[root + '/' + b] = h
    return root, AT.sha256_file(mp), used


def session1_modules():
    """{project-relative path: sha256} of every loaded module file under session 1's folder (canonical or a release)"""
    canon = os.path.realpath(CANON) + '/'; out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None) or ''
        if f.endswith('.py'):
            rf = os.path.realpath(f)
            if rf.startswith(canon): out[os.path.relpath(rf, os.path.realpath(DW))] = AT.sha256_file(rf)
    return out


def audit_imports():
    """every loaded session 1 module comes from the frozen release (never the canonical folder or another release)"""
    root = os.path.realpath(_abs(CODE['root'])) + '/'; mods = session1_modules()
    bad = sorted(k for k in mods if not os.path.realpath(os.path.join(os.path.realpath(DW), k)).startswith(root))
    if bad: raise Refused('session 1 modules imported from outside the release %s: %s' % (CODE['root'], bad))
    return mods


def setup_code_root(stage):
    root, msha, used = resolve_code_root()
    while CANON in sys.path: sys.path.remove(CANON)
    if _abs(root) not in sys.path: sys.path.insert(0, _abs(root))
    CODE.update(root=root, manifest_sha256=msha, used=used)
    if stage == 'part':                                                                # align_targets.build inserts CANON and imports prefix_pack: load the
        import prefix_pack                                                             # release copy first (it sets OMP / MKL threads to 1, as the build stage does)
    audit_imports()
    return root


SMOKE_MON = ('share_mov', 'L_mov', 'L_sta', 'v_mov', 'v_sta', 'adv_time', 'rel_time', 'rel_time_null', 'adv_cross', 'rel_cross', 'rel_cross_null', 'gtap',
             'tap_var', 'tap_erank', 'tap_pr', 'tap_top1', 'tap_tshare', 'hd_erank', 'hd_top1', 'mu_var')
SPECTRA = tuple('%s_%s' % (p_, k_) for p_ in ('tap', 'hd') for k_ in ('var', 'erank', 'pr', 'n95', 'top1', 'top3', 'tshare', 'sshare')) + ('mu_var',)


def smoke_monitors(logs, step, mon_every):
    """collapse-instrumentation preflight of one smoke sample at INIT (logs = the trainer-facing 'plugin/<key>' logs): the wrong-pair
    discriminability equals its no-motion reference exactly (zero-initialised head output, mu = 0: rel_time == rel_time_null and rel_cross ==
    rel_cross_null; NaN == NaN when there are no moving tokens); at a spectrum step (step % mon_every == 0) every spectrum monitor is present
    and finite. -> dict(values, init_identity, spectrum_step, spectra_finite, ok)"""
    g = lambda k: logs.get('plugin/' + k)
    def same(a, b): return isinstance(a, float) and isinstance(b, float) and ((a != a and b != b) or a == b)
    ident = same(g('rel_time'), g('rel_time_null')) and same(g('rel_cross'), g('rel_cross_null'))
    spec_step = int(step) % int(mon_every) == 0
    spec = all(isinstance(g(k), (int, float)) and math.isfinite(g(k)) for k in SPECTRA) if spec_step else None
    return dict(values={k: g(k) for k in SMOKE_MON}, init_identity=bool(ident), spectrum_step=spec_step, spectra_finite=spec, ok=bool(ident and spec is not False))


def code_shas():
    return dict(fmalign_sha256=AT.sha256_file(os.path.join(HERE, 'fmalign.py')), align_targets_sha256=AT.sha256_file(os.path.join(HERE, 'align_targets.py')),
                align_v1b_r6_sha256=AT.sha256_file(os.path.abspath(__file__)), code_dir=rel(HERE), code_root=CODE['root'], code_manifest_sha256=CODE['manifest_sha256'])


def write_once(p, obj):
    raw = (json.dumps(obj, sort_keys=True, indent=1) + '\n').encode()
    if os.path.exists(p):
        if open(p, 'rb').read() != raw: raise Refused('%s exists with different content' % p)
        return AT.sha256_bytes(raw)
    open(p + '.tmp', 'wb').write(raw); os.replace(p + '.tmp', p); return AT.sha256_bytes(raw)


def write_record(p, obj, volatile):
    """r3: write-once with attempt-2 recovery. An existing record equal byte for byte is fine; an existing record with status OK whose content
    equals obj apart from the per-run fields `volatile` (and obj is OK too) is KEPT; anything else is refused, as write_once does."""
    raw = (json.dumps(obj, sort_keys=True, indent=1) + '\n').encode()
    if os.path.exists(p):
        if open(p, 'rb').read() == raw: return AT.sha256_bytes(raw)
        old = json.load(open(p)); norm = lambda d: json.loads(json.dumps({k: v for k, v in d.items() if k not in volatile}, sort_keys=True))
        if old.get('status') == 'OK' and obj.get('status') == 'OK' and norm(old) == norm(obj):
            print('S8_V1B_RECORD_KEPT %s of job %s (same content apart from %s)' % (os.path.basename(p), old.get('job'), list(volatile)), flush=True)
            return AT.sha256_file(p)
        raise Refused('%s exists with different content' % p)
    open(p + '.tmp', 'wb').write(raw); os.replace(p + '.tmp', p); return AT.sha256_bytes(raw)



def attempt(env=None):
    """r7: the attempt number of this chain run (V1B_ATTEMPT, exported by v1b_entry_r7.sh), 1 or 2"""
    v = (os.environ if env is None else env).get('V1B_ATTEMPT', '1')
    if v not in ('1', '2'): raise Refused('V1B_ATTEMPT %r is not 1 or 2' % v)
    return int(v)


def write_accept(q, A, ok, env=None):
    """r7: an OK acceptance -> ACCEPT.json (r6 write_record, attempt-2 KEPT rule unchanged); a FAIL -> ACCEPT_FAIL_a<attempt>.json, write-once,
    so a failed attempt never blocks the next one and ACCEPT.json is never a FAIL record. -> (sha256, path)"""
    if ok: return write_record(q['accept'], A, ('sec', 'job')), q['accept']
    A['attempt'] = attempt(env); p = q['accept_fail'] % A['attempt']
    return write_once(p, A), p


def lnE_at(fr, d):
    """r7: independent numpy channel-10 teacher for frame offset d (window tf(k)-4+d -> tf(k)+d): (NFU, P) float32, NaN rows outside 0..106"""
    out = np.full((AT.NL - AT.NC, AT.P), np.nan, np.float32)
    for j, k in enumerate(range(AT.NC, AT.NL)):
        b = AT.tf(k) + d; a = b - AT.DT
        if a < 0 or b > AT.NF - 1: continue
        e = np.abs(fr[b].astype(np.float32) - fr[a].astype(np.float32)).reshape(AT.GH, 32, AT.GW, 32, 3).mean(axis=(1, 3, 4)).reshape(AT.P)
        out[j] = np.log1p(e / 3.0)
    return out


def time_index_row(i, w, prec, E0, fr=None):
    """r7 gate row: the stored channel-10 teacher E0 (NFU, P) vs the independent teacher of the decoded clip at every offset in DELTAS"""
    if fr is None: fr = AT.decode(_abs(w['clip']))
    f107 = AT.sha256_bytes(np.ascontiguousarray(fr).tobytes()) == (prec or {}).get('frames107_sha256')
    dist = {}
    for d in DELTAS:
        Ed = lnE_at(fr, d); m = np.isfinite(Ed).all(1)
        dist[d] = (float(np.abs(Ed[m] - E0[m]).max()), float(np.abs(Ed[m] - E0[m]).mean()), int(m.sum()))
    uniq = all(dist[d][1] > dist[0][1] for d in DELTAS if d != 0)
    ok = bool(f107 and dist[0][0] <= TI_TOL and uniq)
    return dict(id=i, frames107_sha_eq_part=bool(f107), max_abs0=round(dist[0][0], 6), mean_abs={str(d): round(v[1], 6) for d, v in dist.items()},
                n_k={str(d): v[2] for d, v in dist.items()}, unique_zero=bool(uniq), ok=ok)


def lag_diag(E, dl, i, boot=LAG_BOOT):
    """r7 (recorded only): each lag s against 0 on the same k (k and k + s in-chunk 4-frame differences), real frame distances, token bootstrap"""
    def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(('v1b_r7|lag|' + i).encode()).digest()[:8], 'big')); res = []
    for s in (-2, -1, 1, 2):
        K = [k for k in range(AT.NC, AT.NL) if k % 5 != 0 and (k + s) % 5 != 0 and 1 <= k + s <= AT.NL - 1]
        A_ = np.stack([E[k - AT.NC] for k in K]); B0 = np.stack([dl[k - 1] for k in K]); Bs = np.stack([dl[k + s - 1] for k in K]); dd = []
        for _ in range(boot):
            c = rng.integers(0, AT.P, AT.P); dd.append(corr(A_[:, c], Bs[:, c]) - corr(A_[:, c], B0[:, c]))
        lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5)); fd = {}
        for k in K: fd[str(AT.tf(k + s) - AT.tf(k))] = fd.get(str(AT.tf(k + s) - AT.tf(k)), 0) + 1
        res.append(dict(s=s, n_k=len(K), frame_dist=fd, corr0=round(corr(A_, B0), 5), corrs=round(corr(A_, Bs), 5), ci=[round(lo, 5), round(hi, 5)],
                        verdict='lag_better' if lo > 0 else ('zero_better' if hi < 0 else 'undetermined')))
    return res


def identity_all(wrows, W, out_rows, caption_root=None):
    """r7 gate: L1-L6 for every whitelist row (shared latent inputs produced from the very clip bytes the teacher used)"""
    croot = caption_root or DW + '/runs/mix21/caption_io'; okrow = {r['id']: r.get('ok') is True for r in out_rows}
    keys, cands, enc = {}, {}, {}; bad = []; cnt = {k: 0 for k in ('L1', 'L2', 'L3', 'L4', 'L5', 'L6')}
    for w in wrows:
        i, b = w['id'], w['batch']; why = []
        if b not in keys:
            kp = os.path.join(croot, b, 'private', 'keys.jsonl'); cp = os.path.join(croot, b, 'candidates.jsonl')
            keys[b] = {json.loads(l)['id']: json.loads(l) for l in open(kp) if l.strip()} if os.path.isfile(kp) else {}
            cands[b] = {json.loads(l)['id']: json.loads(l) for l in open(cp) if l.strip()} if os.path.isfile(cp) else {}
        if (keys[b].get(i) or {}).get('clip_sha256') != w['clip_sha256']: why.append('L1')
        if (cands[b].get(i) or {}).get('prefix_sha256') != w['prefix_sha256']: why.append('L2')
        ref, j = w['latent_ref'].split('#'); sp = os.path.join(W.root, ref)
        try:
            if not os.stat(_abs(w['clip'])).st_mtime < os.stat(sp).st_mtime: why.append('L3')
        except OSError: why.append('L3')
        ep = os.path.join(os.path.dirname(sp), 'encode_%s.json' % os.path.basename(sp).split('.')[0].split('_')[-1])
        if ep not in enc:
            try: enc[ep] = {p['id']: p for p in json.load(open(ep))['per']}
            except Exception: enc[ep] = {}
        p = enc[ep].get(i) or {}
        if not (isinstance(p.get('d0'), (int, float)) and isinstance(p.get('d_shift1'), (int, float)) and p['d0'] <= 0.05 and p['d0'] < p['d_shift1']): why.append('L4')
        try:
            zl, jj = W._open(w['latent_ref'])
            if str(zl['ids'][jj]) != i: why.append('L5')
        except Exception: why.append('L5')
        if okrow.get(i) is not True: why.append('L6')
        for x in why: cnt[x] += 1
        if why: bad.append(dict(id=i, why=why))
    return dict(n=len(wrows), n_bad=len(bad), fail_counts=cnt, bad=bad[:20])


def whitelist_counts(wl):
    """-> (rows, {'nv': n, 'wisa': n}); refuses rows without the bound fields, other domains and duplicate ids"""
    rows = [json.loads(l) for l in open(wl) if l.strip()]; dom = dict(nv=0, wisa=0)
    for r in rows:
        for k in ('id', 'domain', 'clip', 'clip_sha256', 'prefix_sha256'):
            if not r.get(k): raise Refused('whitelist row without %s' % k)
        if r['domain'] not in dom: raise Refused('whitelist row %s has domain %r (only nv / wisa)' % (r['id'], r['domain']))
        dom[r['domain']] += 1
    if len({r['id'] for r in rows}) != len(rows): raise Refused('duplicate ids in the whitelist')
    return rows, dom


def frozen_file(env=None):
    """production: runs/mix21/launch/FROZEN.json (must exist); tests: V1B_FROZEN when given, else None"""
    env = os.environ if env is None else env
    if is_production(env):
        if not os.path.exists(FROZEN): raise Refused('no runs/mix21/launch/FROZEN.json: the gate is not frozen')
        return FROZEN
    return env.get('V1B_FROZEN') or None


def check(tag):
    need = need_nv()                                                                   # r6: before anything is read (production refuses count knobs)
    q = paths(tag); G = json.load(open(q['gate']))
    if G.get('status') != 'OK' or not all(bool(v) for v in (G.get('checks') or {}).values()): raise Refused('gate %s is not OK' % tag)
    wsha = AT.sha256_file(q['wl']); gsha = AT.sha256_file(q['gate'])
    if G.get('whitelist_sha256') != wsha: raise Refused('WHITELIST.jsonl sha256 differs from GATE.json')
    rows, dom = whitelist_counts(q['wl'])
    ev = G.get('evidence') if isinstance(G.get('evidence'), dict) else {}
    g_cnt = {d: _count((ev.get('count_' + d) or {}).get('n')) for d in ('nv', 'wisa')}
    if g_cnt != dom: raise Refused('GATE.json evidence counts %s differ from the whitelist rows %s' % (g_cnt, dom))
    if dom['nv'] != need: raise Refused('NV has %d ids; exactly %d required (never relaxed)' % (dom['nv'], need))
    if not WISA_MIN <= dom['wisa'] <= need: raise Refused('WISA has %d ids; allowed %d..%d' % (dom['wisa'], WISA_MIN, need))
    fp = frozen_file(); frozen, sc = None, None
    if fp:                                                                             # the formally FROZEN whitelist only (session 1's launch.py writes FROZEN.json once)
        if not os.path.isfile(fp): raise Refused('no %s' % rel(fp))
        F = json.load(open(fp)); frozen = dict(path=rel(fp), tag=F.get('tag'), gate_sha256=F.get('gate_sha256'), whitelist_sha256=F.get('whitelist_sha256'), sha256=AT.sha256_file(fp))
        if F.get('tag') != tag or F.get('gate_sha256') != gsha or F.get('whitelist_sha256') != wsha: raise Refused('FROZEN.json names another gate / whitelist')
        sc = F.get('supply_close')
    gc = ev.get('close') if isinstance(ev.get('close'), dict) else {}; close = None
    if dom['wisa'] < need:                                                             # all qualified WISA only after a valid sealed close
        if fp is None: raise Refused('WISA %d < %d needs FROZEN supply_close (no FROZEN file)' % (dom['wisa'], need))
        if not isinstance(sc, dict): raise Refused('WISA %d < %d but FROZEN supply_close is %r' % (dom['wisa'], need, sc))
        p_, h_, n_ = sc.get('path'), sc.get('sha256'), _count(sc.get('wisa_strict_n'))
        if not (isinstance(p_, str) and p_ and isinstance(h_, str) and re.fullmatch(r'[0-9a-f]{64}', h_)): raise Refused('FROZEN supply_close path / sha256 malformed: %r' % sc)
        if is_production() and not CLOSE_RE.fullmatch(p_): raise Refused('supply_close path %s is not runs/mix21/close/SUPPLY_CLOSE_v<N>.json' % p_)
        if not os.path.isfile(_abs(p_)) or AT.sha256_file(_abs(p_)) != h_: raise Refused('supply close file %s missing or its sha256 differs from FROZEN' % p_)
        if n_ != dom['wisa']: raise Refused('supply_close wisa_strict_n %r != WISA rows %d' % (sc.get('wisa_strict_n'), dom['wisa']))
        if gc.get('path') != p_ or _count(gc.get('wisa_strict_n')) != dom['wisa']: raise Refused('GATE.json evidence.close %r does not name the frozen close / count' % gc)
        close = dict(path=p_, sha256=h_, wisa_strict_n=n_)
    else:
        if sc is not None: raise Refused('WISA = %d but FROZEN supply_close is set: %r' % (need, sc))
        if gc.get('path') is not None: raise Refused('WISA = %d but GATE.json evidence.close names %r' % (need, gc.get('path')))
    for nm in ('check', 'accept'):                                                     # r6: never continue on another chain version's records
        if os.path.exists(q[nm]) and json.load(open(q[nm])).get('chain') != CHAIN: raise Refused('%s is a record of another chain version (not %s)' % (rel(q[nm]), CHAIN))
    os.makedirs(q['vdir'], exist_ok=True)
    C = dict(tag=tag, gate=rel(q['gate']), gate_sha256=gsha, whitelist=rel(q['wl']), whitelist_sha256=wsha, n_ids=len(rows), per_domain=dom, chain=CHAIN,
             need_nv=need, wisa_bounds=[WISA_MIN, need], count_source='WHITELIST.jsonl rows == GATE.json evidence.count_nv.n / count_wisa.n', supply_close=close,
             frozen=frozen, production=is_production(), **code_shas())
    s = write_once(q['check'], C); print('S8_V1B_CHECK %s n %d %s close %s sha %s' % (tag, len(rows), dom, (close or {}).get('sha256'), s), flush=True); return C


def accept(tag):
    q = paths(tag); C = json.load(open(q['check'])); t0 = time.time()
    if C.get('chain') != CHAIN: raise Refused('CHECK.json is a record of another chain version (%r, not %s)' % (C.get('chain'), CHAIN))
    if AT.sha256_file(q['wl']) != C['whitelist_sha256'] or AT.sha256_file(q['gate']) != C['gate_sha256']: raise Refused('gate / whitelist changed since check')
    if code_shas() != {k: C[k] for k in code_shas()}: raise Refused('code changed since check')
    wrows, dom = whitelist_counts(q['wl'])
    if dom != C['per_domain'] or len(wrows) != C['n_ids']: raise Refused('whitelist counts %s differ from CHECK %s' % (dom, C['per_domain']))
    ip, isha = AT.index(q['wl'], q['name']); St = AT.TargetStore(ip, isha)
    rows = {r['id']: r for r in wrows}; A = dict(tag=tag, index_path=rel(ip), index_sha256=isha, chain=CHAIN, per_domain=dom); ok = True
    A['ids_equal_whitelist'] = St.ids() == sorted(rows); ok &= A['ids_equal_whitelist']
    A['clip_sha_match'] = all(i in St.I['items'] and St.I['items'][i]['clip_sha256'] == rows[i]['clip_sha256'] for i in rows); ok &= A['clip_sha_match']
    d = os.path.dirname(ip); parts = sorted(f for f in os.listdir(d) if f.startswith('part_') and f.endswith('.json')); repeat, selfsha, nbytes = 0, set(), 0
    precs = {}
    for f in parts:
        m = json.load(open(os.path.join(d, f))); selfsha.add(m['self_sha256']); repeat += sum(1 for r in m['items'] if r['repeat_bitwise'])
        nbytes += os.path.getsize(os.path.join(d, m['z_file'])) + os.path.getsize(os.path.join(d, m['typ_file']))
        for r in m['items']: precs.setdefault(r['id'], []).append((m, r))
    # r6: every whitelist row against its teacher, by clip id (ROWS.jsonl)
    out, bad = [], []
    for i in sorted(rows):
        w = rows[i]; it = St.I['items'].get(i); pr = precs.get(i) or []; why = []
        rec = dict(id=i, domain=w['domain'], clip_sha256=w['clip_sha256'], prefix_sha256=w['prefix_sha256'])
        if it is None: why.append('no index row')
        if len(pr) != 1: why.append('%d part records' % len(pr))
        if it is not None and len(pr) == 1:
            m, r = pr[0]
            for k in ('domain', 'clip_sha256'):
                if not w[k] == it.get(k) == r.get(k): why.append(k)
            for k in ('clip', 'prefix_sha256'):
                if w[k] != r.get(k): why.append(k)
            if (it['z_file'], it['typ_file'], it['row'], it['z_sha256'], it['typ_sha256']) != (m['z_file'], m['typ_file'], r['row'], r['z_sha256'], r['typ_sha256']): why.append('index row != part record')
        if it is not None:
            try: z, t = St.get(i)
            except AT.Refused as e: z = t = None; why.append('row bytes: %s' % e)
            if z is not None:
                if not bool(np.isfinite(z).all()): why.append('teacher not finite')
                tv = sorted(int(v) for v in np.unique(t))
                if not set(tv) <= {0, 1, 2}: why.append('typ values %s' % tv[:6])
                mk = np.ascontiguousarray(t > 0).reshape(-1)
                rec.update(z_sha256=it['z_sha256'], typ_sha256=it['typ_sha256'], mask_sha256=AT.sha256_bytes(np.packbits(mk).tobytes()), n_mask=int(mk.sum()), n_tokens=int(mk.size))
        rec.update(ok=not why, why=why); out.append(rec)
        if why: bad.append(dict(id=i, why=why))
    extra = sorted(set(St.I['items']) - set(rows)) + sorted(set(precs) - set(rows))
    rraw = ''.join(json.dumps(r_, sort_keys=True) + '\n' for r_ in out).encode()
    if os.path.exists(q['rows']) and open(q['rows'], 'rb').read() != rraw: raise Refused('%s exists with different content' % q['rows'])
    if not os.path.exists(q['rows']): open(q['rows'] + '.tmp', 'wb').write(rraw); os.replace(q['rows'] + '.tmp', q['rows'])
    A.update(rows_path=rel(q['rows']), rows_sha256=AT.sha256_bytes(rraw), rows_n=len(out), n_rows_bad=len(bad), rows_bad=bad[:20], extra_ids=extra[:20],
             rows_ok=not bad and not extra and len(out) == C['n_ids'])
    ok &= A['rows_ok']
    A['parts'] = len(parts); A['built_with_this_align_targets'] = selfsha == {C['align_targets_sha256']}; ok &= A['built_with_this_align_targets']
    A['repeat_bitwise_ids'] = repeat; A['bytes'] = nbytes
    import mix21_data as MD
    W = MD.Whitelist(q['wl'], C['whitelist_sha256']); perm_T = np.arange(AT.P).reshape(AT.GW, AT.GH).T.reshape(-1); ks = [k for k in range(AT.NC, AT.NL) if k % 5 != 0]
    def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))
    pick = []
    for dom_ in ('nv', 'wisa'):
        ids_ = sorted(i for i in rows if rows[i]['domain'] == dom_); pick += sorted(ids_, key=lambda i: u32(TAG, 'layout', i))[:min(64, len(ids_))]
    reg = []
    for i in pick:
        r = W.items[i]; zl, j = W._open(r['latent_ref'])
        if str(zl['ids'][j]) != i: raise Refused('latent row is not %s' % i)
        x = np.concatenate([np.asarray(zl['prefix_rows'][j], np.float64), np.asarray(zl['future_rows'][j], np.float64)], 0).reshape(AT.NL, AT.P, 96)
        dl = np.abs(x[1:] - x[:-1]).mean(-1); E = St.get(i)[0][:, :, 10].astype(np.float64)
        co = corr(np.stack([E[k - AT.NC] for k in ks]), np.stack([dl[k - 1] for k in ks])); ct = corr(np.stack([E[k - AT.NC] for k in ks]), np.stack([dl[k - 1][perm_T] for k in ks]))
        sh = {s_: corr(np.stack([E[k - AT.NC] for k in ks if 1 <= k + s_ <= AT.NL - 1]), np.stack([dl[k + s_ - 1] for k in ks if 1 <= k + s_ <= AT.NL - 1])) for s_ in (-2, -1, 0, 1, 2)}
        reg.append(dict(id=i, order=round(co, 4), transposed=round(ct, 4), best_shift=max(sh, key=sh.get), ok=bool(co > ct and max(sh, key=sh.get) == 0)))
    A['registration_r6'] = dict(n=len(reg), passed=sum(r['ok'] for r in reg), r6_rule_ok=sum(r['ok'] for r in reg) >= 0.95 * len(reg), rows=reg,
                                note='r6 statistic (best latent shift == 0 and order > transposed), recorded only: not a gate in r7 (fma_diag_r1 1789004)')
    lay, lag, tix = [], [], []                                                       # r7 gates on the same picked ids
    for i in pick:
        r = W.items[i]; zl, j = W._open(r['latent_ref'])
        x = np.concatenate([np.asarray(zl['prefix_rows'][j], np.float64), np.asarray(zl['future_rows'][j], np.float64)], 0).reshape(AT.NL, AT.P, 96)
        dl = np.abs(x[1:] - x[:-1]).mean(-1); E = St.get(i)[0][:, :, 10].astype(np.float64)
        co = corr(np.stack([E[k - AT.NC] for k in ks]), np.stack([dl[k - 1] for k in ks])); ct = corr(np.stack([E[k - AT.NC] for k in ks]), np.stack([dl[k - 1][perm_T] for k in ks]))
        lay.append(dict(id=i, order=round(co, 4), transposed=round(ct, 4), ok=bool(co > ct))); lag.append(dict(id=i, lags=lag_diag(E, dl, i)))
        pr_ = precs.get(i) or []; tix.append(time_index_row(i, r, pr_[0][1] if len(pr_) == 1 else None, St.get(i)[0][:, :, 10]))
    A['layout'] = dict(n=len(lay), passed=sum(x_['ok'] for x_ in lay), rows=lay); A['layout_ok'] = len(lay) > 0 and A['layout']['passed'] >= 0.95 * len(lay); ok &= A['layout_ok']
    A['lag_diagnostic'] = dict(rows=lag, note='paired in-chunk lag test, recorded only')
    A['time_index'] = dict(n=len(tix), passed=sum(t_['ok'] for t_ in tix), deltas=list(DELTAS), tol=TI_TOL, rows=tix); A['time_index_ok'] = len(tix) > 0 and A['time_index']['passed'] == len(tix); ok &= A['time_index_ok']
    A['identity'] = identity_all(wrows, W, out); A['identity_ok'] = A['identity']['n_bad'] == 0 and A['identity']['n'] == C['n_ids']; ok &= A['identity_ok']
    A['registration_ok'] = A['layout_ok'] and A['time_index_ok'] and A['identity_ok']           # r7 meaning (the r6 verdict is registration_r6.r6_rule_ok)
    A['all_static_ids'] = sum(1 for r_ in out if r_.get('n_mask') == 0)              # r6: from the per-row pass (no second read)
    A['finite'] = not any('teacher not finite' in b_['why'] for b_ in bad) and all('n_mask' in r_ for r_ in out)   # r6: computed (r3 wrote True)
    A['status'] = 'OK' if ok else 'FAIL'; A['sec'] = round(time.time() - t0, 1); A['job'] = os.environ.get('SLURM_JOB_ID')
    asha, apath = write_accept(q, A, ok)                                              # r7: FAIL -> ACCEPT_FAIL_a<attempt>.json                              # r3: an attempt-2 re-run keeps an equal OK record
    print('S8_V1B_ACCEPT %s %s ids_equal %s clip %s parts %d r6reg %d/%d identity bad %d time_index %d/%d layout %d/%d bytes %d sha %s %s' % (tag, A['status'], A['ids_equal_whitelist'], A['clip_sha_match'], len(parts),
          A['registration_r6']['passed'], len(reg), A['identity']['n_bad'], A['time_index']['passed'], len(tix), A['layout']['passed'], len(lay), nbytes, asha, rel(apath)), flush=True)
    print('S8_V1B_ROWS %s n %d bad %d extra %d per_domain %s sha %s %s' % (tag, len(out), len(bad), len(extra), dom, A['rows_sha256'], json.dumps(bad[:3])), flush=True)
    if not ok: raise Refused('acceptance failed (%s)' % rel(apath))
    R = dict(version='mix21_align_ready_v1', gate_tag=tag, gate_path=C['gate'], gate_sha256=C['gate_sha256'], whitelist_path=C['whitelist'], whitelist_sha256=C['whitelist_sha256'],
             n_ids=C['n_ids'], index_path=A['index_path'], index_sha256=isha, fmalign_sha256=C['fmalign_sha256'], align_targets_sha256=C['align_targets_sha256'],
             accept_sha256=asha, check_sha256=AT.sha256_file(q['check']), code_root=CODE['root'], code_manifest_sha256=CODE['manifest_sha256'],
             tick_launcher=CODE['root'] + '/launch.py', tick_launcher_sha256=CODE['used'][CODE['root'] + '/launch.py'],
             chain=CHAIN, n_per_domain=C['per_domain'], need_nv=C['need_nv'], frozen_tag=(C.get('frozen') or {}).get('tag'),          # r6 (session 1's list)
             supply_close_sha256=(C.get('supply_close') or {}).get('sha256'), rows_sha256=A['rows_sha256'])
    open(q['pending'] + '.tmp', 'w').write(json.dumps(R, sort_keys=True) + '\n'); os.replace(q['pending'] + '.tmp', q['pending'])
    print('S8_V1B_PENDING %s %s' % (q['pending'], AT.sha256_file(q['pending'])), flush=True); return A


def gpu(tag, n_each=4):
    q = paths(tag)
    if os.path.exists(q['gpu']):                                                      # r3: attempt-2 recovery, decided before any import / GPU use
        old = json.load(open(q['gpu']))
        same = (old.get('status') == 'OK' and old.get('bound') is True and old.get('no_update') is True and old.get('spectrum_samples') == 2 and
                old.get('pending_sha256') == AT.sha256_file(q['pending']) and old.get('code_root') == CODE['root'] and old.get('code_manifest_sha256') == CODE['manifest_sha256'])
        if not same: raise Refused('%s exists (status %s) and does not match this READY.pending / code root: not re-run' % (q['gpu'], old.get('status')))
        print('S8_V1B_GPU_KEPT GPU.json of job %s (status OK, same pending %s, same code root)' % (old.get('job'), str(old.get('pending_sha256'))[:12]), flush=True)
        print('S8_V1B_GPU_OK bound True no_update True sha %s (kept)' % AT.sha256_file(q['gpu']), flush=True); return old
    import torch
    C = json.load(open(q['check'])); t0 = time.time()
    os.environ.update(GATE=q['gate'], GATESHA=C['gate_sha256'], WL=q['wl'], WLSHA=C['whitelist_sha256'], MIX21_ALIGN_READY=q['pending'], ALIGN_ROOT=ALIGN_ROOT)
    import mix21_env as ME, mix21_data as MD, fmalign as FA
    if os.path.realpath(ME.__file__) != os.path.realpath(_abs(CODE['root'] + '/mix21_env.py')): raise Refused('mix21_env not loaded from the release: %s' % ME.__file__)
    E = ME.build_env(rank=0, world=1, extra_mods={'align_v1b_r7': SELF_REL, 'fmalign': rel(os.path.join(HERE, 'fmalign.py')), 'align_targets': rel(os.path.join(HERE, 'align_targets.py'))})
    prod = os.path.realpath(HERE) == os.path.realpath(DW + '/srcfield/handoff/mix21_align')
    arm = ME.make_arm('fmalign', E) if prod else FA.make_arm(E)                       # production REGISTRY path when this folder is the main tree
    pl = arm.plugin; G = dict(tag=tag, production_registry_path=prod, plugin_file=rel(sys.modules[type(pl).__module__].__file__))
    G['bound'] = getattr(pl, 'binding', None) is not None and pl.binding.get('index_sha256') == json.load(open(q['pending']))['index_sha256'] and len(pl.store.ids()) == C['n_ids']
    W = MD.Whitelist(q['wl'], C['whitelist_sha256']); rows = sorted(W.items); ps = [p for g in arm.param_groups() for p in g['params']]
    d0 = arm.digest(); res = []; ok = G['bound']
    for dom_ in ('nv', 'wisa'):
        for j_, i in enumerate(sorted([i for i in rows if W.items[i]['domain'] == dom_], key=lambda i: u32(TAG, 'gpu', i))[:n_each]):
            st_ = 0 if j_ == 0 else 1                                                  # r2: one spectrum step per domain (mon_every divides 0)
            dr = dict(step=st_, rank=0, epoch=0, id=i, domain=dom_, sig=0.9, fm_seed=u32(TAG, 'fm', i), txt_drop=False, mirror_seed=u32(TAG, 'mir', i), perm_seed=u32(TAG, 'perm', i), aux_seed=u32(TAG, 'aux', i))
            t_s = time.time(); x = MD.load_sample(W, dr); out = ME.sample_step(E, arm, x); g = torch.autograd.grad(out['loss'], ps, allow_unused=True); sec_s = round(time.time() - t_s, 3)
            nl = len(arm.lora); gl = float(torch.stack([t.float().norm() for t in g[:nl] if t is not None]).norm()); gh = float(torch.stack([t.float().norm() for t in g[nl:] if t is not None]).norm())
            logs = out.get('logs', {}); fin = all(np.isfinite(v) or k.endswith(('L_mov', 'L_sta', 'mse_mov', 'mse_sta', 'v_mov', 'v_sta', 'rel_time', 'adv_time', 'rel_cross', 'adv_cross', 'rel_time_null', 'rel_cross_null')) for k, v in logs.items())
            acc = list(getattr(x['loss'], 'accessed', [])); inv, dmax = ME.sigma1_future_invariance(E, arm, x)
            r = dict(id=i, domain=dom_, loss=float(out['loss']), fm=out['fm'], plugin_L=logs.get('plugin/L'), g_lora=gl, g_head=gh, logs_finite=bool(fin), loss_side_access=acc,
                     sigma1_invariant=inv, sigma1_max_diff=dmax, sec=sec_s, step=st_, monitor_keys=sorted(k for k in logs if k.startswith('plugin/')),
                     monitors=smoke_monitors(logs, st_, pl.cfg['mon_every']))
            r['ok'] = bool(np.isfinite(r['loss']) and fin and r['plugin_L'] is not None and gl > 0 and gh > 0 and set(acc) <= {'fm_target'} and inv and r['monitors']['ok']); ok &= r['ok']; res.append(r)
            print('S8_V1B_GPU %s %s loss %.5f fm %.5f plugin_L %s |g| lora %.3g head %.3g access %s s1-invariant %s %s' % (i, dom_, r['loss'], r['fm'], r['plugin_L'], gl, gh, acc, inv, 'ok' if r['ok'] else 'FAIL'), flush=True)
            del out, g, x
    G['rows'] = res; G['no_update'] = arm.digest() == d0; ok &= G['no_update']
    G['spectrum_samples'] = sum(1 for r_ in res if r_['monitors']['spectrum_step'] and r_['monitors']['spectra_finite']); ok &= G['spectrum_samples'] == 2; G['status'] = 'OK' if ok else 'FAIL'; G['job'] = os.environ.get('SLURM_JOB_ID'); G['sec'] = round(time.time() - t0, 1)
    G['peak_GiB'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2); G['pending_sha256'] = AT.sha256_file(q['pending'])
    G.update(code_root=CODE['root'], code_manifest_sha256=CODE['manifest_sha256'], session1_modules=audit_imports(), device=torch.cuda.get_device_name(0),
             sec_per_sample=[r_['sec'] for r_ in res])
    s = write_once(q['gpu'], G); print('S8_V1B_GPU_%s bound %s no_update %s sha %s' % (G['status'], G['bound'], G['no_update'], s), flush=True)
    if not ok: raise Refused('GPU smoke failed')
    return G


def final(tag):
    q = paths(tag); C = json.load(open(q['check'])); A = json.load(open(q['accept'])); Gp = json.load(open(q['gpu'])); Rp = json.load(open(q['pending']))
    bad = []
    if A.get('status') != 'OK': bad.append('accept')
    if not (A.get('identity_ok') is True and A.get('time_index_ok') is True and A.get('layout_ok') is True): bad.append('r7 gates')
    if Gp.get('status') != 'OK' or Gp.get('pending_sha256') != AT.sha256_file(q['pending']): bad.append('gpu')
    if AT.sha256_file(q['gate']) != Rp['gate_sha256'] or AT.sha256_file(q['wl']) != Rp['whitelist_sha256']: bad.append('gate / whitelist changed')
    if code_shas()['fmalign_sha256'] != Rp['fmalign_sha256'] or code_shas()['align_targets_sha256'] != Rp['align_targets_sha256']: bad.append('code changed')
    if AT.sha256_file(q['accept']) != Rp['accept_sha256'] or AT.sha256_file(q['check']) != Rp['check_sha256']: bad.append('records changed')
    if (C.get('code_root'), C.get('code_manifest_sha256'), Rp.get('code_root'), Rp.get('tick_launcher_sha256')) != \
            (CODE['root'], CODE['manifest_sha256'], CODE['root'], CODE['used'][CODE['root'] + '/launch.py']): bad.append('code root / launcher changed')
    try: AT.TargetStore(_abs(Rp['index_path']), Rp['index_sha256'])
    except Exception as e: bad.append('index: %s' % e)
    # r6: chain, counts, rows, FROZEN and the supply close re-verified
    if not (C.get('chain') == A.get('chain') == Rp.get('chain') == CHAIN): bad.append('chain version')
    try: _, dom = whitelist_counts(q['wl'])
    except Refused as e: dom = str(e)
    if not (dom == C.get('per_domain') == A.get('per_domain') == Rp.get('n_per_domain')): bad.append('per-domain counts')
    if not os.path.isfile(q['rows']) or not (AT.sha256_file(q['rows']) == A.get('rows_sha256') == Rp.get('rows_sha256')) or A.get('rows_ok') is not True: bad.append('ROWS.jsonl')
    fz = C.get('frozen')
    if fz and (not os.path.isfile(_abs(fz['path'])) or AT.sha256_file(_abs(fz['path'])) != fz['sha256']): bad.append('FROZEN file changed since check')
    if C.get('production') and not fz: bad.append('production check without FROZEN')
    cl = C.get('supply_close')
    if cl and (not os.path.isfile(_abs(cl['path'])) or AT.sha256_file(_abs(cl['path'])) != cl['sha256'] or Rp.get('supply_close_sha256') != cl['sha256']): bad.append('supply close changed')
    if bad: raise Refused('final verification failed: %s' % bad)
    R = dict(Rp, gpu_sha256=AT.sha256_file(q['gpu']), gpu_job=Gp.get('job'), accept_job=A.get('job'), written_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    line = json.dumps(R, sort_keys=True) + '\n'
    if os.path.exists(q['ready']):
        old = json.loads(open(q['ready']).read())
        if {k: v for k, v in old.items() if k != 'written_at'} != {k: v for k, v in R.items() if k != 'written_at'}: raise Refused('READY_%s exists with different bindings' % tag)
        print('S8_READY %s %s (already written)' % (tag, AT.sha256_file(q['ready'])), flush=True); return old
    open(q['ready'] + '.tmp', 'w').write(line); os.replace(q['ready'] + '.tmp', q['ready'])
    print('S8_READY %s %s' % (tag, AT.sha256_file(q['ready'])), flush=True); return R


def part(tag, k, n):
    """build part k of n, resumable: a finished part whose files match its record and this whitelist is kept; stale files of an interrupted
    attempt (no record, or a record that does not match) are removed first"""
    q = paths(tag); k, n = int(k), int(n); wsha = AT.sha256_file(q['wl']); d, pz, pt, pj = AT.part_paths(q['name'], k)
    if os.path.exists(pj):
        m = json.load(open(pj))
        same_code = m.get('self_sha256') == AT.sha256_file(os.path.abspath(AT.__file__)) and m.get('version') == AT.VERSION   # r6: another align_targets -> rebuilt
        if same_code and m.get('snapshot_sha256') == wsha and m.get('n_parts') == n and os.path.exists(pz) and os.path.exists(pt) and AT.sha256_file(pz) == m['z_sha256'] and AT.sha256_file(pt) == m['typ_sha256']:
            print('S8_V1B_PART_KEPT %d/%d (finished by an earlier attempt)' % (k, n), flush=True); return m
    for f in (pj, pz, pt, pz + '.tmp.npy', pt + '.tmp.npy', pj + '.tmp'):
        if os.path.exists(f): os.remove(f); print('S8_V1B_PART_STALE_REMOVED %s' % os.path.basename(f), flush=True)
    return AT.build(q['wl'], q['name'], k, n)


def report(tag):
    """after the last attempt failed: V1B_FAILED_<tag>.json with the last S8_* line of every stage log (READY is NOT written)"""
    q = paths(tag); ld = os.path.join(q['vdir'], 'logs'); rows = []
    for f in sorted(os.listdir(ld)) if os.path.isdir(ld) else []:
        last = [l.strip() for l in open(os.path.join(ld, f), errors='replace') if l.startswith(('S8_', 'stage '))]
        rows.append(dict(log=f, last=last[-3:]))
    R = dict(tag=tag, status='FAILED', attempts=sorted(f for f in os.listdir(q['vdir']) if f.startswith(('CHAIN', 'attempt', 'ACCEPT_FAIL'))), logs=rows, at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    p = os.path.join(ALIGN_ROOT, 'V1B_FAILED_%s.json' % tag); json.dump(R, open(p + '.tmp', 'w'), indent=1); os.replace(p + '.tmp', p); print('S8_V1B_FAILED_REPORT %s' % p, flush=True)
    return R


def importcheck(opts):
    """self-test only: import what the stages import, repeat align_targets.build's canonical insertion, then the audit"""
    import mix21_data, mix21_text, data_gate, prefix_pack
    if 'env' in opts: import mix21_env
    sys.path.insert(0, CANON); import prefix_pack as PK2                              # exactly what align_targets.build does
    if PK2.__file__ != prefix_pack.__file__: raise Refused('a second prefix_pack was loaded: %s' % PK2.__file__)
    mods = audit_imports(); print('S8_V1B_IMPORTS %s' % json.dumps(mods, sort_keys=True), flush=True)


def main(a):
    assert os.environ.get('SLURM_JOB_ID'), 'compute nodes only (Slurm)'
    stage = a[0] if a else ''
    if stage == 'importcheck' and 'canonical_first' in a[1:]:                           # negative control: a canonical module loaded before the setup
        sys.path.insert(0, CANON); import prefix_pack; sys.path.remove(CANON)
    try: setup_code_root(stage)
    except (Refused, AT.Refused) as e: print('S8_V1B_REFUSED code root: %s' % e, flush=True); return 8
    except Exception: traceback.print_exc(); print('S8_V1B_ERROR code root', flush=True); return 9
    print('S8_V1B_CODE_ROOT %s manifest %s launcher %s' % (CODE['root'], CODE['manifest_sha256'], CODE['used'][CODE['root'] + '/launch.py']), flush=True)
    if stage == 'part' and len(a) == 4:
        try: part(a[1], a[2], a[3]); audit_imports(); return 0
        except (Refused, AT.Refused) as e: print('S8_V1B_REFUSED part: %s' % e, flush=True); return 8
        except Exception: traceback.print_exc(); print('S8_V1B_ERROR part', flush=True); return 9
    if stage == 'importcheck':
        try: importcheck(a[1:]); return 0
        except (Refused, AT.Refused) as e: print('S8_V1B_REFUSED importcheck: %s' % e, flush=True); return 8
        except Exception: traceback.print_exc(); print('S8_V1B_ERROR importcheck', flush=True); return 9
    fn = dict(check=check, accept=accept, gpu=gpu, final=final, report=report).get(stage)
    if fn is None or len(a) != 2: print(__doc__); return 2
    try: fn(a[1]); audit_imports(); return 0
    except (Refused, AT.Refused) as e: print('S8_V1B_REFUSED %s: %s' % (stage, e), flush=True); return 8   # r6: align_targets refusals (index) are rc 8 too
    except Exception: traceback.print_exc(); print('S8_V1B_ERROR %s' % stage, flush=True); return 9


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
