#!/usr/bin/env python3
"""clean_video_prefix.py -- session 3 (DESIGN_clean_video_prefix.md): the VIDEO-INPUT side of the clean training round (PLAN_clean_training_evolving_h
+ _ADD1, interface step 2, 'the 17-frame re-encode'). Session 2 owns geometry and supervision, session 5 the arm core; this file owns only the prefix
frames, their re-encode interface and the boundary checks. It reads no label, target, physics, training state, review material, old h or old model.
  lock     the 64 train + 8 dev-val runs of clean_split_v1 from split.json and smoke_inputs.json whose sha256 are passed IN by the caller (trusted values,
           64 hex, from session 1's receipt); a file is never trusted by its own content. Recomputed with clean_split's own rules: content_sha256 (the 10
           content keys), every split list digest, assignment_sha256, the smoke list digests; smoke content_sha256 = split content_sha256; smoke runs /
           labels / order = split.json's smoke lists; train runs in train, val runs in val, none in test / ho1; 64 + 8 distinct runs; exactly one row per
           run; row fields consistent (stem = nv_ + run, run prefixed by its scene, mp4 = clips/<stem>.mp4, data set in {mt3sub30, nvx30}, camera set)
  key      segment key = (dataset, run, camera, stem), the real manifest fields, in smoke order (64 train, then 8 val); align_keys() compares session 2's list
  manifest the rows of the 72 stems, from manifests whose sha256 equal split.json's inputs and field-identical to the smoke rows: fps 30, time_mode
           seq30, 107 source frames strictly increasing, the first 17 equal the set's declared time.json mapping
  frames   frames 0..16 of <set>/clips/<stem>.mp4, decoded from the original video by two readers that must agree (h_prefix_r2_core.decode_traced with its
           packet trace, and h_prefix_extract.read_prefix): 30 fps, consecutive, (17, 384, 672, 3) uint8. PrefixFrames refuses any index outside 0..16.
           The decoder may FEED packets of later frames (codec reordering; trace 'packets_beyond_prefix') -- an internal read-ahead -- but only frames 0..16
           are returned to the model. No latent cache and no whole-clip decode result stands in for this
  encode   xapp_x1b.enc_ctx (taken from its source unchanged) on the frozen base model's VAE: h3e_core.Sampler.encode_ctx pads the 17 frames with 5 copies of
           frame 16, the VAE encodes 17-frame chunks independently, the first 5 latents are kept; no gradient -> rows (NC P, 96) = (1260, 96) float32,
           normalised posterior mode, latent frame major. GPU use: clean_video_prefix_gpu.py (separate, pending review)
  cache    only these clean base-VAE rows may be cached (write_prefix_cache refuses any other key, dtype, shape or source); no feature of a trainable module
           is produced or frozen here
  guard    ReadGuard (builtins.open allow-list) around the real-data modes: latent caches (lat_full, feat_*), checkpoints and every undeclared file refused
Modes: --selftest (CPU, synthetic; temporary files under $TMPDIR) | --verify72 (CPU, real: lock + manifest + both readers + a full decode count + trace on
the 72 prefixes, no VAE) -> a new json. Exit 0 / 1 self-test failed / 2 bad argument or output exists / 7 refused (STOP)."""
import os, re, sys, ast, json, time, hashlib, argparse, builtins, collections, tempfile

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (DW + '/probe_prep/scripts', DW + '/srcfield/lpd', S5): sys.path.insert(0, _p) if _p not in sys.path else None
NPRE, NC, P, H, W, FPS, NF, PAD = 17, 5, 252, 384, 672, 30, 107, 5
ROWS_SHAPE = (NC * P, 96)
SETS = {'mt3sub30': 'data/nvsynth/mt3sub30', 'nvx30': 'data/nvsynth/nvx30'}
MANIFEST_KEY = {'mt3sub30': 'manifest_mt3sub30', 'nvx30': 'manifest_nvx30'}
N_TRAIN, N_VAL = 64, 8
CONTENT_KEYS = ('version', 'key', 'splits', 'split_sha256', 'assignment_sha256', 'reasons', 'same_source_rows', 'counts_by_set_scene', 'checks', 'smoke')
LABELS = ('test', 'ho1', 'val', 'train')
HEX64 = re.compile('^[0-9a-f]{64}$')
CACHE_KEYS = ('rows',)
FORBIDDEN_HINTS = ('lat_full', 'feat_vae', 'feat_', '.pt', '.pth', '.ckpt', '.safetensors', '/transformer/')
SECTION = {}                                                                        # lazily loaded producer functions (enc_ctx)


class Refused(Exception):
    pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def jsha(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()      # clean_split.jsha


def trusted(h, what):
    if not isinstance(h, str) or not HEX64.match(h): raise Refused('%s: a trusted sha256 (64 lower-case hex) must be passed in explicitly' % what)
    return h


# ---------------------------------------------------------------- lock and key --------------------------------------------------------------------
def lock_split(split_path, split_sha, smoke_path, smoke_sha):
    """-> (segments in smoke order: dict(label, dataset, run, camera, stem, scene, mp4), lock record, split.json)"""
    ts, tm = trusted(split_sha, 'split.json'), trusted(smoke_sha, 'smoke_inputs.json')
    for p, h, what in ((split_path, ts, 'split.json'), (smoke_path, tm, 'smoke_inputs.json')):
        got = sha256_file(p)
        if got != h: raise Refused('%s sha256 %s is not the trusted %s' % (what, got, h))
    with open(split_path) as f: S = json.load(f)
    with open(smoke_path) as f: M = json.load(f)
    if S.get('status') != 'OK' or S.get('version') != 'clean_split_v1' or M.get('version') != 'clean_split_v1': raise Refused('not an OK clean_split_v1 output')
    if any(k not in S for k in CONTENT_KEYS): raise Refused('split.json lacks content keys %s' % [k for k in CONTENT_KEYS if k not in S])
    if jsha({k: S[k] for k in CONTENT_KEYS}) != S.get('content_sha256'): raise Refused('split.json content_sha256 does not match its content (clean_split rule)')
    if M.get('content_sha256') != S['content_sha256']: raise Refused('smoke_inputs content_sha256 differs from split.json')
    sp = S['splits']
    if set(sp) != set(LABELS) or any(jsha(sp[l]) != S['split_sha256'].get(l) for l in LABELS): raise Refused('a split list digest does not match')
    allr = [r for l in LABELS for r in sp[l]]
    if len(allr) != len(set(allr)): raise Refused('a run is in two splits')
    if jsha(sorted([r, l] for l in LABELS for r in sp[l])) != S['assignment_sha256']: raise Refused('assignment_sha256 does not match the split lists')
    sm = S['smoke']; tr, va = list(sm.get('train') or []), list(sm.get('val') or [])
    if len(tr) != N_TRAIN or len(va) != N_VAL: raise Refused('smoke lists: %d train, %d val (64 + 8 required)' % (len(tr), len(va)))
    if jsha(tr) != sm.get('train_sha256') or jsha(va) != sm.get('val_sha256'): raise Refused('smoke list digests differ from split.json')
    if len(set(tr) | set(va)) != N_TRAIN + N_VAL: raise Refused('a run appears twice in the smoke lists')
    if not set(tr) <= set(sp['train']) or not set(va) <= set(sp['val']): raise Refused('a smoke run is outside its split')
    if (set(tr) | set(va)) & (set(sp['test']) | set(sp['ho1'])): raise Refused('a smoke run is a test / ho1 run')
    runs = M.get('runs') or []
    if [(r.get('run'), r.get('label')) for r in runs] != [(x, 'train') for x in tr] + [(x, 'val') for x in va]: raise Refused('smoke_inputs runs / labels / order differ from split.json')
    segs, seen = [], set()
    for r in runs:
        rows = r.get('rows') or []
        if len(rows) != 1: raise Refused('run %s has %d rows (exactly 1 required)' % (r['run'], len(rows)))
        x = rows[0]; ds, run, cam, stem, sc = x.get('dataset'), x.get('run'), x.get('camera'), x.get('stem'), x.get('scene')
        if (ds not in SETS or run != r['run'] or not isinstance(cam, str) or not cam or stem != 'nv_' + str(run) or not isinstance(sc, str) or not str(run).startswith(sc + '_')
                or x.get('mp4') != 'clips/%s.mp4' % stem):
            raise Refused('run %s: row fields inconsistent %s' % (r['run'], {k: x.get(k) for k in ('dataset', 'run', 'camera', 'stem', 'scene', 'mp4')}))
        key = (ds, run, cam, stem)
        if key in seen: raise Refused('segment %s twice' % (key,))
        seen.add(key); segs.append(dict(label=r['label'], dataset=ds, run=run, camera=cam, stem=stem, scene=sc, mp4=x['mp4'], row=dict(x)))
    lock = dict(split_sha256=ts, smoke_sha256=tm, content_sha256=S['content_sha256'], assignment_sha256=S['assignment_sha256'], train_sha256=sm['train_sha256'],
                val_sha256=sm['val_sha256'], identity_sha256=jsha([list(segment_key(s)) + [s['label']] for s in segs]))
    return segs, lock, S


def segment_key(s): return (s['dataset'], s['run'], s['camera'], s['stem'])


def align_keys(mine, theirs, ordered=True):
    """another session's identity list (dicts with dataset, run, camera, stem[, label]) against this lock -> problems ([] = aligned)"""
    a = [segment_key(s) for s in mine]; b = []
    for t in theirs:
        try: b.append((t['dataset'], t['run'], t['camera'], t['stem']))
        except (KeyError, TypeError): return ['an entry lacks dataset / run / camera / stem: %r' % (t,)]
    prob = []
    dup = sorted(k for k, n in collections.Counter(b).items() if n > 1)
    if dup: prob.append('the other list repeats keys %s' % dup[:5])
    miss, extra = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if miss: prob.append('keys missing from the other list: %s' % miss[:5])
    if extra: prob.append('keys not in this lock: %s' % extra[:5])
    by_run = {k[1]: k for k in a}; mism = [(by_run[k[1]], k) for k in b if k[1] in by_run and by_run[k[1]] != k]
    if mism: prob.append('same run, different fields: %s' % mism[:5])
    lab = {segment_key(s): s['label'] for s in mine}; badl = [k for k, t in zip(b, theirs) if 'label' in t and k in lab and t['label'] != lab[k]]
    if badl: prob.append('labels differ: %s' % badl[:5])
    if ordered and not prob and a != b: prob.append('same keys in a different order')
    return prob


# ---------------------------------------------------------------- manifest ------------------------------------------------------------------------
def check_manifest_row(r, s, decl):
    """one manifest row of a locked segment -> dict(fps, time_mode, src17, n_src_frames); refuses misalignment, fps, time mode, length, order"""
    st = s['stem']
    for k in ('stem', 'scene', 'run', 'camera', 'mp4') + tuple(k for k in ('src_set', 'shard', 'in_mt3') if k in s.get('row', {})):
        want = s['row'][k] if k in s.get('row', {}) else s[k]
        if r.get(k) != want: raise Refused('%s: manifest field %s %r differs from the split row %r' % (st, k, r.get(k), want))
    if isinstance(r.get('fps'), bool) or r.get('fps') != FPS: raise Refused('%s: fps %r (30 required)' % (st, r.get('fps')))
    if r.get('time_mode') != 'seq30': raise Refused('%s: time_mode %r (seq30 required)' % (st, r.get('time_mode')))
    f = r.get('src_frames')
    if not isinstance(f, list) or len(f) != NF or any(isinstance(x, bool) or not isinstance(x, int) for x in f): raise Refused('%s: %s source frames (107 integers required)' % (st, len(f) if isinstance(f, list) else type(f).__name__))
    if not all(b > a for a, b in zip(f, f[1:])): raise Refused('%s: source frames are not strictly increasing' % st)
    if [int(x) for x in f[:NPRE]] != [int(x) for x in decl]: raise Refused('%s: source frames 0..16 %s differ from the declared mapping %s' % (st, f[:NPRE], list(decl)))
    return dict(fps=r['fps'], time_mode=r['time_mode'], src17=[int(x) for x in f[:NPRE]], n_src_frames=len(f))


def manifest_check(dw, segs, S, declared=None):
    """the manifest rows of the locked stems, from manifests whose sha256 equal split.json's inputs -> {stem: check_manifest_row(...)}"""
    import nvtime as NT
    inp = S.get('inputs') or {}; out = {}
    for ds, key in MANIFEST_KEY.items():
        rec = inp.get(key) or {}
        if not rec.get('path'): raise Refused('split.json does not record %s' % key)
        p = os.path.join(dw, rec['path'])
        if sha256_file(p) != rec.get('sha256'): raise Refused('%s differs from the manifest split.json was built from' % key)
        decl = list(declared[ds]) if declared else [int(x) for x in NT.src_index(os.path.join(dw, SETS[ds]), 150)][:NPRE]
        if not declared and NT.mode_of(os.path.join(dw, SETS[ds])) != 'seq30': raise Refused('%s declares a time mode other than seq30' % ds)
        want = {s['stem']: s for s in segs if s['dataset'] == ds}; seen = collections.Counter()
        with open(p) as fh:
            for line in fh:
                if not line.strip(): continue
                r = json.loads(line)
                if r.get('stem') in want: seen[r['stem']] += 1; out[r['stem']] = check_manifest_row(r, want[r['stem']], decl)
        dup, miss = sorted(k for k, n in seen.items() if n > 1), sorted(set(want) - set(seen))
        if dup or miss: raise Refused('%s: stems twice %s / missing %s' % (key, dup[:3], miss[:3]))
    return out


# ---------------------------------------------------------------- frames 0..16 ---------------------------------------------------------------------
class PrefixFrames:
    """frames 0..16 only (read-only): any other index, a slice reaching past frame 16 or any negative index is refused"""
    def __init__(self, fr, meta):
        import numpy as np
        if not isinstance(fr, np.ndarray) or fr.shape != (NPRE, H, W, 3) or fr.dtype != np.uint8: raise Refused('prefix frames must be (17, 384, 672, 3) uint8, got %s %s' % (getattr(fr, 'shape', None), getattr(fr, 'dtype', None)))
        self._f = fr.copy(); self._f.setflags(write=False); self.meta = dict(meta)

    def __len__(self): return NPRE

    def __getitem__(self, i):
        if isinstance(i, slice):
            bad = lambda v: v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0)
            if bad(i.start) or bad(i.stop) or (i.stop is not None and i.stop > NPRE) or (i.start is not None and i.start >= NPRE) or (i.step is not None and (bad(i.step) or i.step == 0)):
                raise Refused('frames %r requested: only 0..16 exist' % (i,))
            return self._f[i]
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < NPRE: raise Refused('frame %r requested: only 0..16 exist' % (i,))
        return self._f[i]

    def array(self): return self._f


def _module(name):
    return __import__(name)


def preload():
    """import every library the guarded sections use BEFORE a ReadGuard is entered (an import that opens files must not be refused)"""
    import numpy, av, torch                                                          # noqa: F401  (h_prefix_extract imports torch)
    for m in ('h_prefix_core', 'h_prefix_r2_core', 'h_prefix_r2b_core', 'h_prefix_extract', 'nvtime'): _module(m)


def read_prefix_frames(path, n=NPRE, opener=None):
    """frames 0..16 of one original video, decoded by two readers that must agree -> PrefixFrames whose meta holds the frames' sha256, the returned frame
    indices, the packets fed to the decoder (relative frame indices), those beyond the prefix (decoder read-ahead) and the picture types"""
    import numpy as np, av
    if n != NPRE: raise Refused('only the 17 prefix frames can be read (asked for %r)' % (n,))
    if any(h in path for h in FORBIDDEN_HINTS) or not path.endswith('.mp4') or '/clips/' not in path: raise Refused('not an original clip: %s' % path)
    R2, HX = _module('h_prefix_r2_core'), _module('h_prefix_extract')
    c = (opener or av.open)(path)
    try: fr, trace = R2.decode_traced(c, NPRE, FPS)
    except R2.Refused as e: raise Refused('%s: %s' % (path, e))
    finally: c.close()
    root, rest = path.rsplit('/clips/', 1)
    try: fr2 = HX.read_prefix(root, rest[:-4], (H, W))
    except Exception as e:
        if type(e).__name__ == 'Refused': raise Refused('%s: %s' % (path, e))
        raise
    if fr.shape != (NPRE, H, W, 3) or fr.dtype != np.uint8: raise Refused('%s: decoded prefix %s %s' % (path, fr.shape, fr.dtype))
    if not np.array_equal(fr, fr2): raise Refused('%s: the two prefix readers differ' % path)
    meta = dict(frames_sha256=hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest(), returned_frames=list(range(NPRE)), readers_equal=True,
                packets_fed=trace['packets_fed'], max_packet_frame=trace['max_packet_frame'], packets_beyond_prefix=trace['packets_beyond_prefix'], pict_types=trace['pict_types'])
    return PrefixFrames(fr, meta)


def full_decode_count(path, first=NPRE):
    """an independent full decode of the same video: the frame count and the sha256 of its first 17 frames (only to check length and the prefix readers)"""
    import numpy as np, av
    c = av.open(path); n = 0; h = hashlib.sha256(); s = c.streams.video[0]; rate = s.average_rate
    try:
        for f in c.decode(video=0):
            if n < first: h.update(np.ascontiguousarray(f.to_ndarray(format='rgb24')).tobytes())
            n += 1
    finally: c.close()
    return dict(frames=n, first17_sha256=h.hexdigest(), average_rate=str(rate))


# ---------------------------------------------------------------- encode interface ----------------------------------------------------------------
def enc_ctx_fn():
    """xapp_x1b.enc_ctx exactly as written (taken from its source by AST and run with its constants NC, P), without importing that module's data layer"""
    if 'enc_ctx' not in SECTION:
        src = open(S5 + '/xapp_x1b.py', encoding='utf-8').read(); fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'enc_ctx'][0]
        ns = dict(NC=NC, P=P); exec(compile(ast.Module(body=[fn], type_ignores=[]), 'xapp_x1b.py:enc_ctx', 'exec'), ns)
        SECTION['enc_ctx'] = ns['enc_ctx']; SECTION['enc_ctx_source_sha256'] = hashlib.sha256(ast.get_source_segment(src, fn).encode()).hexdigest()
    return SECTION['enc_ctx']


def encode_prefix(smp, pf, torch):
    """PrefixFrames -> rows (1260, 96) float32 CPU tensor without a gradient graph; only the 17 prefix frames reach the encoder (its padding is frame 16)"""
    import numpy as np
    if not isinstance(pf, PrefixFrames): raise Refused('only PrefixFrames can be encoded (no other frame source)')
    R2B = _module('h_prefix_r2b_core')
    try: r = R2B.encode_nograd(torch, enc_ctx_fn(), smp, np.array(pf.array()))
    except R2B.R2.Refused as e: raise Refused(str(e))
    if tuple(r.shape) != ROWS_SHAPE or r.dtype != torch.float32 or not bool(torch.isfinite(r).all()): raise Refused('encoded rows %s %s (finite (1260, 96) float32 required)' % (tuple(r.shape), r.dtype))
    return r


def write_prefix_cache(out_dir, seg, arrays, meta):
    """the only cache this module writes: one prefix's clean base-VAE rows (key 'rows', (1260, 96) float32) + its meta json; any other key, dtype, shape or
    source is refused (no feature of a trainable module is ever cached); never overwritten -> sha256 of the npz"""
    import numpy as np
    if set(arrays) != set(CACHE_KEYS): raise Refused('cache keys %s: only %s may be cached' % (sorted(arrays), list(CACHE_KEYS)))
    r = arrays['rows']
    if not isinstance(r, np.ndarray) or r.shape != ROWS_SHAPE or r.dtype != np.float32 or not np.isfinite(r).all(): raise Refused('cached rows must be finite (1260, 96) float32')
    if meta.get('source') != 'base_vae' or not isinstance(meta.get('encoder_identity_sha256'), str) or not HEX64.match(meta['encoder_identity_sha256']):
        raise Refused('only clean base-VAE latents may be cached (source %r, encoder identity %r)' % (meta.get('source'), meta.get('encoder_identity_sha256')))
    if not HEX64.match(str(meta.get('frames_sha256', ''))): raise Refused('the cache record must name the frames it encodes (frames_sha256)')
    base = os.path.join(out_dir, '%s__%s' % (seg['dataset'], seg['stem'])); p, pj = base + '.npz', base + '.json'
    if os.path.lexists(p) or os.path.lexists(pj): raise Refused('exists (never overwritten): %s' % p)
    tmp = base + '.tmp%d.npz' % os.getpid(); np.savez(tmp, rows=r); os.replace(tmp, p); h = sha256_file(p)
    rec = dict(meta, key=list(segment_key(seg)), label=seg['label'], npz=os.path.basename(p), npz_sha256=h, rows_shape=list(ROWS_SHAPE), rows_dtype='float32')
    tj = pj + '.tmp%d' % os.getpid()
    with open(tj, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    os.replace(tj, pj); return h


# ---------------------------------------------------------------- read guard ----------------------------------------------------------------------
class ReadGuard:
    """builtins.open allow-list for the real-data modes: reads only of declared files or under declared folders, writes only under the output folder;
    a refused path raises before anything is read (latent caches, checkpoints, undeclared files). Imports do not go through builtins.open"""
    def __init__(self, files=(), dirs=(), out=None):
        self.files = {os.path.realpath(p) for p in files}; self.dirs = [os.path.realpath(d) for d in dirs]; self.out = os.path.realpath(out) if out else None; self.log = []; self._orig = None

    def allowed(self, p, write):
        if write: return self.out is not None and (p == self.out or p.startswith(self.out + os.sep))
        if any(h in p for h in FORBIDDEN_HINTS): return False
        return p in self.files or any(p.startswith(d + os.sep) for d in self.dirs)

    def __enter__(self):
        self._orig = builtins.open
        def guarded(file, mode='r', *a, **k):
            p = os.path.realpath(os.fspath(file)) if not isinstance(file, int) else file; w = any(c in mode for c in 'wax+')
            if isinstance(p, int) or not self.allowed(p, w): self.log.append(('refused', str(p))); raise Refused('read guard: %s %s refused' % ('write' if w else 'read', p))
            self.log.append(('write' if w else 'read', p)); return self._orig(file, mode, *a, **k)
        builtins.open = guarded; return self

    def __exit__(self, *e): builtins.open = self._orig


# ---------------------------------------------------------------- verify72 (CPU, real, no VAE) -----------------------------------------------------
def verify72(a, declared=None, dw=DW):
    """lock + manifest + two readers + an independent full decode count + trace on the 72 prefixes; controls: a deliberate latent-cache read and a
    frame-17 request must be refused. No VAE, no pixels written."""
    import numpy as np
    if os.path.lexists(a.out): print('CVP_REFUSED output exists:', a.out); return 2
    rep = dict(status='REFUSED', problems=[], producer='clean_video_prefix.py', script_sha256=sha256_file(os.path.abspath(__file__)))
    t0 = time.time(); preload()
    try:
        g0 = ReadGuard(files=[a.split, a.smoke])
        with g0: segs, lock, S = lock_split(a.split, a.split_sha256, a.smoke, a.smoke_sha256)
        rep.update(lock=lock, n_train=sum(1 for s in segs if s['label'] == 'train'), n_val=sum(1 for s in segs if s['label'] == 'val'),
                   identity=[dict(label=s['label'], dataset=s['dataset'], run=s['run'], camera=s['camera'], stem=s['stem']) for s in segs])
        mf = [os.path.join(dw, S['inputs'][k]['path']) for k in MANIFEST_KEY.values()]; tj = [os.path.join(dw, SETS[d], 'time.json') for d in SETS]
        with ReadGuard(files=mf + tj): man = manifest_check(dw, segs, S, declared)
        vids = {s['stem']: os.path.join(dw, SETS[s['dataset']], s['mp4']) for s in segs}
        per = []; probs = []
        with ReadGuard(files=list(vids.values())) as g:
            for s in segs:
                try:
                    pf = read_prefix_frames(vids[s['stem']]); fd = full_decode_count(vids[s['stem']])
                    if fd['frames'] != NF: raise Refused('%s: %d frames in the video (107 required)' % (s['stem'], fd['frames']))
                    if fd['first17_sha256'] != pf.meta['frames_sha256']: raise Refused('%s: the prefix differs from the first 17 frames of a full decode' % s['stem'])
                    try: pf[NPRE]; probs.append('%s: frame 17 was returned' % s['stem'])
                    except Refused: pass
                    per.append(dict(key=list(segment_key(s)), label=s['label'], video_sha256=sha256_file(vids[s['stem']]), frames_sha256=pf.meta['frames_sha256'],
                                    returned_frames=pf.meta['returned_frames'], source_frames=man[s['stem']]['src17'], packets_beyond_prefix=pf.meta['packets_beyond_prefix'],
                                    max_packet_frame=pf.meta['max_packet_frame'], pict_types=pf.meta['pict_types'], full_decode=fd, readers_equal=True))
                except Refused as e: probs.append(str(e))
            ctrl = {}
            for name, p in (('latent_cache', os.path.join(dw, SETS['mt3sub30'], 'lpd', 'lat_full.npy')), ('checkpoint', os.path.join(dw, 'runs', 'lpd-s5', 'g1-main-8k', 'ckpt_best.pt'))):
                try:
                    with open(p, 'rb'): ctrl[name] = 'NOT REFUSED'                     # builtins.open, i.e. the guard; never np.load on a real cache
                except Refused: ctrl[name] = 'refused before reading'
        bad_ctrl = [k for k, v in ctrl.items() if v != 'refused before reading']
        if bad_ctrl: probs.append('controls not refused: %s' % bad_ctrl)
        rep.update(status='OK' if not probs and len(per) == N_TRAIN + N_VAL else 'REFUSED', problems=probs, segments=per, controls=ctrl,
                   decoder_read_ahead=dict(segments_with_packets_beyond_prefix=sum(1 for x in per if x['packets_beyond_prefix']), max_packet_frame=max([x['max_packet_frame'] or 0 for x in per] or [None])),
                   opened=len(g.log), seconds=round(time.time() - t0, 1),
                   note='frames decoded from the original videos only; no VAE; returned frames 0..16 vs packets the decoder fed beyond them are reported apart')
    except Refused as e:
        rep['problems'].append(str(e))
    fd_ = os.open(a.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd_, 'w') as f: json.dump(rep, f, indent=1, sort_keys=True)
    print('CVP_VERIFY72 %s | segments %d | problems %d -> %s' % (rep['status'], len(rep.get('segments', [])), len(rep['problems']), a.out), flush=True)
    return 0 if rep['status'] == 'OK' else 7


def main():
    if sys.argv[1:] == ['--selftest']:
        import selftest_clean_video_prefix_cpu as ST
        return ST.main()
    ap = argparse.ArgumentParser(); ap.add_argument('--verify72', action='store_true'); ap.add_argument('--split'); ap.add_argument('--split-sha256'); ap.add_argument('--smoke')
    ap.add_argument('--smoke-sha256'); ap.add_argument('--out'); a = ap.parse_args()
    if not (a.verify72 and a.split and a.smoke and a.out and os.path.isabs(a.out)): ap.error('--selftest, or --verify72 --split F --split-sha256 H --smoke F --smoke-sha256 H --out <new json, absolute>')
    return verify72(a)


if __name__ == '__main__': sys.path.insert(0, HERE); sys.exit(main())
