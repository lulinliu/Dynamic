#!/usr/bin/env python3
"""h_prefix_r2_core.py -- session 5: CPU-testable helpers of the r2 pure-prefix extraction and of its training-run leak / resource smoke
(PLAN_h_prefix_leak_smoke_r2.md). numpy / json / hashlib only; no torch, no model, no data at import time.
  load_link       the ONLY link to the CPU state audit: train_sample.json (800-run list, folds, same-origin groups) and state_audit.json (the 83
                  validation IDs with their four flags, the measured test access) of the v3 output (1528492, hashes pinned); never a denominator file
  feature_view    the per-clip arrays the feature path may see: q, qm, hist, v0 (frames 0..16); any other key (d, val, dep, cls, ...) stops
  pick_smoke      per data source (mt3sub30, nvx30) n training runs of the 800 list, stratified by scene; each with a donor run (same source and
                  scene, different run, different same-origin group) whose frames 17..106 replace the clip's own in the suffix test
  frame edits     splice_suffix / zero_suffix / noise_suffix (same 107-frame shape, frames >= 17 only), bright (one prefix frame)
  decode_traced   the first 17 frames and the packets the decoder consumed to produce them (PyAV interface, injectable for tests)
  run folder      open_run / part_done / write_part / finalize: fixed output folder with an identity checked on restart, per-clip files written
                  atomically and never overwritten, orphans moved aside (never deleted), a sha256 manifest of every output at the end
  Meter           wall time and peak memory per stage (clock and memory functions injected)
  verdicts        verdict_prefix (path P) and verdict_whole (path F)"""
import os, json, hashlib
import numpy as np
import h_prefix_core as HC

NPRE, NFULL = 17, 107
ALLOW_FEATURES = ('q', 'qm', 'hist', 'v0')
AUDIT_VERSIONS = ('h_prefix_state_audit_v3',)
V3_DIR = 'runs/lpd-s5/h_probe/state_audit_v3'                       # job 1528492 (M112); the only state audit the extraction may read
V3_PINS = {'train_sample.json': 'f30f24edbe31700360ea8826ce9cdf5a31aebd5ce943f5024771bec4f2d70409',
           'state_audit.json': 'fd3b0493dc333f5fb2b0645b7f06e98a8f4bc979d8213dd673b0624443d7ac06'}
FLAGS = ('suspected_dup', 'unresolved', 'unverifiable', 'unchecked')
SOURCES = ('mt3sub30', 'nvx30')


class Refused(Exception):
    pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def canon(obj): return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str)
def canon_sha(obj): return hashlib.sha256(canon(obj).encode()).hexdigest()


def test_measured(A):
    """measured test access recorded by the state audit: v3 access levels 2-3, v2 physics reads; absent -> Refused"""
    acc = A.get('access')
    if isinstance(acc, dict) and isinstance(acc.get('test_measured_levels_2_3'), dict): return int(sum(acc['test_measured_levels_2_3'].values())) + int(acc.get('test_selected', 0))
    if 'test_runs_read_measured' in A: return int(A['test_runs_read_measured'])
    raise Refused('the state audit has no measured test access')


def load_link(audit_dir, n_train=800, n_val=83, pins=None):
    """state-audit output -> list + flags only (reads train_sample.json and state_audit.json, nothing else); pins {file name: sha256} -> each file
    must have that hash (the jobs pass V3_PINS)"""
    if not os.path.isdir(audit_dir): raise Refused('state-audit output missing: %s' % audit_dir)
    ft, fs = os.path.join(audit_dir, 'train_sample.json'), os.path.join(audit_dir, 'state_audit.json')
    for f in (ft, fs):
        if not os.path.isfile(f): raise Refused('missing: %s' % f)
    if pins is not None:
        bad = [os.path.basename(f) for f in (ft, fs) if sha256_file(f) != pins.get(os.path.basename(f))]
        if bad: raise Refused('not the pinned state-audit output: %s' % bad)
    T, A = json.load(open(ft)), json.load(open(fs))
    if A.get('version') not in AUDIT_VERSIONS: raise Refused('state-audit version %r not accepted' % A.get('version'))
    st = list(T.get('stems', []))
    if len(st) != n_train or len(set(st)) != n_train or st != sorted(st): raise Refused('training list: %d stems, %d distinct, sorted %s' % (len(st), len(set(st)), st == sorted(st)))
    if hashlib.sha256(json.dumps(st).encode()).hexdigest() != T.get('stems_sha256'): raise Refused('training list hash')
    fo = T.get('folds', {}); og = T.get('origin_group', {})
    if set(st) - set(fo): raise Refused('runs without a fold: %s' % sorted(set(st) - set(fo))[:3])
    vt = A.get('val_table', [])
    if len(vt) != n_val or len(set(r['stem'] for r in vt)) != n_val or len(set(int(r['clip']) for r in vt)) != n_val: raise Refused('validation table: %d rows' % len(vt))
    if any(set(FLAGS) - set(r) for r in vt): raise Refused('validation table without the four flags')
    if set(st) & set(r['stem'] for r in vt): raise Refused('training and validation lists overlap')
    if test_measured(A) != 0: raise Refused('the state audit measured test access: %d' % test_measured(A))
    return dict(train=st, train_sha=T['stems_sha256'], folds={s: fo[s] for s in st}, origin={s: og.get(s, s) for s in st},
                val=[r['stem'] for r in vt], val_clip={r['stem']: int(r['clip']) for r in vt}, val_flags={r['stem']: {k: bool(r[k]) for k in FLAGS} for r in vt},
                audit_version=A['version'], files={os.path.basename(f): sha256_file(f) for f in (ft, fs)})


class FeatureView(dict):
    """prefix fields only; a missing key stops (no silent default, get() included)"""
    def __missing__(self, k): raise Refused('field %r is not in the feature path (prefix fields only: %s)' % (k, ', '.join(ALLOW_FEATURES)))
    def get(self, k, default=None): return self[k]


def feature_view(g, allow=ALLOW_FEATURES):
    miss = [k for k in allow if k not in g]
    if miss: raise Refused('prefix fields missing: %s' % miss)
    return FeatureView({k: g[k] for k in allow})


def pick_smoke(train, source_of, scene_of, run_of, origin, n_per_source, seed, sources=SOURCES):
    """per source n clips of the list stratified by scene (h_prefix_core.stratified_sample, seed); donor: same source and scene, different run,
    different same-origin group, RandomState(seed + 1) over the sorted candidates in clip order; none -> Refused"""
    out = []; rs = np.random.RandomState(seed + 1)
    for src in sources:
        pool = sorted(s for s in train if source_of[s] == src)
        if len(pool) < n_per_source: raise Refused('source %s: %d runs in the list, %d asked' % (src, len(pool), n_per_source))
        pick, _ = HC.stratified_sample(pool, scene_of, n_per_source, seed)
        for s in pick:
            cand = sorted(x for x in pool if scene_of[x] == scene_of[s] and run_of[x] != run_of[s] and origin.get(x, x) != origin.get(s, s))
            if not cand: raise Refused('no donor run for %s (source %s, scene %s)' % (s, src, scene_of[s]))
            out.append(dict(stem=s, source=src, scene=scene_of[s], donor=cand[rs.randint(len(cand))]))
    return out


def check_full(x, shape):
    if x.dtype != np.uint8 or x.shape != (NFULL,) + tuple(shape) + (3,): raise Refused('full clip %s %s, expected (%d, %s, 3) uint8' % (x.shape, x.dtype, NFULL, tuple(shape)))
    return x


def splice_suffix(full, donor):
    if full.shape != donor.shape: raise Refused('donor shape %s != %s' % (donor.shape, full.shape))
    y = full.copy(); y[NPRE:] = donor[NPRE:]; return y


def zero_suffix(full): y = full.copy(); y[NPRE:] = 0; return y
def noise_suffix(full, seed): y = full.copy(); y[NPRE:] = np.random.RandomState(seed).randint(0, 256, y[NPRE:].shape).astype(np.uint8); return y


def bright(fr, k, delta=16):
    if not 0 <= k < NPRE: raise Refused('positive control frame %d outside the prefix' % k)
    y = fr.copy(); y[k] = np.clip(y[k].astype(np.int16) + delta, 0, 255).astype(np.uint8); return y


def decode_traced(container, n=NPRE, fps=30):
    """container: an open PyAV container or an object with its interface (streams.video[0].average_rate / .time_base; demux(stream) -> packets
    with .pts and .decode() -> frames with .pts, .pict_type, .to_ndarray(format=)). Decodes until n frames are out -> (frames (n, H, W, 3) uint8,
    trace: frame indices (relative to the first frame out) of the packets fed, those beyond the prefix, picture types of the n frames)"""
    s = container.streams.video[0]
    if s.average_rate != fps: raise Refused('not %d fps (%s)' % (fps, s.average_rate))
    tb = s.time_base; ix = lambda pts: None if pts is None else int(round(float(pts * tb) * fps))
    fed, frames, types, outi = [], [], [], []
    for pk in container.demux(s):
        fed.append(ix(pk.pts))
        for f in pk.decode():
            if len(frames) < n: frames.append(f.to_ndarray(format='rgb24')); types.append(str(f.pict_type)); outi.append(ix(f.pts))
        if len(frames) >= n: break
    if len(frames) < n: raise Refused('only %d frames decoded' % len(frames))
    if None in outi or [i - outi[0] for i in outi] != list(range(n)): raise Refused('decoded frames are not consecutive in order: %s' % outi)
    rel = [None if p is None else p - outi[0] for p in fed]; known = [p for p in rel if p is not None]
    return np.stack(frames), dict(packets_fed=rel, max_packet_frame=max(known) if known else None, packets_beyond_prefix=sorted(p for p in known if p >= n), pict_types=types)


def _atomic(path, write):
    if os.path.exists(path): raise Refused('exists (never overwritten): %s' % path)
    tmp = '%s.tmp%d' % (path, os.getpid())
    with open(tmp, 'wb') as f: write(f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path, obj): _atomic(path, lambda f: f.write(json.dumps(obj, indent=1, default=str).encode()))
def atomic_npz(path, arrays): _atomic(path, lambda f: np.savez(f, **arrays))


def open_run(out, identity):
    """fixed output folder: new -> created with identity.json; existing -> its identity must be equal (canonical JSON) -> (identity sha, restarted)"""
    f = os.path.join(out, 'identity.json'); sid = canon_sha(identity)
    if not os.path.exists(out): os.makedirs(out); atomic_json(f, dict(identity, identity_sha256=sid)); return sid, False
    if not os.path.isfile(f): raise Refused('output folder without identity.json: %s' % out)
    old = json.load(open(f)); osid = old.pop('identity_sha256', None)
    if canon(old) != canon(identity) or osid != sid: raise Refused('identity differs from the existing run in %s' % out)
    return sid, True


def part_paths(out, stage, key): return os.path.join(out, '%s_%s.json' % (stage, key)), os.path.join(out, '%s_%s.npz' % (stage, key))


def part_done(out, sid, stage, key):
    """a stage's per-clip json is the commit mark: absent -> False (an orphan npz is moved to out/orphans/, never deleted); present -> it must carry
    this identity, complete=True and (with an npz) the npz's sha256, else Refused"""
    fj, fz = part_paths(out, stage, key)
    if not os.path.exists(fj):
        if os.path.exists(fz):
            od = os.path.join(out, 'orphans'); os.makedirs(od, exist_ok=True); k = len(os.listdir(od)); os.replace(fz, os.path.join(od, '%s.%d' % (os.path.basename(fz), k)))
        return False
    r = json.load(open(fj))
    if r.get('identity_sha256') != sid or r.get('complete') is not True: raise Refused('foreign or incomplete part: %s' % fj)
    if r.get('npz_sha256') is not None and (not os.path.exists(fz) or sha256_file(fz) != r['npz_sha256']): raise Refused('npz of %s missing or changed' % fj)
    return True


def write_part(out, sid, stage, key, rec, arrays=None):
    fj, fz = part_paths(out, stage, key); rec = dict(rec, identity_sha256=sid, complete=True, npz_sha256=None)
    if arrays is not None: atomic_npz(fz, arrays); rec['npz_sha256'] = sha256_file(fz)
    atomic_json(fj, rec); return rec


def finalize(out, sid, keys, stages, summary):
    """every stage part present -> summary.json and MANIFEST.sha256 (identity, every part, the summary), both never overwritten"""
    miss = [(st, k) for st in stages for k in keys if not part_done(out, sid, st, k)]
    if miss: raise Refused('parts missing: %s' % miss[:4])
    atomic_json(os.path.join(out, 'summary.json'), dict(summary, identity_sha256=sid))
    names = ['identity.json'] + sorted(n for n in os.listdir(out) if n.split('_', 1)[0] in stages and (n.endswith('.json') or n.endswith('.npz'))) + ['summary.json']
    _atomic(os.path.join(out, 'MANIFEST.sha256'), lambda f: f.write(''.join('%s  %s\n' % (sha256_file(os.path.join(out, n)), n) for n in names).encode()))
    return names


class Meter:
    """wall time and peak memory per stage: with m('encode_full'): ... ; clock, peak, reset injected (time.time, torch.cuda.max_memory_allocated,
    torch.cuda.reset_peak_memory_stats)"""
    def __init__(self, clock, peak=lambda: 0, reset=lambda: None): self.clock, self.peak, self.reset, self.rec = clock, peak, reset, {}
    def __call__(self, name): return _Stage(self, name)


class _Stage:
    def __init__(self, m, name): self.m, self.name = m, name
    def __enter__(self): self.m.reset(); self.t = self.m.clock(); return self
    def __exit__(self, *e):
        r = self.m.rec.setdefault(self.name, dict(n=0, sec=0.0, peak_bytes=0)); r['n'] += 1; r['sec'] += self.m.clock() - self.t; r['peak_bytes'] = max(r['peak_bytes'], int(self.m.peak()))
        return False


def project(per_call_sec, counts):
    """seconds for a planned run: sum over operations of (mean seconds per call) x (number of calls); an operation without a measurement -> Refused"""
    miss = [k for k in counts if k not in per_call_sec]
    if miss: raise Refused('no measurement for %s' % miss)
    return float(sum(per_call_sec[k] * counts[k] for k in counts))


def verdict_prefix(lat_floor, lat_pos, h_floor, h_pos):
    """path P: every positive control moves the latents and h beyond the path's own repeat floor -> (seen, blind controls)"""
    blind = [k for k in sorted(lat_pos) if not lat_pos[k] > lat_floor] + ['h:%s' % k for k in sorted(h_pos) if not h_pos[k] > h_floor]
    return not blind, blind


def verdict_whole(lat_floor, lat_suffix, future_moved, h_floor, h_suffix, fut_floor):
    """path F: every replaced future must move the future rows beyond their own repeat floor (fut_floor: the replacement took effect) and leave the
    prefix rows and h within path F's own repeat floor (lat_floor, h_floor) -> (clean, effective, findings)"""
    ineff = [k for k in sorted(future_moved) if not future_moved[k] > fut_floor]; dep = [k for k in sorted(lat_suffix) if lat_suffix[k] > lat_floor] + ['h:%s' % k for k in sorted(h_suffix) if h_suffix[k] > h_floor]
    return not dep, not ineff, dict(suffix_dependence=dep, ineffective_replacement=ineff)
