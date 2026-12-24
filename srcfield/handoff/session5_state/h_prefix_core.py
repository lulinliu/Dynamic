#!/usr/bin/env python3
"""h_prefix_core.py -- session 5: pure helpers of the prefix-only probe (PREREG_h_interaction_probe.md). numpy only; no model, no file I/O.
Every input that a helper may use as a FEATURE or for SELECTION is a prefix quantity (frames 0..16): q (frame 16), hist (frames 12 / 8 / 4 / 0
relative to frame 16), qm, v0 = |P[12] - P[16]| / 4. Future arrays (d, val, ok and positions after frame 16) enter only label_class(), which
returns a TARGET and is never called by the extraction.
  population      U = qm & v0 <= 0.015 (all initially slow bodies, true negatives included); U' adds |hist| <= TAU at frames 0..12
  label_class     timed t (first frame 1..68 with |d| > 0.5 while valid) / never (valid through 68; band if max |d| in (0.25, 0.5]) /
                  lost_left / lost_occluded (first invalid frame outside the near band / inside it with ok False) / no_valid
  prefix_geometry per-body vector from q, hist, v0 only (positions and 4-frame differences); pairwise features from frame-16 positions
  mw_perm / mx_partner   the two mismatch controls (cyclic shift within a clip, never a fixed point; partner run of the same scene)
  stratified_sample      proportional allocation by scene, largest remainder, RandomState(seed); excluded runs never drawn
  fingerprint / dup_pairs   rigid-motion invariant initial-state fingerprint (sorted pairwise distances of the frame-0 3D centres)"""
import hashlib, json
import numpy as np

V_SLOW, HOR, THR, BAND_LO, TAU = 0.015, 68, 0.5, 0.25, 0.25
GW, GH, NEARPAD = 21, 12, 2.0
LABEL_FIELDS = ('lab', 'label', 'labels', 'onset', 'onset_true', 'd', 'val', 'cls', 'dmax', 'b_onset', 'b_agent', 'b_moved', 'tg', 'targets')


def population(qm, v0, hist, strict=False):
    """qm (Q,) bool, v0 (Q,), hist (Q, 4, 2) prefix offsets -> (Q,) bool"""
    m = np.asarray(qm, bool) & (np.asarray(v0, float) <= V_SLOW)
    if strict: m = m & (np.linalg.norm(np.asarray(hist, float), axis=-1) <= TAU).all(-1)
    return m


def label_class(d, val, near, ok):
    """TARGET only. d (90, 2) displacement from frame 16, val (90,) prefix validity, near (90,) inside [-2, GW+2] x [-2, GH+2], ok (90,) tracker ok
    -> dict(cls, t, maxdisp, band)"""
    d, val, near, ok = np.asarray(d, float), np.asarray(val, bool), np.asarray(near, bool), np.asarray(ok, bool)
    if not val[0]: return dict(cls='no_valid', t=None, maxdisp=None, band=False)
    nd = np.linalg.norm(d[:HOR], axis=-1); mv = (nd > THR) & val[:HOR]
    if mv.any(): return dict(cls='timed', t=int(np.argmax(mv)) + 1, maxdisp=float(nd[val[:HOR]].max()), band=False)
    mx = float(nd[val[:HOR]].max()) if val[:HOR].any() else 0.0
    if val[HOR - 1]: return dict(cls='never', t=None, maxdisp=mx, band=bool(BAND_LO < mx <= THR))
    f0 = int(np.argmin(val[:HOR]))
    return dict(cls='lost_left' if not near[f0] else ('lost_occluded' if not ok[f0] else 'lost_other'), t=None, maxdisp=mx, band=False)


def prefix_geometry(q, hist, v0):
    """q (B, 2), hist (B, 4, 2) = P[16 - 4(j + 1)] - P[16], v0 (B,) -> (B, 19): q / (GW, GH) (2), hist / 2 (8), the four 4-frame velocities
    0->4, 4->8, 8->12, 12->16 (8), v0 (1); prefix only"""
    q, hist, v0 = np.asarray(q, float), np.asarray(hist, float), np.asarray(v0, float); B = len(q)
    pos = np.concatenate([hist[:, ::-1], np.zeros((B, 1, 2))], 1)
    vel = np.diff(pos, axis=1) / 4.0
    return np.concatenate([q / np.array([GW, GH]), hist.reshape(B, 8) / 2.0, vel.reshape(B, 8), v0[:, None]], 1)


def pair_geometry(q, hist):
    """(B, B, 7) for body i (row) seen from j (column): relative position at frame 16 (2), distance, log distance, relative velocity over
    12->16 (2), closing speed; prefix only"""
    q, hist = np.asarray(q, float), np.asarray(hist, float); v = -hist[:, 0] / 4.0
    rp = q[None] - q[:, None]; dist = np.linalg.norm(rp, axis=-1); rv = v[None] - v[:, None]
    close = -(rp * rv).sum(-1) / np.maximum(dist, 1e-6)
    return np.concatenate([rp, dist[..., None], np.log(dist[..., None] + 1e-3), rv, close[..., None]], -1)


def mw_perm(n):
    """fixed cyclic shift i -> i + 1 mod n; None for n < 2 (a shift cannot mismatch anything)"""
    return None if n < 2 else [(i + 1) % n for i in range(n)]


def mx_partner(clips, scene_of, run_of, seed):
    """{clip: partner clip}: another clip of the same scene and a DIFFERENT run, fixed by seed; clips without a partner -> None"""
    rs = np.random.RandomState(seed); out = {}
    by = {}
    for c in clips: by.setdefault(scene_of[c], []).append(c)
    for c in sorted(clips):
        cand = [x for x in by[scene_of[c]] if run_of[x] != run_of[c]]
        out[c] = int(cand[rs.randint(len(cand))]) if cand else None
    return out


def stratified_sample(clips, scene_of, n, seed, exclude=()):
    """proportional allocation by scene (largest remainder), uniform within a scene with RandomState(seed) -> (sorted list, sha256)"""
    ex = set(exclude); pool = sorted(c for c in clips if c not in ex); by = {}
    for c in pool: by.setdefault(scene_of[c], []).append(c)
    if n > len(pool): raise ValueError('sample of %d from %d runs' % (n, len(pool)))
    sc = sorted(by); quota = {s: n * len(by[s]) / len(pool) for s in sc}; take = {s: int(np.floor(quota[s])) for s in sc}
    for s in sorted(sc, key=lambda s: (-(quota[s] - take[s]), s))[:n - sum(take.values())]: take[s] += 1
    rs = np.random.RandomState(seed); pick = []
    for s in sc: pick += [by[s][i] for i in sorted(rs.choice(len(by[s]), take[s], replace=False))]
    pick = sorted(pick); return pick, hashlib.sha256(json.dumps(pick).encode()).hexdigest()


def fingerprint(com0):
    """com0 (N, 3) frame-0 centres -> (N, sorted pairwise distances): invariant to rotation, translation and object order"""
    c = np.asarray(com0, float); n = len(c)
    if n < 2: return n, np.zeros(0)
    d = np.linalg.norm(c[:, None] - c[None], axis=-1)[np.triu_indices(n, 1)]; return n, np.sort(d)


def fp_diff(a, b):
    """max |difference| of two fingerprints with the same object count, else inf"""
    if a[0] != b[0]: return float('inf')
    return float(np.abs(a[1] - b[1]).max()) if len(a[1]) else 0.0


def dup_pairs(fp_a, fp_b, tol):
    """fp_a / fp_b {run: fingerprint} -> sorted list of (run_a, run_b, max diff) with diff <= tol (run_a != run_b)"""
    out = []
    for ra, fa in fp_a.items():
        for rb, fb in fp_b.items():
            if ra == rb: continue
            x = fp_diff(fa, fb)
            if x <= tol: out.append((ra, rb, x))
    return sorted(out)


def no_label_keys(keys):
    """raise if an output about to be written carries a label-like field"""
    bad = [k for k in keys if str(k).split('/')[-1] in LABEL_FIELDS]
    if bad: raise ValueError('label-like keys in a prefix output: %s' % bad)
    return True
