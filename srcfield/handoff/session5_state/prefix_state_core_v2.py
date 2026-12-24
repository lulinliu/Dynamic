#!/usr/bin/env python3
"""prefix_state_core_v2.py -- session 5: STRICT-PREFIX state inputs of the six P-series arms, minimal diagnostic path (NOTE_prefix_state_core_v2.md;
v2 of prefix_state_core.py, which stays as evidence: the lead's static review found that v1's check_src used np.diff, which wraps around on
narrow unsigned integers (uint8), so a SRC and a declared mapping misordered the same way, or with an out-of-range middle entry, passed. v2
checks each side apart (1-D, 17 integer entries, every entry in range), compares the order with Python ints (no narrow-integer subtraction),
refuses the same object passed as both SRC and declared mapping, refuses bool / str camera values and checks that J0 and every projected or
kinematic float are finite;
design NOTE_strict_prefix_inference_six_arms.md + _ADD1; the lead's approval of 2026-12-13 01:25): camera J0 = the static camera JSON, carrier
B0 = the centre token. refit16 / B1 and the image-encoding / mirror inputs are isolated interfaces that refuse (not implemented / not verified).
Separate from the existing (locked) scheme: own producer and outputs; nothing here is evidence about the existing scheme, nor the reverse.
The ONLY inputs of prefix_inputs: the set's actual SRC[:17] (it must equal the declared mapping's first 17 entries), the physics row ids (0..n-1
in physics order), the COM of those rows at exactly those 17 source frames (float64, (n, 17, 3), finite) and the static camera entry
(cameras_<scene>.json[run][camera]). No file is read here; no old table (gt.npz, its calib, owner, the frame-16 masks, the simulator labels) and
no full-length array that is masked afterwards is accepted (shape and type are checked).
Rebuilt with the ORIGINAL formulas, applied to the prefix only:
  grouping     gt_tracks.bodies_of, called as is, on the 17 prefix frames (1 mm, greedy against the representatives: NOT transitive)
  camera J0    simgt_labels.projection = (fx WR, cx WR, -fx WR, cy HR); the formula is copied because that module reads the set's time.json at
               import; the self-test compares it with the original function's own source
  projection   gt_tracks.project_tok, called as is: P16 (nb, 17, 2) float32 token units, ok16 (nb, 17) in front
  kinematics   train_dyn.load_gt's formulas on frames 0..16: q = P16[:, 16]; hist = P16[:, 16 - 4 j] - q (j = 1..4); qm = in front at 16, inside
               [0, 21] x [0, 12] at 16 and in front at every frame 0..16; hist = 0 where not qm; v0 = |hist[:, 0]| / 4 (torch float32)
  carrier B0   pst_render.body_tokens without a mask: token cy * 21 + cx of the clamped q (int truncation), valid bodies only (-1 otherwise)
Truth matching (evaluation side, independent of inference): match_truth pairs a truth body with a prefix body only when their FULL member sets of
physics rows are equal. The 1 mm grouping is not transitive, so the two partitions can cross: neither nesting nor a representative-row shortcut
is assumed (selftest truth.1 shows a crossing produced by bodies_of itself).
Not verified / not quantified here: the image encoding and mirror inputs (isolated, refuse); how often the six arms met the centre fallback in
training (train_p used centre tokens for clips without a frame-16 mask; that share was not measured)."""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, HERE)
import gt_tracks as GT, h_prefix_r2_core as R2

Refused = R2.Refused
PRODUCER = 'strict_prefix_core_v2'
NPRE, REF, NSRC = 17, 16, 150
QW, QH, PIX_W, PIX_H = 21, 12, 1920, 1080
assert (QW, QH, REF, PIX_W, PIX_H) == (GT.GW, GT.GH, GT.REF, GT.WR, GT.HR), 'gt_tracks constants changed'
NOT_VERIFIED = ['image encoding (latents) and mirror inputs: isolated interfaces, not verified as strict prefix; not used by J0 + B0',
                'share of centre-token carriers the six arms met in training: not quantified',
                'camera J0 (static JSON) differs from the refit J the arms were trained with; size pending session 2 Q1 / Q0']


# ---------------------------------------------------------------- input checks (time, row identity, order, shape, dtype)
def ints17(x, what, n_src=NSRC):
    """one side: 1-D, exactly 17 integer entries (not bool), every entry in 0..n_src-1, strictly increasing; compared as Python ints (no
    arithmetic in the array's own, possibly narrow, integer type) -> list of Python ints"""
    a = np.asarray(x)
    if a.ndim != 1 or len(a) != NPRE: raise Refused('%s must hold exactly the 17 prefix source frames (got shape %s)' % (what, a.shape))
    if a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.integer): raise Refused('%s indices must be integers (got %s)' % (what, a.dtype))
    v = [int(t) for t in a.tolist()]
    out = [t for t in v if not 0 <= t < n_src]
    if out: raise Refused('%s indices outside [0, %d): %s' % (what, n_src, out))
    if not all(b > a_ for a_, b in zip(v, v[1:])): raise Refused('%s indices must be strictly increasing (time order)' % what)
    return v


def check_src(src17, declared, n_src=NSRC):
    """SRC and the declared mapping, each checked on its own, then equal entry by entry; the declared mapping must come from an independent
    source (the set's pinned time.json in a real run); passing the very same object twice is refused (equal copies cannot be told apart here)"""
    if src17 is declared: raise Refused('the declared mapping must come from an independent source (the same object was passed as SRC and as declared mapping)')
    s, d = ints17(src17, 'SRC', n_src), ints17(declared, 'the declared mapping', n_src)
    if s != d: raise Refused("SRC differs from the set's declared mapping (its first 17 entries)")
    return s


def check_com(com16):
    if not isinstance(com16, np.ndarray): raise Refused('COM must be a numpy array (got %s)' % type(com16).__name__)
    if com16.dtype != np.float64: raise Refused('COM must be float64, the dtype of the original grouping (got %s)' % com16.dtype)
    if com16.ndim != 3 or com16.shape[0] < 1 or com16.shape[1] != NPRE or com16.shape[2] != 3: raise Refused('COM must be (rows, 17, 3): only the 17 prefix source frames (got %s)' % (com16.shape,))
    if not np.isfinite(com16).all(): raise Refused('COM holds non-finite values')
    return com16


def check_rows(rows, n):
    r = np.asarray(rows)
    if r.ndim != 1 or not np.issubdtype(r.dtype, np.integer): raise Refused('row ids must be a 1-D integer array')
    if len(r) != n or not (r == np.arange(n)).all(): raise Refused('row ids must be the physics rows 0..n-1 in physics order (got a permutation, a subset or other ids)')
    return r


def camera_j0(cam_json):
    """simgt_labels.projection (the original expression on the original values): (fx WR, cx WR, -fx WR, cy HR)"""
    try: fx, fy = cam_json['focal_length']; cx, cy = cam_json['principal_point']
    except (TypeError, KeyError, ValueError): raise Refused('the static camera entry needs focal_length (2 numbers) and principal_point (2 numbers)')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) for v in (fx, fy, cx, cy)): raise Refused('camera values must be numbers (not bool, str or other types)')
    if not all(math.isfinite(float(v)) for v in (fx, fy, cx, cy)) or not fx > 0: raise Refused('the static camera entry is not finite or has a focal length <= 0')
    J = np.array([fx * PIX_W, cx * PIX_W, -fx * PIX_W, cy * PIX_H])
    if not (np.isfinite(J.astype(np.float64)).all() and J[0] > 0 and J[2] < 0): raise Refused('J0 is not a valid finite projection')
    return J


# ---------------------------------------------------------------- the original formulas on the prefix
def kin_prefix(P16, ok16):
    """train_dyn.load_gt's q / hist / qm / v0 on frames 0..16 of one clip"""
    import torch
    p0 = P16[:, REF]; inf = ok16[:, REF] & (p0[:, 0] >= 0) & (p0[:, 0] <= QW) & (p0[:, 1] >= 0) & (p0[:, 1] <= QH) & ok16[:, :REF + 1].all(1)
    q = np.array(p0, np.float32); hist = np.stack([P16[:, REF - 4 * j] - p0 for j in (1, 2, 3, 4)], 1).astype(np.float32); hist[~inf] = 0
    v0 = (torch.from_numpy(hist)[:, 0].norm(dim=-1) / 4).numpy()
    return q, hist, v0, inf


def carrier_b0(q, qm):
    """pst_render.body_tokens with no frame-16 mask (owner -1 everywhere): the centre token of every valid body; -1 for the others"""
    out = np.full(len(q), -1, np.int64)
    for j in np.nonzero(qm)[0]:
        cx = int(min(max(float(q[j, 0]), 0.0), QW - 1e-3)); cy = int(min(max(float(q[j, 1]), 0.0), QH - 1e-3)); out[j] = cy * QW + cx
    return out


def prefix_inputs(src17, declared_src, rows, com16, cam_json):
    """the only entry: checks, then grouping -> J0 -> projection -> kinematics -> B0 carriers (all arrays of this clip)"""
    src = check_src(src17, declared_src); com16 = check_com(com16); r = check_rows(rows, com16.shape[0]); J0 = camera_j0(cam_json)
    r2b, reps = GT.bodies_of(com16); P16, ok16 = GT.project_tok(com16[reps], J0); q, hist, v0, qm = kin_prefix(P16, ok16)
    if not all(np.isfinite(x).all() for x in (P16, q, hist, v0)): raise Refused('non-finite projection or kinematics (camera or COM out of the representable range)')
    return dict(producer=PRODUCER, mode=dict(camera='J0: static camera JSON', carrier='B0: centre token'), src17=src, n_rows=int(len(r)), r2b=r2b, reps=reps, J0=J0,
                P16=P16, ok16=ok16, q=q, hist=hist, v0=v0, qm=qm, carrier_b0=carrier_b0(q, qm), not_verified=list(NOT_VERIFIED))


# ---------------------------------------------------------------- truth matching (evaluation side; independent of inference)
def partition(r2b):
    r = np.asarray(r2b)
    if r.ndim != 1 or not np.issubdtype(r.dtype, np.integer) or (r < 0).any(): raise Refused('a row -> body array of non-negative integers is needed')
    return {int(b): frozenset(np.nonzero(r == b)[0].tolist()) for b in np.unique(r)}


def match_truth(r2b_truth, r2b_prefix):
    """pairs {truth body: prefix body} only where the two member sets of physics rows are EQUAL; the rest is listed as unmatched on each side
    (splits, merges and crossings alike; the 1 mm grouping is not transitive, so no nesting is assumed)"""
    if len(r2b_truth) != len(r2b_prefix): raise Refused('the two groupings must cover the same physics rows')
    T, Pp = partition(r2b_truth), partition(r2b_prefix); inv = {m: p for p, m in Pp.items()}
    pairs = {t: inv[m] for t, m in T.items() if m in inv}
    return dict(pairs=pairs, truth_unmatched=sorted(set(T) - set(pairs)), prefix_unmatched=sorted(set(Pp) - set(pairs.values())), n_rows=len(r2b_truth))


# ---------------------------------------------------------------- isolated interfaces (refuse: not part of the minimal diagnostic path)
def camera_refit16(*a, **k):
    raise Refused('camera refit16: interface only (refit on the 5 prefix label frames); not implemented until session 2 Q1 / Q0 decide the camera path')


def carrier_b1(*a, **k):
    raise Refused('carrier B1: interface only (frame-16 position rule with moved-so-far); not implemented in the minimal diagnostic path')


def latents_prefix(*a, **k):
    raise Refused('image encoding: isolated interface, NOT verified as strict prefix (smoke 1529532 covers 8 training clips of one encoder path only)')


def mirror_prefix(*a, **k):
    raise Refused('mirror inputs: isolated interface, NOT verified as strict prefix')
