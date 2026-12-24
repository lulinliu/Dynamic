#!/usr/bin/env python3
"""piq_common.py -- piq_bidi20 (session 6, 2026-12-20): CPU parts of the EVALUATION-ONLY Physics-IQ Verified entry for the formal bidit20 arms
(bi / uni). Nothing here trains, tunes, calibrates or selects anything; no Physics-IQ file is read by any training-side code.

  items()            the 198 take-1 samples (descriptions_base.csv of the benchmark repo: scenario, category, generated_video_name) and the Verified
                     30 FPS CONDITIONING clip of each (split-videos/conditioning/30FPS) -- the only Physics-IQ pixels the generation side may open
  GenGuard           generation-side read guard: refuses (open / io.open / os.open / np.load / av.open / cv2.VideoCapture) every path of the test side
                     (split-videos/testing, video-masks, full-videos, switch-frames, take-2, the project's derived PIQ caches) and logs every
                     data/physiq path that was opened
  read_conditioning  the last 17 frames of the 30 FPS conditioning clip (t = -16/30 .. 0 s; the last one is the switch frame), mapped to the bidit
                     grid 384 x 672 like the project's 'nat' clips (scale 384 / H, INTER_AREA, centre crop to 672 columns)
  prefix_geometry    PREFIX-ONLY geometry on 17 frames (no simulator here, so no instance mask / COM): one node per token whose point, placed at the
                     token centre in frame 16, is tracked BACKWARD through frames 15..0 with OpenCV DIS optical flow (forward-backward check per step);
                     valid = tracked over the WHOLE prefix (frames 16..0) and inside the view -- no future frame, no future validity (the old
                     piq_pred valid[:, :, 0] = frame 17 is NOT used). Fields exactly in the format of session 2's clean_geometry (prefix_state_core_v2):
                     q = frame-16 position (tokens), hist = p(f) - p(16) at frames 12, 8, 4, 0 (tokens), v0 = |hist[0]| / 4, rows = every valid node
                     (cap 0, as in training; training clips had 3..294 bodies), kin_raw = [hist / 2 (8), q / (21, 12)], carrier_b0 = centre token
  ph_ref_head        session 2's frozen ph_ref ridge head (clean_ph_ref, fit 'val' = all 64 training runs; mu, sd, W, b from its summary.json, pinned
                     by the ph_ref.npz sha256 the formal model uses) applied unchanged: ((kin_raw[:, :8] - mu) / sd) @ W + b, float64; k = 0 is q
  proto_map          protocol.to_protocol (h3eval_ctx, protocol-v1) of [17 context + 150 generated] at 30 FPS, t0 = -16/30: 80 frames at 16 FPS,
                     nearest native frame j = floor(1.875 k + 16.5) (k = 1..80 -> j = 18..166; no frame used twice, no context frame), 324 x 576
CPU only; numpy, cv2, av."""
import os, re, io, sys, csv, json, glob, math, hashlib, builtins
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
PQ = DW + '/data/physiq'; VER = PQ + '/physics-IQ-benchmark-verified'; COND = VER + '/split-videos/conditioning/30FPS'
DESC = PQ + '/physics-IQ-benchmark/descriptions/best_practice/descriptions_base.csv'
PHREF_DIR = DW + '/runs/lpd-a/clean_ph_ref_smoke_v1'; PHREF_SHA = '654a56e33a4e7e9098ecef9fff2d9bcaff97d3f09a00b2dc380b4ece47969043'   # = train_short.PH_REF_SHA
PROTO_DIR = DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx'
NPRE, NC, P, H, W, GH, GW, TOK, FPS = 17, 5, 252, 384, 672, 12, 21, 32.0, 30.0
NGEN_W1, NKEEP_W2 = 90, 60                                              # 90 + 60 = 150 generated frames = 5.0 s at 30 FPS
TAG = 'piq_bidi20/v1'
FORBID = (r'/split-videos/testing', r'/video-masks', r'/full-videos', r'/switch-frames', r'take-2', r'orig-take2', r'/runs/lpd-piq', r'/data/physiq/(clips|nat|lpd)/',
          r'/data/physiq/piq_(set|checks)', r'/physics-IQ-benchmark/(full-videos|split-videos|video-masks|switch-frames)')


class Refused(Exception):
    pass


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def sha256_bytes(b): return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with builtins.open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- items
def items(desc=DESC, cond=COND):
    out = []
    with builtins.open(desc, newline='') as f:
        for r in csv.DictReader(f):
            sid = int(r['scenario'][:4])
            if sid > 198: continue
            a = r['scenario'][:-4].split('_'); assert len(a) == 4 and a[2] == 'take-1', r['scenario']
            fs = sorted(glob.glob('%s/%04d_conditioning-videos_30FPS_%s_take-1_*.mp4' % (cond, sid, a[1])))
            if len(fs) != 1: raise Refused('conditioning clip of %04d: %s' % (sid, fs))
            out.append(dict(sid=sid, view=a[1], scen=a[3], cat=r['category'], name=r['generated_video_name'], cond=fs[0]))
    if len(out) != 198 or len({o['sid'] for o in out}) != 198 or len({o['scen'] for o in out}) != 66: raise Refused('expected 198 take-1 samples of 66 scenarios, got %d' % len(out))
    return sorted(out, key=lambda o: o['sid'])


# ---------------------------------------------------------------- generation-side read guard
class GenGuard:
    """refuses the test side; logs data/physiq reads. Enter AFTER the model is loaded (weights are not under data/physiq anyway)."""
    def __init__(self): self.log, self.refused, self._saved = [], [], None

    def check(self, p):
        try: s = os.path.realpath(os.fspath(p))
        except TypeError: return
        for rx in FORBID:
            if re.search(rx, s): self.refused.append(s); raise Refused('generation read guard: %s is a test-side path' % s)
        if '/data/physiq/' in s: self.log.append(s)

    def __enter__(self):
        import av, cv2
        o = dict(open=builtins.open, io_open=io.open, os_open=os.open, np_load=np.load, av_open=av.open, cap=cv2.VideoCapture)
        g = self
        def w_open(f, *a, **k): g.check(f); return o['open'](f, *a, **k)
        def w_ioopen(f, *a, **k): g.check(f); return o['io_open'](f, *a, **k)
        def w_osopen(f, *a, **k): g.check(f); return o['os_open'](f, *a, **k)
        def w_npload(f, *a, **k):
            if isinstance(f, (str, bytes, os.PathLike)): g.check(f)
            return o['np_load'](f, *a, **k)
        def w_avopen(f, *a, **k):
            if isinstance(f, (str, bytes, os.PathLike)): g.check(f)
            return o['av_open'](f, *a, **k)
        def w_cap(f=None, *a, **k):
            if isinstance(f, (str, bytes, os.PathLike)): g.check(f)
            return o['cap'](f, *a, **k) if f is not None else o['cap']()
        builtins.open, io.open, os.open, np.load, av.open, cv2.VideoCapture = w_open, w_ioopen, w_osopen, w_npload, w_avopen, w_cap
        self._saved = o; return self

    def __exit__(self, *exc):
        import av, cv2
        o = self._saved; builtins.open, io.open, os.open, np.load, av.open, cv2.VideoCapture = o['open'], o['io_open'], o['os_open'], o['np_load'], o['av_open'], o['cap']


# ---------------------------------------------------------------- conditioning clip -> 17 prefix frames on the bidit grid
def to_grid(fr):
    """(n, h0, w0, 3) uint8 -> (n, 384, 672, 3): scale 384 / h0 (INTER_AREA), centre crop to 672 columns (the 'nat' clips' mapping)"""
    import cv2
    n, h0, w0, _ = fr.shape; w1 = int(round(w0 * H / h0))
    if w1 < W: raise Refused('frame too narrow after scaling: %d < %d' % (w1, W))
    x0 = (w1 - W) // 2; out = np.empty((n, H, W, 3), np.uint8)
    for i in range(n): out[i] = cv2.resize(fr[i], (w1, H), interpolation=cv2.INTER_AREA)[:, x0:x0 + W]
    return out, dict(src_hw=[int(h0), int(w0)], scaled_w=w1, crop_x0=x0)


def read_conditioning(path):
    import av
    if not path.startswith(COND + '/') or not path.endswith('.mp4'): raise Refused('not a Verified 30 FPS conditioning clip: %s' % path)
    c = av.open(path); s = c.streams.video[0]; rate = float(s.average_rate); fr = [f.to_ndarray(format='rgb24') for f in c.decode(video=0)]; c.close()
    if abs(rate - 30.0) > 1e-3: raise Refused('%s: %.3f FPS, 30 expected' % (path, rate))
    if len(fr) < NPRE: raise Refused('%s: only %d frames' % (path, len(fr)))
    raw = np.stack(fr[-NPRE:]); g, mp = to_grid(raw)
    meta = dict(cond_file=os.path.basename(path), cond_sha256=sha256_file(path), cond_frames=len(fr), cond_fps=rate, used_src_frames=list(range(len(fr) - NPRE, len(fr))),
                t_used_s=[round((i - (len(fr) - 1)) / FPS, 4) for i in range(len(fr) - NPRE, len(fr))], frames17_sha256=sha256_bytes(np.ascontiguousarray(g).tobytes()), **mp)
    return g, meta


# ---------------------------------------------------------------- prefix-only geometry (token nodes)
def _bilinear(flow, pts):
    """flow (H, W, 2), pts (N, 2) pixel (x, y) -> (N, 2) bilinear, border-clamped"""
    x = np.clip(pts[:, 0], 0, W - 1.001); y = np.clip(pts[:, 1], 0, H - 1.001); x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); ax = (x - x0)[:, None]; ay = (y - y0)[:, None]
    f = flow; return (f[y0, x0] * (1 - ax) * (1 - ay) + f[y0, x0 + 1] * ax * (1 - ay) + f[y0 + 1, x0] * (1 - ax) * ay + f[y0 + 1, x0 + 1] * ax * ay)


def token_centres_px():
    yy, xx = np.meshgrid(np.arange(GH), np.arange(GW), indexing='ij'); return np.stack([(xx.ravel() + 0.5) * TOK, (yy.ravel() + 0.5) * TOK], 1).astype(np.float64)   # (252, 2), token p = y * 21 + x


def prefix_geometry(frames17, fb_tol=1.0, fb_rel=0.05):
    """frames17 (17, 384, 672, 3) uint8 -> dict of the clean_geometry prefix fields (+ the raw backward tracks). Uses ONLY these 17 frames."""
    import cv2
    fr = np.asarray(frames17)
    if fr.shape != (NPRE, H, W, 3) or fr.dtype != np.uint8: raise Refused('prefix_geometry needs (17, 384, 672, 3) uint8, got %s %s' % (fr.shape, fr.dtype))
    cv2.setNumThreads(1); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fr]
    p = np.zeros((NPRE, P, 2), np.float64); p[16] = token_centres_px(); ok = np.ones(P, bool); fberr = np.zeros((NPRE, P))
    for f in range(16, 0, -1):
        back = dis.calc(gray[f], gray[f - 1], None); fwd = dis.calc(gray[f - 1], gray[f], None)
        d = _bilinear(back, p[f]); p[f - 1] = p[f] + d
        rt = p[f - 1] + _bilinear(fwd, p[f - 1]); e = np.linalg.norm(rt - p[f], axis=1); fberr[f - 1] = e
        inside = (p[f - 1][:, 0] >= 0) & (p[f - 1][:, 0] <= W - 1) & (p[f - 1][:, 1] >= 0) & (p[f - 1][:, 1] <= H - 1)
        ok &= inside & (e <= fb_tol + fb_rel * np.linalg.norm(d, axis=1))
    tok = p / TOK                                                                                 # token units, (x, y)
    q = tok[16].astype(np.float32); hist = np.stack([tok[16 - 4 * j] - tok[16] for j in (1, 2, 3, 4)], 1).astype(np.float32)   # (252, 4, 2): frames 12, 8, 4, 0
    v0 = (np.linalg.norm(hist[:, 0], axis=1) / 4.0).astype(np.float32); qm = ok.copy()
    rows = np.nonzero(qm)[0].astype(np.int64)
    kin = np.concatenate([hist[rows].reshape(len(rows), 8) / 2.0, q[rows] / np.array([GW, GH], np.float32)], 1).astype(np.float32)
    cb = np.full(P, -1, np.int64)
    for j in rows: cx = int(min(max(float(q[j, 0]), 0.0), GW - 1e-3)); cy = int(min(max(float(q[j, 1]), 0.0), GH - 1e-3)); cb[j] = cy * GW + cx
    pre = dict(rows=rows, q=q[rows], kin_raw=kin, carrier_b0=cb[rows])
    raw = dict(tracks_px=p.astype(np.float32), fb_err_px=fberr.astype(np.float32), valid=qm, v0=v0, hist=hist)
    return pre, raw


# ---------------------------------------------------------------- frozen ph_ref head (session 2, fit 'val' = all 64 training runs)
def load_ph_ref_head(d=PHREF_DIR, pin=PHREF_SHA):
    if sha256_file(d + '/ph_ref.npz') != pin: raise Refused('ph_ref.npz is not the pinned product the formal model uses')
    with builtins.open(d + '/summary.json') as f: S = json.load(f)
    if S.get('ph_ref_sha256') != pin: raise Refused('ph_ref summary does not record the pinned npz')
    v = S['fits']['val']; par = dict(mu=np.asarray(v['mu'], np.float64), sd=np.asarray(v['sd'], np.float64), W=np.asarray(v['W'], np.float64), b=np.asarray(v['b'], np.float64))
    if par['mu'].shape != (8,) or par['W'].shape != (8, 54) or par['b'].shape != (54,) or len(v['runs']) != 64: raise Refused('ph_ref fit val malformed')
    return par, dict(fit='val', runs=len(v['runs']), n_rows=v['n_rows'], lam=v['lam'], summary_code=S.get('code_sha256'))


def ph_ref_head(par, kin_raw, q):
    X = np.asarray(kin_raw, np.float64)[:, :8]; disp = (((X - par['mu']) / par['sd']) @ par['W'] + par['b']).reshape(len(X), 27, 2)
    q = np.asarray(q, np.float32); ph = np.empty((len(q), 28, 2), np.float32); ph[:, 0] = q; ph[:, 1:] = (q[:, None, :].astype(np.float64) + disp).astype(np.float32)
    return ph


# ---------------------------------------------------------------- mapping to the scorer's layout
def proto_map(ctx17, gen150):
    if PROTO_DIR not in sys.path: sys.path.insert(0, PROTO_DIR)
    import protocol as PR
    full = np.concatenate([np.asarray(ctx17), np.asarray(gen150)], 0)
    if full.shape != (NPRE + NGEN_W1 + NKEEP_W2, H, W, 3): raise Refused('proto_map: %s' % (full.shape,))
    x, info = PR.to_protocol(full, FPS, 'piq', t0=-16.0 / FPS, orig_hw=PR.PIQ_ORIG_HW, return_info=True)
    if not info['complete'] or info['n_repeated'] != 0 or info['idx_first'] < NPRE or x.shape != (80, 324, 576, 3): raise Refused('protocol mapping incomplete / repeated: %s' % info)
    return x, dict(info, protocol_version=PR.VERSION)


def write_proto(path, x):
    if PROTO_DIR not in sys.path: sys.path.insert(0, PROTO_DIR)
    import protocol as PR
    PR.write_video(path, x, fps=16)
