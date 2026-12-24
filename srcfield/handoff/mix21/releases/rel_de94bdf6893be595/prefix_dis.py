#!/usr/bin/env python3
"""mix21/prefix_dis.py -- session 1 (2026-12-20): PREFIX-ONLY state inputs for the mix21 round, from the verified DIS tracker of
srcfield/lpd/wisa_tracks.py (imported unchanged: start_points, chain, token_stat, gmed; DIS MEDIUM, forward-backward check, 16 points per token,
median >= 4 live points). Input is ONLY the 17 context frames (17, 384, 672, 3) uint8 -- there is no later frame in memory, so the tracker
physically cannot read the future (the backward chain 16 -> 0 is wisa_tracks' `history`, read at frames 12, 8, 4, 0).

Per clip:
  hist (252, 4, 2) tokens = P(f) - P(16) at f = 12, 8, 4, 0 (train_dyn.load_gt's convention, the same field as clean_geometry's hist);
  hist_valid (252, 4); glob_hist (4, 2) = median over valid tokens (camera estimate).
Bodies (deterministic, prefix only): a token is a moving body candidate when valid at all 4 history frames and its camera-compensated
  displacement at frame 0, |hist[:, 3] - glob_hist[3]|, exceeds MOV_THR = 0.15 token; candidates are taken by decreasing motion with a
  non-maximum suppression of Chebyshev distance < 2 tokens, at most BMAX = 8. A clip with no moving token has B = 0 (no R rows, the branch
  gets a zero-body context -- the bidit20 rule for clips without a body).
  q (B, 2) = token centre (x + 0.5, y + 0.5) in token units (the 4 x 4 lattice's centroid); carrier_b0 = y * 21 + x (= pst_render.body_tokens'
  centre token of q); kin_raw (B, 10) = [hist / 2 (8), q / (21, 12)] (pst_data.kin_raw / clean_geometry's formula).
ph_ref (B, 28, 2): session 2's FROZEN geometry-A head (clean_ph_ref_smoke_v1, fit 'val' = all 64 old training runs, job 1541599; formula of
  clean_ph_ref.predict / assemble: ((X - mu) / sd) @ W + b on X = kin_raw[:, :8], k = 0 is q bitwise). Its 64 fit runs are not in mix21's pool.
Modes: selftest (CPU, synthetic) | verify_wisa <n> (CPU job: reproduce wisa_tracks' stored hist on real WISA block-a clips from frames 0..16 only)."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, hashlib
import numpy as np, cv2
cv2.setNumThreads(1)
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))
sys.path.insert(0, DW + '/srcfield/lpd')
import wisa_tracks as WT                     # constants H, W, REF = 16, HF = (12, 8, 4, 0), GH, GW, P; functions used unchanged
PHREF_SUMMARY = DW + '/runs/lpd-a/clean_ph_ref_smoke_v1/summary.json'
PHREF_SUMMARY_SHA = None                     # pinned by the job script (env MIX21_PHREF_SUMMARY_SHA)
NPRE, MOV_THR, BMAX, NMS = 17, 0.15, 8, 2
assert WT.REF == 16 and tuple(WT.HF) == (12, 8, 4, 0) and (WT.GH, WT.GW, WT.P) == (12, 21, 252)


def grey_of(frames):
    return [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames]


def prefix_hist(seq):
    """seq: EXACTLY 17 grey frames (clip frames 0..16) -> hist (252, 4, 2), hist_valid (252, 4), glob_hist (4, 2)"""
    if len(seq) != NPRE: raise ValueError('prefix_hist takes exactly the 17 context frames, got %d' % len(seq))
    seq = tuple(seq); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); cache = {}
    def flows(a, b):
        if not (0 <= a < NPRE and 0 <= b < NPRE): raise IndexError('frame outside the prefix requested: %d -> %d' % (a, b))
        if (a, b) not in cache: cache[(a, b)] = dis.calc(seq[a], seq[b], None)
        return cache[(a, b)]
    p0 = WT.start_points(); a0 = np.ones(len(p0), bool)
    hp, hl = WT.chain(list(seq), flows, list(range(WT.REF - 1, -1, -1)), a0, p0); sel = [WT.REF - 1 - f for f in WT.HF]
    Hd, Hv, _, _ = WT.token_stat(hp[sel] - p0[None], hl[sel])                          # (P, 4, 2), (P, 4)
    return Hd.astype(np.float32), Hv, WT.gmed(Hd, Hv).astype(np.float32)


def bodies(hist, hv, gh):
    ok = hv.all(1); m = np.linalg.norm(hist[:, 3] - gh[3][None], axis=-1); m = np.where(ok, m, 0.0)
    order = [int(i) for i in np.argsort(-m, kind='stable') if m[i] > MOV_THR]; pick = []
    for i in order:
        y, x = divmod(i, WT.GW)
        if all(max(abs(y - yy), abs(x - xx)) >= NMS for yy, xx in (divmod(j, WT.GW) for j in pick)): pick.append(i)
        if len(pick) >= BMAX: break
    pick = np.array(pick, np.int64); y, x = pick // WT.GW, pick % WT.GW
    q = np.stack([x + 0.5, y + 0.5], 1).astype(np.float32) if len(pick) else np.zeros((0, 2), np.float32)
    hb = hist[pick] if len(pick) else np.zeros((0, 4, 2), np.float32)
    kin = np.concatenate([hb.reshape(len(pick), 8) / 2.0, q / np.array([WT.GW, WT.GH], np.float32)], 1).astype(np.float32) if len(pick) else np.zeros((0, 10), np.float32)
    return dict(tokens=pick, q=q, carrier_b0=pick.copy(), kin_raw=kin, motion=m[pick].astype(np.float32) if len(pick) else np.zeros(0, np.float32), B=int(len(pick)))


def load_head(path=PHREF_SUMMARY, sha=None):
    raw = open(path, 'rb').read(); h = hashlib.sha256(raw).hexdigest()
    if sha and h != sha: raise RuntimeError('ph_ref summary sha differs: %s' % h)
    S = json.loads(raw); f = S['fits']['val']; par = {k: np.asarray(f[k], np.float64) for k in ('mu', 'sd', 'W', 'b')}
    assert par['W'].shape == (8, 54) and par['mu'].shape == (8,) and par['b'].shape == (54,), {k: v.shape for k, v in par.items()}
    return par, h


def ph_ref_of(par, q, kin):
    """clean_ph_ref.predict + assemble (float64 head, float32 result, k = 0 is q bitwise)"""
    if len(q) == 0: return np.zeros((0, 28, 2), np.float32)
    disp = (((np.asarray(kin[:, :8], np.float64) - par['mu']) / par['sd']) @ par['W'] + par['b']).reshape(len(q), 27, 2)
    ph = np.empty((len(q), 28, 2), np.float32); ph[:, 0] = q; ph[:, 1:] = (q[:, None, :].astype(np.float64) + disp).astype(np.float32)
    assert np.isfinite(ph).all() and np.array_equal(ph[:, 0], q); return ph


def state_of(frames17, par):
    if frames17.shape != (NPRE, WT.H, WT.W, 3) or frames17.dtype != np.uint8: raise ValueError('need (17, 384, 672, 3) uint8, got %s %s' % (frames17.shape, frames17.dtype))
    hist, hv, gh = prefix_hist(grey_of(frames17)); b = bodies(hist, hv, gh); b['ph_ref'] = ph_ref_of(par, b['q'], b['kin_raw'])
    b.update(glob_hist=gh, hist_valid_share=float(hv.mean())); return b


def selftest():
    ok = []
    def case(n, g, info=''): ok.append((n, bool(g))); print('%s %s %s' % ('ok' if g else 'FAIL', n, info), flush=True)
    rng = np.random.default_rng(1); bg = cv2.GaussianBlur(rng.integers(0, 255, (WT.H, WT.W, 3)).astype(np.uint8), (0, 0), 2.0)
    obj = cv2.GaussianBlur(rng.integers(0, 255, (64, 64, 3)).astype(np.uint8), (0, 0), 1.0)
    fr = []
    for t in range(NPRE):
        f = bg.copy(); x0 = 200 + 3 * t; f[150:214, x0:x0 + 64] = obj; fr.append(f)        # an object moving right 3 px / frame on a static background
    fr = np.stack(fr); hist, hv, gh = prefix_hist(grey_of(fr)); b = bodies(hist, hv, gh)
    case('static_background_glob_zero', float(np.abs(gh).max()) < 0.05, gh[3].tolist())
    case('moving_body_found', b['B'] >= 1 and all(6 <= t % WT.GW <= 9 and 4 <= t // WT.GW <= 6 for t in b['tokens'][:1]), b['tokens'][:3].tolist())
    if b['B']: case('hist_sign_convention', abs(float(hist[b['tokens'][0], 3, 0]) + 48 / 32) < 0.2, float(hist[b['tokens'][0], 3, 0]))
    try: prefix_hist(grey_of(np.concatenate([fr, fr[:1]]))); case('refuses_18_frames', False)
    except ValueError: case('refuses_18_frames', True)
    st = np.repeat(fr[:1], NPRE, 0); h2, v2, g2 = prefix_hist(grey_of(st)); b2 = bodies(h2, v2, g2); case('static_clip_zero_bodies', b2['B'] == 0)
    par = dict(mu=np.zeros(8), sd=np.ones(8), W=np.zeros((8, 54)), b=np.tile([0.5, -0.25], 27).astype(np.float64))
    ph = ph_ref_of(par, b['q'], b['kin_raw']); case('ph_ref_k0_is_q_and_shift', b['B'] == 0 or (np.array_equal(ph[:, 0], b['q']) and np.allclose(ph[:, 5] - b['q'], [0.5, -0.25])))
    case('kin_layout', b['B'] == 0 or np.allclose(b['kin_raw'][:, 8:], b['q'] / np.array([21, 12])) and np.allclose(b['kin_raw'][:, :8], hist[b['tokens']].reshape(-1, 8) / 2))
    case('carrier_is_centre_token', b['B'] == 0 or all(int(c) == int(np.floor(q[1])) * 21 + int(np.floor(q[0])) for c, q in zip(b['carrier_b0'], b['q'])))
    bad = [n for n, g in ok if not g]; print('PREFIXDIS_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def verify_wisa(n):
    """wisa_tracks stored hist (data/wisa/nat/a/lpd/tracks.npz) vs prefix_hist on frames 0..16 decoded by wisa_tracks.read_grey's reader"""
    root = DW + '/data/wisa/nat/a'; z = np.load(root + '/lpd/tracks.npz'); stems = [str(s) for s in z['stems']]
    if stems != json.load(open(root + '/lpd/stems.json'))['stems']: raise RuntimeError('tracks.npz row order differs from stems.json')
    Hs, Vs = z['hist'], z['hist_valid']; res = []
    for i, s in enumerate(stems[:n]):
        seq, fps = WT.read_grey('%s/clips/%s.mp4' % (root, s)); h, v, g = prefix_hist(seq[:NPRE])
        res.append(dict(stem_index=i, equal_hist=bool(np.array_equal(h, Hs[i])), equal_valid=bool(np.array_equal(v, Vs[i])), max_abs=float(np.abs(h - Hs[i]).max())))
    allok = all(r['equal_hist'] and r['equal_valid'] for r in res)
    print('PREFIXDIS_VERIFY_WISA %s %d clips %s' % ('OK' if allok else 'DIFF', len(res), json.dumps(res[:4])), flush=True); return allok, res


if __name__ == '__main__':
    if sys.argv[1:2] == ['selftest']: sys.exit(0 if selftest() else 3)
    if sys.argv[1:2] == ['verify_wisa']: sys.exit(0 if verify_wisa(int(sys.argv[2]))[0] else 8)
    sys.exit(2)
