#!/usr/bin/env python3
"""phase1_preview20/rgb_check.py -- session 5 (2026-12-20): the INDEPENDENT RGB departure check of Phase 1 (does a body leave its frame-16
place?), measured on pixels only and VALIDATED against the simulator truth on the REAL videos before it is used on generated films.

Feature (no model, no latent): for body b with frame-16 position q (tokens; pixel centre = 32 q), radius r (px):
  s_b,r(f) = RMS over the disc pixels and RGB of (frame f - frame 16) of the SAME video, f = 0..106 (a disc with < MINPX pixels inside the
  image -> NaN: undeterminable, kept as missing, never dropped).
  score S_b,r = max over clip frames 17..84 (offsets 1..68 = cls's horizon) of the 3-frame running median of s_b,r.
Truth (validation only): moved = cls > 0 (clean_geometry_v1: > 0.25 token by offset 68).
REAL videos = the accepted latents of the run (prefix rows 1541731 + future rows 1541904 through train_short.RealData) decoded by the same VAE
as every generated film (the codec path is shared; the true clip pixels are never read).
Calibration (rule fixed before any number): the 50 train runs NOT in the run list's 14; bodies in frame (margin 0.5 token). Grid radius in
RADII, threshold over the calibration scores; choose (r, tau) by the best balanced accuracy (ties: smaller r, then smaller tau).
Validation: the 14 chosen runs' real videos with that (r, tau): balanced accuracy, sensitivity, specificity, AUC, by cls; VALIDATED iff balanced
accuracy >= 0.75 and AUC >= 0.8 (else the detector is reported as not validated and its film labels as unverified).
Modes: selftest (synthetic; last line RGBCHK_SELFTEST_OK <n> checks) | real (GPU: decode + features + calibration -> new folder)."""
import os, sys, json, csv, time, gc, hashlib, argparse, traceback
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))); S5 = DW + '/srcfield/handoff/session5_state'
VERSION = 'phase1_preview20/rgb_check_v1'
SELF = 'srcfield/handoff/session5_state/phase1_preview20/rgb_check.py'
RADII = (4, 6, 8, 12, 16)
MINPX, TOKPX, H, W, NF, F16, F_END = 12, 32.0, 384, 672, 107, 16, 84
MARGIN = 0.5
VALID_BACC, VALID_AUC = 0.75, 0.8
OUT_ROOT = DW + '/runs/lpd-s5/phase1_preview20/'


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def disc_index(cx, cy, r):
    """pixel indices (ys, xs) of the disc of radius r around pixel (cx, cy), clipped to the image"""
    x0, x1, y0, y1 = max(0, int(np.floor(cx - r))), min(W, int(np.ceil(cx + r)) + 1), max(0, int(np.floor(cy - r))), min(H, int(np.ceil(cy + r)) + 1)
    if x0 >= x1 or y0 >= y1: return np.zeros(0, np.int64), np.zeros(0, np.int64)
    yy, xx = np.mgrid[y0:y1, x0:x1]; m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r; return yy[m], xx[m]


def departure(frames, q, radii=RADII):
    """frames (NF, H, W, 3) uint8; q (B, 2) tokens -> s (B, NF, len(radii)) float32 RMS vs frame 16 inside each disc (NaN if < MINPX px)"""
    fr = np.asarray(frames); assert fr.shape == (NF, H, W, 3) and fr.dtype == np.uint8, fr.shape
    out = np.full((len(q), NF, len(radii)), np.nan, np.float32); ref = fr[F16].astype(np.float32)
    for b, (qx, qy) in enumerate(np.asarray(q, np.float64)):
        for j, r in enumerate(radii):
            ys, xs = disc_index(qx * TOKPX, qy * TOKPX, r)
            if len(ys) < MINPX: continue
            d = fr[:, ys, xs, :].astype(np.float32) - ref[ys, xs, :][None]; out[b, :, j] = np.sqrt((d * d).mean(axis=(1, 2)))
    return out


def med3(v):
    """3-frame running median along the last axis (the two end frames kept as they are), NaN kept"""
    v = np.asarray(v, np.float64); o = v.copy()
    if v.shape[-1] >= 3: o[..., 1:-1] = np.median(np.stack([v[..., :-2], v[..., 1:-1], v[..., 2:]], -1), -1)
    return o


def score(s, f0=F16 + 1, f1=F_END):
    """s (..., NF, R) -> (..., R) max over frames f0..f1 of the running median (NaN if all NaN)"""
    m = med3(np.moveaxis(s, -2, -1))[..., f0:f1 + 1]
    with np.errstate(all='ignore'):
        return np.where(np.isnan(m).all(-1), np.nan, np.nanmax(np.where(np.isnan(m), -np.inf, m), -1))


def auc(pos, neg):
    """Mann-Whitney AUC with ties as 1/2; None if a side is empty"""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    if not len(pos) or not len(neg): return None
    a = np.concatenate([pos, neg]); order = np.argsort(a, kind='mergesort'); ranks = np.empty(len(a)); i = 0; sa = a[order]
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1; i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bacc(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    se = float((pred & y).sum() / y.sum()) if y.sum() else None; sp = float((~pred & ~y).sum() / (~y).sum()) if (~y).sum() else None
    return (None if se is None or sp is None else (se + sp) / 2), se, sp


def calibrate(S, y):
    """S (N, R) scores (NaN = missing), y (N,) bool -> dict(r index, tau, bacc) best over radii and thresholds (ties: smaller r, smaller tau)"""
    best = None
    for j in range(S.shape[1]):
        ok = ~np.isnan(S[:, j]); s, t = S[ok, j], y[ok]
        for tau in np.unique(s):
            b, se, sp = bacc(t, s > tau)
            if b is None: continue
            k = (-b, j, float(tau))
            if best is None or k < best[0]: best = (k, dict(r_index=j, radius=RADII[j], tau=float(tau), bacc=b, sens=se, spec=sp, n=int(ok.sum())))
    return best[1] if best else None


def inframe(q, m=MARGIN): return (q[:, 0] >= m) & (q[:, 0] <= 21 - m) & (q[:, 1] >= m) & (q[:, 1] <= 12 - m)


# ---------------------------------------------------------------- self-test
def selftest():
    ok = []

    def case(n, g, info=''):
        ok.append((n, bool(g))); print('CASE %s %s %s' % (n, 'ok' if g else 'FAIL', info), flush=True)
    rng = np.random.default_rng(3); fr = np.full((NF, H, W, 3), 100, np.uint8); fr += rng.integers(0, 3, fr.shape, dtype=np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    for f in range(NF):                                                                          # a still square at token (5, 5); a mover from (12, 6) leaving after frame 30
        fr[f][(abs(xx - 160) <= 8) & (abs(yy - 160) <= 8)] = 220
        cx = 384 + (0 if f <= 30 else 4 * (f - 30)); fr[f][(abs(xx - cx) <= 8) & (abs(yy - 192) <= 8)] = 30
    s = departure(fr, np.array([[5.0, 5.0], [12.0, 6.0], [30.0, 6.0]]))
    S = score(s)
    case('still_low_mover_high', S[0, 2] < 3 and S[1, 2] > 50, str(np.round(S[:2], 2).tolist()))
    case('offscreen_body_is_nan', bool(np.isnan(s[2]).all()) and bool(np.isnan(S[2]).all()))
    case('frame16_is_zero', float(np.nanmax(s[:2, F16])) == 0.0)
    v = np.array([[0, 0, 100, 0, 0, 0, 0]], np.float64); case('median_removes_one_frame_flicker', float(med3(v).max()) == 0.0, str(med3(v)))
    s2 = np.zeros((1, NF, 1)); s2[0, 90:, 0] = 50; case('score_ignores_frames_after_84', float(score(s2)[0, 0]) == 0.0)
    case('auc_known', auc([3, 4], [1, 2]) == 1.0 and auc([1], [1]) == 0.5 and auc([], [1]) is None)
    Sc = np.array([[0.1, 1.0], [0.2, 2.0], [5.0, 0.5], [6.0, 3.0]]); yc = np.array([False, False, True, True]); c = calibrate(Sc, yc)
    case('calibrate_picks_separating_radius_and_tau', c['r_index'] == 0 and c['bacc'] == 1.0 and abs(c['tau'] - 0.2) < 1e-12, str(c))
    case('inframe_margin', inframe(np.array([[0.4, 5.0], [0.5, 5.0], [20.6, 5.0]])).tolist() == [False, True, False])
    bad = [n for n, g in ok if not g]
    print('RGBCHK_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- real videos (GPU decode)
def real(out, runlist, runlist_sha):
    import torch
    sys.path.insert(0, S5 + '/clean_train_short_v1'); sys.path.insert(0, S5 + '/clean_film_v2'); sys.path.insert(0, DW + '/srcfield/lpd')
    import train_short as TS, cache_lat as CL
    if sha256_file(runlist) != runlist_sha: raise RuntimeError('run list differs from its pin')
    RL = json.load(open(runlist)); chosen = list(RL['chosen_runs'])
    ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, target_index=TS.TARGET_INDEX, target_index_sha=TS.TARGET_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
    rd = TS.RealData(ext, 'A'); train = list(rd.train_runs); calib_runs = [r for r in train if r not in chosen]
    if len(train) != 64 or len(calib_runs) != 64 - len(chosen) or any(r not in train for r in chosen): raise RuntimeError('run sets: %d train, %d calib, chosen %d' % (len(train), len(calib_runs), len(chosen)))
    sys.path.insert(0, DW + '/srcfield/handoff/session2_A/clean_geometry_v1'); import clean_geometry_loader as GL
    idl, Ssum, npz = GL.lock(); z = np.load(npz, allow_pickle=False)
    dev = torch.device('cuda'); smp = CL.load_sampler(TS.MODEL_DIR, dev); from h3rig import NL, P, LH, LW
    os.makedirs(out); os.makedirs(os.path.join(out, 'real_mp4')); feats = {}; rows = []; t0 = time.time()
    import film as FM
    for run in train:
        lab = {f: np.asarray(z['%s|%s' % (run, f)]) for f in ('rows', 'q_t', 'cls', 'loss_pos')}
        x = torch.cat([torch.as_tensor(rd.prefix_rows(run)).float(), torch.as_tensor(rd.future_rows(run)).float()], 0).to(dev)
        if tuple(x.shape) != (NL * P, 96): raise RuntimeError('%s: real rows %s' % (run, tuple(x.shape)))
        with torch.no_grad():
            fr = smp.decode(smp.unpatchify(x.view(1, NL * P, 96), NL, LH, LW)); fr = FM.as_uint8(fr)
        x = None; gc.collect(); torch.cuda.empty_cache()
        s = departure(fr, lab['q_t']); feats['%s|s' % run] = s.astype(np.float32); feats['%s|q' % run] = lab['q_t'].astype(np.float32); feats['%s|body_id' % run] = lab['rows'][lab['loss_pos']].astype(np.int64)
        feats['%s|cls' % run] = lab['cls'].astype(np.int64)
        if run in chosen: FM.write_mp4(os.path.join(out, 'real_mp4', run + '.mp4'), fr)
        Sb = score(s); inf = inframe(lab['q_t'])
        for b in range(len(lab['cls'])):
            rows.append(dict(run=run, set='eval14' if run in chosen else 'calib50', body=b, body_id=int(feats['%s|body_id' % run][b]), cls=int(lab['cls'][b]), inframe=bool(inf[b]),
                             **{'S_r%d' % r: (None if np.isnan(Sb[b, j]) else round(float(Sb[b, j]), 4)) for j, r in enumerate(RADII)}))
        fr = None
        print('RGB_REAL %s %s bodies %d (%.0fs)' % (run, 'eval14' if run in chosen else 'calib50', len(lab['cls']), time.time() - t0), flush=True)
    z.close()
    tmp = os.path.join(out, 'feats_real.tmp.npz'); np.savez_compressed(tmp, **feats); os.replace(tmp, os.path.join(out, 'feats_real.npz'))
    def arr(sel):
        R = [x for x in rows if sel(x)]; S = np.array([[np.nan if x['S_r%d' % r] is None else x['S_r%d' % r] for r in RADII] for x in R], np.float64); y = np.array([x['cls'] > 0 for x in R]); return R, S, y
    Rc, Sc, yc = arr(lambda x: x['set'] == 'calib50' and x['inframe']); cal = calibrate(Sc, yc)
    Re, Se, ye = arr(lambda x: x['set'] == 'eval14' and x['inframe']); j = cal['r_index']; okm = ~np.isnan(Se[:, j])
    b, se, sp = bacc(ye[okm], Se[okm, j] > cal['tau']); a = auc(Se[okm & ye, j], Se[okm & ~ye, j])
    by_cls = {}
    for c in (0, 1, 2):
        m = okm & np.array([x['cls'] == c for x in Re]); by_cls[str(c)] = dict(n=int(m.sum()), moved_pred=int((Se[m, j] > cal['tau']).sum()))
    val = dict(n=int(okm.sum()), missing=int((~okm).sum()), bacc=b, sens=se, spec=sp, auc=a, by_cls=by_cls, validated=bool(b is not None and a is not None and b >= VALID_BACC and a >= VALID_AUC))
    rec = dict(version=VERSION, radii=list(RADII), rule=dict(score='max over clip frames 17..84 of the 3-frame median RMS vs frame 16', truth='cls > 0', calib='50 train runs not in the 14', criteria=dict(bacc=VALID_BACC, auc=VALID_AUC)),
               calibration=cal, validation_eval14=val, n_rows=len(rows), runlist_sha256=runlist_sha, feats_sha256=sha256_file(os.path.join(out, 'feats_real.npz')), self_sha256=sha256_file(os.path.join(DW, SELF)),
               sec=round(time.time() - t0, 1), job=os.environ.get('SLURM_JOB_ID'))
    with open(os.path.join(out, 'bodies_real.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, 'rgb_check.json'), 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    print('RGBCHK_DONE OK calib %s | eval14 %s' % (json.dumps(cal), json.dumps(val)), flush=True); return rec


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'real')); ap.add_argument('--out'); ap.add_argument('--runlist'); ap.add_argument('--runlist-sha'); a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)) or os.path.lexists(a.out): print('RGBCHK_REFUSED out must be a new folder under %s' % OUT_ROOT); return 7
        real(a.out, a.runlist, a.runlist_sha); return 0
    except Exception as e:
        traceback.print_exc(); print('RGBCHK_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
