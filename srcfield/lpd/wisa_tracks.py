#!/usr/bin/env python3
"""wisa_tracks.py -- pseudo ground truth for the WISA clips in the form the LPD state uses: the dense LAGRANGIAN displacement of the material
that sits in each of the 252 tokens at the last context frame (16). CPU job only (srcfield/slurm/lpd_wisa_tracks.sbatch; a Pool of
$SLURM_CPUS_PER_TASK processes); never on the login node. WISA has no simulator, so this replaces gt.npz's exact COM tracks; it is a
measurement (optical flow), not truth: use `valid`, `cnt` and `spread` to mask what it cannot know.

Method (per clip, 107 grey frames 384 x 672, the 12 x 21 grid of 32 px tokens; token i spans [i, i + 1) in token units):
  flow     OpenCV DIS, preset MEDIUM (the repo's label rule: viz/piq_labels_v2.Labeler, srcfield/corr/label_base.py), between every pair of
           consecutive frames, in BOTH directions (f -> f + 1 and f + 1 -> f).
  points   16 per token: the 4 x 4 lattice at pixel offsets 4, 12, 20, 28 inside the token (the Labeler's points), placed at frame 16.
  future   chained frame by frame from 16 to 106: p <- p + flow_{f -> f+1}(p), bilinear. A point DIES (for the rest of the clip) when
             - the forward-backward check fails: |flow_fwd(p) + flow_bwd(p + flow_fwd(p))|^2 > 0.01 (|fwd|^2 + |bwd|^2) + 0.5 px^2
               (occlusion, flow error, drift onto another surface), or
             - it leaves the frame.
  history  the same chain backwards from 16 to 0 (flow_{f -> f-1}, checked against flow_{f-1 -> f}); read at frames 12, 8, 4, 0.
  token    D[i, t] = component-wise MEDIAN of the displacements of the token's live points (>= MINPT = 4 of 16), in token units; otherwise
           invalid (D = 0). Points only die, so `valid` never comes back: 'valid until first lost', like train_dyn.load_gt's val.
Limits: chained flow drifts (no re-detection); a token that straddles an object boundary holds two motions (large `spread`); fast,
blurred or textureless material is lost or reads as static. The median makes a half-covered token follow its majority.

Output: ONE file data/wisa/lpd/tracks.npz (row order = data/wisa/wisa_set.jsonl = lpd/cache_wisa.py's stems.json):
  stems, label (n,)
  D       (n, 252, 90, 2) float32  displacement since frame 16 at future frames 1..90 (clip frames 17..106), tokens (x, y); 0 where invalid
  valid   (n, 252, 90) bool        cnt (n, 252, 90) uint8 = live points (0..16)
  spread  (n, 252, 90) float32     mean distance of the live points' displacements from the token median (tokens): boundary / non-rigid tokens
  hist    (n, 252, 4, 2) float32   displacement at frames 12, 8, 4, 0 relative to frame 16 (train_dyn.load_gt's hist: P[16 - 4 j] - P[16]);
  hist_valid (n, 252, 4) bool
  glob    (n, 90, 2) float32       per frame, the median of D over the valid tokens: the global (camera) motion estimate; glob_hist (n, 4, 2)
  dmax    (n, 252) float32         largest |D| over the valid frames 1..68 (train_dyn's class rule uses > 0.25 token)
  moving  (n, 252) bool            valid at future frame 68 and |D| there > 0.25 token (not camera-compensated: subtract glob to do that)
  fps, nframes (n,)                read from the file (asserted: 107 frames, 384 x 672; fps = the set file's clip_fps, 24 where it has none)
+ data/wisa/lpd/tracks_qa.json (overall / per label / per clip) and the same table in the log. If the correction route's DIS labels of the real
WISA clips exist (runs/corr-base/labels/wisa_ref.npz), row 4 (clip frames 16 -> 17, where its Eulerian label and this Lagrangian field are the
same quantity) is compared on the common clips."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, time, argparse
from multiprocessing import Pool
import numpy as np, cv2
cv2.setNumThreads(1)

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); WISA = os.environ.get('LPD_WISA_ROOT', DW + '/data/wisa'); OUT = WISA + '/lpd'
SETF = os.environ.get('LPD_WISA_SET', 'wisa_set.jsonl')   # another set of the same form (data/wisa/x2, data/physiq with piq_set.jsonl): <root>/<set file>, <root>/clips, <root>/lpd
H, W, NF, TOK, GH, GW, REF = 384, 672, 107, 32, 12, 21, 16; P = GH * GW; NT = NF - 1 - REF; NPT = 16; MINPT = 4
FB_REL, FB_ABS = 0.01, 0.5; QF = (20, 68, 90); HF = (12, 8, 4, 0)
CLIP_FPS = {r['stem']: float(r['clip_fps']) for r in (json.loads(l) for l in open(WISA + '/' + SETF) if l.strip()) if 'clip_fps' in r} if os.path.exists(WISA + '/' + SETF) else {}
# clips cut without resampling (2026-12-07) keep their source frame rate (set file field clip_fps; 24 where the field is absent). Everything here is PER FRAME:
# D at future frame t is the displacement after t frames = t / fps seconds; `fps` in tracks.npz is the clip's own rate.


def start_points():
    o = (np.arange(4) * 8 + 4).astype(np.float32); gy, gx = np.meshgrid(np.arange(GH), np.arange(GW), indexing='ij')
    py = gy.reshape(-1, 1, 1) * TOK + o.reshape(1, 4, 1) + 0 * o.reshape(1, 1, 4); px = gx.reshape(-1, 1, 1) * TOK + o.reshape(1, 1, 4) + 0 * o.reshape(1, 4, 1)
    return np.stack([px.reshape(-1), py.reshape(-1)], 1).astype(np.float32)                          # (P * 16, 2) pixel (x, y), token-major


def samp(flow, p):
    """flow (H, W, 2) at the points p (N, 2) pixel coordinates, bilinear, border-replicated"""
    return cv2.remap(flow, np.ascontiguousarray(p[:, 0]).reshape(-1, 1), np.ascontiguousarray(p[:, 1]).reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 2)


def read_grey(path):
    cap = cv2.VideoCapture(path); assert cap.isOpened(), path
    fps = float(cap.get(cv2.CAP_PROP_FPS)); hw = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))); out = []
    while True:
        ok, f = cap.read()
        if not ok: break
        assert f.shape == (H, W, 3), (path, f.shape); out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release(); assert hw == (H, W), (path, hw); return out, fps


def chain(seq, flows, frames, alive0, p0):
    """follow the points p0 (at frame REF) through `frames` (consecutive, each +-1 from the previous) -> positions (len(frames), N, 2), alive (len, N)"""
    p = p0.copy(); alive = alive0.copy(); pos = np.zeros((len(frames), len(p), 2), np.float32); liv = np.zeros((len(frames), len(p)), bool); f = REF
    for j, g in enumerate(frames):
        assert abs(g - f) == 1
        fw = samp(flows(f, g), p); q = p + fw; bw = samp(flows(g, f), q); e = fw + bw
        ok = (e * e).sum(1) <= FB_REL * ((fw * fw).sum(1) + (bw * bw).sum(1)) + FB_ABS
        ins = (q[:, 0] >= 0) & (q[:, 0] <= W - 1) & (q[:, 1] >= 0) & (q[:, 1] <= H - 1)
        alive = alive & ok & ins; p = q; pos[j] = p; liv[j] = alive; f = g
    return pos, liv


def token_stat(disp, liv):
    """disp (T, P * 16, 2) px, liv (T, P * 16) -> D (P, T, 2) tokens, valid (P, T), cnt (P, T) uint8, spread (P, T) tokens"""
    T = disp.shape[0]; d = disp.reshape(T, P, NPT, 2) / TOK; l = liv.reshape(T, P, NPT); cnt = l.sum(2); valid = cnt >= MINPT
    dm = np.where(l[..., None], d, np.nan)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning); med = np.nanmedian(dm, axis=2); spr = np.nanmean(np.linalg.norm(dm - med[:, :, None], axis=-1), axis=2)
    D = np.where(valid[..., None], med, 0.0).astype(np.float32); spr = np.where(valid, spr, 0.0).astype(np.float32)
    assert np.isfinite(D).all() and np.isfinite(spr).all()
    return D.transpose(1, 0, 2), valid.T, cnt.T.astype(np.uint8), spr.T


def gmed(D, valid):
    """D (P, T, 2), valid (P, T) -> (T, 2) median over the valid tokens (0 where none)"""
    x = np.where(valid[..., None], D, np.nan); out = np.zeros((D.shape[1], 2), np.float32)
    for t in range(D.shape[1]):
        if valid[:, t].any(): out[t] = np.nanmedian(x[:, t], axis=0)
    return out


def clip_task(stem):
    seq, fps = read_grey('%s/clips/%s.mp4' % (WISA, stem)); assert len(seq) == NF, (stem, len(seq)); assert abs(fps - CLIP_FPS.get(stem, 24.0)) < 0.01, (stem, fps, CLIP_FPS.get(stem, 24.0))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); cache = {}
    def flows(a, b):
        if (a, b) not in cache: cache[(a, b)] = dis.calc(seq[a], seq[b], None)
        return cache[(a, b)]
    p0 = start_points(); a0 = np.ones(len(p0), bool)
    pos, liv = chain(seq, flows, list(range(REF + 1, NF)), a0, p0); assert pos.shape[0] == NT
    D, valid, cnt, spr = token_stat(pos - p0[None], liv); cache.clear()
    hp, hl = chain(seq, flows, list(range(REF - 1, -1, -1)), a0, p0); sel = [REF - 1 - f for f in HF]             # index of frame f in the backward chain
    Hd, Hv, _, _ = token_stat(hp[sel] - p0[None], hl[sel])
    nrm = np.linalg.norm(D, axis=-1); dmax = (nrm[:, :68] * valid[:, :68]).max(1); mov = valid[:, 67] & (nrm[:, 67] > 0.25)
    glob = gmed(D, valid); qa = dict(stem=stem, fps=round(fps, 3), nframes=len(seq), n_moving=int(mov.sum()), n_dyn=int((dmax > 0.25).sum()))
    for f in QF: qa['valid%d' % f] = round(float(valid[:, f - 1].mean()), 4)
    for f in QF: qa['pts%d' % f] = round(float(liv[f - 1].mean()), 4)
    qa['valid68_dyn'] = round(float(valid[dmax > 0.25, 67].mean()), 4) if (dmax > 0.25).any() else None
    qa['med68_moving'] = round(float(np.median(nrm[mov, 67])), 3) if mov.any() else None
    qa['spread68_moving'] = round(float(np.median(spr[mov, 67])), 3) if mov.any() else None
    qa['glob68'] = round(float(np.linalg.norm(glob[67])), 4); qa['glob_max'] = round(float(np.linalg.norm(glob, axis=1).max()), 4)
    qa['hist_valid'] = round(float(Hv.mean()), 4)
    return dict(D=D, valid=valid, cnt=cnt, spread=spr, hist=Hd, hist_valid=Hv, glob=glob, glob_hist=gmed(Hd, Hv), dmax=dmax.astype(np.float32), moving=mov,
                fps=np.float32(fps), nframes=np.int32(len(seq)), row4=D[:, 0].copy()), qa


def job(stem):
    ts = time.time()
    try:
        z, qa = clip_task(stem); return stem, z, qa, round(time.time() - ts, 1), None
    except Exception as e:
        import traceback; return stem, None, None, 0, '%r %s' % (e, traceback.format_exc()[-1200:])


def agg(qs):
    o = dict(n=len(qs))
    for k in ('valid20', 'valid68', 'valid90', 'pts20', 'pts68', 'pts90', 'valid68_dyn', 'n_moving', 'n_dyn', 'med68_moving', 'spread68_moving', 'glob68', 'glob_max', 'hist_valid'):
        v = [q[k] for q in qs if q[k] is not None]; o[k] = round(float(np.mean(v)), 4) if v else None
    o['clips_with_moving'] = int(sum(q['n_moving'] > 0 for q in qs)); o['clips_glob68_gt_0.25'] = int(sum(q['glob68'] > 0.25 for q in qs)); return o


def corr_check(stems, row4, valid1):
    """row 4 of the correction route's labels (clip frames 16 -> 17) vs D at future frame 1, on the common clips"""
    fn = DW + '/runs/corr-base/labels/wisa_ref.npz'
    if not os.path.exists(fn): return dict(file=fn, found=False)
    z = np.load(fn, allow_pickle=False); cs = [str(s) for s in z['stems']]; common = [s for s in cs if s in stems]
    if not common: return dict(file=fn, found=True, common=0)
    a = np.stack([row4[stems.index(s)] for s in common]); va = np.stack([valid1[stems.index(s)] for s in common])
    b = np.stack([z['v_old'][cs.index(s), 4] for s in common]); ok = np.stack([np.repeat(z['ok'][cs.index(s), 4], P) for s in common]) & va
    bm = np.stack([z['m'][cs.index(s), 4] for s in common]); e = np.linalg.norm(a - b, axis=-1)
    r = dict(file=fn, found=True, common=len(common), tokens=int(ok.sum()), epe_all=round(float(e[ok].mean()), 5), mean_abs_ref=round(float(np.linalg.norm(b, axis=-1)[ok].mean()), 5))
    mk = ok & bm
    if mk.any():
        r.update(tokens_moving_ref=int(mk.sum()), epe_moving_ref=round(float(e[mk].mean()), 5), ref_speed_moving=round(float(np.linalg.norm(b, axis=-1)[mk].mean()), 5),
                 own_speed_moving=round(float(np.linalg.norm(a, axis=-1)[mk].mean()), 5))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=OUT); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'CPU job only: submit srcfield/slurm/lpd_wisa_tracks.sbatch'
    print('cv2', cv2.__version__, 'numpy', np.__version__, flush=True)
    rows = [json.loads(l) for l in open(WISA + '/' + SETF) if l.strip()]; stems = [r['stem'] for r in rows]; labels = [r['label'] for r in rows]
    assert len(set(stems)) == len(stems)
    if a.limit: assert os.path.abspath(a.out) != os.path.abspath(OUT), '--limit is a test: use another --out'; stems, labels = stems[:a.limit], labels[:a.limit]
    missing = [s for s in stems if not os.path.isfile('%s/clips/%s.mp4' % (WISA, s))]; assert not missing, ('clips missing', len(missing), missing[:5])
    os.makedirs(a.out, exist_ok=True); sj = a.out + '/stems.json'
    if os.path.exists(sj): assert json.load(open(sj))['stems'] == stems, 'stems.json (cache_wisa.py) has another clip order'
    fo = a.out + '/tracks.npz'
    if os.path.exists(fo): print('exists:', fo, flush=True); return
    n = len(stems); nproc = max(1, min(16, int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))); print('clips', n, 'procs', nproc, flush=True)
    res, qas, errs = {}, {}, []; t0 = time.time()
    with Pool(nproc) as pool:
        for i, (stem, z, qa, sec, err) in enumerate(pool.imap_unordered(job, stems)):
            if err: errs.append(stem); print('ERR', stem, err, flush=True); continue
            res[stem] = z; qas[stem] = qa
            if i % 20 == 0: print('%d/%d %.0fs (%s %.1fs)' % (i, n, time.time() - t0, stem, sec), flush=True)
    if errs: print('FAILED %d clips, nothing written: %s' % (len(errs), ' '.join(errs[:20])), flush=True); sys.exit(1)
    out = {k: np.stack([res[s][k] for s in stems]) for k in ('D', 'valid', 'cnt', 'spread', 'hist', 'hist_valid', 'glob', 'glob_hist', 'dmax', 'moving', 'fps', 'nframes')}
    assert out['D'].shape == (n, P, NT, 2) and out['valid'].shape == (n, P, NT) and out['hist'].shape == (n, P, 4, 2) and out['glob'].shape == (n, NT, 2), {k: v.shape for k, v in out.items()}
    assert out['D'].dtype == np.float32 and out['valid'].dtype == bool and np.isfinite(out['D']).all() and np.isfinite(out['hist']).all()
    assert not (out['valid'][:, :, 1:] & ~out['valid'][:, :, :-1]).any(), 'valid must be monotone (points only die)'
    qs = [dict(qas[s], label=l) for s, l in zip(stems, labels)]
    qa = dict(method=dict(flow='cv2 DIS MEDIUM, consecutive frames, both directions', points_per_token=NPT, min_points=MINPT, fb_rule='|fw+bw|^2 <= %g (|fw|^2+|bw|^2) + %g px^2' % (FB_REL, FB_ABS),
                          token='component-wise median of the live points', units='tokens (32 px)'),
              overall=agg(qs), per_label={l: agg([q for q in qs if q['label'] == l]) for l in sorted(set(labels))},
              corr_check=corr_check(stems, np.stack([res[s]['row4'] for s in stems]), out['valid'][:, :, 0]), per_clip=qs)
    np.savez_compressed(fo + '.tmp.npz', stems=np.array(stems), label=np.array(labels), **out); os.replace(fo + '.tmp.npz', fo)
    json.dump(qa, open(a.out + '/tracks_qa.json.tmp', 'w'), indent=1); os.replace(a.out + '/tracks_qa.json.tmp', a.out + '/tracks_qa.json')
    cols = ('n', 'valid20', 'valid68', 'valid90', 'valid68_dyn', 'n_dyn', 'n_moving', 'med68_moving', 'spread68_moving', 'glob68', 'glob_max', 'hist_valid', 'clips_with_moving', 'clips_glob68_gt_0.25')
    print('| label | ' + ' | '.join(cols) + ' |'); print('|' + ' --- |' * (len(cols) + 1))
    for name, r in [('ALL', qa['overall'])] + sorted(qa['per_label'].items()): print('| %s | ' % name + ' | '.join(str(r[c]) for c in cols) + ' |')
    print('corr_check', json.dumps(qa['corr_check']))
    print('fps', sorted(set(round(float(x), 3) for x in out['fps'])), 'frames', sorted(set(int(x) for x in out['nframes'])))
    print('WROTE', fo, {k: list(v.shape) for k, v in out.items()}, '%.0fs' % (time.time() - t0), flush=True); print('WISA_TRACKS_DONE', flush=True)


if __name__ == '__main__':
    main()
