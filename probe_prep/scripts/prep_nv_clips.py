#!/usr/bin/env python3
"""prep_nv_clips.py [--procs N] [--limit N] [--runs FILE] -- rebuild mt3 NVIDIA training clips + DIS motion labels from the raw HF videos.

Why this exists: the mt3 caches / labels live on Adobe S3 (unreachable here) and the original clip builder (nvsynth_build) and the v1
labeler's flow module (cdiag/rgblabels/code/m1f_v2.py) are not in the snapshot. This rebuilds the same geometry from the public raw data.

Clip (RULES_nvwisa 0.3 / W1-W2 conventions, the clip builder itself is missing):
  raw   data/nvsynth/raw_rgb/<scene>/<run>/<Camera>.mp4  (1920 x 1080, 30 fps, 150 frames = 5.0 s)
  time  107 frames at 24 fps, nearest source frame (no interpolation), window centred in the clip exactly as h3_prep_cache /
        h3c_cache_nv_vae.decode_window: t0 = max(0, (dur - 106/24 - 1e-3) / 2), dur = 150/30 -> t0 = 0.291 s (source frames ~9..141)
  space cover-resize with cv2 INTER_AREA to 683 x 384, centre-crop to 672 x 384 (12 x 21 tokens of 32 px)
  file  H.264 yuv420p crf 10, 24 fps -> clips/<stem>.mp4, stem = nv_<run> (= the train_mt3_nv.txt stems)
Camera: the builder used one camera per run but its rule is lost. All 4 cameras are cut and labelled; the one with the most moving
  token-steps (sum of m over the 31 rows) is kept (ties: alphabetical). Per-camera stats are kept in the manifest for re-selection.
Labels (DIS 'mov' rule = h3-motion-adaptive/viz/piq_labels_v2.py, the Physics-IQ eval-label rule; validated there against the original
  NVIDIA training labels: |v|/|v1| 0.80, cos 0.85), computed on the DECODED clip, as the original labels were:
  row k = latent k -> k + 1 (k = 0..30), content frames tf(k) = 17 (k // 5) + [0, 4, 8, 12, 16][k % 5] (the v1 latmap)
  v      (31, 252, 2) f32 (dx, dy) tokens over the transition; 0 on non-moving tokens
  m      (31, 252) bool: speed per 4 frames > 0.06 token (as v1) and >= 1 tracked point inside
  nvalid (31, 252) int8 tracked points (moving tokens; 0 elsewhere, as v1);  v_DIS = v, m_M1 = m, c_tok = 0 (no contact tracker)
  c1     (31, 252) f16 STUB = 1 where valid (static, or moving with nvalid > 0). The probe only uses c1 > 0 as the fut validity mask;
         label_v2.py's alive x texture x photo is > 0 exactly there, so the mask is the same. Not a real confidence.
  ctxlabels: the clip frozen after frame 16 gives rows 0..3 that only see frames <= 16 -> identical to labels rows 0..3 (saved as such).
Outputs under data/nvsynth/mt3sub/: clips/, labels_dis/nvpool/{labels,ctxlabels}/, manifest.jsonl (one row per run)."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, glob, time, argparse, shutil
from multiprocessing import Pool
import numpy as np, cv2, av
cv2.setNumThreads(1)
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'
sys.path.insert(0, DW + '/mt3-motion-inference-20261124/h3-motion-adaptive/viz')
import piq_labels_v2 as PL   # Labeler (DIS MEDIUM tracking of 16 points per token), gframes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nvtime as NT   # THE clip-frame -> source-frame mapping (one definition)

RAW = DW + '/data/nvsynth/raw_rgb'; OUT = DW + '/data/nvsynth/mt3sub'
LISTS = DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/cdiag/mt3/lists'
NF, FPS, SFPS, H, W, TOK, GH, GW = 107, 24.0, 30.0, 384, 672, 32, 12, 21; P = GH * GW; NR = 31; TAU = 0.06
OFF = [0, 4, 8, 12, 16]; tf = lambda k: 17 * (k // 5) + OFF[k % 5]
assert tf(31) == NF - 1


def src_index(n_src, root=None):
    """-> (start time of the window, the source frame of every clip frame) in the mapping the set <root> declares (nvtime.py; default: this
    script's own set, mt3sub = legacy near24: 107 frames on a 24 fps timeline, nearest source frame, centred window)"""
    root = root or OUT; return NT.t0_of(root, n_src), NT.src_index(root, n_src)


def cover(fr):
    h, w = fr.shape[:2]; s = max(W / w, H / h); nw, nh = int(round(w * s)), int(round(h * s))
    r = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA); y0, x0 = (nh - H) // 2, (nw - W) // 2
    return r[y0:y0 + H, x0:x0 + W], dict(scale=s, resized=[nw, nh], crop_xy=[x0, y0])


def cut(src, dst, root=None):
    """root: the set the clip belongs to (its time.json decides the frames and the file's frame rate); None = this script's set (mt3sub)"""
    c = av.open(src); frames = [f.to_ndarray(format='rgb24') for f in c.decode(video=0)]; c.close()
    t0, idx = src_index(len(frames), root); out = []; geo = None; rate = NT.clip_fps(root or OUT)
    for i in idx:
        im, geo = cover(frames[i]); out.append(im)
    o = av.open(dst, 'w'); s = o.add_stream('libx264', rate=rate); s.width, s.height, s.pix_fmt = W, H, 'yuv420p'
    s.options = {'crf': '10', 'preset': 'medium'}
    for im in out:
        for pk in s.encode(av.VideoFrame.from_ndarray(im, format='rgb24')): o.mux(pk)
    for pk in s.encode(): o.mux(pk)
    o.close()
    return dict(n_src=len(frames), t0=round(t0, 4), src_frames=idx, time_mode=NT.mode_of(root or OUT), fps=rate, **geo)


def label(clip):
    F = PL.gframes(clip); assert len(F) == NF and F[0].shape == (H, W), (len(F), F[0].shape)
    Lb = PL.Labeler(F, 0, 0, W, H, GH, GW)
    v = np.zeros((NR, P, 2), np.float32); vo = np.zeros_like(v); m = np.zeros((NR, P), bool); nv = np.zeros((NR, P), np.int8)
    for k in range(NR):
        x0, x1 = float(tf(k)), float(tf(k + 1)); new, old, cnt = Lb.step_mov(x0, x1)
        sp = np.linalg.norm(new, axis=1) / TOK * (4.0 / (x1 - x0)); mv = (sp > TAU) & (cnt > 0)
        v[k] = np.where(mv[:, None], new / TOK, 0); vo[k] = old / TOK; m[k] = mv; nv[k] = np.where(mv, np.minimum(cnt, 127), 0)
    c1 = ((~m) | (nv > 0)).astype(np.float16)
    return dict(v=v, v_DIS=v, m=m, m_M1=m, nvalid=nv, c_tok=np.zeros_like(m), c1=c1, v_old=vo)


def stats(z):
    m, v = z['m'], z['v']; sp = np.linalg.norm(v, axis=-1)
    return dict(mov=int(m.sum()), mov_ctx=int(m[:4].sum()), mov_r3=int(m[3].sum()), mov_r4=int(m[4].sum()),
                frac=round(float(m.mean()), 4), speed=round(float(sp[m].mean()), 4) if m.any() else 0.0)


def one(run):
    sc = run.split('_' + run.split('_')[-2] + '_')[0]; stem = 'nv_' + run
    fo = '%s/labels_dis/nvpool/labels/%s.npz' % (OUT, stem)
    if os.path.exists(fo) and os.path.exists('%s/clips/%s.mp4' % (OUT, stem)): return dict(stem=stem, skip=True)
    tmp = '%s/_tmp/%s' % (OUT, stem); os.makedirs(tmp, exist_ok=True); t = time.time()
    try:
        cams = sorted(os.path.basename(p)[:-4] for p in glob.glob('%s/%s/%s/*.mp4' % (RAW, sc, run)))
        per = {}; Z = {}; geo = None
        for cam in cams:
            geo = cut('%s/%s/%s/%s.mp4' % (RAW, sc, run, cam), '%s/%s.mp4' % (tmp, cam)); Z[cam] = label('%s/%s.mp4' % (tmp, cam)); per[cam] = stats(Z[cam])
        best = max(cams, key=lambda c: (per[c]['mov'], -cams.index(c))); z = Z[best]
        os.replace('%s/%s.mp4' % (tmp, best), '%s/clips/%s.mp4' % (OUT, stem))
        np.savez_compressed('%s/labels_dis/nvpool/ctxlabels/%s.npz' % (OUT, stem), v=z['v'][:4], m=z['m'][:4], nvalid=z['nvalid'][:4], v_DIS=z['v'][:4], m_M1=z['m'][:4])
        np.savez_compressed(fo + '.tmp.npz', **z); os.replace(fo + '.tmp.npz', fo)
        return dict(stem=stem, scene=sc, run=run, camera=best, cameras=per, sec=round(time.time() - t, 1), mp4='clips/%s.mp4' % stem, **geo)
    except Exception as e:
        import traceback; return dict(stem=stem, error='%r %s' % (e, traceback.format_exc()[-600:]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=16); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--runs', default=''); a = ap.parse_args()
    for d in ('clips', '_tmp', 'labels_dis/nvpool/labels', 'labels_dis/nvpool/ctxlabels'): os.makedirs('%s/%s' % (OUT, d), exist_ok=True)
    if a.runs: runs = [l.strip() for l in open(a.runs) if l.strip()]
    else:
        want = set(l.strip()[3:] for l in open(LISTS + '/train_mt3_nv.txt') if l.strip())
        runs = sorted(r for r in (os.path.basename(p.rstrip('/')) for p in glob.glob(RAW + '/*/*/')) if r in want)
    if a.limit: runs = runs[:a.limit]
    print('runs', len(runs), 'procs', a.procs, flush=True); t0 = time.time(); n = nerr = 0
    with Pool(a.procs) as Pp, open(OUT + '/manifest.jsonl', 'a') as fm:
        for r in Pp.imap_unordered(one, runs):
            n += 1
            if r.get('skip'): continue
            if 'error' in r: nerr += 1; print('ERR', r['stem'], r['error'], flush=True); continue
            fm.write(json.dumps(r) + '\n'); fm.flush()
            if n % 25 == 0 or n == len(runs): print('%d/%d %.0fs last %s cam %s mov %d' % (n, len(runs), time.time() - t0, r['stem'], r['camera'], r['cameras'][r['camera']]['mov']), flush=True)
    print('PREP_DONE', n, 'errors', nerr, '%.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
