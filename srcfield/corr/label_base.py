#!/usr/bin/env python3
"""label_base.py -- DIS motion fields of the generated videos and of their references, with ONE rule for all of them, for the correction
experiment. CPU job only (srcfield/slurm/corr_label.sbatch; a Pool of $SLURM_CPUS_PER_TASK processes); never on the login node.

Rule = the repo's eval-label rule, unchanged: h3-motion-adaptive/viz/piq_labels_v2.py Labeler.step_mov (DIS MEDIUM, 16 points per 32 px
token tracked over each latent transition, displacement = the mean of the points that moved), m = speed per 4 frames at 24 FPS > 0.06 token.
This is the rule that made data/nvsynth/mt3sub/labels_dis (prep_nv_clips.label), so generated and real NVIDIA clips are measured alike.
  row k = latent k -> k + 1, content frames tf(k) = 17 (k // 5) + [0, 4, 8, 12, 16][k % 5]; rows 0..3 = context, rows >= 4 = generated.
Sources (per suite):
  nv    gen   OUT/nv/videos/<stem>.mp4 (384 x 672, 107 frames, 12 x 21 tokens, 31 rows). The reference labels already exist
              (labels_dis = the same rule on the real clip, labels_simgt = simulator ground truth) and are read by corr_eval.py.
  wisa  gen + ref (data/wisa/clips/<stem>.mp4), same geometry as nv.
  piq   gen   OUT/piq/videos/<stem>.mp4 (512 x 896, 141 frames, 16 x 28 tokens, 41 rows; frame 16 = the switch frame)
        ref1 / ref2  the real take-1 / take-2 video (full-videos/take-k/30FPS, 240 frames, conditioning = frames 0..89, so the switch frame
              is frame 89; checked against the conditioning clip for take-1), with the geometry of piq_labels_v2.one: grey frames resized to
              910 x 512 (INTER_AREA), label window x = 7..903, latent k at 30 FPS position XS[k] = (tf(k) - 16) 30 / 24 after the switch frame,
              m = speed per 5 frames at 30 FPS > 0.06 token. Rows past the end of the real video (t > 5 s) are not labelled (ok = False).
              take-2: the Verified take-2 full videos (h264) decode to 90 frames only ('missing picture in access unit' after the switch
              frame; the files match the HF sha256, so the dataset is broken). ref2 therefore reads the ORIGINAL Physics-IQ take-2
              (srcfield/slurm/piq_take2_dl.sbatch -> data/physiq/physics-IQ-benchmark-orig-take2, same names, 240 frames, frame 89 identical
              to Verified's); ref2 is labelled only when all 198 files are there.
Output: OUT/labels/<suite>_<src>.npz: stems, v (n, R, P, 2) f32 tokens over the transition (0 where not moving), m (n, R, P) bool,
nvalid (n, R, P) int8, v_old (n, R, P, 2) f32 (mean of all points), ok (n, R) bool (row labelled). Existing outputs are skipped."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, glob, json, time, math, argparse
from multiprocessing import Pool
import numpy as np, cv2
cv2.setNumThreads(1)
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.insert(0, DW + '/mt3-motion-inference-20261124/h3-motion-adaptive/viz')

VER = DW + '/data/physiq/physics-IQ-benchmark-verified'; WISA = DW + '/data/wisa'
ORIG2 = DW + '/data/physiq/physics-IQ-benchmark-orig-take2/full-videos/take-2/30FPS'
TOK, TAU = 32, 0.06; OFF = [0, 4, 8, 12, 16]; tf = lambda k: 17 * (k // 5) + OFF[k % 5]
GEOM = {'nv': dict(H=384, W=672, GH=12, GW=21, NF=107), 'wisa': dict(H=384, W=672, GH=12, GW=21, NF=107), 'piq': dict(H=512, W=896, GH=16, GW=28, NF=141)}
PIQ_SWITCH, PIQ_WR, PIQ_X0, NCTXF = 89, 910, 7, 16


def nrows(suite): return (GEOM[suite]['NF'] - 5) // 17 * 5 + 2 - 1


def run_labeler(seq, o, xoff, g, X, unit):
    import piq_labels_v2 as PL
    """X: positions of latents 0..R (frames of seq relative to o); unit: frames per '4 eval frames' (4 at 24 FPS, 5 at 30 FPS)"""
    Lb = PL.Labeler(seq, o, xoff, g['W'], g['H'], g['GH'], g['GW']); R = len(X) - 1; P = g['GH'] * g['GW']
    xmax = len(seq) - 1 - o
    v = np.zeros((R, P, 2), np.float32); vo = np.zeros_like(v); m = np.zeros((R, P), bool); nv = np.zeros((R, P), np.int8); ok = np.zeros(R, bool)
    for k in range(R):
        x0, x1 = float(X[k]), float(X[k + 1])
        if x1 > xmax + 1e-6 or x0 < -o - 1e-6: continue
        new, old, cnt = Lb.step_mov(x0, x1)
        sp = np.linalg.norm(new, axis=1) / TOK * (unit / (x1 - x0)); mv = (sp > TAU) & (cnt > 0)
        v[k] = np.where(mv[:, None], new / TOK, 0); vo[k] = old / TOK; m[k] = mv; nv[k] = np.where(mv, np.minimum(cnt, 127), 0); ok[k] = True
    return dict(v=v, m=m, nvalid=nv, v_old=vo, ok=ok)


def clip_task(suite, path):
    import piq_labels_v2 as PL
    g = GEOM[suite]; F = PL.gframes(path); assert len(F) == g['NF'] and F[0].shape == (g['H'], g['W']), (path, len(F), F[0].shape)
    return run_labeler(F, 0, 0, g, [tf(k) for k in range(nrows(suite) + 1)], 4.0)


def piq_real(stem, take):
    """the real take-1 / take-2 video of a Physics-IQ item (stem = the take-1 generated-video stem, 'NNNN_...take-1...')"""
    sid = int(stem[:4]); f1 = sorted(glob.glob('%s/full-videos/take-1/30FPS/%04d_*.mp4' % (VER, sid))); assert len(f1) == 1, (sid, f1)
    if take == 1: return f1[0]
    key = os.path.basename(f1[0])[5:].replace('take-1', 'take-2')
    f2 = [p for p in glob.glob('%s/*.mp4' % ORIG2) if os.path.basename(p)[5:] == key]; assert len(f2) == 1, (sid, key, f2)   # original take-2 (docstring)
    return f2[0]


def piq_ref_task(stem, take):
    g = GEOM['piq']; NB = int(math.ceil((NCTXF) * 30.0 / 24.0)) + 1; path = piq_real(stem, take)
    cap = cv2.VideoCapture(path); seq = []; i = 0; chk = None
    while True:
        ok, f = cap.read()
        if not ok: break
        if i == PIQ_SWITCH and take == 1: chk = f.copy()
        if i >= PIQ_SWITCH - (NB - 1): seq.append(cv2.cvtColor(cv2.resize(f, (PIQ_WR, g['H']), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        i += 1
    cap.release(); assert i == 240, (path, i)
    mae = np.float32(np.nan)
    if take == 1:   # the switch frame of the full video vs the last frame of the (Verified, possibly edited) conditioning clip: recorded
        cf = sorted(glob.glob('%s/split-videos/conditioning/30FPS/%04d_*.mp4' % (VER, int(stem[:4])))); c = cv2.VideoCapture(cf[0]); last = None; n = 0
        while True:
            ok, f = c.read()
            if not ok: break
            last = f; n += 1
        c.release(); assert n == PIQ_SWITCH + 1, (cf[0], n)
        mae = np.float32(np.abs(last.astype(np.float32) - chk.astype(np.float32)).mean())
        assert mae < 20.0, ('switch frame far from the conditioning clip end: misaligned?', stem, float(mae))
    X = [(tf(k) - NCTXF) * 30.0 / 24.0 for k in range(nrows('piq') + 1)]
    z = run_labeler(seq, NB - 1, PIQ_X0, g, X, 5.0); z['switch_mae'] = mae; return z


def job(t):
    suite, src, stem, path = t; ts = time.time()
    try:
        z = piq_ref_task(stem, int(src[-1])) if (suite == 'piq' and src.startswith('ref')) else clip_task(suite, path)
        return t, z, round(time.time() - ts, 1), None
    except Exception as e:
        import traceback; return t, None, 0, '%r %s' % (e, traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', default=DW + '/runs/corr-base'); ap.add_argument('--suites', default='nv,piq,wisa')
    ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'CPU job only: submit srcfield/slurm/corr_label.sbatch'
    od = a.gen + '/labels'; os.makedirs(od, exist_ok=True); groups = {}
    for s in a.suites.split(','):
        stems = sorted(os.path.basename(p)[:-4] for p in glob.glob('%s/%s/videos/*.mp4' % (a.gen, s)))
        if a.limit: stems = stems[:a.limit]
        if not stems: print('no %s videos, skipped' % s, flush=True); continue
        have2 = os.path.isdir(ORIG2) and len(glob.glob(ORIG2 + '/*.mp4')) == 198
        srcs = {'nv': ['gen'], 'wisa': ['gen', 'ref'], 'piq': ['gen', 'ref1'] + (['ref2'] if have2 else [])}[s]   # take-2: original files (docstring)
        for src in srcs:
            if os.path.exists('%s/%s_%s.npz' % (od, s, src)): print('exists: %s_%s' % (s, src), flush=True); continue
            groups[(s, src)] = [(s, src, st, '%s/%s/videos/%s.mp4' % (a.gen, s, st) if src == 'gen' else
                                 ('%s/clips/%s.mp4' % (WISA, st) if s == 'wisa' else None)) for st in stems]
    tasks = [t for v in groups.values() for t in v]; nproc = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    print('tasks', len(tasks), {'%s_%s' % k: len(v) for k, v in groups.items()}, 'procs', nproc, flush=True)
    res = {k: {} for k in groups}; nerr = 0; t0 = time.time()
    with Pool(nproc) as p:
        for i, (t, z, sec, err) in enumerate(p.imap_unordered(job, tasks)):
            if err: nerr += 1; print('ERR', t[:3], err, flush=True); continue
            res[(t[0], t[1])][t[2]] = z
            if i % 50 == 0: print('%d/%d %.0fs (%s %s %.0fs)' % (i, len(tasks), time.time() - t0, t[1], t[2], sec), flush=True)
    for (s, src), d in res.items():
        stems = sorted(d); failed = sorted(set(t[2] for t in groups[(s, src)]) - set(stems))
        if not stems: print('NOTHING labelled for %s_%s' % (s, src), flush=True); continue
        out = {k: np.stack([d[st][k] for st in stems]) for k in ('v', 'm', 'nvalid', 'v_old', 'ok')}
        if 'switch_mae' in d[stems[0]]: out['switch_mae'] = np.array([d[st]['switch_mae'] for st in stems], np.float32)
        f = '%s/%s_%s.npz' % (od, s, src); np.savez_compressed(f + '.tmp.npz', stems=np.array(stems), failed=np.array(failed, dtype=str), **out); os.replace(f + '.tmp.npz', f)
        m = out['m'][:, 4:][out['ok'][:, 4:]]
        print('WROTE %s_%s n %d (FAILED %d: %s) rows %d ok %.3f moving %.4f' % (s, src, len(stems), len(failed), ' '.join(failed[:10]), out['v'].shape[1], out['ok'].mean(), m.mean()), flush=True)
        if 'switch_mae' in out and np.isfinite(out['switch_mae']).any():
            x = out['switch_mae'][np.isfinite(out['switch_mae'])]; print('  switch frame vs conditioning end, grey MAE: median %.2f p90 %.2f max %.2f' % (np.median(x), np.percentile(x, 90), x.max()), flush=True)
    print('LABEL_DONE errors %d %.0fs' % (nerr, time.time() - t0), flush=True)
    sys.exit(1 if nerr else 0)


if __name__ == '__main__':
    main()
