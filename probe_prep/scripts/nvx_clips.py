#!/usr/bin/env python3
"""nvx_clips.py [--procs N] [--limit N] -- camera selection + training clips for the set data/nvsynth/nvx (HF video shards 6-8, EVERY run of the
shards, not only the mt3 pool). Run inside a Slurm job (srcfield/slurm/lpd_nvx_clips.sbatch).

Input : data/nvsynth/nvx/runs_s<N>.txt (runs per shard), simgt_allcam/<stem>.npz (simgt_labels.py with NV_* env: all 4 cameras),
        meta/physics_<scene>.npz, data/nvsynth/raw_rgb/<scene>/<run>/<Cam>.mp4
Camera: mt3sub chose the camera with the most moving token-steps of the DIS optical-flow labels (prep_nv_clips.py). No DIS here: the SAME count
        (sum of m over the 31 label rows; ties: alphabetical) on the simulator-GT labels '<cam>|m'. A camera is a candidate only if its raw mp4,
        its labels and a valid physics track (150 frames, finite: gt_tracks.py's test) all exist.
Clip  : prep_nv_clips.cut, unchanged (107 frames at 24 fps, nearest source frame, centred window, INTER_AREA cover-resize + centre crop to 672 x 384,
        H.264 crf 10) -> clips/<stem>.mp4, stem = nv_<run>. The source must have 150 frames (the label geometry assumes it), else the run is skipped.
Output: manifest.jsonl (one row per kept run: stem, scene, run, shard, in_mt3 (stem in train_mt3_nv.txt), camera, cameras {cam: mov, mov_ctx,
        mov_r3, mov_r4, frac, speed, unk, physics_ok}, n_src, t0, src_frames, scale, resized, crop_xy, mp4, sec), skipped.jsonl (run, reason),
        lists/all_nv.txt (kept stems), lists/md5_heldout_nv.txt (int(md5(stem)[:8], 16) % 10 == 0, the mt3sub rule; informational),
        summary.json. A run with a manifest row and a clip is skipped on a re-run.
--compare-mt3sub: also apply the camera rule to mt3sub's simgt_allcam and report how often it picks the camera DIS picked (summary.json)."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, glob, time, hashlib, argparse, collections
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import prep_nv_clips as PC
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'; NVX = DW + '/data/nvsynth/nvx'; RAW = DW + '/data/nvsynth/raw_rgb'; SUB = DW + '/data/nvsynth/mt3sub'
LIST = DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/cdiag/mt3/lists/train_mt3_nv.txt'
PH = {}


def stats(g, cam):
    m, v, unk = g[cam + '|m'], g[cam + '|v'], g[cam + '|unk']; sp = np.linalg.norm(v, axis=-1)
    return dict(mov=int(m.sum()), mov_ctx=int(m[:4].sum()), mov_r3=int(m[3].sum()), mov_r4=int(m[4].sum()), frac=round(float(m.mean()), 4),
                speed=round(float(sp[m].mean()), 4) if m.any() else 0.0, unk=int(unk.sum()))


def pick(per, cams): return max(cams, key=lambda c: (per[c]['mov'], -cams.index(c)))      # cams sorted: ties go to the alphabetically first


def one(arg):
    run, shard, in_mt3 = arg; sc = run.rsplit('_', 2)[0]; stem = 'nv_' + run; t = time.time()
    try:
        fg = '%s/simgt_allcam/%s.npz' % (NVX, stem)
        if not os.path.exists(fg): return dict(run=run, scene=sc, shard=shard, skip='no_labels')
        if sc not in PH: PH[sc] = np.load('%s/meta/physics_%s.npz' % (NVX, sc))
        g = np.load(fg); lab = sorted(set(k.split('|')[0] for k in g.files)); raw = sorted(os.path.basename(p)[:-4] for p in glob.glob('%s/%s/%s/*.mp4' % (RAW, sc, run)))
        per = {}; cand = []
        for cam in lab:
            per[cam] = stats(g, cam); key = '%s|%s|com' % (run, cam); ok = key in PH[sc].files
            if ok: com = PH[sc][key]; ok = com.ndim == 3 and com.shape[1] == 150 and bool(np.isfinite(com).all())
            per[cam]['physics_ok'] = bool(ok)
            if ok and cam in raw: cand.append(cam)
        if not cand: return dict(run=run, scene=sc, shard=shard, skip='no_valid_camera', labelled=lab, raw=raw)
        best = pick(per, cand); dst = '%s/clips/%s.mp4' % (NVX, stem); tmp = '%s/clips/_%s.tmp.mp4' % (NVX, stem)
        geo = PC.cut('%s/%s/%s/%s.mp4' % (RAW, sc, run, best), tmp, root=NVX)      # the frames of the mapping this set declares (nvtime.py)
        if geo['n_src'] != 150: os.remove(tmp); return dict(run=run, scene=sc, shard=shard, skip='n_src_%d' % geo['n_src'])
        os.replace(tmp, dst)
        return dict(stem=stem, scene=sc, run=run, shard=shard, in_mt3=in_mt3, camera=best, cameras=per, n_labelled=len(lab), n_candidates=len(cand),
                    sec=round(time.time() - t, 1), mp4='clips/%s.mp4' % stem, **geo)
    except Exception as e:
        import traceback; return dict(run=run, scene=sc, shard=shard, error='%r %s' % (e, traceback.format_exc()[-600:]))


def compare_mt3sub():
    agree = collections.Counter(); tot = collections.Counter()
    for l in open(SUB + '/manifest.jsonl'):
        r = json.loads(l); fg = '%s/simgt_allcam/%s.npz' % (SUB, r['stem'])
        if not os.path.exists(fg): continue
        g = np.load(fg); cams = sorted(set(k.split('|')[0] for k in g.files)); per = {c: stats(g, c) for c in cams}
        tot[r['scene']] += 1; agree[r['scene']] += int(pick(per, cams) == r['camera'])
    return {s: [agree[s], tot[s]] for s in sorted(tot)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=16); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--compare-mt3sub', action='store_true'); a = ap.parse_args()
    for d in ('clips', 'lists'): os.makedirs('%s/%s' % (NVX, d), exist_ok=True)
    mt3 = set(l.strip() for l in open(LIST) if l.strip()); todo = []; shard_of = {}
    for f in sorted(glob.glob(NVX + '/runs_s*.txt')):
        sh = int(os.path.basename(f)[6:-4])
        for l in open(f):
            if l.strip(): assert l.strip() not in shard_of, l; shard_of[l.strip()] = sh
    have = {}
    if os.path.exists(NVX + '/manifest.jsonl'):
        for l in open(NVX + '/manifest.jsonl'):
            r = json.loads(l)
            if os.path.exists('%s/clips/%s.mp4' % (NVX, r['stem'])): have[r['run']] = r
    todo = [(r, sh, ('nv_' + r) in mt3) for r, sh in sorted(shard_of.items()) if r not in have]
    if a.limit: todo = todo[:a.limit]
    print('runs', len(shard_of), 'already done', len(have), 'todo', len(todo), 'procs', a.procs, flush=True); t0 = time.time(); n = nerr = 0; skipped = []
    with Pool(a.procs) as Pp:
        for r in Pp.imap_unordered(one, todo):
            n += 1
            if 'error' in r: nerr += 1; print('ERR', r['run'], r['error'], flush=True); continue
            if 'skip' in r: skipped.append(r); print('SKIP', json.dumps(r), flush=True); continue
            have[r['run']] = r
            if n % 100 == 0 or n == len(todo): print('%d/%d %.0fs last %s cam %s mov %d' % (n, len(todo), time.time() - t0, r['stem'], r['camera'], r['cameras'][r['camera']]['mov']), flush=True)
    rows = [have[k] for k in sorted(have)]
    with open(NVX + '/manifest.tmp.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    os.replace(NVX + '/manifest.tmp.jsonl', NVX + '/manifest.jsonl')
    with open(NVX + '/skipped.jsonl', 'w') as f:
        for r in skipped: f.write(json.dumps(r) + '\n')
    stems = [r['stem'] for r in rows]; open(NVX + '/lists/all_nv.txt', 'w').write(''.join(s + '\n' for s in stems))
    open(NVX + '/lists/md5_heldout_nv.txt', 'w').write(''.join(s + '\n' for s in stems if int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 10 == 0))
    S = collections.defaultdict(collections.Counter)
    for r, sh in shard_of.items(): S['%d|%s' % (sh, r.rsplit('_', 2)[0])]['runs'] += 1; S['%d|%s' % (sh, r.rsplit('_', 2)[0])]['runs_in_mt3'] += int(('nv_' + r) in mt3)
    for r in rows:
        q = S['%d|%s' % (r['shard'], r['scene'])]; q['kept'] += 1; q['kept_in_mt3'] += int(r['in_mt3']); q['cam_' + r['camera']] += 1
        q['kept_no_motion'] += int(r['cameras'][r['camera']]['mov'] == 0); q['fewer_than_4_candidates'] += int(r['n_candidates'] < 4)
    for r in skipped: S['%d|%s' % (r['shard'], r['scene'])]['skip_' + r['skip']] += 1
    summ = dict(runs=len(shard_of), kept=len(rows), skipped=len(skipped), errors=nerr, per_shard_scene={k: dict(v) for k, v in sorted(S.items())})
    if a.compare_mt3sub: summ['mt3sub_simgt_rule_agrees_with_dis_camera'] = compare_mt3sub()
    json.dump(summ, open(NVX + '/summary.json', 'w'), indent=1)
    print(json.dumps(summ)); print('NVX_CLIPS_DONE kept', len(rows), 'skipped', len(skipped), 'errors', nerr, '%.0fs' % (time.time() - t0), flush=True)
    sys.exit(1 if nerr else 0)


if __name__ == '__main__':
    main()
