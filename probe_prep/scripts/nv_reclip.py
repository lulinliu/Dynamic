#!/usr/bin/env python3
"""nv_reclip.py SRC_SET DST_SET [--dis] [--procs N] [--limit N] -- the clips of an existing NVIDIA set, cut again with the time mapping that the
DESTINATION set declares (nvtime.py; DST_SET/time.json must exist: `nvtime.py --init DST_SET seq30`). Run inside a Slurm job.

Why (2026-12-07): the legacy sets (mt3sub, nvx) are near24: 107 frames on a 24 fps timeline, nearest 30 fps source frame, so every 4th step
spans two source frames (judder). The new sets are seq30: consecutive source frames, clip frame 16 = the same source frame as before.

Same runs, same SELECTED camera (the source set's manifest), same stems, same geometry (prep_nv_clips.cover: INTER_AREA cover-resize to
683 x 384 + centre crop to 672 x 384), same codec (H.264 yuv420p crf 10); only the frames differ, and the file's frame rate (30 for seq30).
  runs    SRC_SET/runs.txt when present (mt3sub's manifest also holds a smoke-test run outside it), else every manifest row
  --dis   also the DIS motion labels of the decoded clip (prep_nv_clips.label, the rule unchanged: per 4 CLIP frames) ->
          labels_dis/nvpool/{labels,ctxlabels}/<stem>.npz (mt3sub has them: sample.py's reference 'dis' and finalize_labels.py read them)
Output: DST_SET/clips/<stem>.mp4, manifest.jsonl (the source row with n_src / t0 / src_frames / time_mode / fps of the new clip; the per-camera
statistics the camera was chosen on are kept under 'cameras_src' = measured on the SOURCE set's mapping), lists/all_nv.txt when the source set
has one (must come out identical). A run whose clip (and labels) exist is skipped."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, time, argparse
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nvtime as NT, prep_nv_clips as PC
RAW = PC.RAW; A = None


def one(r):
    stem = r['stem']; dst = '%s/clips/%s.mp4' % (A.dst, stem); fo = '%s/labels_dis/nvpool/labels/%s.npz' % (A.dst, stem); t = time.time()
    try:
        tmp = '%s/clips/_%s.tmp.mp4' % (A.dst, stem); geo = PC.cut('%s/%s/%s/%s.mp4' % (RAW, r['scene'], r['run'], r['camera']), tmp, root=A.dst)
        assert geo['n_src'] == 150 and geo['src_frames'] == NT.src_index(A.dst) and geo['time_mode'] == NT.mode_of(A.dst), (stem, geo['n_src'])
        out = {k: v for k, v in r.items() if k not in ('cameras', 'sec', 'mp4', 'n_src', 't0', 'src_frames', 'scale', 'resized', 'crop_xy', 'time_mode', 'fps')}
        out.update(cameras_src=r['cameras'], src_set=os.path.basename(A.src.rstrip('/')), mp4='clips/%s.mp4' % stem, **geo)
        if A.dis:
            z = PC.label(tmp); out['dis'] = PC.stats(z)
            np.savez_compressed('%s/labels_dis/nvpool/ctxlabels/%s.npz' % (A.dst, stem), v=z['v'][:4], m=z['m'][:4], nvalid=z['nvalid'][:4], v_DIS=z['v'][:4], m_M1=z['m'][:4])
            np.savez_compressed(fo + '.tmp.npz', **z); os.replace(fo + '.tmp.npz', fo)
        os.replace(tmp, dst); out['sec'] = round(time.time() - t, 1); return out
    except Exception as e:
        import traceback; return dict(stem=stem, error='%r %s' % (e, traceback.format_exc()[-700:]))


def main():
    global A
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--dis', action='store_true')
    ap.add_argument('--procs', type=int, default=16); ap.add_argument('--limit', type=int, default=0); A = ap.parse_args()
    assert os.path.exists(A.dst + '/time.json'), 'declare the mapping of %s first: nvtime.py --init %s seq30' % (A.dst, A.dst)
    assert os.path.abspath(A.src) != os.path.abspath(A.dst) and NT.mode_of(A.src) != NT.mode_of(A.dst), 'source and destination declare the same mapping'
    for d in ['clips', 'lists'] + (['labels_dis/nvpool/labels', 'labels_dis/nvpool/ctxlabels'] if A.dis else []): os.makedirs('%s/%s' % (A.dst, d), exist_ok=True)
    rows = [json.loads(l) for l in open(A.src + '/manifest.jsonl')]
    if os.path.exists(A.src + '/runs.txt'): runs = set(l.strip() for l in open(A.src + '/runs.txt') if l.strip()); rows = [r for r in rows if r['run'] in runs]; assert len(rows) == len(runs), (len(rows), len(runs))
    rows.sort(key=lambda r: r['stem']); assert len(set(r['stem'] for r in rows)) == len(rows)
    have = {}
    if os.path.exists(A.dst + '/manifest.jsonl'):
        for l in open(A.dst + '/manifest.jsonl'):
            r = json.loads(l)
            if os.path.exists('%s/clips/%s.mp4' % (A.dst, r['stem'])) and (not A.dis or os.path.exists('%s/labels_dis/nvpool/labels/%s.npz' % (A.dst, r['stem']))): have[r['stem']] = r
    todo = [r for r in rows if r['stem'] not in have]
    if A.limit: todo = todo[:A.limit]
    print('set', A.dst, 'mapping', NT.mode_of(A.dst), 'frames', NT.src_index(A.dst)[:5], '...', 'from', A.src, '(%s)' % NT.mode_of(A.src), '| rows', len(rows), 'done', len(have), 'todo', len(todo), 'procs', A.procs, 'dis', A.dis, flush=True)
    t0 = time.time(); n = nerr = 0
    with Pool(A.procs) as Pp:
        for r in Pp.imap_unordered(one, todo):
            n += 1
            if 'error' in r: nerr += 1; print('ERR', r['stem'], r['error'], flush=True); continue
            have[r['stem']] = r
            if n % 100 == 0 or n == len(todo): print('%d/%d %.0fs last %s cam %s' % (n, len(todo), time.time() - t0, r['stem'], r['camera']), flush=True)
    out = [have[k] for k in sorted(have)]
    with open(A.dst + '/manifest.tmp.jsonl', 'w') as f:
        for r in out: f.write(json.dumps(r) + '\n')
    os.replace(A.dst + '/manifest.tmp.jsonl', A.dst + '/manifest.jsonl')
    if not A.limit:
        assert nerr == 0 and len(out) == len(rows), 'clips %d of %d, errors %d' % (len(out), len(rows), nerr)
        if os.path.exists(A.src + '/lists/all_nv.txt'):
            txt = ''.join(r['stem'] + '\n' for r in out); assert txt == open(A.src + '/lists/all_nv.txt').read(), 'lists/all_nv.txt would differ from the source set'
            open(A.dst + '/lists/all_nv.txt', 'w').write(txt)
    print('RECLIP_DONE', A.dst, 'clips', len(out), 'of', len(rows), 'errors', nerr, '%.0fs' % (time.time() - t0), flush=True); sys.exit(1 if nerr else 0)


if __name__ == '__main__':
    main()
