#!/usr/bin/env python3
"""wisa_clips_native.py [--limit K --root DIR] -- the WISA clips again, WITHOUT frame-rate resampling (2026-12-07).

Why: wisa_clips.py cut every clip as "the source frame nearest to t0 + k / 24 s". For a 25 or 30 fps source this skips a source frame every
few steps (25 -> 24: one in 25; 30 -> 24: every 4th step spans two source frames), so the time base of the clip is irregular and the tracks
measured on it carry a saw-tooth. Here a clip is 107 source frames with a CONSTANT stride, written at its own frame rate; nothing is resampled.

One set, one rule, both earlier selections (data/wisa/wisa_set.jsonl: 157 clips; data/wisa/x2/wisa_set.jsonl: 1,518 clips; the same videos,
the same stems, so the md5-bucket split of every clip is unchanged and the first set's 23 test clips stay test clips):
  reference   clip frame 16 = the SAME source frame as in the resampled clip (src_frames[16] of the old row): the content at the last context
              frame is unchanged.
  block a / b source rate 23.9 .. 30.1 fps: stride 1, clip frame k = source frame s16 + (k - 16); a = first selection, b = second selection.
  block c     source rate 47.8 .. 60.2 fps (both selections): stride 2 (every second source frame: exact 2:1 decimation, a constant time
              step, effective 23.9 .. 30.1 fps). Kept apart (its own folder and cache) so that it can be left out: it is not "consecutive".
  left out    any other source rate, a window that does not fit in the file, or a source whose frame times are not uniform in the window
              (largest |dt - median dt| > 2 % of the median dt, from the frame timestamps) -> <root>/left_out.jsonl with the reason.
Geometry and encoding as wisa_clips.py (cover-resize INTER_AREA + centre crop to 384 x 672, libx264 crf 10); the file's frame rate is the
clip's own (source rate / stride).
Recorded per clip: fps (source), stride, clip_fps, src_frames (the 107 source indices), dt_dev, the camera / cut / motion numbers of
wisa_clips.py recomputed on the new window (information only: membership is NOT re-decided, the selection rules were fixed on the first cut),
and mae16_old = mean |grey| difference between the new clip's frame 16 and the old clip's frame 16 (the same source frame; > 6 is an error).
-> <root>/{a,b,c}/clips/<stem>.mp4, <root>/{a,b,c}/wisa_set.jsonl (the set files lpd/wisa_tracks.py and lpd/cache_wisa.py read with
LPD_WISA_ROOT=<root>/<block>), <root>/wisa_set.jsonl (all blocks), <root>/left_out.jsonl. CPU job only (srcfield/slurm/lpd_wisa_native.sbatch)."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, argparse, collections
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, cv2, av
cv2.setNumThreads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import piq_clips as PC   # cover, checks, write_clip, grey (the same helpers)
D0 = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/data/wisa'; NF, REF, H, W = 107, 16, 384, 672; DT_MAX, MAE_MAX = 0.02, 6.0
SETS = (('a', D0), ('b', D0 + '/x2'))
ONE = os.environ.get('WISA_NAT_BLOCK', '')   # e.g. d (2026-12-07, a further selection): WISA_NAT_SRC = its resampled selection folder (data/wisa/x3); ALL its clips go to block
if ONE: SETS = ((ONE, os.environ['WISA_NAT_SRC']),)   # <root>/<ONE> (stride-2 clips too, marked by `stride`), with its own left_out.jsonl; the files of the other blocks are not touched
BLOCKS = ONE if ONE else 'abc'


def plan(r):
    """-> (stride, None) or (None, reason)"""
    f = float(r['fps'])
    st = 1 if 23.9 <= f <= 30.1 else 2 if 47.8 <= f <= 60.2 else None
    if st is None: return None, 'source rate %.3f fps' % f
    s16 = r['src_frames'][REF]
    if s16 - st * REF < 0 or s16 + st * (NF - 1 - REF) > r['n'] - 1: return None, 'window does not fit (s16 %d, stride %d, n %d)' % (s16, st, r['n'])
    return st, None


def one(job):
    root, src_root, sel, r = job; stem, vn = r['stem'], r['video_name']
    try:
        st, why = plan(r)
        if st is None: return dict(stem=stem, video_name=vn, label=r['label'], sel=sel, ok=False, why=why, fps=r['fps'])
        s16 = r['src_frames'][REF]; idx = [s16 + st * (k - REF) for k in range(NF)]; pos = {i: k for k, i in enumerate(idx)}; clip = [None] * NF; ts = {}
        with av.open('%s/raw/%s' % (src_root, vn)) as c:
            vs = c.streams.video[0]; rate = Fraction(vs.average_rate); tb = float(vs.time_base)
            assert abs(float(rate) - float(r['fps'])) < 0.01, (stem, float(rate), r['fps'])
            for j, f in enumerate(c.decode(video=0)):
                if idx[0] <= j <= idx[-1] and f.pts is not None: ts[j] = f.pts * tb
                if j in pos: clip[pos[j]] = PC.cover(f.to_ndarray(format='rgb24'))
                if j >= idx[-1]: break
        assert all(x is not None for x in clip), (stem, 'decode mismatch')
        if len(ts) == idx[-1] - idx[0] + 1:
            dt = np.diff([ts[j] for j in range(idx[0], idx[-1] + 1)]); med = float(np.median(dt)); dev = float(np.abs(dt - med).max() / med)
            fps_ts = 1.0 / med
        else: return dict(stem=stem, video_name=vn, label=r['label'], sel=sel, ok=False, why='frames without timestamps', fps=r['fps'])
        if dev > DT_MAX: return dict(stem=stem, video_name=vn, label=r['label'], sel=sel, ok=False, why='frame times not uniform (largest deviation %.3f of the step)' % dev, fps=r['fps'], dt_dev=round(dev, 4))
        if abs(fps_ts - float(rate)) > 0.02 * float(rate): return dict(stem=stem, video_name=vn, label=r['label'], sel=sel, ok=False, why='timestamps say %.3f fps, the header %.3f' % (fps_ts, float(rate)), fps=r['fps'])
        blk = sel if ONE else ('c' if st == 2 else sel); out = '%s/%s/clips/%s.mp4' % (root, blk, stem); crate = rate / st
        if not os.path.exists(out): PC.write_clip(clip, out, crate)
        with av.open('%s/clips/%s.mp4' % (src_root, stem)) as c:               # the old (resampled) clip: its frame 16 is the same source frame
            old = None
            for j, f in enumerate(c.decode(video=0)):
                if j == REF: old = f.to_ndarray(format='rgb24'); break
        mae = float(np.abs(PC.grey(old) - PC.grey(clip[REF])).mean())
        return dict(stem=stem, video_name=vn, label=r['label'], block=blk, sel=sel, ok=True, n=r['n'], fps=round(float(rate), 4), stride=st, clip_fps=round(float(crate), 4),
                    src16=s16, src_frames=idx, dt_dev=round(dev, 5), mae16_old=round(mae, 3), caption=r.get('caption'), checks_resampled={k: r[k] for k in ('cam_med', 'cam_p90', 'max_step_diff', 'motion_med')},
                    **PC.checks(clip))
    except Exception as e:
        import traceback; return dict(stem=stem, video_name=vn, label=r['label'], sel=sel, ok=False, why='ERROR ' + repr(e)[:200] + traceback.format_exc()[-600:], error=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=D0 + '/nat'); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'run inside a Slurm job (srcfield/slurm/lpd_wisa_native.sbatch), never on the login node'
    assert not a.limit or os.path.abspath(a.root) != os.path.abspath(D0 + '/nat'), '--limit is a test: use another --root'
    if ONE and not a.limit:                                                   # a new block must not repeat a clip of the blocks that exist
        have = {json.loads(l)['stem'] for b_ in 'abcdefgh' if b_ != ONE and os.path.exists('%s/%s/wisa_set.jsonl' % (a.root, b_)) for l in open('%s/%s/wisa_set.jsonl' % (a.root, b_))}
        new = {json.loads(l)['stem'] for l in open(SETS[0][1] + '/wisa_set.jsonl')}; assert not have & new, ('block %s repeats clips of other blocks' % ONE, len(have & new))
    os.environ['PIQ_NATIVE'] = '0'; jobs = []
    for sel, d in SETS:
        rows = [json.loads(l) for l in open(d + '/wisa_set.jsonl') if l.strip()]
        if a.limit:                                                           # a test: some of every plan (stride 1, stride 2, left out)
            pl = [plan(r)[0] for r in rows]; rows = [r for r, p in zip(rows, pl) if p == 1][:a.limit] + [r for r, p in zip(rows, pl) if p == 2][:a.limit] + [r for r, p in zip(rows, pl) if p is None][:1]
        jobs += [(a.root, d, sel, r) for r in rows]
    assert len({j[3]['stem'] for j in jobs}) == len(jobs), 'stems repeat between the two selections'
    for b in BLOCKS: os.makedirs('%s/%s/clips' % (a.root, b), exist_ok=True)
    nproc = int(os.environ.get('SLURM_CPUS_PER_TASK', '4')); print('WISA_NATIVE clips', len(jobs), 'procs', nproc, flush=True); res = {}
    with ProcessPoolExecutor(nproc) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one, j) for j in jobs])):
            r = fu.result(); res[r['stem']] = r
            if (i + 1) % 100 == 0 or i + 1 == len(jobs): print('  %d / %d  kept so far %d' % (i + 1, len(jobs), sum(x['ok'] for x in res.values())), flush=True)
    R = [res[j[3]['stem']] for j in jobs]; err = [r for r in R if r.get('error')]
    if err:
        for r in err[:10]: print('ERR', r['stem'], r['why'], flush=True)
        print('FAILED %d clips: nothing is written' % len(err), flush=True); sys.exit(1)
    keep = [r for r in R if r['ok']]; out = [r for r in R if not r['ok']]
    def dump(fn, rows):
        with open(fn + '.tmp', 'w') as f: f.writelines(json.dumps(r) + '\n' for r in rows)
        os.replace(fn + '.tmp', fn)
    for b in BLOCKS: dump('%s/%s/wisa_set.jsonl' % (a.root, b), [r for r in keep if r['block'] == b])
    if ONE: dump('%s/%s/left_out.jsonl' % (a.root, ONE), out)
    else: dump(a.root + '/wisa_set.jsonl', keep); dump(a.root + '/left_out.jsonl', out)
    # ---- the proof of the fix, and what changed
    for r in keep:
        d = np.diff(r['src_frames']); assert len(r['src_frames']) == NF and (d == r['stride']).all() and r['src_frames'][REF] == r['src16'], r['stem']
        assert (ONE or (r['stride'] == 1) == (r['block'] in 'ab')) and 23.9 <= r['clip_fps'] <= 30.1 and r['dt_dev'] <= DT_MAX, r['stem']
    bad = [r['stem'] for r in keep if r['mae16_old'] > MAE_MAX]; assert not bad, ('frame 16 differs from the old clip', len(bad), bad[:10])
    for b in BLOCKS:
        rs = [r for r in keep if r['block'] == b]; n = len(os.listdir('%s/%s/clips' % (a.root, b))); assert n == len(rs), (b, n, len(rs))
        print('block %s: stride 1 (consecutive) %d, stride 2 (50-60 fps sources) %d; per label %s' % (b, sum(r['stride'] == 1 for r in rs), sum(r['stride'] == 2 for r in rs), dict(sorted(collections.Counter(r['label'] for r in rs).items()))))
        bk = collections.Counter(int(__import__('hashlib').md5(r['stem'].encode()).hexdigest()[:8], 16) % 10 for r in rs); te, va = bk[0] + bk[1], bk[2]
        print('block %s: %d clips (test %d, val %d, train %d); clip fps %s; from the first / second selection %d / %d; labels %d' % (
            b, len(rs), te, va, len(rs) - te - va, sorted(collections.Counter(round(r['clip_fps'], 2) for r in rs).items()), sum(r['sel'] == 'a' for r in rs), sum(r['sel'] == 'b' for r in rs), len({r['label'] for r in rs})))
    print('NATIVE: all %d kept clips have a constant source stride (a, b: consecutive source frames; c: every second), frame times uniform within %.0f %%' % (len(keep), 100 * DT_MAX))
    q = lambda k, rs: [round(float(x), 3) for x in np.percentile([r[k] for r in rs], [0, 50, 90, 100])] if rs else None
    print('mae16_old (new frame 16 vs the resampled clip\'s frame 16) min / median / p90 / max', q('mae16_old', keep), '| dt_dev', q('dt_dev', keep))
    for k in ('cam_med', 'cam_p90', 'max_step_diff', 'motion_med'): print('%-14s median: native window %.3f, resampled window %.3f' % (k, np.median([r[k] for r in keep]), np.median([r['checks_resampled'][k] for r in keep])))
    wis = lambda r: r['cam_med'] <= 0.5 and r['cam_p90'] <= 1.5 and r['max_step_diff'] <= 40 and r['motion_med'] >= 1.0
    print('the selection checks recomputed on the native window (information only): %d of %d would pass' % (sum(map(wis, keep)), len(keep)))
    print('left out %d:' % len(out), dict(collections.Counter(r['why'].split(' (')[0] if not r['why'].startswith('source rate') else 'source rate ' + r['why'].split()[2] for r in out)))
    print('WISA_NATIVE_DONE', len(keep), 'clips ->', a.root, flush=True)


if __name__ == '__main__':
    main()
