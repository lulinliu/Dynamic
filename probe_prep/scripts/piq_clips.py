#!/usr/bin/env python3
"""piq_clips.py [--limit K --root DIR] -- Physics-IQ full videos (take-1 of the Verified set, take-2 of the original set: the Verified take-2
files do not decode past frame 89) -> clips in the LPD format (the WISA / NVIDIA clip form): 384 x 672, 24 FPS, 107 frames, with
CLIP FRAME 16 = THE SWITCH FRAME (source frame 89 of the 30 FPS, 240-frame video = the last conditioning frame of the benchmark), i.e. 17 context
frames + 90 future frames (3.75 s of the benchmark's 5 s). A TEST-ONLY domain for the LPD state model: nothing here is ever trained on.

Timing, --native (2026-12-07, the form to use): clip frame k = source frame 89 + (k - 16): 107 CONSECUTIVE source frames at the source's
own 30 fps (17 context frames + 90 future frames = 3 s), written at 30 fps -> data/physiq/nat/. Nothing is resampled.
Timing without --native (the first version, kept for the record; -> data/physiq/): clip frame k shows the source frame nearest to
89 / 30 + (k - 16) / 24 s, written at 24 fps. Every 4th frame step then spans TWO source frames (step 1.25): an irregular time base. Geometry: cover-resize (cv2 INTER_AREA) + centre crop, libx264 crf 10.
Rows: all 198 take-1 clips (stem piq_<id>_t1, id = the take-1 file number 0001..0198), then the 198 take-2 clips of the same scenario and view
(stem piq_<id>_t2, the SAME id as its take-1 partner; the take-2 file number is id + 198).
Label = the benchmark's category (descriptions_base.csv); scenario and view are kept in the row.
Recorded per clip, nothing is filtered (the benchmark is static-camera by construction; the numbers are for the reader):
  cam_med / cam_p90 / max_step_diff / motion_med   the checks of wisa_clips.py, same definitions
  switch_mae   mean |grey| difference between clip frame 16 and the take's switch-frame JPEG (both at 672 x 384). Rule (added 2026-12-06 after the
               first run: three original take-2 files, silk-cover, are 7.7-14.6 off at frame 89): when it is > 6 at source frame 89, the frame in
               89 +- 8 nearest to the JPEG becomes the switch frame if its MAE is <= 6 (switch_src; the clip is cut around it), otherwise the take
               is LEFT OUT of piq_set.jsonl (its take-1 partner stays; piq_checks.jsonl lists every take). Take-1 must always pass.
  pair_mae16   mean |grey| difference between the take-1 and take-2 clips at frame 16 (how alike the two takes start)
-> <root>/clips/<stem>.mp4 (up to 396 files), <root>/piq_checks.jsonl, <root>/piq_set.jsonl (the set file lpd/wisa_tracks.py and lpd/cache_wisa.py read with
LPD_WISA_ROOT=<root> LPD_WISA_SET=piq_set.jsonl). CPU job only (srcfield/slurm/lpd_piq_clips.sbatch)."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, csv, json, re, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, cv2, av
cv2.setNumThreads(1)
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'; PQ = DW + '/data/physiq'
T1 = PQ + '/physics-IQ-benchmark-verified/full-videos/take-1/30FPS'; T2 = PQ + '/physics-IQ-benchmark-orig-take2/full-videos/take-2/30FPS'
SWF = PQ + '/physics-IQ-benchmark-verified/switch-frames'; DESC = PQ + '/physics-IQ-benchmark/descriptions/best_practice/descriptions_base.csv'
NF, FPS, H, W, SW, SFPS, NSRC, REF = 107, 24.0, 384, 672, 89, 30.0, 240, 16; SEARCH, MAXMAE = 8, 6.0
PAT = re.compile(r'^(\d{4})_full-videos_30FPS_perspective-(left|center|right)_take-([12])_trimmed-(.+)\.mp4$')


def cover(fr):
    h, w = fr.shape[:2]; s = max(W / w, H / h); nw, nh = int(round(w * s)), int(round(h * s))
    r = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA); y0, x0 = (nh - H) // 2, (nw - W) // 2
    return r[y0:y0 + H, x0:x0 + W]


NATIVE = os.environ.get('PIQ_NATIVE') == '1'   # --native (2026-12-07): the clip is 107 CONSECUTIVE source frames at the source's own 30 fps (sw - 16 .. sw + 90), nothing resampled


def src_frames(n, fps, sw=SW):
    if NATIVE: return list(range(sw - REF, sw - REF + NF))
    ts = np.arange(n) / fps; return [int(np.argmin(np.abs(ts - (sw / SFPS + (k - REF) / FPS)))) for k in range(NF)]


def read_clip(path, sw=SW):
    """-> the 107 clip frames (H, W, 3) uint8, the source frame count, fps, the source frame indices, the source frame size"""
    with av.open(path) as c:
        st = c.streams.video[0]; fps = float(st.average_rate); assert abs(fps - SFPS) < 0.01, (path, fps)
        idx = src_frames(NSRC, fps, sw); assert idx[REF] == sw and len(set(idx)) == NF and idx[-1] < NSRC, (idx[REF], len(set(idx)), idx[-1]); pos = {i: k for k, i in enumerate(idx)}
        clip = [None] * NF; n = 0; size = None
        for j, f in enumerate(c.decode(video=0)):
            n += 1
            if j in pos: a = f.to_ndarray(format='rgb24'); size = a.shape[:2]; clip[pos[j]] = cover(a)
    assert n == NSRC, (path, 'frames', n, 'expected', NSRC); assert all(x is not None for x in clip), path
    return clip, n, fps, idx, size


def find_switch(path, jpg, lo=SW - SEARCH, hi=SW + SEARCH):
    """the source frame in [lo, hi] nearest (grey MAE at 672 x 384) to the switch-frame JPEG -> (frame, its MAE, {frame: MAE})"""
    ref = grey(cover(np.ascontiguousarray(jpg[..., ::-1]))); e = {}
    with av.open(path) as c:
        for j, f in enumerate(c.decode(video=0)):
            if lo <= j <= hi: e[j] = float(np.abs(grey(cover(f.to_ndarray(format='rgb24'))) - ref).mean())
            if j >= hi: break
    b = min(e, key=e.get); return b, e[b], e


def checks(clip):
    g = [cv2.cvtColor(cv2.resize(x, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for x in clip]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); ring = np.zeros((H // 2, W // 2), bool); bh, bw = int(0.12 * H / 2), int(0.12 * W / 2)
    ring[:bh] = ring[-bh:] = True; ring[:, :bw] = ring[:, -bw:] = True; cam, mot = [], []
    for j in range(0, NF - 4, 4):
        f = dis.calc(g[j], g[j + 4], None); cm = np.median(f[ring], axis=0); cam.append(2 * float(np.linalg.norm(cm)))
        mot.append(2 * float(np.percentile(np.linalg.norm(f - cm, axis=-1), 95)))
    cut = max(float(np.abs(g[j + 1].astype(np.float32) - g[j].astype(np.float32)).mean()) for j in range(NF - 1))
    return dict(cam_med=round(float(np.median(cam)), 3), cam_p90=round(float(np.percentile(cam, 90)), 3), max_step_diff=round(cut, 1), motion_med=round(float(np.median(mot)), 3))


def write_clip(clip, out, rate=None):
    from fractions import Fraction
    rate = Fraction(30 if NATIVE else 24) if rate is None else Fraction(rate); assert len(clip) == NF
    o = av.open(out + '.tmp.mp4', 'w'); st = o.add_stream('libx264', rate=rate); st.width, st.height, st.pix_fmt = W, H, 'yuv420p'; st.options = {'crf': '10', 'preset': 'medium'}
    for im in clip:
        for pk in st.encode(av.VideoFrame.from_ndarray(im, format='rgb24')): o.mux(pk)
    for pk in st.encode(): o.mux(pk)
    o.close(); os.replace(out + '.tmp.mp4', out)
    with av.open(out) as c:                                                   # what the readers will see
        s = c.streams.video[0]; k = sum(1 for _ in c.decode(video=0)); assert (k, s.width, s.height) == (NF, W, H) and abs(float(s.average_rate) - float(rate)) < 1e-3, (out, k, s.width, s.height, s.average_rate, rate)


def grey(x): return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)


def pair(job):
    root, sid, f1, f2, view, name, cat, swf = job; rows = []; ref = None
    for take, src in ((1, T1 + '/' + f1), (2, T2 + '/' + f2)):
        stem = 'piq_%04d_t%d' % (sid, take); clip, n, fps, idx, size = read_clip(src); out = '%s/clips/%s.mp4' % (root, stem)
        j = cv2.imread(swf[take - 1], cv2.IMREAD_COLOR); assert j is not None, swf[take - 1]; jg = grey(cover(np.ascontiguousarray(j[..., ::-1])))
        mae = float(np.abs(jg - grey(clip[REF])).mean()); extra = {}
        if mae > MAXMAE:                                                      # source frame 89 is not this take's switch frame: look for it nearby (seen: the original take-2 files of one scenario)
            b, eb, e = find_switch(src, j); extra = dict(switch_mae89=round(mae, 3), switch_search={str(k): round(v, 2) for k, v in sorted(e.items())})
            if eb <= MAXMAE and b != SW: clip, n, fps, idx, size = read_clip(src, b); mae = float(np.abs(jg - grey(clip[REF])).mean()); write_clip(clip, out)   # replaces a clip cut at 89
        ok = mae <= MAXMAE
        if ok and not os.path.exists(out): write_clip(clip, out)
        if not ok and os.path.exists(out): os.remove(out)                     # no frame near 89 is the switch frame: this take is left out (its partner stays)
        r = dict(stem=stem, video_name=os.path.basename(src), label=cat, scenario=name, view=view, take=take, sid=sid, ok=ok, n=n, fps=round(fps, 3), clip_fps=30.0 if NATIVE else 24.0, src_size=list(size), switch_src=idx[REF], src_frames=idx, **checks(clip), **extra)
        r['switch_mae'] = round(mae, 3)
        if take == 1: ref = grey(clip[REF])
        else: r['pair_mae16'] = round(float(np.abs(grey(clip[REF]) - ref).mean()), 3)
        rows.append(r)
    rows[0]['pair_mae16'] = rows[1]['pair_mae16']; return rows   # (take 2 at its own switch frame)


def main():
    global NATIVE
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=''); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--native', action='store_true'); a = ap.parse_args()
    NATIVE = a.native; os.environ['PIQ_NATIVE'] = '1' if NATIVE else '0'; DEF = PQ + '/nat' if NATIVE else PQ; a.root = a.root or DEF                      # the workers read PIQ_NATIVE (set here) however they are started
    assert os.environ.get('SLURM_JOB_ID'), 'run inside a Slurm job (srcfield/slurm/lpd_piq_clips.sbatch), never on the login node'
    assert not a.limit or os.path.abspath(a.root) != os.path.abspath(DEF), '--limit is a test: use another --root'
    cat = {}
    for r in csv.DictReader(open(DESC)):
        m = re.match(r'^(\d{4})_perspective-(left|center|right)_take-([12])_trimmed-(.+)\.mp4$', r['scenario']); assert m, r['scenario']
        if m.group(3) == '1': cat[int(m.group(1))] = (m.group(2), m.group(4), r['category'])
    one, two = {}, {}
    for d, tk, dst in ((T1, '1', one), (T2, '2', two)):
        for f in sorted(os.listdir(d)):
            m = PAT.match(f); assert m and m.group(3) == tk, (d, f); dst[(m.group(2), m.group(4))] = (int(m.group(1)), f)
    assert len(one) == len(two) == 198 and set(one) == set(two) and len(cat) == 198, (len(one), len(two), len(cat))
    sw = {}
    for f in os.listdir(SWF):
        m = re.match(r'^(\d{4})_switch-frames_anyFPS_perspective-(left|center|right)_(take-2_)?trimmed-(.+)\.jpg$', f); assert m, f
        assert (int(m.group(1)) > 198) == bool(m.group(3)), f; sw[int(m.group(1))] = (m.group(2), m.group(4), f)
    jobs = []
    for (view, name), (sid, f1) in sorted(one.items(), key=lambda kv: kv[1][0]):
        sid2, f2 = two[(view, name)]; assert sid2 == sid + 198 and cat[sid][:2] == (view, name) and sw[sid][:2] == sw[sid2][:2] == (view, name), (sid, sid2, view, name, cat.get(sid), sw.get(sid))
        jobs.append((a.root, sid, f1, f2, view, name, cat[sid][2], (SWF + '/' + sw[sid][2], SWF + '/' + sw[sid2][2])))
    assert [j[1] for j in jobs] == list(range(1, 199))
    if a.limit: jobs = jobs[:a.limit]
    os.makedirs(a.root + '/clips', exist_ok=True); res = {}; nproc = int(os.environ.get('SLURM_CPUS_PER_TASK', '4')); print('PIQ_CLIPS pairs', len(jobs), 'procs', nproc, flush=True)
    with ProcessPoolExecutor(nproc) as ex:
        for i, fu in enumerate(as_completed([ex.submit(pair, j) for j in jobs])):
            rows = fu.result(); res[rows[0]['sid']] = rows                       # a failing pair raises here: nothing is skipped silently
            if (i + 1) % 25 == 0 or i + 1 == len(jobs): print('  %d / %d' % (i + 1, len(jobs)), flush=True)
    A = [res[j[1]][0] for j in jobs] + [res[j[1]][1] for j in jobs]; assert len({r['stem'] for r in A}) == len(A) == 2 * len(jobs)
    with open(a.root + '/piq_checks.jsonl.tmp', 'w') as f: f.writelines(json.dumps(r) + '\n' for r in A)        # every take, kept or not
    os.replace(a.root + '/piq_checks.jsonl.tmp', a.root + '/piq_checks.jsonl')
    for r in A:
        if 'switch_mae89' in r: print('SWITCH', r['stem'], r['scenario'], r['view'], 'MAE at 89: %.2f' % r['switch_mae89'], '-> source frame', r['switch_src'], 'MAE %.2f' % r['switch_mae'], 'kept' if r['ok'] else 'LEFT OUT', r['switch_search'])
    R = [r for r in A if r['ok']]; assert all(r['ok'] for r in A if r['take'] == 1), 'a take-1 clip does not show its switch frame at frame 16'
    if NATIVE:                                                                # the proof of the fix: every clip is 107 consecutive source frames around its switch frame
        for r in R: assert r['src_frames'] == list(range(r['switch_src'] - REF, r['switch_src'] - REF + NF)) and r['src_frames'][0] >= 0 and r['src_frames'][-1] < r['n'] and r['clip_fps'] == 30.0, r['stem']
        print('NATIVE: all %d clips are consecutive source frames (no skipped or repeated index), 30 fps, switch frame at clip frame 16' % len(R))
    else: print('RESAMPLED (30 -> 24 fps, nearest source frame): clips with a skipped source index: %d of %d' % (sum(any(b - c != 1 for c, b in zip(r['src_frames'], r['src_frames'][1:])) for r in R), len(R)))
    with open(a.root + '/piq_set.jsonl.tmp', 'w') as f: f.writelines(json.dumps({k: v for k, v in r.items() if k != 'switch_search'}) + '\n' for r in R)
    os.replace(a.root + '/piq_set.jsonl.tmp', a.root + '/piq_set.jsonl')
    q = lambda k, rs: [round(float(x), 3) for x in np.percentile([r[k] for r in rs], [0, 50, 90, 100])]
    t1 = [r for r in R if r['take'] == 1]; t2 = [r for r in R if r['take'] == 2]
    print('source sizes', sorted({tuple(r['src_size']) for r in R}), 'labels', sorted({r['label'] for r in R}))
    for k in ('cam_med', 'cam_p90', 'max_step_diff', 'motion_med'): print('%-14s min / median / p90 / max  take-1 %s  take-2 %s' % (k, q(k, t1), q(k, t2)))
    print('switch_mae (clip frame 16 vs the take\'s switch-frame JPEG) take-1', q('switch_mae', t1), 'take-2', q('switch_mae', t2), '| pair_mae16 (take-1 vs take-2 at frame 16)', q('pair_mae16', t1))
    wis = lambda r: r['cam_med'] <= 0.5 and r['cam_p90'] <= 1.5 and r['max_step_diff'] <= 40 and r['motion_med'] >= 1.0
    print('would pass the WISA checks (camera static, no cut, something moves): take-1 %d / %d, take-2 %d / %d' % (sum(map(wis, t1)), len(t1), sum(map(wis, t2)), len(t2)))
    assert all(r['switch_mae'] <= MAXMAE for r in R) and len(os.listdir(a.root + '/clips')) == len(R), (len(os.listdir(a.root + '/clips')), len(R))
    print('PIQ_CLIPS_DONE', len(R), 'clips (take-1 %d, take-2 %d; switch frame moved %d, left out %d) ->' % (len(t1), len(t2), sum(r['switch_src'] != SW for r in R), len(A) - len(R)), a.root, flush=True)


if __name__ == '__main__':
    main()
