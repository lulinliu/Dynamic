#!/usr/bin/env python3
"""wisa_clips.py -- WISA candidates (data/wisa/raw) -> 107-frame 24 FPS clips at 672 x 384 like the NVIDIA clips and the nvwisa W1 rule:
window centred (t0 = max(0, (duration - 106/24 - 0.001) / 2)), nearest source frame (no blending, no repeated frames since fps >= 23.9),
cover-resize (cv2 INTER_AREA) + centre crop, libx264 crf 10 -> data/wisa/clips/wisa_<first 16 hex of the video name>.mp4.
Checks (fixed before looking at any clip; computed on the window at 336 x 192, DIS MEDIUM, steps j -> j + 4, j = 0, 4, .., 100):
  camera   the 2D median flow of the border ring (12 % of each side) = camera motion; static if its magnitude (x2 = 672-scale px per 4 frames)
           has median <= 0.5 and 90th percentile <= 1.5
  cut      no step with mean |I_j+1 - I_j| > 40 grey (a scene cut)
  motion   the 95th percentile of |flow - camera| over the frame, median over steps, >= 1.0 px per 4 frames at 672 scale (something moves)
Kept: the first 10 per label (candidates are in md5 order) that pass all three -> data/wisa/wisa_set.jsonl (stem, video_name, label, caption,
checks), data/wisa/clip_checks.jsonl (every candidate)."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import json, collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, cv2, av
cv2.setNumThreads(1)
D0 = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/data/wisa'; NF, FPS, H, W = 107, 24.0, 384, 672
D = os.environ.get('WISA_ROOT', D0); PER_LABEL = int(os.environ.get('WISA_PER_LABEL', '10'))   # another set (data/wisa/x2): its own raw / clips / candidates / wisa_set


def cover(fr):
    h, w = fr.shape[:2]; s = max(W / w, H / h); nw, nh = int(round(w * s)), int(round(h * s))
    r = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA); y0, x0 = (nh - H) // 2, (nw - W) // 2
    return r[y0:y0 + H, x0:x0 + W]


def one(rec):
    vn = rec['video_name']; stem = 'wisa_' + vn[:16]; out = '%s/clips/%s.mp4' % (D, stem)
    try:
        src = '%s/raw/%s' % (D, vn)
        with av.open(src) as c:   # pass 1: frame count only (many candidates are 4K: decoding a whole one into memory is ~6 GB per worker)
            fps = float(c.streams.video[0].average_rate); n = sum(1 for _ in c.decode(video=0))
        dur = n / fps; t0 = max(0.0, (dur - (NF - 1) / FPS - 1e-3) / 2); ts = np.arange(n) / fps
        idx = [int(np.argmin(np.abs(ts - (t0 + k / FPS)))) for k in range(NF)]
        if idx[-1] >= n or len(set(idx)) < NF: return dict(stem=stem, video_name=vn, label=rec['label'], ok=False, why='short_or_repeat', n=n, fps=fps)
        pos = {i: k for k, i in enumerate(idx)}; clip = [None] * NF
        with av.open(src) as c:   # pass 2: keep only the window's frames, cover-resized at once
            for j, f in enumerate(c.decode(video=0)):
                if j in pos: clip[pos[j]] = cover(f.to_ndarray(format='rgb24'))
                if j >= idx[-1]: break
        if any(x is None for x in clip): return dict(stem=stem, video_name=vn, label=rec['label'], ok=False, why='decode_mismatch', n=n, fps=fps)
        g = [cv2.cvtColor(cv2.resize(x, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for x in clip]
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); ring = np.zeros((H // 2, W // 2), bool); bh, bw = int(0.12 * H / 2), int(0.12 * W / 2)
        ring[:bh] = ring[-bh:] = True; ring[:, :bw] = ring[:, -bw:] = True; cam, mot = [], []
        for j in range(0, NF - 4, 4):
            f = dis.calc(g[j], g[j + 4], None); cm = np.median(f[ring], axis=0); cam.append(2 * float(np.linalg.norm(cm)))
            mot.append(2 * float(np.percentile(np.linalg.norm(f - cm, axis=-1), 95)))
        cut = max(float(np.abs(g[j + 1].astype(np.float32) - g[j].astype(np.float32)).mean()) for j in range(NF - 1))
        chk = dict(cam_med=round(float(np.median(cam)), 3), cam_p90=round(float(np.percentile(cam, 90)), 3), max_step_diff=round(cut, 1), motion_med=round(float(np.median(mot)), 3))
        ok = chk['cam_med'] <= 0.5 and chk['cam_p90'] <= 1.5 and cut <= 40 and chk['motion_med'] >= 1.0
        os.makedirs(D + '/clips', exist_ok=True)
        if ok and not os.path.exists(out):
            o = av.open(out + '.tmp.mp4', 'w'); st = o.add_stream('libx264', rate=24); st.width, st.height, st.pix_fmt = W, H, 'yuv420p'; st.options = {'crf': '10', 'preset': 'medium'}
            for im in clip:
                for pk in st.encode(av.VideoFrame.from_ndarray(im, format='rgb24')): o.mux(pk)
            for pk in st.encode(): o.mux(pk)
            o.close(); os.replace(out + '.tmp.mp4', out)
        return dict(stem=stem, video_name=vn, label=rec['label'], ok=ok, n=n, fps=round(fps, 3), t0=round(t0, 4), src_frames=idx, **chk)
    except Exception as e:
        return dict(stem=stem, video_name=vn, label=rec['label'], ok=False, why=repr(e)[:200])


def main():
    C = [json.loads(l) for l in open(D + '/candidates.jsonl')]
    if os.path.abspath(D) != os.path.abspath(D0):   # a second set: no video and no stem of the first set
        old = [json.loads(l) for l in open(D0 + '/candidates.jsonl')]
        for d_ in ('x2', 'x3'):                                               # every other selection made so far
            f_ = '%s/%s/candidates.jsonl' % (D0, d_)
            if os.path.exists(f_) and os.path.abspath(D0 + '/' + d_) != os.path.abspath(D): old += [json.loads(l) for l in open(f_)]
        ov = {r['video_name'] for r in old}; os_ = {'wisa_' + r['video_name'][:16] for r in old}
        assert not ov & {c['video_name'] for c in C} and not os_ & {'wisa_' + c['video_name'][:16] for c in C}, 'the second set repeats candidates / stems of the first'
        assert len({c['video_name'][:16] for c in C}) == len(C), 'stems (first 16 hex) are not unique'
    assert os.environ.get('SLURM_JOB_ID'), 'run inside a Slurm job (srcfield/slurm/corr_wisa_clips.sbatch), never on the login node'
    PART = D + '/clip_checks.partial.jsonl'; done = {}   # results so far: a rerun continues; a killed worker stops the job (no silent hang)
    if os.path.exists(PART):
        for l in open(PART): r = json.loads(l); done[r['video_name']] = r
    todo = [c for c in C if c['video_name'] not in done]; print('WISA_CLIPS candidates %d done %d todo %d' % (len(C), len(done), len(todo)), flush=True)
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))) as ex, open(PART, 'a') as f:
        for i, fu in enumerate(as_completed([ex.submit(one, c) for c in todo])):
            r = fu.result(); done[r['video_name']] = r; f.write(json.dumps(r) + '\n'); f.flush()
            if (i + 1) % 25 == 0 or i + 1 == len(todo): print('  %d / %d  pass so far %d' % (i + 1, len(todo), sum(x['ok'] for x in done.values())), flush=True)
    R = [done[c['video_name']] for c in C]
    caps = {c['video_name']: c for c in C}
    with open(D + '/clip_checks.jsonl', 'w') as f: f.writelines(json.dumps(r) + '\n' for r in R)
    keep, n = [], collections.Counter()
    for r in R:
        if r['ok'] and n[r['label']] < PER_LABEL: keep.append(dict(r, caption=caps[r['video_name']].get('captions'))); n[r['label']] += 1
    with open(D + '/wisa_set.jsonl', 'w') as f: f.writelines(json.dumps(r) + '\n' for r in keep)
    for r in R:   # clips written for candidates beyond the 10 per label are not needed
        if r['ok'] and r['stem'] not in {k['stem'] for k in keep} and os.path.exists('%s/clips/%s.mp4' % (D, r['stem'])): os.remove('%s/clips/%s.mp4' % (D, r['stem']))
    fails = collections.Counter('pass' if r['ok'] else ('camera' if r.get('cam_med', 0) > 0.5 or r.get('cam_p90', 0) > 1.5 else 'cut' if r.get('max_step_diff', 0) > 40 else 'still' if 'motion_med' in r else r.get('why', '?')[:30]) for r in R)
    os.remove(PART)   # everything is in clip_checks.jsonl now
    print('WISA_CLIPS kept', len(keep), dict(n), 'checks', dict(fails), flush=True)


if __name__ == '__main__':
    main()
