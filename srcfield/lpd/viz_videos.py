#!/usr/bin/env python3
"""viz_videos.py OUT SCENES NCLIP ARM=label[,ARM=label...] -- side-by-side videos of sampled arms for a web page (user 2026-12-07: "弄个 video viz 的 html").
For every scene in SCENES (comma list) the NCLIP test clips with the largest true motion (obj_ade_zero of the first arm, clips with a moving
body only) are decoded at full resolution (the samples.npy of runs/lpd-s1/<arm>, VAE only) and written as ONE mp4 per clip: a grid of
'real' (the clip file) + the arms, labelled, with a frame counter (frames 0..16 are the context every arm is given). H.264 / yuv420p.
-> OUT/<scene>_<k>.mp4 and OUT/viz.json (per video: scene, stem, per arm PSNR / object error, the real video's own object error).
GPU job (VAE decode)."""
import os, sys, json
import numpy as np, torch, cv2, av
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, cache_lat as CL
from h3rig import NL, P, NF, LH, LW, H, W
S1 = H3.DW + '/runs/lpd-s1'


def label(im, text, sub):
    cv2.rectangle(im, (0, 0), (W, 30), (0, 0, 0), -1); cv2.putText(im, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(im, sub, (W - 8 - cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0], 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 60), 1, cv2.LINE_AA)


def write(path, canvas, fps):
    tmp = path + '.tmp.mp4'; o = av.open(tmp, 'w'); s = o.add_stream('libx264', rate=fps); s.width, s.height, s.pix_fmt = canvas.shape[2], canvas.shape[1], 'yuv420p'
    s.options = {'crf': '21', 'preset': 'slow', 'movflags': '+faststart'}
    for im in canvas:
        for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(im), format='rgb24')): o.mux(pk)
    for pk in s.encode(): o.mux(pk)
    o.close(); os.replace(tmp, path)


@torch.no_grad()
def main():
    out, scenes, nclip = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3]); arms = [x.split('=', 1) for x in sys.argv[4].split(',')]; os.makedirs(out, exist_ok=True); dev = torch.device('cuda')
    R = {a: json.load(open('%s/%s/result.json' % (S1, a))) for a, _ in arms}; clips = R[arms[0][0]]['clips']; assert all(R[a]['clips'] == clips for a, _ in arms), 'the arms were not sampled on the same clips'
    PC = {a: {p['ci']: p for p in R[a]['per_clip']} for a, _ in arms}; p0 = PC[arms[0][0]]
    mm = {a: np.load('%s/%s/samples.npy' % (S1, a), mmap_mode='r') for a, _ in arms}; assert all(m.shape == (len(clips), NL, P, 96) for m in mm.values()), {a: m.shape for a, m in mm.items()}
    smp = CL.load_sampler(H3.DW + '/models/MiniMaxAI__MiniMax-H3', dev); n = len(arms) + 1; cols = 2 if n <= 4 else 3; rows_ = (n + cols - 1) // cols; meta = []
    for sc in scenes:
        cand = sorted([ci for ci in clips if p0[ci]['scene'] == sc and p0[ci].get('obj_ade_zero') is not None], key=lambda ci: -p0[ci]['obj_ade_zero'])[:nclip]; assert cand, 'no test clip with a moving body in scene %s' % sc
        for k, ci in enumerate(cand):
            stem = p0[ci]['stem']; real = CL.read_frames(stem); assert real.shape == (NF, H, W, 3), real.shape; panels = [('real video', real.copy())]
            for a, lab in arms:
                rws = torch.from_numpy(np.ascontiguousarray(mm[a][clips.index(ci)])).to(dev).view(1, NL * P, 96).float(); assert bool(torch.isfinite(rws).all())
                fr = smp.decode(smp.unpatchify(rws, NL, LH, LW)); assert fr.shape == (NF, H, W, 3), fr.shape; panels.append((lab, np.ascontiguousarray(fr)))
            canvas = np.zeros((NF, rows_ * H, cols * W, 3), np.uint8)
            for j, (lab, fr) in enumerate(panels):
                for t in range(NF): label(fr[t], lab, 'frame %d%s' % (t, ' (given)' if t <= 16 else ''))
                canvas[:, (j // cols) * H:(j // cols + 1) * H, (j % cols) * W:(j % cols + 1) * W] = fr
            name = '%s_%d.mp4' % (sc, k); write('%s/%s' % (out, name), canvas, 24)
            meta.append(dict(file=name, scene=sc, stem=stem, clip=int(ci), true_motion=p0[ci]['obj_ade_zero'], real_obj_ade=p0[ci].get('real_obj_ade'),
                             arms=[dict(arm=a, label=lab, psnr=PC[a][ci]['psnr'], obj_ade=PC[a][ci].get('obj_ade')) for a, lab in arms]))
            print('wrote', name, stem, '%.1f MB' % (os.path.getsize('%s/%s' % (out, name)) / 2 ** 20), flush=True)
    json.dump(dict(grid=[rows_, cols], panels=['real video'] + [lab for _, lab in arms], videos=meta), open(out + '/viz.json.tmp', 'w'), indent=1); os.replace(out + '/viz.json.tmp', out + '/viz.json'); print('VIZ_DONE', out, len(meta), flush=True)


if __name__ == '__main__': main()
