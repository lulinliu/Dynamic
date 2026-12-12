#!/usr/bin/env python3
"""sd_videos.py OUT STEMSUB[,STEMSUB...] -- one mp4 per test clip for the seed-variance evidence: a 2 x 5 grid at half resolution,
row 1 = the frozen H3, row 2 = the carrier LoRA with the TRUE state; columns = the real clip, noise seeds 1, 2, 3 (runs/lpd-sd30/k<K>o<O>) and 0 (runs/lpd-s1-30).
Frames 0..16 are the context every version is given. GPU (VAE decode, ~11 s per version). LPD_SUB must be the 30 fps set."""
import os, sys, json
import numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, cache_lat as CL, train_dyn as TD
from h3rig import NL, P, NF, LH, LW, H, W
from viz_videos import write
DW = H3.DW


@torch.no_grad()
def main():
    out, subs = sys.argv[1], sys.argv[2].split(','); os.makedirs(out, exist_ok=True); dev = torch.device('cuda'); cache = H3.SUB + '/lpd'; g, stems, scene, held = TD.load_gt(cache, torch.device('cpu'))
    smp = CL.load_sampler(DW + '/models/MiniMaxAI__MiniMax-H3', dev); RJ = {}
    def rj(folder, arm):
        k = (folder, arm)
        if k not in RJ: RJ[k] = (json.load(open('%s/runs/%s/%s/result.json' % (DW, folder, arm)))['clips'], np.load('%s/runs/%s/%s/samples.npy' % (DW, folder, arm), mmap_mode='r'))
        return RJ[k]
    def dec(folder, arm, ci):
        clips, mm = rj(folder, arm); v = np.asarray(smp.decode(smp.unpatchify(torch.from_numpy(np.ascontiguousarray(mm[clips.index(ci)])).reshape(1, NL * P, 96).float().to(dev), NL, LH, LW)))
        assert v.shape == (NF, H, W, 3), v.shape; return v if v.dtype == np.uint8 else np.clip(v, 0, 255).astype(np.uint8)
    def tile(v, text):
        o = np.stack([cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for f in v])
        for i, f in enumerate(o): cv2.rectangle(f, (0, 0), (W // 2, 16), (0, 0, 0), -1); cv2.putText(f, '%s  %s%d' % (text, 'ctx ' if i <= 16 else '+', i if i <= 16 else i - 16), (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        return o
    done = []; tag = ''
    if subs[0].startswith('ALL:'): tag = '_o' + subs[0][4:]; subs = [stems[c] for c in rj('lpd-sd30/k1o%s' % subs[0][4:], 'base')[0]]      # ALL:<o> = every test clip of that third
    for s in subs:
        ci = next(i for i, st in enumerate(stems) if s in st); o = next(o for o in (0, 1, 2) if ci in rj('lpd-sd30/k1o%d' % o, 'base')[0]); name = '%s_%s.mp4' % (scene[ci], stems[ci].split('_')[-1])
        if os.path.exists('%s/%s' % (out, name)): done.append(dict(file=name, scene=scene[ci], stem=stems[ci], ci=ci)); json.dump(done, open('%s/index%s.json' % (out, tag), 'w')); continue
        real = np.asarray(CL.read_frames(stems[ci])); rows = []
        for arm, lab in (('base', 'frozen H3'), ('carry-lora-30-true', 'true state')):
            rows.append(np.concatenate([tile(real, 'real')] + [tile(dec('lpd-sd30/k%do%d' % (k, o), arm, ci), '%s seed %d' % (lab, k)) for k in (1, 2, 3)] + [tile(dec('lpd-s1-30', arm, ci), '%s seed 0' % lab)], 2))
        write('%s/%s' % (out, name), np.concatenate(rows, 1), 30); done.append(dict(file=name, scene=scene[ci], stem=stems[ci], ci=ci)); json.dump(done, open('%s/index%s.json' % (out, tag), 'w')); print('SD_VIDEO', name, flush=True)


if __name__ == '__main__': main()
