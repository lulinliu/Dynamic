#!/usr/bin/env python3
"""i2v_sample.py -- H3's NATIVE image-to-video (the official fl2va first-frame generation, h3e_core.Sampler.sample with n_ctx = 0) on the test
clips of the set: the keyframe is clip frame --kf (16, the frame all LPD labels refer to), the prompt is the EMPTY prompt of the LPD rig, 107 frames
are generated; generated frame t corresponds to clip frame kf + t (so the first 107 - kf generated frames have a ground truth).
Why (user 2026-12-08: "转向 I2V 会不会好一点"): with one frame the model sees no motion at all, so the state would be the ONLY source of motion.
This script measures the frozen model in that regime (how far apart do the noise seeds put a body, which events happen); it injects no state.
Noise: seed 424243 + 100000 * LPD_SEEDK + clip index (the seed rule of sample.py; the draw order is the official sampler's, not Rig.draw).
LPD_CLIP_STRIDE=S:O as in sample.py.
-> <out>/<arm>/samples.npy (n, NL, P, 96) = the GENERATED latents in the generated video's own time base, result.json with i2v_shift = kf:
eval_gt.py then places the decoded frames at clip frames kf.. before scoring. GPU."""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, cache_lat as CL, train_dyn as TD
from h3rig import NL, P, NF, LH, LW, H, W, log
DW = H3.DW; SEED0 = 424243 + 100000 * int(os.environ.get('LPD_SEEDK', '0'))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', default='i2v'); ap.add_argument('--out', default=DW + '/runs/lpd-i2v30'); ap.add_argument('--cache', default=H3.SUB + '/lpd'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--kf', type=int, default=16); ap.add_argument('--steps', type=int, default=30); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    dev = torch.device('cuda'); out = '%s/%s' % (a.out, a.arm); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    g, stems, scene, held = TD.load_gt(a.cache, dev); sp = TD.splits('id', stems, scene, held, g); tid = [int(i) for i in sp['test_id']]; cs = os.environ.get('LPD_CLIP_STRIDE', '')
    if cs: tid = tid[(int(cs.split(':')[1]) if ':' in cs else 0)::int(cs.split(':')[0])]
    idx = tid[:a.limit] if a.limit else tid; assert idx
    rig = H3.Rig(a.model, dev, act_ckpt=False); smp = CL.load_sampler(a.model, dev); smp.T = rig.T
    e = torch.load(DW + '/probe_prep/bundle/h3train/empty_space_t2va.pt', map_location='cpu', weights_only=True); tags = e['text_token_tags'].reshape(-1).long()
    fs = out + '/samples.npy'; ft = '%s/samples.s%d.n%d.tmp' % (out, a.steps, len(idx)); fd = ft + '.done.json'
    mm = np.lib.format.open_memmap(ft, mode='r+') if os.path.exists(ft) and os.path.exists(fd) else np.lib.format.open_memmap(ft, mode='w+', dtype=np.float32, shape=(len(idx), NL, P, 96))
    done = json.load(open(fd)) if os.path.exists(fd) else {}; per = []
    for i, ci in enumerate(idx):
        t0 = time.time(); fr = CL.read_frames(stems[ci]); kf = np.ascontiguousarray(fr[a.kf])
        if str(ci) not in done:
            enc = dict(prompt_embeds=rig.prm, text_token_tags=tags, keyframe=kf, height=H, width=W); lat = smp.sample(enc, NF, a.steps, SEED0 + ci); assert lat.shape == (1, 24, NL, LH, LW), tuple(lat.shape)
            rows = smp.patchify(lat.float()).reshape(NL, P, 96); assert bool(torch.isfinite(rows).all()); mm[i] = rows.cpu().numpy(); mm.flush()
            if i == 0:                                                       # the generated first frame must be the keyframe (the conditioning took effect), and unpatchify must invert patchify
                assert torch.allclose(smp.unpatchify(rows.reshape(1, NL * P, 96), NL, LH, LW), lat.float(), atol=1e-5); v0 = smp.decode(lat)[0].astype(np.float32); ps = 10 * np.log10(255.0 ** 2 / max(float(((v0 - kf.astype(np.float32)) ** 2).mean()), 1e-9))
                log('check: generated frame 0 vs the keyframe: PSNR %.1f dB' % ps); assert ps > 20.0 or a.steps < 20, 'the first generated frame is not the keyframe (%.1f dB): the conditioning did not take effect' % ps      # a few-step smoke may be blurrier
            done[str(ci)] = round(time.time() - t0, 1); json.dump(done, open(fd, 'w'))
        per.append(dict(ci=int(ci), stem=stems[ci], scene=scene[ci], sec=done[str(ci)]))
        if i % 10 == 0: log('clip %d/%d %s %.0fs' % (i + 1, len(idx), stems[ci], done[str(ci)]))
    mm.flush(); del mm; os.replace(ft, fs); os.remove(fd)
    json.dump(dict(name=a.arm, kind='i2v-base', args=vars(a), n_clips=len(idx), clips=idx, steps=a.steps, kf=a.kf, i2v_shift=a.kf, seed_rule='424243 + 100000 * LPD_SEEDK + clip index (official fl2va draw order)', seedk=int(os.environ.get('LPD_SEEDK', '0')), per_clip=per), open(out + '/result.json', 'w'))
    log('I2V_DONE %s: %d clips -> %s' % (a.arm, len(idx), out))


if __name__ == '__main__': main()
