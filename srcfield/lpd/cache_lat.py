#!/usr/bin/env python3
"""cache_lat.py -- H3-VisualVAE latents of the WHOLE clip (107 frames -> 32 latent frames) of every clip in gt.npz, for LPD experiment R1
(Render: the flow-matching target). GPU job.

  lat_full.npy  (n, 32, 252, 96) float32   normalised posterior-mode latents (Sampler.encode_clip), patchified to the DiT's rows (frame-major:
                                           latent frame k, token p of the 12 x 21 grid), i.e. exactly the clean video rows x0 of the trainer.
The VAE encodes independent 17-frame chunks, so rows 0..4 must equal the context latents of cache_feats.py (feat_vae.npy, stored as float16):
the largest difference is printed and checked. Written as .tmp and renamed when complete; an existing file is skipped."""
import os, sys, time, argparse
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); SUB = os.environ.get('LPD_SUB', DW + '/data/nvsynth/mt3sub')   # another set: LPD_SUB (as cache_feats.py)
R = DW + '/mt3-motion-inference-20261124/deps/rtc_20261017'
NL, P, H, W, NF, NC = 32, 252, 384, 672, 107, 5


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def read_frames(stem, n=NF):
    import av
    c = av.open('%s/clips/%s.mp4' % (SUB, stem)); fr = []
    for f in c.decode(video=0):
        fr.append(f.to_ndarray(format='rgb24'))
        if len(fr) == n: break
    c.close(); x = np.stack(fr); assert x.shape == (n, H, W, 3), (stem, x.shape); return x


def load_sampler(model, dev):
    sys.path.insert(0, R + '/h3eval_ctx'); import h3e_core
    from diffusers import AutoencoderKLMiniMaxH3
    vae = AutoencoderKLMiniMaxH3.from_pretrained(model, subfolder='vae', torch_dtype=torch.float32).to(dev).eval()
    return h3e_core.Sampler(None, vae, model, dev)


def encode_rows(smp, stem):
    """-> (32, 252, 96) float32 on the GPU: the clean video rows of the whole clip"""
    lat = smp.encode_clip(read_frames(stem)); assert lat.shape == (1, 24, NL, H // 16, W // 16), lat.shape
    rows = smp.patchify(lat); rows = rows.reshape(-1, rows.shape[-1]); assert rows.shape == (NL * P, 96), rows.shape
    assert bool(torch.isfinite(rows).all()); return rows.float().view(NL, P, 96)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=SUB + '/lpd'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    a = ap.parse_args(); dev = torch.device('cuda'); fn = a.out + '/lat_full.npy'
    if os.path.exists(fn): log('exists:', fn); return
    stems = [str(s) for s in np.load(a.out + '/gt.npz')['stems']]; n = len(stems); smp = load_sampler(a.model, dev)
    ref = np.load(a.out + '/feat_vae.npy', mmap_mode='r'); assert ref.shape == (n, NC, P, 96), ref.shape
    mm = np.lib.format.open_memmap(fn + '.tmp', mode='w+', dtype=np.float32, shape=(n, NL, P, 96)); dmax = 0.0; amax = 0.0
    for i, stem in enumerate(stems):
        r = encode_rows(smp, stem); mm[i] = r.cpu().numpy(); amax = max(amax, float(r.abs().max()))
        dmax = max(dmax, float((r[:NC].cpu() - torch.from_numpy(np.asarray(ref[i])).float()).abs().max()))
        if i % 50 == 0: log('lat', i, n, 'max |context rows - feat_vae| so far %.4f' % dmax)
    assert dmax < 0.05, 'context latents differ from feat_vae.npy by %.4f: the two encodes are not the same thing' % dmax
    mm.flush(); del mm; os.replace(fn + '.tmp', fn); log('LAT_DONE', fn, 'amax %.2f' % amax, 'max |context rows - feat_vae| %.4f' % dmax)


if __name__ == '__main__':
    main()
