#!/usr/bin/env python3
"""cache_feats.py -- frozen features of the 17 CONTEXT frames of every clip in gt.npz, for LPD experiment E0. GPU job (lpd_prep.sbatch).

No source ever sees a frame after the last context frame (16):
  rgb    (n, 17, 192, 336, 3) uint8      the context frames at half resolution
  vae    (n, 5, 252, 96) float16         H3-VisualVAE latents of the context (Sampler.encode_ctx: the 17-frame chunk is encoded on its own),
                                         patchified to the DiT's 12 x 21 token grid (the DiT's input before any transformer block)
  h3 'ctx'   (n, 5, 252, 5376) float32 (never clipped) per layer: the INPUT of transformer block L (1-based, the probe's convention) on the 5 context latent
             frames, from a forward pass whose video rows are ONLY the 5 context latents (t = CTX_T, default 0.999 = H3's 'clean context')
  h3 'fut1'  same rows, from the forward pass V2V sampling starts with: 5 context latents + 27 future latents of PURE NOISE (t = 0). The
             future rows carry no ground truth, so this is still context-only information, but the sequence is the one H3 was trained on.
  vjepa  (n, 8, 252, D) float16          V-JEPA 2 encoder tokens of context frames 1..16 (two square crops, stitched), pooled to 12 x 21.
                                         Only if --vjepa points to a downloaded model directory.
H3 forward = the trainer's v2v layout (h3_train_k.Sample: text-only prompt, no keyframe block, context inside the video rows, one timestep
per row); prompt = the empty-text embedding of the probe bundle (empty_space_t2va.pt), so no text encoder is loaded; audio rows = noise at t = 0.
Files: <out>/feat_<name>.npy (written as .tmp, renamed when complete; existing files are skipped) + <out>/feats.json (shapes, value ranges)."""
import os, sys, json, time, hashlib, argparse
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); SUB = os.environ.get('LPD_SUB', DW + '/data/nvsynth/mt3sub')
R = DW + '/mt3-motion-inference-20261124/deps/rtc_20261017'
NCTX_F, NC, P, GH, GW, H, W, NF = 17, 5, 252, 12, 21, 384, 672, 107


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def read_ctx(stem):
    import av
    c = av.open('%s/clips/%s.mp4' % (SUB, stem)); fr = []
    for f in c.decode(video=0):
        fr.append(f.to_ndarray(format='rgb24'))
        if len(fr) == NCTX_F: break
    c.close(); x = np.stack(fr); assert x.shape == (NCTX_F, H, W, 3), (stem, x.shape); return x


def seed_of(stem): return int(hashlib.md5(stem.encode()).hexdigest()[:8], 16)


def open_out(out, name, shape, dtype):
    fn = '%s/feat_%s.npy' % (out, name)
    if os.path.exists(fn): return None
    return np.lib.format.open_memmap(fn + '.tmp', mode='w+', dtype=dtype, shape=shape)


def close_out(out, name, mm, info):
    mm.flush(); del mm; os.replace('%s/feat_%s.npy.tmp' % (out, name), '%s/feat_%s.npy' % (out, name)); log('wrote feat_%s' % name, info)
    fj = out + '/feats.json'; d = json.load(open(fj)) if os.path.exists(fj) else {}
    d[name] = info; json.dump(d, open(fj, 'w'), indent=1)


def to16(x, stat):
    x = x.float(); stat['amax'] = max(stat.get('amax', 0.0), float(x.abs().max())); stat['sq'] = stat.get('sq', 0.0) + float((x * x).mean()); stat['n'] = stat.get('n', 0) + 1
    assert stat['amax'] < 6e4 and bool(torch.isfinite(x).all()), 'value %.3g does not fit float16: store this feature as float32' % stat['amax']
    return x.to(torch.float16).cpu().numpy()


def to32(x, stat):
    """H3 hidden states: float32, nothing clipped (a few channels reach 1e5 .. 1e7, beyond float16)"""
    x = x.float(); assert bool(torch.isfinite(x).all()), 'non-finite feature'
    stat['amax'] = max(stat.get('amax', 0.0), float(x.abs().max())); stat['sq'] = stat.get('sq', 0.0) + float((x.double() ** 2).mean()); stat['n'] = stat.get('n', 0) + 1
    return x.cpu().numpy()


def fin(stat, shape): return dict(shape=list(shape), amax=round(stat.get('amax', 0.0), 2), rms=round((stat.get('sq', 0.0) / max(1, stat.get('n', 0))) ** 0.5, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=SUB + '/lpd'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--layers', default='9,19,29,39', help="h3 'ctx' block inputs (1-based)")
    ap.add_argument('--layers-fut1', default='19,39', help="h3 'fut1' block inputs ('' = skip the mode)")
    ap.add_argument('--ctx-t', type=float, default=0.999, help='timestep of the context rows (t = 1 - sigma; 0.999 = clean context)')
    ap.add_argument('--tag', default='', help='suffix of the h3 feature names (use with another --ctx-t)')
    ap.add_argument('--vjepa', default='', help='V-JEPA 2 model directory (skipped when empty or missing)')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--skip-h3', action='store_true')
    a = ap.parse_args(); dev = torch.device('cuda'); torch.backends.cuda.matmul.allow_tf32 = True
    stems = [str(s) for s in np.load(a.out + '/gt.npz')['stems']]
    if a.limit: stems = stems[:a.limit]
    n = len(stems); log('clips', n)
    LA = [int(x) for x in a.layers.split(',') if x]; LF = [int(x) for x in a.layers_fut1.split(',') if x]

    # ---------------- pass 1: frames -> rgb, vae latents (kept in RAM for pass 2)
    sys.path.insert(0, R + '/h3eval_ctx'); import h3e_core
    from diffusers import AutoencoderKLMiniMaxH3
    import cv2
    vae = AutoencoderKLMiniMaxH3.from_pretrained(a.model, subfolder='vae', torch_dtype=torch.float32).to(dev).eval()
    smp = h3e_core.Sampler(None, vae, a.model, dev)
    m_rgb = open_out(a.out, 'rgb', (n, NCTX_F, H // 2, W // 2, 3), np.uint8); m_vae = open_out(a.out, 'vae', (n, NC, P, 96), np.float16)
    rows_all = torch.zeros(n, NC * P, 96, dtype=torch.float32); st = {}
    need1 = not a.skip_h3 or m_rgb is not None or m_vae is not None          # --skip-h3 with rgb / vae cached: nothing to encode here
    for i, stem in (enumerate(stems) if need1 else []):
        fr = read_ctx(stem)
        if m_rgb is not None: m_rgb[i] = np.stack([cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for f in fr])
        lat = smp.encode_ctx(fr); assert lat.shape == (1, 24, NC, H // 16, W // 16), lat.shape
        rows = smp.patchify(lat); rows = rows.reshape(-1, rows.shape[-1]); assert rows.shape == (NC * P, 96), rows.shape
        rows_all[i] = rows.float().cpu()
        if m_vae is not None: m_vae[i] = to16(rows.view(NC, P, 96), st)
        if i % 100 == 0: log('vae', i, n)
    if m_rgb is not None: close_out(a.out, 'rgb', m_rgb, dict(shape=[n, NCTX_F, H // 2, W // 2, 3]))
    if m_vae is not None: close_out(a.out, 'vae', m_vae, fin(st, (n, NC, P, 96)))
    del vae, smp; torch.cuda.empty_cache()

    # ---------------- pass 2: V-JEPA 2 (optional)
    if a.vjepa and os.path.isdir(a.vjepa) and not os.path.exists(a.out + '/feat_vjepa.npy'):
        from transformers import VJEPA2Model
        import torch.nn.functional as F
        vj = VJEPA2Model.from_pretrained(a.vjepa, torch_dtype=torch.float32).to(dev).eval(); cs = int(vj.config.crop_size); ps = int(vj.config.patch_size)
        Wr = int(round(W * cs / H / ps)) * ps; g, gw = cs // ps, Wr // ps; x1 = Wr - cs; assert x1 % ps == 0 and 0 < x1 <= cs, (cs, Wr)
        D = int(vj.config.hidden_size); mm = open_out(a.out, 'vjepa', (n, 8, P, D), np.float16); st = {}
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        for i, stem in enumerate(stems):
            fr = torch.from_numpy(read_ctx(stem)[1:]).to(dev).permute(0, 3, 1, 2).float() / 255.0                      # frames 1..16 (16, 3, H, W)
            fr = (F.interpolate(fr, size=(cs, Wr), mode='bilinear', antialias=True, align_corners=False) - mean) / std
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                o = [vj.get_vision_features(fr[None, :, :, :, x0:x0 + cs]).float().view(8, g, g, D) for x0 in (0, x1)]
            full = torch.zeros(8, g, gw, D, device=dev); cnt = torch.zeros(1, 1, gw, 1, device=dev)
            for o_, x0 in zip(o, (0, x1)): full[:, :, x0 // ps:x0 // ps + g] += o_; cnt[:, :, x0 // ps:x0 // ps + g] += 1
            full = (full / cnt).permute(0, 3, 1, 2); full = F.adaptive_avg_pool2d(full, (GH, GW)).permute(0, 2, 3, 1).reshape(8, P, D)
            mm[i] = to16(full, st)
            if i % 100 == 0: log('vjepa', i, n)
        close_out(a.out, 'vjepa', mm, fin(st, (n, 8, P, D))); del vj; torch.cuda.empty_cache()
    elif a.vjepa: log('vjepa skipped (missing model dir or already cached):', a.vjepa)

    # ---------------- pass 3: H3 block inputs on the context rows
    if a.skip_h3: log('CACHE_DONE (h3 skipped)'); return
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
    e = torch.load(DW + '/probe_prep/bundle/h3train/empty_space_t2va.pt', map_location='cpu', weights_only=True)
    prm = e['prompt_embeds']; prm = (prm[0] if prm.dim() == 3 else prm).to(dev, torch.bfloat16)[None]; tags = e['text_token_tags'].reshape(-1).long()
    T = MiniMaxH3Transformer3DModel.from_pretrained(a.model, subfolder='transformer', torch_dtype=torch.bfloat16).to(dev).eval()
    D = T.transformer_blocks[0].attn.to_q.in_features if hasattr(T.transformer_blocks[0].attn, 'to_q') else 5376; log('H3 loaded, hidden', D)
    feats = {}; cur = {'vs': 0}
    def mk(b):
        def pre(mod, args):
            vs = cur['vs']; feats[b] = args[0][0, vs:vs + NC * P].detach().float().view(NC, P, -1); return None
        return pre
    for b in sorted(set(LA + LF)): T.transformer_blocks[b - 1].register_forward_pre_hook(mk(b))

    def layout(Fn, n_frames):
        na = audio_latent_num_frames(n_frames)
        pos, tg, vi, ai, ti, ncond, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, Fn, H // 16, W // 16, na, (1, 2, 2), 2, 2, 0, ())
        assert ncond == 0 and vi.numel() == Fn * P and torch.equal(vi, torch.arange(int(vi[0]), int(vi[0]) + Fn * P)), 'video rows must be a contiguous block'
        return dict(position_ids=pos.to(dev), token_tags=tg.to(dev), video_indices=vi.to(dev), audio_indices=ai.to(dev), text_indices=ti.to(dev)), vi, ai, int(ti.numel()), na

    def run(mode, layers, name):
        outs = {b: open_out(a.out, '%s_l%02d%s' % (name, b, a.tag), (n, NC, P, D), np.float32) for b in layers}
        outs = {b: m for b, m in outs.items() if m is not None}
        if not outs: log(name, 'already cached'); return
        Fn, nfr = (NC, 22) if mode == 'ctx' else ((NF - 5) // 17 * 5 + 2, NF)     # 'ctx': 5 latents (audio rows as for the shortest clip, 22 frames)
        lay, vi, ai, nt, na = layout(Fn, nfr); cur['vs'] = int(vi[0]); t_text = a.ctx_t if mode == 'ctx' else 0.0
        t_rows = torch.zeros(Fn * P); t_rows[:NC * P] = a.ctx_t                      # future rows (fut1): t = 0 = pure noise
        rt = torch.full((int(vi.numel() + ai.numel()) + nt,), float(t_text), dtype=torch.float32); rt[vi] = t_rows; rt[ai] = 0.0
        ts, ti_ = torch.unique(rt, sorted=True, return_inverse=True); stt = {b: {} for b in outs}
        for i, stem in enumerate(stems):
            g = torch.Generator(device='cuda').manual_seed(seed_of(stem))
            eps = torch.randn(Fn * P, 96, device=dev, generator=g); aud = torch.randn(na * 2, 32, device=dev, generator=g)
            video = eps.clone(); video[:NC * P] = a.ctx_t * rows_all[i].to(dev) + (1.0 - a.ctx_t) * eps[:NC * P]
            feats.clear()
            with torch.no_grad():
                T(hidden_states=video[None].to(torch.bfloat16), audio_hidden_states=aud[None].to(torch.bfloat16), encoder_hidden_states=prm,
                  timestep=ts.to(dev), timestep_indices=ti_.to(dev), return_dict=False, **lay)
            for b, m in outs.items(): m[i] = to32(feats[b], stt[b])
            if i % 50 == 0: log(name, i, n)
        for b, m in outs.items(): close_out(a.out, '%s_l%02d%s' % (name, b, a.tag), m, dict(fin(stt[b], (n, NC, P, D)), dtype='float32', mode=mode, ctx_t=a.ctx_t, latents=Fn))

    run('ctx', LA, 'h3ctx')
    if LF: run('fut1', LF, 'h3fut1')
    log('CACHE_DONE')


if __name__ == '__main__':
    main()
