#!/usr/bin/env python3
"""mix21_pa/pa_read.py -- session 9 (2026-12-20): v2 reader of the mix21 plan arms (replaces the failed v1 latent reader, see
C1_FAIL_v1_latent_reader.md; user direction 2026-12-20): the generated latents are decoded by the FROZEN base VAE, differentiably, and the
visible motion is read in RGB by an independent, fixed, parameter-free, differentiable local multi-scale matcher. Nothing here reads a
condition, a plan, a PlanWrite token or an H3 hidden state: read_pix sees frames only, decode_diff sees rows only.

decode_diff(vae, rows, lmean, lstd, pm, ps): rows (NL*P, 96) -> frames (107, 3, 384, 672) float in [0, 1]; = h3e_core.Sampler.decode
  (unpatchify, x lstd + lmean, vae.decode, x ps + pm, clamp) without the uint8 rounding, with gradient; every temporal clip of the VAE's own
  chunked _decode (non-causal ViT per clip, spatial tiles, linear cross-fade) runs under a non-reentrant checkpoint: the backward recomputes
  one clip at a time (chunked reverse recompute).
read_pix(frames, k_list): for each future latent k (latent l = NC + k): frames b = tf(l), a = b - 4 (the 4-frame window of the DIS target);
  grey -> local contrast normalisation (5 x 5) -> 5 x 5 patch descriptors (unit norm for the cosine score; texture strength |u|^2/(|u|^2+nu^2)
  gates the update so flat patches do not move); coarse-to-fine
  matching of b against a on a pyramid 1/16, 1/8, 1/4, 1/2 (windows +-4, +-2, +-2, +-2; 2, 2, 2, 1 iterations re-centring the window;
  score = correlation / TAU_PIX - PRIOR_BETA |d|^2, hard argmax, LOCAL soft-argmax over the 3 x 3 offsets around it, texture-gated update; a
  is warped by the current flow with bilinear grid_sample, integer shifts around it, out-of-image offsets excluded); flow b -> a at 1/2 resolution, x 2 -> full-resolution pixels;
  full-resolution final level (+-1, job 1741880: NV small objects); motion = -flow (content at x in b came from x + flow in a: the DIS
  convention of pa_c1.py); token mean / 32 px -> token units per 4 frames.
  r = |I_b - warp(I_a, flow)| (RGB mean, 0..1), token mean: the change a motion copy does not explain (optics, fluids, entering content,
  occlusion); it is a robust local-change observable, NOT optical flow. conf = max softmax at the finest level, token mean.
reliability(frames_real): target side only (the real training RGB): the standard forward-backward test of the soft flow
  (|f_ba + f_ab(x + f_ba)|^2 <= 0.01 (|f_ba|^2 + |f_ab(.)|^2) + 0.5 px^2) AND texture (local std >= TEX_THR) -> w (27, 252) = token fraction
  of reliable pixels (job 1741880: the fixed 2-px test gave w 0.07 on moving NV tokens).
Modes: selftest (CPU, synthetic; last line PA_READ_SELFTEST_OK <n> checks)."""
import os, sys, math, json, hashlib
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

VERSION = 'pa_read_v2'
SELF = 'srcfield/handoff/mix21_pa/pa_read.py'
NC, NL, P, GH, GW, LH, LW = 5, 32, 252, 12, 21, 24, 42
NFU = NL - NC; H, W, NF = 384, 672, 107
LEVELS = ((16, 4, 2), (8, 2, 2), (4, 2, 2), (2, 2, 1), (1, 1, 1))   # (downsampling factor, window radius in pixels of that level, iterations)
FINAL_FAC = LEVELS[-1][0]                       # the flow is returned at full resolution
SMOOTH_MIN_FAC = 4                              # confidence-weighted 3 x 3 smoothing only on the coarse levels (fac >= 4)
TAU_PIX = 0.1
DESC_K = 5
DESC_NU = 0.5 * DESC_K       # descriptor norm floor: flat / low-contrast patches -> small descriptors -> near-uniform matching (zero motion)
LCN_K = 5
LCN_EPS = 2.0 / 255.0
FB_A, FB_B = 0.01, 0.5                           # standard forward-backward test |f + f^|^2 <= FB_A (|f|^2 + |f^|^2) + FB_B (full-resolution pixels)
TEX_THR = 2.0 / 255.0
OFF = [0, 4, 8, 12, 16]


def tf(l): return 17 * (l // 5) + OFF[l % 5]
FRAME_B = [tf(NC + k) for k in range(NFU)]
FRAME_A = [b - 4 for b in FRAME_B]


# ------------------------------------------------------------------ differentiable decode
def unpatchify(rows):
    """(NL*P, 96) -> (1, 24, NL, 24, 42) = h3e_core.Sampler.unpatchify"""
    assert rows.shape == (NL * P, 96), rows.shape
    return rows.reshape(1, NL, GH, GW, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, NL, LH, LW)


class _CkptClip:
    """installs a checkpointed _decode_clip on the vae instance (the VAE's own _decode loops over its temporal clips)"""
    def __init__(self, vae): self.vae = vae; self.orig = None

    def __enter__(self):
        v = self.vae; self.orig = type(v)._decode_clip.__get__(v)
        v._decode_clip = (lambda z: checkpoint(self.orig, z, use_reentrant=False)) if torch.is_grad_enabled() else self.orig
        return self

    def __exit__(self, *a):
        try: del self.vae._decode_clip
        except AttributeError: pass


def decode_diff(vae, rows, lmean, lstd, pm, ps):
    """rows (NL*P, 96) float32 -> frames (NF, 3, H, W) float32 in [0, 1], differentiable in rows; lmean / lstd (1, 24, 1, 1, 1),
    pm / ps (1, 3, 1, 1, 1) as h3e_core.Sampler"""
    lat = unpatchify(rows.float())
    if torch.is_grad_enabled() and hasattr(vae, 'enable_gradient_checkpointing') and not getattr(getattr(vae, 'decoder', None), 'gradient_checkpointing', True):
        vae.enable_gradient_checkpointing()                                    # ViT blocks checkpointed inside each recomputed clip (memory)
    with _CkptClip(vae):
        v = vae.decode(lat * lstd + lmean, return_dict=False)[0]
    v = (v.float() * ps + pm).clamp(0, 1)[0].permute(1, 0, 2, 3)
    assert v.shape == (NF, 3, H, W), v.shape
    return v


# ------------------------------------------------------------------ the fixed pixel reader
def grey(x): return (x * torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True)


def lcn(g, k=LCN_K):
    mu = F.avg_pool2d(g, k, 1, k // 2, count_include_pad=False); var = (F.avg_pool2d(g * g, k, 1, k // 2, count_include_pad=False) - mu * mu).clamp(min=0)
    return (g - mu) / torch.sqrt(var + LCN_EPS ** 2)


def local_std(g, k=LCN_K):
    mu = F.avg_pool2d(g, k, 1, k // 2, count_include_pad=False); return torch.sqrt((F.avg_pool2d(g * g, k, 1, k // 2, count_include_pad=False) - mu * mu).clamp(min=0) + 1e-12)


def desc(g, k=DESC_K, nu=DESC_NU):
    """k x k patches of the LCN image -> (unit descriptors, texture strength |u|^2 / (|u|^2 + nu^2) in [0, 1)). Matching scores are cosines of
    the UNIT descriptors, so on identical frames the identity offset always scores highest (job 1741965: dot products of norm-floored
    descriptors let stronger-texture neighbours win and drifted up to 1.5 token on identical real frames); flat patches are handled by the
    texture gate instead (job 1741686: unit-normalised flat patches matched garbage when nothing gated them)."""
    N, _, h, w = g.shape; u = F.unfold(lcn(g), k, padding=k // 2).view(N, k * k, h, w); n2 = (u * u).sum(1, keepdim=True)
    return u / torch.sqrt(n2 + 1e-12), n2 / (n2 + nu * nu)


def warp(img, flow, padding='border'):
    """sample img (N, C, h, w) at x + flow (N, 2, h, w), flow in pixels (x, y); bilinear"""
    N, _, h, w = img.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=img.device, dtype=img.dtype), torch.arange(w, device=img.device, dtype=img.dtype), indexing='ij')
    gx = (xs[None] + flow[:, 0]) / max(w - 1, 1) * 2 - 1; gy = (ys[None] + flow[:, 1]) / max(h - 1, 1) * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode='bilinear', padding_mode=padding, align_corners=True)


def _shift(x, dy, dx, R, mode='replicate'):
    xp = F.pad(x, (R, R, R, R), mode=mode) if mode != 'zeros' else F.pad(x, (R, R, R, R)); h, w = x.shape[-2:]
    return xp[..., R + dy:R + dy + h, R + dx:R + dx + w]


PRIOR_BETA = 0.05                                 # score penalty per squared offset pixel: ties (flat regions) resolve to zero motion
TEX_LO, TEX_HI = 0.1, 0.4                         # texture gate on |descriptor|^2: below LO no update, above HI the full update


def soft_flow(Ib, Ia, levels=LEVELS, tau=TAU_PIX, beta=PRIOR_BETA):
    """grey Ib, Ia (N, 1, H, W) -> flow b -> a (N, 2, H, W) in full-resolution pixels (last level FINAL_FAC = 1), confidence (N, 1, H, W).
    Per level and iteration: score(d) = corr(D_b(x), D_a(x + flow + d)) / tau - beta |d|^2 over the window; the hard argmax picks the peak and
    the soft-argmax is taken over the 3 x 3 offsets around it only (sub-pixel, differentiable; job 1741730: a softmax over all 81 / 25
    offsets drifted up to 38 px on a static clip); the update is gated by the patch texture |D_b|^2 (flat patches do not move)."""
    flow = None; conf = None
    for fac, R, iters in levels:
        b = F.avg_pool2d(Ib, fac) if fac > 1 else Ib; a = F.avg_pool2d(Ia, fac) if fac > 1 else Ia
        (Db, sb), (Da, _) = desc(b), desc(a)
        gate = (sb - TEX_LO).div(TEX_HI - TEX_LO).clamp(0, 1)
        if flow is None: flow = torch.zeros(b.shape[0], 2, b.shape[2], b.shape[3], device=b.device, dtype=b.dtype)
        else: flow = 2.0 * F.interpolate(flow, size=b.shape[-2:], mode='bilinear', align_corners=True)
        offs = [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)]
        oyf = torch.tensor([o[0] for o in offs], device=b.device, dtype=b.dtype); oxf = torch.tensor([o[1] for o in offs], device=b.device, dtype=b.dtype)
        oy, ox = oyf.view(1, -1, 1, 1), oxf.view(1, -1, 1, 1); d2 = oy * oy + ox * ox
        ones = torch.ones_like(b)
        for _ in range(iters):                                                  # re-centre the window on the current estimate
            Daw = warp(Da, flow); Vw = warp(ones, flow.detach(), padding='zeros')   # Vw: where x + flow is inside the image
            corr = torch.stack([(Db * _shift(Daw, dy, dx, R)).sum(1) for dy, dx in offs], 1)            # (N, O, h, w)
            valid = torch.cat([_shift(Vw, dy, dx, R, mode='zeros') > 0.999 for dy, dx in offs], 1)      # offsets that sample outside: excluded
            valid = valid | ~valid.any(1, keepdim=True)                                                 # (a pixel with no valid offset keeps all)
            score = corr / tau - beta * d2
            idx = score.masked_fill(~valid, -1e4).argmax(1, keepdim=True)
            local = ((oy - oyf[idx]).abs() <= 1) & ((ox - oxf[idx]).abs() <= 1) & valid
            pi = torch.softmax(score.masked_fill(~local, -1e4), 1)
            flow = flow + gate * torch.cat([(pi * ox).sum(1, keepdim=True), (pi * oy).sum(1, keepdim=True)], 1)
        conf = pi.max(1, keepdim=True).values * gate
        if fac >= SMOOTH_MIN_FAC:                                               # confidence-weighted 3 x 3 smoothing (coarse levels): outliers do not propagate
            cw = conf + 1e-3
            flow = F.avg_pool2d(cw * flow, 3, 1, 1, count_include_pad=False) / F.avg_pool2d(cw, 3, 1, 1, count_include_pad=False)
    return flow, conf


def _tok(a, fac):
    """(N, C, h, w) at 1/fac resolution -> (N, C, 252) token means (a token = 32 full-resolution pixels)"""
    s = 32 // fac; N, C = a.shape[:2]; return F.avg_pool2d(a, s).reshape(N, C, P)


LK_LEVELS, LK_EPS = ((32, 3), (16, 3), (8, 2), (4, 2)), 0.05   # coarse-to-fine symmetric Lucas-Kanade (factor, Gauss-Newton steps); regulariser
S_FAC = 16                                        # level of the signed change channel s
LK_FAC = 4                                        # the level the result is expressed in


def lk_flow(Ib, Ia, levels=LK_LEVELS, eps=LK_EPS):
    """low-frequency signed direction observable: token-level coarse-to-fine SYMMETRIC Lucas-Kanade on LCN images (1/32, 1/16, 1/8, 1/4).
    Step: Lb_w(x) = L_b(x + v/2), La_w(x) = L_a(x - v/2) (bilinear), Dt = Lb_w - La_w (SIGNED), G = spatial gradient of (Lb_w + La_w) / 2;
    per token (3 x 3 neighbourhood of level pixels): J = <G G^T>, c = <Dt G>; v <- v - (J + eps I)^-1 c (content moving by v from a to b:
    L_b(x + v/2) ~ L_a(x - v/2)). The first step (v = 0) is linear in L_b - L_a: the gradient w.r.t. the frames is NOT zero at a static video
    (unlike |frame difference|); swapping the frames flips every step exactly (job 1741862: the one-sided warp gave reversal cos -0.86);
    LCN removes local brightness gain / offset.
    -> v (N, 2, 12, 21) in pixels of the 1/LK_FAC level per 4 frames, s (N, 1, 12, 21) = token mean of the unwarped signed L_b - L_a at 1/16"""
    v = None; s_tok = F.avg_pool2d(lcn(F.avg_pool2d(Ib, S_FAC)) - lcn(F.avg_pool2d(Ia, S_FAC)), 32 // S_FAC)
    for fac, iters in levels:
        Lb, La = lcn(F.avg_pool2d(Ib, fac)), lcn(F.avg_pool2d(Ia, fac))
        pool = lambda z, f_=fac: F.avg_pool2d(F.avg_pool2d(z, 3, 1, 1, count_include_pad=False), 32 // f_)   # 3 x 3 neighbourhood, then token mean
        v = torch.zeros(Lb.shape[0], 2, GH, GW, device=Lb.device, dtype=Lb.dtype) if v is None else v * (prev / fac)
        for _ in range(iters):
            vp = F.interpolate(v, size=Lb.shape[-2:], mode='bilinear', align_corners=False)
            Lbw, Law = warp(Lb, 0.5 * vp), warp(La, -0.5 * vp); M = 0.5 * (Lbw + Law); Dt = Lbw - Law     # symmetric: swapping a, b flips v exactly
            Mp = F.pad(M, (1, 1, 1, 1), mode='replicate'); Gx = 0.5 * (Mp[..., 1:-1, 2:] - Mp[..., 1:-1, :-2]); Gy = 0.5 * (Mp[..., 2:, 1:-1] - Mp[..., :-2, 1:-1])
            jxx, jxy, jyy = pool(Gx * Gx) + eps, pool(Gx * Gy), pool(Gy * Gy) + eps; cx, cy = pool(Dt * Gx), pool(Dt * Gy); det = jxx * jyy - jxy * jxy
            v = v + torch.cat([-(jyy * cx - jxy * cy) / det, -(-jxy * cx + jxx * cy) / det], 1)
        prev = fac
    assert prev == LK_FAC
    return v, s_tok


def read_pix(frames, k_list=None, chunk=9):
    """frames (NF, 3, H, W) float in [0, 1] -> dict, all (K, 252, .) per future latent and token, differentiable in frames:
      v    (K, 252, 2) soft-matching motion, token units per 4 frames                      [plan channels]
      lk   (K, 252, 2) low-frequency Lucas-Kanade direction, token units per 4 frames      [plan channels; signed, non-zero gradient at static]
      s    (K, 252)    token mean of the signed LCN temporal difference                    [plan channel; signed, brightness-robust]
      r    (K, 252)    |I_b - warp(I_a)| token mean (diagnostic only: abs, zero gradient at static, brightness-sensitive)
      conf (K, 252)    max softmax at the finest matching level (diagnostic, detached; never a loss weight)
    k_list: future latents (default all 27); processed in chunks."""
    ks = list(range(NFU)) if k_list is None else list(k_list)
    return read_pairs(frames[[FRAME_B[k] for k in ks]], frames[[FRAME_A[k] for k in ks]], chunk)


def read_pairs(b_all, a_all, chunk=9):
    """the reader on explicit frame pairs: b_all, a_all (K, 3, H, W) -> the read_pix dict (motion from a to b). Swapping the arguments is the
    time-reversal control."""
    vs, ls, ss, rs, cs = [], [], [], [], []
    for i in range(0, b_all.shape[0], chunk):
        b, a = b_all[i:i + chunk], a_all[i:i + chunk]; n_ = b.shape[0]
        gb, ga = grey(b), grey(a)
        fl, cf = soft_flow(gb, ga)
        fl_full = fl if FINAL_FAC == 1 else FINAL_FAC * F.interpolate(fl, size=(H, W), mode='bilinear', align_corners=True)
        res = (b - warp(a, fl_full)).abs().mean(1, keepdim=True)
        lv, st = lk_flow(gb, ga)
        vs.append(-_tok(fl_full, 1).permute(0, 2, 1) / 32.0); rs.append(_tok(res, 1)[:, 0]); cs.append(_tok(cf, FINAL_FAC)[:, 0].detach())
        ls.append((lv * (LK_FAC / 32.0)).reshape(n_, 2, P).permute(0, 2, 1)); ss.append(st.reshape(n_, P))
    return dict(v=torch.cat(vs), lk=torch.cat(ls), s=torch.cat(ss), r=torch.cat(rs), conf=torch.cat(cs))


@torch.no_grad()
def reliability(frames, k_list=None, chunk=9):
    """target side only: (K, 252) fraction of pixels that pass the standard forward-backward test AND are textured"""
    ks = list(range(NFU)) if k_list is None else list(k_list); out = []
    for i in range(0, len(ks), chunk):
        kk = ks[i:i + chunk]; gb = grey(frames[[FRAME_B[k] for k in kk]]); ga = grey(frames[[FRAME_A[k] for k in kk]])
        f_ba, _ = soft_flow(gb, ga); f_ab, _ = soft_flow(ga, gb); f_abw = warp(f_ab, f_ba)
        fb = (f_ba + f_abw).square().sum(1, keepdim=True) <= FB_A * (f_ba.square().sum(1, keepdim=True) + f_abw.square().sum(1, keepdim=True)) + FB_B
        tex = local_std(gb if FINAL_FAC == 1 else F.avg_pool2d(gb, FINAL_FAC)) >= TEX_THR
        out.append(_tok((fb & tex).float(), FINAL_FAC)[:, 0])
    return torch.cat(out)


# ------------------------------------------------------------------ self-test (CPU, synthetic)
def selftest():
    import numpy as np
    n = [0]; fails = []
    def case(name, ok, info=''):
        n[0] += 1; print('%-4s %-66s %s' % ('ok' if ok else 'FAIL', name, info), flush=True)
        if not ok: fails.append(name)
    assert __debug__ and sys.flags.optimize == 0 and not os.environ.get('PYTHONOPTIMIZE'), 'assertions must be live'
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))); case('threads read back', torch.get_num_threads() == int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    case('frame windows: b = tf(5 + k), a = b - 4, all inside 0..106', FRAME_B[0] == 17 and FRAME_A[0] == 13 and FRAME_B[-1] == 106 and min(FRAME_A) >= 0)
    g = torch.Generator().manual_seed(1)
    M = 900                                                                 # margin >= 8 px/frame x 106 frames
    def texture(seed):
        """multi-scale (1/f-like) texture in [0, 1]: equal-weight sum of bilinearly upsampled noise at cell sizes 2, 8, 32, 128 px, so every
        pyramid level has contrast (a smoothed white noise has none at 1/16: job 1741686)"""
        gg = torch.Generator().manual_seed(seed); hh, ww = H + 2 * M, W + 2 * M; t = torch.zeros(1, 3, hh, ww)
        for c in (2, 8, 32, 128):
            t = t + F.interpolate(torch.randn(1, 3, hh // c + 2, ww // c + 2, generator=gg), size=(hh, ww), mode='bilinear', align_corners=False)
        t = t / 4.0; return (0.5 + 0.25 * t).clamp(0, 1)
    def moving_clip(vx, vy, seed=3):
        """content moves by (vx, vy) full-resolution pixels per frame; frames = crops of one texture"""
        base = texture(seed); fr = torch.zeros(NF, 3, H, W)
        for t in range(NF):
            oy, ox = M - round(vy * t), M - round(vx * t); assert 0 <= oy <= 2 * M and 0 <= ox <= 2 * M, (oy, ox); fr[t] = base[0, :, oy:oy + H, ox:ox + W]
        return fr
    inner = torch.zeros(GH, GW, dtype=torch.bool); inner[2:-2, 2:-2] = True; inner = inner.reshape(-1)
    def cosv(a_, b_): return float((a_ * b_).sum() / (a_.norm() * b_.norm()).clamp(min=1e-12))
    for vx, vy in ((2, 0), (0, -3), (4, 3), (8, -2)):
        fr = moving_clip(vx, vy); o = read_pix(fr, k_list=[0, 5, 13, 26])
        want = torch.tensor([vx, vy], dtype=torch.float32) * 4 / 32.0; v = o['v'][:, inner]; err = float((v - want).abs().max()); rmean = float(o['r'][:, inner].mean())
        case('read_pix v: translation %+d, %+d px/frame -> %.3f, %.3f tok/4f on inner tokens' % (vx, vy, float(want[0]), float(want[1])), err < 0.05, 'max err %.4f r %.4f conf %.3f' % (err, rmean, float(o['conf'][:, inner].mean())))
        lk = o['lk'][:, inner]; cl = cosv(lk, want.expand_as(lk))
        case('read_pix lk: same direction (cos >= 0.9) for %+d, %+d px/frame' % (vx, vy), cl >= 0.9, 'cos %.3f mean lk %s' % (cl, [round(float(z), 3) for z in lk.mean((0, 1))]))
    fr = moving_clip(0, 0); o = read_pix(fr, k_list=[0, 9])
    case('static clip -> v, lk, s all ~0 (inner tokens)', float(o['v'][:, inner].abs().max()) < 0.02 and float(o['lk'][:, inner].abs().max()) < 0.02 and float(o['s'].abs().max()) < 1e-3,
         'max |v| inner %.2e (all tokens %.2e) |lk| %.2e |s| %.2e' % (float(o['v'][:, inner].abs().max()), float(o['v'].abs().max()), float(o['lk'][:, inner].abs().max()), float(o['s'].abs().max())))
    frc = moving_clip(0, 0); ramp = torch.linspace(0.05, 1.0, W).view(1, 1, 1, W) * torch.linspace(1.0, 0.3, H).view(1, 1, H, 1)
    frc = (0.5 + (frc - 0.5) * ramp).clamp(0, 1); o = read_pix(frc, k_list=[0, 9])                        # identical frames, contrast varying in space
    case('static clip with spatially varying contrast -> |v| ~0 (inner tokens)', float(o['v'][:, inner].abs().max()) < 0.02, 'max |v| inner %.2e all %.2e' % (float(o['v'][:, inner].abs().max()), float(o['v'].abs().max())))
    frb = moving_clip(0, 0)
    for t in range(NF): frb[t] = (frb[t] * (1.0 + 0.004 * t) + 0.001 * t).clamp(0, 1)          # brightness ramp, no motion
    o = read_pix(frb, k_list=[0, 13]); ob = o
    case('brightness ramp without motion -> v, lk, s ~0 (LCN)', float(o['v'][:, inner].abs().max()) < 0.05 and float(o['lk'][:, inner].abs().max()) < 0.05 and float(o['s'][:, inner].abs().max()) < 0.05,
         'max |v| %.3f |lk| %.3f |s| %.3f (r %.3f, abs residual is fooled)' % (float(o['v'][:, inner].abs().max()), float(o['lk'][:, inner].abs().max()), float(o['s'][:, inner].abs().max()), float(o['r'][:, inner].mean())))
    frf = moving_clip(3, 2); kk_ = [2, 8]; Bf, Af = frf[[FRAME_B[k] for k in kk_]], frf[[FRAME_A[k] for k in kk_]]
    of = read_pairs(Bf, Af); orv = read_pairs(Af, Bf)                                  # the same pairs, time reversed
    case('time reversal (pairs swapped): v, lk, s flip sign (cos <= -0.9 on inner tokens)', cosv(orv['v'][:, inner], of['v'][:, inner]) <= -0.9 and cosv(orv['lk'][:, inner], of['lk'][:, inner]) <= -0.9
         and (float(of['s'].abs().max()) < 1e-6 or cosv(orv['s'], of['s']) <= -0.9),
         'cos v %.3f lk %.3f s %.3f' % (cosv(orv['v'][:, inner], of['v'][:, inner]), cosv(orv['lk'][:, inner], of['lk'][:, inner]), cosv(orv['s'], of['s'])))
    xs_ = moving_clip(0, 0).clone().requires_grad_(True); o = read_pix(xs_, k_list=[6])
    tgt_lk = torch.full_like(o['lk'], 0.3); tgt_s = torch.full_like(o['s'], 0.1)
    (g_lk,) = torch.autograd.grad(((o['lk'] - tgt_lk) ** 2).sum() + ((o['s'] - tgt_s) ** 2).sum(), xs_, retain_graph=True)
    fd_ = (xs_[FRAME_B[6]] - xs_[FRAME_A[6]]).abs().mean(); (g_r,) = torch.autograd.grad((fd_ - 0.1) ** 2, xs_)     # the user's |frame delta| at a static video
    case('static clip: signed channels give a non-zero gradient; |I_b - I_a| gives none', float(g_lk.abs().sum()) > 0 and bool(torch.isfinite(g_lk).all()) and float(g_r.abs().sum()) == 0.0,
         '|grad| signed %.2e, |frame delta| %.2e' % (float(g_lk.abs().sum()), float(g_r.abs().sum())))
    # periodic stripes (diagnostic only, not counted): vertical stripes of period 16 px moving +6 px/frame (24 px per 4 frames > period / 2)
    xx = torch.arange(W + 2 * M, dtype=torch.float32); st_ = 0.5 + 0.4 * torch.sin(2 * math.pi * xx / 16.0); frs = torch.zeros(NF, 3, H, W)
    for t in range(NF): frs[t] = st_[M - 6 * t:M - 6 * t + W].view(1, 1, W).expand(3, H, W)
    os_ = read_pix(frs, k_list=[3])
    print('info periodic stripes (period 16 px, +6 px/frame): mean v_x %.3f, lk_x %.3f tok/4f (true +0.75; aliasing makes the sign ambiguous)' % (float(os_['v'][..., 0].mean()), float(os_['lk'][..., 0].mean())), flush=True)
    fr = moving_clip(3, 1); fr2 = fr.clone(); fr2[FRAME_B[4]] = texture(77)[0, :, M:M + H, M:M + W]
    o1 = read_pix(fr, k_list=[4]); o2 = read_pix(fr2, k_list=[4])
    case('read_pix: new content at frame b raises r', float(o2['r'].mean()) > 3 * float(o1['r'].mean()) + 0.02, 'r %.4f -> %.4f' % (float(o1['r'].mean()), float(o2['r'].mean())))
    w1 = reliability(fr, k_list=[4]); w2 = reliability(fr2, k_list=[4])
    case('reliability: translation mostly reliable, new content less', float(w1[0][inner].mean()) > 0.8 and float(w2[0][inner].mean()) < float(w1[0][inner].mean()) - 0.2, 'w %.3f -> %.3f' % (float(w1[0][inner].mean()), float(w2[0][inner].mean())))
    flat = torch.full((NF, 3, H, W), 0.5); wf = reliability(flat, k_list=[0]); case('reliability: flat frames -> 0 (no texture)', float(wf.max()) == 0.0)
    x = moving_clip(2, 1).clone().requires_grad_(True); o = read_pix(x, k_list=[3]); L = (o['v'] ** 2).sum() + (o['lk'] ** 2).sum() + o['s'].sum() + o['r'].sum(); (gx,) = torch.autograd.grad(L, x)
    used = torch.zeros(NF, dtype=torch.bool); used[[FRAME_B[3], FRAME_A[3]]] = True
    case('read_pix: finite gradient only on the frames it reads', bool(torch.isfinite(gx).all()) and float(gx[used].abs().sum()) > 0 and float(gx[~used].abs().sum()) == 0.0)
    xd = moving_clip(2, 1)[[FRAME_A[3], FRAME_B[3]]].double().clone()
    def Lof(z):
        fr_ = torch.zeros(NF, 3, H, W, dtype=torch.float64); fr_[FRAME_A[3]] = z[0]; fr_[FRAME_B[3]] = z[1]; oo = read_pix(fr_, k_list=[3])
        return (oo['v'] * torch.linspace(-1, 1, oo['v'].numel(), dtype=torch.float64).view_as(oo['v'])).sum() + (oo['lk'] * 0.5).sum() + oo['s'].sum() + oo['r'].sum()
    z = xd.clone().requires_grad_(True); (gz,) = torch.autograd.grad(Lof(z), z)
    idx = (1, 1, 100, 300); hstep = 1e-5; zp = xd.clone(); zm = xd.clone(); zp[idx] += hstep; zm[idx] -= hstep
    fd = float((Lof(zp) - Lof(zm)) / (2 * hstep)); an = float(gz[idx])
    case('read_pix: analytic gradient = finite difference (float64)', abs(fd - an) <= 1e-4 * max(1.0, abs(an)), 'fd %.6e an %.6e' % (fd, an))
    # decode_diff wrapper on a stand-in VAE whose _decode loops over clips like the real one: checkpointed == plain, gradient equal
    class FakeVAE(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.lin = torch.nn.Conv3d(24, 3, 1); s.tokens_chunk_size = 5
            with torch.no_grad(): s.lin.weight.normal_(0, 0.1, generator=torch.Generator().manual_seed(5)); s.lin.bias.zero_()
        def _decode_clip(s, z): return F.interpolate(s.lin(z), scale_factor=(4, 16, 16), mode='nearest')
        def decode(s, z, return_dict=False):
            outs = [s._decode_clip(z[:, :, i:i + 5]) for i in range(0, z.shape[2], 5)]; v = torch.cat(outs, 2)[:, :, 3:3 + NF]; return (v,)
    fv = FakeVAE(); rows = torch.randn(NL * P, 96, generator=g).requires_grad_(True); one = lambda c: torch.ones(1, c, 1, 1, 1)
    fr_c = decode_diff(fv, rows, 0 * one(24), one(24), 0.5 * one(3), 0.5 * one(3)); (g_c,) = torch.autograd.grad(fr_c.square().sum(), rows)
    v_ref = fv.decode(unpatchify(rows), return_dict=False)[0]; fr_r = (v_ref.float() * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 0, 2, 3); (g_r,) = torch.autograd.grad(fr_r.square().sum(), rows)
    case('decode_diff: checkpointed clips == plain decode (values and gradient)', torch.equal(fr_c.detach(), fr_r.detach()) and torch.allclose(g_c, g_r, atol=1e-6, rtol=1e-5) and '_decode_clip' not in fv.__dict__,
         'max grad diff %.2e' % float((g_c - g_r).abs().max()))
    print('PA_READ_SELFTEST_%s %d checks%s' % ('OK' if not fails else 'FAIL', n[0], '' if not fails else ' failed: %s' % fails), flush=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest': sys.exit(selftest())
    print(__doc__)
