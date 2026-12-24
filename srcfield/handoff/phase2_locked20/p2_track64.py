#!/usr/bin/env python3
"""phase2_locked20/p2_track64.py -- session 1 (2026-12-20): NUMERICAL fix of p2_eval.track (p2_eval.py unchanged, kept with its outputs).
Defect (found by session 2 on the GPU: NCC at frame 17 above 1, up to 2.8e4, in 25 of 42 films_v1 run x seed items): track() formed the window variance as
(s2 - s1^2 / n).clamp_min(1e-6) in float32 from convolutions that may run in TF32; on near-flat windows of 0..255 gray values the cancellation leaves a
tiny / wrong variance, NCC explodes and a spurious peak wins. track64 is the SAME formula (32 x 32 template from frame 16 at q, zero-mean NCC, peak
inside +-WIN px of q, frames >= 17) computed in float64 with TF32 disabled; a window with zero variance (exactly flat) gets NCC 0 (undefined -> no
match) instead of a clamp. No threshold, window, template or rule changes. patch() installs it as p2_eval.track (p2_eval.readout and
p2_eval_nv.score_* look it up at call time)."""
import numpy as np, torch
import torch.nn.functional as F_
import p2_eval as PE
ORIG_TRACK = PE.track


def track64(fr, qx, qy, dev='cpu'):
    tf = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    try:
        g = torch.from_numpy(PE.gray(fr).astype(np.float64)).to(dev); N, H, W = g.shape; cx, cy = float(qx) * PE.PX, float(qy) * PE.PX; h2 = PE.TPL // 2
        x0 = int(round(min(max(cx - h2, 0), W - PE.TPL))); y0 = int(round(min(max(cy - h2, 0), H - PE.TPL)))
        T = g[PE.F_PRE, y0:y0 + PE.TPL, x0:x0 + PE.TPL]; T0 = T - T.mean(); tn = float(T0.norm()); n = PE.TPL * PE.TPL
        disp = np.zeros(N); ncc = np.ones(N)
        if tn < 1e-6: return disp, np.zeros(N), (x0, y0)
        I = g[PE.F_LO:].unsqueeze(1); ones = torch.ones(1, 1, PE.TPL, PE.TPL, device=dev, dtype=torch.float64)
        num = F_.conv2d(I, T0[None, None]); s1 = F_.conv2d(I, ones); s2 = F_.conv2d(I * I, ones); var = (s2 - s1 * s1 / n)
        den = torch.sqrt(var.clamp_min(0.0)) * tn; R = torch.where(var > 1e-9 * n, num / den.clamp_min(1e-300), torch.zeros_like(num))[:, 0]
        yy, xx = torch.meshgrid(torch.arange(R.shape[1], device=dev), torch.arange(R.shape[2], device=dev), indexing='ij')
        win = ((xx - x0).abs() <= PE.WIN) & ((yy - y0).abs() <= PE.WIN); R = torch.where(win[None], R, torch.full_like(R, -2.0))
        flat = R.reshape(len(R), -1); pk, ix = flat.max(1); py, px_ = ix // R.shape[2], ix % R.shape[2]
        disp[PE.F_LO:] = torch.sqrt((px_ - x0).double() ** 2 + (py - y0).double() ** 2).cpu().numpy(); ncc[PE.F_LO:] = pk.cpu().numpy(); return disp, ncc, (x0, y0)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf


def patch(): PE.track = track64


def selftest_cases():
    """-> list of (name, ok, info): the v1 tracker's synthetic decisions are reproduced; NCC <= 1 on a high-offset near-flat frame"""
    out = []; rng = np.random.default_rng(0); N, H, W = 107, 384, 672; bg = rng.integers(40, 90, (H, W, 3)).astype(np.uint8)
    def clip(pf):
        fr = np.repeat(bg[None], N, 0).copy()
        for f in range(N):
            x, y = pf(f)
            if x is None: continue
            fr[f, y - 16:y + 16, x - 16:x + 16] = 0; fr[f, y - 8:y + 8, x - 8:x + 8] = 255; fr[f, y - 16:y - 8, x - 16:x] = 160
        return fr
    X0, Y0 = 320, 192
    cases = dict(still=clip(lambda f: (X0, Y0)), moving=clip(lambda f: (X0 + max(0, f - 30) * 2 if f < 70 else X0 + 80, Y0)), jitter=clip(lambda f: (X0 + (3 if f % 2 else 0), Y0)),
                 gone=clip(lambda f: (X0, Y0) if f < 20 else (None, None)))
    for nm, fr in cases.items():
        d0, n0, _ = ORIG_TRACK(fr, 10.0, 6.0); d1, n1, _ = track64(fr, 10.0, 6.0)
        same = (n0 >= PE.NCC_MIN).tolist() == (n1 >= PE.NCC_MIN).tolist() and bool(np.all((d0 >= PE.MOVE_PX) == (d1 >= PE.MOVE_PX)))
        out.append(('track64_same_decisions_as_v1_%s' % nm, same and float(n1.max()) <= 1 + 1e-9, 'max ncc v1 %.6g new %.6g' % (n0.max(), n1.max())))
    fl = np.full((N, H, W, 3), 250, np.uint8); fl[:, 150:250, 250:400] = 251; fl[:, 192 - 16:192 + 16, 320 - 16:320 + 16] = rng.integers(200, 255, (32, 32, 3)).astype(np.uint8)
    d1, n1, _ = track64(fl, 10.0, 6.0)
    out.append(('track64_ncc_bounded_on_high_offset_near_flat_frame', float(n1.max()) <= 1 + 1e-9 and float(n1.min()) >= -1 - 1e-9, 'range %.6g..%.6g' % (n1.min(), n1.max())))
    return out
