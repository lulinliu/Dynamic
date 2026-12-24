#!/usr/bin/env python3
"""mix21_pa/pa_energy.py -- session 9 (2026-12-21): the user's fallback plan for check C3 if exact optical flow does not hold: a fixed,
parameter-free, differentiable LOCAL TEMPORAL-CHANGE representation read on a fixed grid from the RGB of a frame pair, identical for the real
target and the decoded generated video. Per future latent k (frames b = tf(5 + k), a = b - 4) and video token i (32 x 32 px), at 1/4
resolution (4 x 4 box average of the frame):
  dY, dCb, dCr   token mean of the SIGNED change b - a of luma / chroma (BT.601 YCbCr, 0..1 units)              brightness / colour change
  lkx, lky       pa_read.lk_flow: symmetric coarse-to-fine Lucas-Kanade on LCN images (signed directional differences Dt x G
                 solved per token), token units per 4 frames                                                     direction of the change
  eT             token mean of (Y_b - Y_a)^2                                                                     change energy
  -> phi (K, 252, 6). Signed channels: linear in b - a for dY / dCb / dCr and in the first LK step -> non-zero gradient at a static video; they
  flip sign when the pair is swapped (time reversal). eT is the energy observable (zero gradient at exactly static, the signed channels carry it).
No static-background shortcut: the distance weighs every token by the REAL target's change energy, omega = (eT* + EPS_W) / mean(eT* + EPS_W)
(capped at OMEGA_MAX), so predicting 'no change' everywhere does not get a low loss from the static majority of the tokens.
energy_distance(phi, phi*, scales) = sum_k,i omega_k,i sum_c ((phi_c - phi*_c) / scale_c)^2 / (6 sum omega).
Modes: selftest (CPU; last line PA_ENERGY_SELFTEST_OK <n> checks)."""
import os, sys
import torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import pa_read as PR
VERSION = 'pa_energy_v1'
FAC = 4
EPS_W, OMEGA_MAX = 1e-4, 20.0
CHANNELS = ('dY', 'dCb', 'dCr', 'lkx', 'lky', 'eT')


def ycbcr(x):
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return torch.cat([0.299 * r + 0.587 * g + 0.114 * b, -0.168736 * r - 0.331264 * g + 0.5 * b, 0.5 * r - 0.418688 * g - 0.081312 * b], 1)


def phi_pairs(b_all, a_all, chunk=9):
    """explicit pairs (K, 3, H, W) in [0, 1] -> phi (K, 252, 6); motion from a to b"""
    out = []
    for i in range(0, b_all.shape[0], chunk):
        b, a = b_all[i:i + chunk], a_all[i:i + chunk]; n = b.shape[0]
        yb, ya = F.avg_pool2d(ycbcr(b), FAC), F.avg_pool2d(ycbcr(a), FAC); d = yb - ya
        s = 32 // FAC; dm = F.avg_pool2d(d, s).reshape(n, 3, PR.P).permute(0, 2, 1)
        eT = F.avg_pool2d(d[:, 0:1] ** 2, s).reshape(n, PR.P, 1)
        lv, _ = PR.lk_flow(PR.grey(b), PR.grey(a)); lk = (lv * (PR.LK_FAC / 32.0)).reshape(n, 2, PR.P).permute(0, 2, 1)
        out.append(torch.cat([dm, lk, eT], -1))
    return torch.cat(out)


def phi(frames, k_list=None):
    ks = list(range(PR.NFU)) if k_list is None else list(k_list)
    return phi_pairs(frames[[PR.FRAME_B[k] for k in ks]], frames[[PR.FRAME_A[k] for k in ks]])


def omega(phi_star):
    e = phi_star[..., 5].detach() + EPS_W; return (e / e.mean()).clamp(max=OMEGA_MAX)


def energy_distance(p, p_star, scales):
    """weighted by the REAL target's change energy (no static shortcut); scales (6,) per-channel"""
    w = omega(p_star); sc = torch.as_tensor(scales, dtype=p.dtype, device=p.device)
    return (w[..., None] * ((p - p_star) / sc) ** 2).sum() / (6.0 * w.sum())


def selftest():
    n = [0]; fails = []
    def case(name, ok, info=''):
        n[0] += 1; print('%-4s %-66s %s' % ('ok' if ok else 'FAIL', name, info), flush=True)
        if not ok: fails.append(name)
    assert __debug__ and sys.flags.optimize == 0 and not os.environ.get('PYTHONOPTIMIZE'), 'assertions must be live'
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))); case('threads read back', torch.get_num_threads() == int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    g = torch.Generator().manual_seed(4); H, W = PR.H, PR.W; M = 400; t = torch.zeros(1, 3, H + 2 * M, W + 2 * M)
    for c in (2, 8, 32, 128): t = t + F.interpolate(torch.randn(1, 3, (H + 2 * M) // c + 2, (W + 2 * M) // c + 2, generator=g), size=(H + 2 * M, W + 2 * M), mode='bilinear', align_corners=False)
    tex = (0.5 + 0.08 * t).clamp(0, 1)
    def clip(vx, vy):
        fr = torch.zeros(PR.NF, 3, H, W)
        for k in range(PR.NF): fr[k] = tex[0, :, M - vy * k:M - vy * k + H, M - vx * k:M - vx * k + W]
        return fr
    inner = torch.zeros(PR.GH, PR.GW, dtype=torch.bool); inner[2:-2, 2:-2] = True; inner = inner.reshape(-1)
    st = phi(clip(0, 0), k_list=[1, 9]); case('static -> all channels exactly 0', float(st.abs().max()) == 0.0, '%.2e' % float(st.abs().max()))
    mv = phi(clip(3, -2), k_list=[1, 9]); case('moving -> energy > 0 on inner tokens; lk direction right', float(mv[:, inner, 5].min()) > 0 and float(mv[:, inner, 3].mean()) > 0.2 and float(mv[:, inner, 4].mean()) < -0.1,
                                              'eT min %.2e lk mean (%.3f, %.3f)' % (float(mv[:, inner, 5].min()), float(mv[:, inner, 3].mean()), float(mv[:, inner, 4].mean())))
    fr = clip(3, -2); kk = [2, 8]; Bf, Af = fr[[PR.FRAME_B[k] for k in kk]], fr[[PR.FRAME_A[k] for k in kk]]
    p1, p2 = phi_pairs(Bf, Af), phi_pairs(Af, Bf)
    c_ = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-12))
    case('time reversal: signed channels flip (cos <= -0.99), energy unchanged', all(c_(p1[..., j], p2[..., j]) <= -0.99 for j in range(5)) and torch.allclose(p1[..., 5], p2[..., 5]),
         'cos %s' % [round(c_(p1[..., j], p2[..., j]), 3) for j in range(5)])
    xs = clip(0, 0).clone().requires_grad_(True); pp = phi(xs, k_list=[4])
    gsig = torch.autograd.grad((pp[..., :5] - 0.1).square().sum(), xs, retain_graph=True)[0]; ge = torch.autograd.grad((pp[..., 5] - 0.1).square().sum(), xs)[0]
    case('static video: signed channels give a non-zero gradient, energy gives none', float(gsig.abs().sum()) > 0 and float(ge.abs().sum()) == 0.0, '|g| signed %.2e energy %.2e' % (float(gsig.abs().sum()), float(ge.abs().sum())))
    ps = phi(clip(3, -2)); sc = torch.ones(6)
    d_static = float(energy_distance(torch.zeros_like(ps), ps, sc)); d_self = float(energy_distance(ps, ps, sc))
    w = omega(ps); frac = float((w * (ps[..., 5] > ps[..., 5].median()).float()).sum() / w.sum())
    case('no static shortcut: predicting no change costs > 0; omega puts the weight on changing tokens', d_static > 0 and d_self == 0.0 and frac > 0.5, 'D(static) %.3e weight share on the upper-energy half %.2f' % (d_static, frac))
    print('PA_ENERGY_SELFTEST_%s %d checks%s' % ('OK' if not fails else 'FAIL', n[0], '' if not fails else ' failed: %s' % fails), flush=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest': sys.exit(selftest())
    print(__doc__)
