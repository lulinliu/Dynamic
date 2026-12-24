#!/usr/bin/env python3
"""phase2_locked20/p2_core.py -- session 1 (2026-12-20): the pure parts of Phase 2 (locked-head, restricted write) on M141 V step 200 (1542948).
No model, no data, no GPU here; imported by p2_probe.py / p2_train.py / p2_film.py; tested by selftest() (CPU, synthetic).

The read-out head of the state pathway (pst_core.SPath.readout): o = head(hn(h)) = W_head (gamma * (h - mu 1) / sd + beta) + b_head, 12 outputs
(dp slots 8, vel 2, left 1, log depth 1). Lock matrix B = [1^T ; W_head diag(gamma)] (13 x 256). Q = orthonormal basis of B's row space (float64).
  h = a + r,  a = Q Q^T h (row-space part),  r = h - a  (in ker B, so B r = 0, mean(r) = 0)
  a proposed direction d (from the read-back corrector, or random for arm B) -> d_k = d - Q Q^T d (into ker B) -> d_perp = d_k - (d_k . rhat) rhat
  u = d_perp / |d_perp|;  h_new = a + cos(theta) r + sin(theta) |r| u
Then B h_new = B h, |h_new| = |h|, mean(h_new) = mean(h) -> LayerNorm's mean / variance are kept and W_head diag(gamma) (h_new - h) = 0: the 12 explicit
read-outs are unchanged in exact arithmetic (float32 drift is MEASURED on the real head, never assumed). theta default = atan2(|d_perp|, |r|), i.e.
h_new = a + |r| (r + d_perp) / |r + d_perp| (the step r -> r + d_perp put back on the sphere of radius |r|). Degenerate (|r| <= tol |h|, or |d_perp| <=
tol |r|, or non-finite) -> the row is NOT changed (flag recorded).
Arms of the fork (p2_film): A native; B random u in ker B _|_ r with theta matched per row so that |W_R (h_B - h)| = |W_R (h_C - h)| (written magnitude
balanced to C); C restricted rotation from the corrector with the correct read-back; D the same corrector / same moment with the read-back of another
body (same k, deranged); E free: h + delta of a separately trained free corrector (no lock)."""
import math
import torch, torch.nn as nn

VERSION = 'phase2_locked20_core_v1'
TOL_R, TOL_D = 1e-6, 1e-7


def lock_matrix(W_head, gamma):
    """(12, 256) head weight, (256,) LayerNorm gamma -> B (13, 256) float64: the ones row (mean) and W_head diag(gamma)"""
    W = W_head.detach().double().cpu(); g = gamma.detach().double().cpu()
    return torch.cat([torch.ones(1, W.shape[1], dtype=torch.float64), W * g[None, :]], 0)


def row_basis(B, rtol=1e-10):
    """B (m, n) -> Q (n, rank) float64 orthonormal basis of B's row space, rank, singular values"""
    _, S, Vh = torch.linalg.svd(B.double(), full_matrices=False); rk = int((S > S[0] * rtol).sum())
    return Vh[:rk].T.contiguous(), rk, S


def split(h, Q):
    """h (M, n) -> a (row space), r (kernel) in float64"""
    hd = h.double(); Qd = Q.to(hd.device, torch.float64); a = (hd @ Qd) @ Qd.T; return a, hd - a


def _norm(x): return x.norm(dim=-1, keepdim=True)


def rotate(h, d, Q, theta=None, tol_r=TOL_R, tol_d=TOL_D):
    """restricted rotation of each row of h (M, n) toward the proposal d (M, n) inside ker B, orthogonal to r; theta (M,) or None (= atan2(|d_perp|,
    |r|)). Differentiable in h and d (float64 inside). -> h_new (h's dtype), info dict(theta (M,), degenerate (M,) bool, u (M, n) float64)"""
    hd = h.double(); Qd = Q.to(hd.device, torch.float64); a = (hd @ Qd) @ Qd.T; r = hd - a
    dd = d.double(); dk = dd - (dd @ Qd) @ Qd.T; nr = _norm(r); rh = r / nr.clamp_min(1e-300)
    dp = dk - (dk * rh).sum(-1, keepdim=True) * rh; nd = _norm(dp)
    deg = (nr[:, 0] <= tol_r * _norm(hd)[:, 0]) | (nd[:, 0] <= tol_d * nr[:, 0]) | ~torch.isfinite(nd[:, 0]) | ~torch.isfinite(nr[:, 0])
    u = dp / nd.clamp_min(1e-300)
    th = torch.atan2(nd[:, 0], nr[:, 0]) if theta is None else theta.to(hd.device, torch.float64)
    hn = a + torch.cos(th)[:, None] * r + (torch.sin(th)[:, None] * nr) * u
    hn = torch.where(deg[:, None], hd, hn)
    return hn.to(h.dtype), dict(theta=torch.where(deg, torch.zeros_like(th), th), degenerate=deg, u=u)


def random_dirs(M, n, gen, device='cpu'):
    """seeded standard normal proposals (M, n) float64 (CPU generator, moved)"""
    return torch.randn(M, n, generator=gen, dtype=torch.float64).to(device)


def written_delta(W, h_new, h):
    """|W (h_new - h)| per row (the written change through U_R; the bias cancels), float64"""
    return ((h_new.double() - h.double()) @ W.double().T.to(h.device)).norm(dim=-1)


def match_theta(h, u, Q, W, target, iters=60, th_max=math.pi / 2):
    """per row theta in [0, th_max] with |W ((cos th - 1) r + sin th |r| u)| = target (bisection; f(0) = 0). Rows whose f(th_max) < target get th_max
    and are flagged. -> theta (M,) float64, unmatched (M,) bool, achieved (M,)"""
    a, r = split(h, Q); nr = _norm(r); Wd = W.double().to(h.device); Wr = r @ Wd.T; Wu = (u.double() * nr) @ Wd.T; t = target.double().to(h.device)
    f = lambda th: ((torch.cos(th)[:, None] - 1) * Wr + torch.sin(th)[:, None] * Wu).norm(dim=-1)
    lo = torch.zeros(len(h), dtype=torch.float64, device=h.device); hi = torch.full_like(lo, th_max); un = f(hi) < t
    for _ in range(iters):
        mid = 0.5 * (lo + hi); big = f(mid) >= t; hi = torch.where(big, mid, hi); lo = torch.where(big, lo, mid)
    th = torch.where(un, torch.full_like(lo, th_max), 0.5 * (lo + hi)); th = torch.where(t <= 0, torch.zeros_like(th), th)
    return th, un & (t > 0), f(th)


class Corrector(nn.Module):
    """read-back corrector K(h, e, sigma) -> delta (M, 256) (a proposal; arm C / D use its direction inside the lock, arm E adds it freely).
    use_e False = the h-only control (the e features are dropped, not zeroed after LN). alpha 0 -> delta exactly 0."""
    def __init__(self, dh=256, de=96, hid=256, alpha=0.0, seed=0, use_e=True):
        super().__init__(); g = torch.Generator().manual_seed(int(seed)); self.use_e = bool(use_e); din = dh + (de if use_e else 0) + 2
        self.ln_h = nn.LayerNorm(dh); self.ln_e = nn.LayerNorm(de) if use_e else None; self.fc1 = nn.Linear(din, hid); self.fc2 = nn.Linear(hid, dh); self.fcg = nn.Linear(hid, 1)
        with torch.no_grad():
            for lin in (self.fc1, self.fc2, self.fcg): lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) / math.sqrt(lin.weight.shape[1])); lin.bias.zero_()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def forward(self, h, e, sigma):
        s = torch.full((len(h), 1), float(sigma), device=h.device, dtype=torch.float32); hf = h.float()
        parts = [self.ln_h(hf)] + ([self.ln_e(e.float())] if self.use_e else []) + [s, torch.log(s.clamp_min(1e-4))]
        a = torch.nn.functional.gelu(self.fc1(torch.cat(parts, 1))); return self.alpha * torch.sigmoid(self.fcg(a)) * self.fc2(a)


def head_out(hn_mod, head_mod, h):
    """the real read-out head on h (as pst_core.SPath.readout): head(hn(h))"""
    return head_mod(hn_mod(h))


def drift(o_new, o):
    d = (o_new.double() - o.double()); return dict(max_abs=float(d.abs().max()) if d.numel() else 0.0, rel=float(d.norm() / o.double().norm()) if float(o.double().norm()) > 0 else None,
                                                   max_abs_ref=float(o.double().abs().max()) if o.numel() else 0.0)


# ---------------------------------------------------------------- synthetic self-test (CPU)
def selftest(verbose=True):
    ok = []; g = torch.Generator().manual_seed(20261220)

    def case(name, good, info=''):
        ok.append((name, bool(good)))
        if verbose: print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    n, M = 256, 40
    hn = nn.LayerNorm(n); head = nn.Linear(n, 12); Wr = torch.randn(64, n, generator=g) / 16
    with torch.no_grad():
        hn.weight.copy_(1 + 0.3 * torch.randn(n, generator=g)); hn.bias.copy_(0.2 * torch.randn(n, generator=g)); head.weight.copy_(torch.randn(12, n, generator=g) / 16); head.bias.copy_(torch.randn(12, generator=g))
    Bm = lock_matrix(head.weight, hn.weight); Q, rk, S = row_basis(Bm)
    case('lock_rank_13', rk == 13 and tuple(Bm.shape) == (13, n), 'rank %d' % rk)
    h = (torch.randn(M, n, generator=g) * 3 + 0.5).double(); d = random_dirs(M, n, g)
    hn_, inf = rotate(h, d, Q); u = inf['u']
    case('B_h_new_equals_B_h_f64', float((hn_ @ Bm.T - h @ Bm.T).abs().max()) < 1e-9 * float((h @ Bm.T).abs().max()))
    case('norm_and_mean_kept_f64', float((hn_.norm(dim=-1) - h.norm(dim=-1)).abs().max()) < 1e-9 and float((hn_.mean(-1) - h.mean(-1)).abs().max()) < 1e-12)
    a, r = split(h, Q)
    case('u_in_kerB_and_orth_r', float((u @ Bm.T).abs().max()) < 1e-9 and float((u * r).sum(-1).abs().max()) < 1e-9 and float((u.norm(dim=-1) - 1).abs().max()) < 1e-12)
    case('changed_nondegenerate', not bool(inf['degenerate'].any()) and float((hn_ - h).norm(dim=-1).min()) > 0)
    with torch.no_grad():
        o0 = head_out(hn, head, h.float()); o1 = head_out(hn, head, hn_.float()); od = head_out(hn.double(), head.double(), hn_) - head_out(hn.double(), head.double(), h)
    hn.float(); head.float()
    case('real_LN_head_unchanged_f64', float(od.abs().max()) < 1e-9, 'f64 max %.3g' % float(od.abs().max()))
    case('real_LN_head_f32_drift_small', drift(o1, o0)['max_abs'] < 1e-4, 'f32 max %.3g' % drift(o1, o0)['max_abs'])
    with torch.no_grad(): ofree = head_out(hn, head, (h + (hn_ - h).norm(dim=-1, keepdim=True) * d / d.norm(dim=-1, keepdim=True)).float())
    case('free_step_same_size_moves_readout', drift(ofree, o0)['max_abs'] > 100 * max(drift(o1, o0)['max_abs'], 1e-7), 'free max %.3g' % drift(ofree, o0)['max_abs'])
    dk = d - (d @ Q) @ Q.T; rh = r / r.norm(dim=-1, keepdim=True); dp = dk - (dk * rh).sum(-1, keepdim=True) * rh
    sph = a + r.norm(dim=-1, keepdim=True) * (r + dp) / (r + dp).norm(dim=-1, keepdim=True)
    case('default_theta_is_sphere_projection', float((sph - hn_).abs().max()) < 1e-9)
    dg = torch.cat([torch.randn(4, 13, generator=g, dtype=torch.float64) @ Bm, r[4:8] * 2.0, d[8:12]], 0)   # rows 0-3 in the row space; 4-7 along r
    hz = h[:12].clone(); hz[8:] = a[8:12]                                                           # rows 8..11: r = 0 (pure row-space h)
    out, inf2 = rotate(hz, dg, Q)
    case('degenerate_rows_unchanged', bool(inf2['degenerate'].all()) and torch.equal(out, hz), str(inf2['degenerate'].tolist()))
    th = torch.full((M,), 0.3, dtype=torch.float64); h3, i3 = rotate(h, d, Q, theta=th)
    ang = torch.acos(((h3 - a) * r).sum(-1) / (r.norm(dim=-1) ** 2)).max()
    case('explicit_theta_angle', abs(float(ang) - 0.3) < 1e-9 and float((h3.norm(dim=-1) - h.norm(dim=-1)).abs().max()) < 1e-9)
    tgt = written_delta(Wr, hn_, h); gB = torch.Generator().manual_seed(3); dB = random_dirs(M, n, gB); _, iB = rotate(h, dB, Q)
    thB, un, ach = match_theta(h, iB['u'], Q, Wr, tgt); hB, _ = rotate(h, dB, Q, theta=thB)
    case('match_theta_balances_written_delta', float(((written_delta(Wr, hB, h) - tgt).abs() / tgt).max()) < 1e-6 and not bool(un.any()) and float((hB @ Bm.T - h @ Bm.T).abs().max()) < 1e-9,
         'max rel %.2g' % float(((written_delta(Wr, hB, h) - tgt).abs() / tgt).max()))
    K0 = Corrector(alpha=0.0, seed=1); e = torch.randn(M, 96, generator=g)
    case('corrector_alpha0_zero', bool((K0(h.float(), e, 0.5) == 0).all()))
    Kh = Corrector(alpha=0.1, seed=1, use_e=False); case('h_only_ignores_e', torch.equal(Kh(h.float(), e, 0.5), Kh(h.float(), torch.randn(M, 96, generator=g), 0.5)))
    K = Corrector(alpha=0.1, seed=1); hf = h.float(); dl = K(hf, e, 0.5); hr, ir = rotate(hf, dl, Q.float())
    L = (hr.float() @ Wr.T).square().mean(); gs = torch.autograd.grad(L, list(K.parameters()))
    case('grad_through_rotation_to_corrector', all(bool(torch.isfinite(t).all()) and float(t.abs().sum()) > 0 for t in gs), str([float(t.abs().sum()) > 0 for t in gs]))
    case('rotation_keeps_dtype', hr.dtype == torch.float32 and hn_.dtype == torch.float64)
    bad = [x for x, good in ok if not good]
    print('P2CORE_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True)
    return not bad


if __name__ == '__main__':
    import sys; sys.exit(0 if selftest() else 3)
