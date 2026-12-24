#!/usr/bin/env python3
"""mix21_pa/pa_repro.py -- session 9 (2026-12-21): a run-to-run reproducible (bitwise) implementation of the PA read-back chain.
Why: the GPU dry runs r1 / r2 (1743154 / 1743400) and diagnostic 1743186 showed run-to-run differences of 2-7 % rel L2 in the read-back
gradient. PyTorch flags three nondeterministic backward kernels on this chain: flash / memory-efficient attention (deterministic under
torch.use_deterministic_algorithms(True) with warn_only=False) and grid_sampler_2d (no deterministic kernel; used by pa_read.warp in the
PHI reader). This module supplies the missing piece and the context:
  det_grid_sample(input, grid, padding_mode)   bilinear, align_corners=True, padding 'zeros' | 'border', 4-D only
      forward  = torch's native grid_sample, the identical call: values are bitwise those of production and of the plan-target cache
      backward = the analytic bilinear backward with PyTorch's grid_sampler_2d_backward formulas (unnormalize factor (size - 1) / 2,
                 clip_coordinates_set_grad for 'border': coordinate <= 0 or >= size - 1 -> clipped, gradient 0; corners outside the image
                 contribute 0). The input gradient is scattered with index_put_(accumulate=True), which is sort-based and deterministic under
                 torch.use_deterministic_algorithms(True). On CUDA the backward asserts that strict mode is on.
  reproducible()   context manager:
      - on CUDA, refuses unless CUBLAS_WORKSPACE_CONFIG is ':4096:8' or ':16:8';
      - sets use_deterministic_algorithms(True) (strict), cudnn.deterministic, no cudnn.benchmark;
      - replaces torch.nn.functional.grid_sample with det_grid_sample. Anything other than bilinear + align_corners True + zeros / border is
        refused, not silently run nondeterministically.
      - Nesting-safe; restores every flag and the function on exit, also on an exception.
  selftest (CPU): see selftest(); last line PA_REPRO_SELFTEST_OK <n> checks."""
import os, sys, contextlib, traceback
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
SELF = 'srcfield/handoff/mix21_pa/pa_repro.py'
_NATIVE = F.grid_sample
CUBLAS_OK = (':4096:8', ':16:8')


class Refused(Exception):
    pass


def needs_cublas(dev=None):
    """True when CUDA work will run (strict mode then needs CUBLAS_WORKSPACE_CONFIG set before CUDA starts)"""
    return (dev is not None and torch.device(dev).type == 'cuda') or (dev is None and torch.cuda.is_available())


def cublas_ok(env=None):
    return (os.environ if env is None else env).get('CUBLAS_WORKSPACE_CONFIG') in CUBLAS_OK


class _DetGS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, grid, padding_mode):
        out = _NATIVE(inp, grid, mode='bilinear', padding_mode=padding_mode, align_corners=True)
        ctx.save_for_backward(inp, grid); ctx.pm = padding_mode
        return out

    @staticmethod
    def backward(ctx, gout):
        inp, grid = ctx.saved_tensors; pm = ctx.pm
        if inp.is_cuda and not (torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()):
            raise Refused('det_grid_sample backward on CUDA needs strict deterministic mode (use pa_repro.reproducible())')
        N, C, H, W = inp.shape; Ho, Wo = grid.shape[1], grid.shape[2]; gout = gout.contiguous()
        gx, gy = grid[..., 0], grid[..., 1]
        ix = ((gx + 1) / 2) * (W - 1); iy = ((gy + 1) / 2) * (H - 1)                          # grid_sampler_unnormalize (align_corners)
        mx = torch.full_like(ix, (W - 1) / 2); my = torch.full_like(iy, (H - 1) / 2)
        if pm == 'border':                                                                       # clip_coordinates_set_grad
            cx = (ix > 0) & (ix < W - 1); cy = (iy > 0) & (iy < H - 1)
            ix = torch.where(ix <= 0, torch.zeros_like(ix), torch.where(ix >= W - 1, torch.full_like(ix, W - 1), ix))
            iy = torch.where(iy <= 0, torch.zeros_like(iy), torch.where(iy >= H - 1, torch.full_like(iy, H - 1), iy))
            mx = mx * cx.to(mx.dtype); my = my * cy.to(my.dtype)
        x0 = torch.floor(ix); y0 = torch.floor(iy); x1 = x0 + 1; y1 = y0 + 1
        corners = ((x0, y0, (x1 - ix) * (y1 - iy)), (x1, y0, (ix - x0) * (y1 - iy)), (x0, y1, (x1 - ix) * (iy - y0)), (x1, y1, (ix - x0) * (iy - y0)))
        flat = inp.reshape(N, C, H * W); vals, idxs, oks = [], [], []
        for cx_, cy_, w_ in corners:
            ok = (cx_ >= 0) & (cx_ <= W - 1) & (cy_ >= 0) & (cy_ <= H - 1)
            li = (cy_.clamp(0, H - 1) * W + cx_.clamp(0, W - 1)).long().reshape(N, 1, Ho * Wo)
            v = torch.gather(flat, 2, li.expand(N, C, Ho * Wo)).reshape(N, C, Ho, Wo) * ok.unsqueeze(1).to(inp.dtype)
            vals.append(v); idxs.append(li.reshape(N, Ho, Wo)); oks.append(ok)
        g_inp = g_grid = None
        if ctx.needs_input_grad[0]:
            g_flat = torch.zeros(N * C * H * W, dtype=inp.dtype, device=inp.device)
            base = (torch.arange(N, device=inp.device).view(N, 1, 1, 1) * C + torch.arange(C, device=inp.device).view(1, C, 1, 1)) * (H * W)
            lin, contrib = [], []
            for (cx_, cy_, w_), li, ok in zip(corners, idxs, oks):
                lin.append((base + li.unsqueeze(1)).reshape(-1)); contrib.append((gout * (w_ * ok.to(w_.dtype)).unsqueeze(1)).reshape(-1))
            g_flat.index_put_((torch.cat(lin),), torch.cat(contrib), accumulate=True)
            g_inp = g_flat.view(N, C, H, W)
        if ctx.needs_input_grad[1]:
            v_nw, v_ne, v_sw, v_se = vals
            dx = (-v_nw * (y1 - iy).unsqueeze(1) + v_ne * (y1 - iy).unsqueeze(1) - v_sw * (iy - y0).unsqueeze(1) + v_se * (iy - y0).unsqueeze(1))
            dy = (-v_nw * (x1 - ix).unsqueeze(1) - v_ne * (ix - x0).unsqueeze(1) + v_sw * (x1 - ix).unsqueeze(1) + v_se * (ix - x0).unsqueeze(1))
            gix = (dx * gout).sum(1) * mx; giy = (dy * gout).sum(1) * my
            g_grid = torch.stack([gix, giy], -1)
        return g_inp, g_grid, None


def det_grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
    """drop-in for torch.nn.functional.grid_sample inside reproducible() (only the read-back's case; anything else refused)"""
    if mode != 'bilinear' or align_corners is not True or padding_mode not in ('zeros', 'border') or input.dim() != 4:
        raise Refused('det_grid_sample supports bilinear, align_corners=True, padding zeros / border, 4-D input; got %s %s %s %d-D' % (mode, align_corners, padding_mode, input.dim()))
    det_grid_sample.calls += 1
    return _DetGS.apply(input, grid, padding_mode)


det_grid_sample.calls = 0


@contextlib.contextmanager
def reproducible(dev=None):
    import torch.backends.cudnn as cu
    if needs_cublas(dev) and not cublas_ok(): raise Refused('reproducible(): CUBLAS_WORKSPACE_CONFIG must be one of %s (set before CUDA starts)' % (CUBLAS_OK,))
    prev = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(), cu.deterministic, cu.benchmark, F.grid_sample)
    F.grid_sample = det_grid_sample
    torch.use_deterministic_algorithms(True); cu.deterministic = True; cu.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev[0], warn_only=prev[1]); cu.deterministic, cu.benchmark = prev[2], prev[3]; F.grid_sample = prev[4]


# ------------------------------------------------------------------ self-test (CPU)
def selftest():
    assert __debug__ and sys.flags.optimize == 0, 'assertions must be live'
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
    n = [0]; fails = []
    def case(name, fn):
        n[0] += 1
        try: ok, info = fn()
        except Exception: ok, info = False, traceback.format_exc()[-1500:]
        print('%-4s %-78s %s' % ('ok' if ok else 'FAIL', name, info), flush=True)
        if not ok: fails.append(name)
    g = torch.Generator().manual_seed(7)
    def fixture(dtype, special):
        inp = torch.randn(2, 3, 9, 9, generator=g, dtype=dtype)                                  # size - 1 = 8: exact coordinates in both unnormalize orders
        grid = (torch.rand(2, 5, 6, 2, generator=g, dtype=dtype) * 2.6 - 1.3)                 # some points outside [-1, 1]
        if special:                                                                              # exact integer / border / corner coordinates
            W_, H_ = 9, 9
            grid[0, 0, :, 0] = torch.tensor([0, 1, 4, 7, 8, 3], dtype=dtype) / (W_ - 1) * 2 - 1; grid[0, 0, :, 1] = torch.tensor([0, 8, 3, 0, 8, 2], dtype=dtype) / (H_ - 1) * 2 - 1
            grid[1, 1, :2] = torch.tensor([[-1.0, -1.0], [1.0, 1.0]], dtype=dtype); grid[1, 2, 0] = torch.tensor([3.0, -4.0], dtype=dtype)
        return inp, grid
    def grads(fn, inp, grid, R):
        a = inp.clone().requires_grad_(True); b = grid.clone().requires_grad_(True); out = fn(a, b); gi, gg = torch.autograd.grad((out * R).sum(), [a, b]); return out, gi, gg
    def rel(a, b): return float((a - b).norm() / b.norm().clamp_min(1e-300))
    for pm in ('border', 'zeros'):
        def c_fwd(pm=pm):
            inp, grid = fixture(torch.float32, True)
            with reproducible(): o1 = F.grid_sample(inp, grid, mode='bilinear', padding_mode=pm, align_corners=True)
            o0 = _NATIVE(inp, grid, mode='bilinear', padding_mode=pm, align_corners=True); return torch.equal(o0, o1), 'bitwise'
        case('%s: forward inside reproducible() == native grid_sample, bitwise (float32)' % pm, c_fwd)
        def c_bwd64(pm=pm):
            inp, grid = fixture(torch.float64, True); R = torch.randn(2, 3, 5, 6, generator=g, dtype=torch.float64)
            _, gi0, gg0 = grads(lambda a, b: _NATIVE(a, b, mode='bilinear', padding_mode=pm, align_corners=True), inp, grid, R)
            with reproducible(): _, gi1, gg1 = grads(lambda a, b: F.grid_sample(a, b, mode='bilinear', padding_mode=pm, align_corners=True), inp, grid, R)
            return rel(gi1, gi0) <= 1e-12 and rel(gg1, gg0) <= 1e-12, 'input rel %.2e grid rel %.2e' % (rel(gi1, gi0), rel(gg1, gg0))
        case('%s: backward == native backward (float64; outside / integer / border / corner points)' % pm, c_bwd64)
        def c_bwd32(pm=pm):
            inp, grid = fixture(torch.float32, False); R = torch.randn(2, 3, 5, 6, generator=g)
            _, gi0, gg0 = grads(lambda a, b: _NATIVE(a, b, mode='bilinear', padding_mode=pm, align_corners=True), inp, grid, R)
            with reproducible(): _, gi1, gg1 = grads(lambda a, b: F.grid_sample(a, b, mode='bilinear', padding_mode=pm, align_corners=True), inp, grid, R)
            with reproducible(): _, gi2, gg2 = grads(lambda a, b: F.grid_sample(a, b, mode='bilinear', padding_mode=pm, align_corners=True), inp, grid, R)
            return rel(gi1, gi0) <= 1e-5 and rel(gg1, gg0) <= 1e-5 and torch.equal(gi1, gi2) and torch.equal(gg1, gg2), 'rel %.2e / %.2e, repeat bitwise' % (rel(gi1, gi0), rel(gg1, gg0))
        case('%s: float32 backward == native (rel <= 1e-5); repeat bitwise' % pm, c_bwd32)
    def c_gradcheck():
        inp, grid = fixture(torch.float64, False); inp = inp[:, :, :5, :6].contiguous(); grid = (grid[:, :3, :4] * 0.7).contiguous()          # CPU unnormalize differs from CUDA by an ulp only at exact points
        f = lambda a, b: _DetGS.apply(a, b, 'border')
        return bool(torch.autograd.gradcheck(f, (inp.requires_grad_(True), grid.requires_grad_(True)), eps=1e-6, atol=1e-6)), 'gradcheck border'
    case('gradcheck of the analytic backward (float64, border, points away from kinks)', c_gradcheck)
    def c_refuse():
        inp, grid = fixture(torch.float32, False); r = []
        with reproducible():
            for kw in (dict(mode='nearest', align_corners=True), dict(mode='bilinear', align_corners=False), dict(mode='bilinear', padding_mode='reflection', align_corners=True)):
                try: F.grid_sample(inp, grid, **kw); r.append(False)
                except Refused: r.append(True)
            try: F.grid_sample(inp[:, :, None], torch.zeros(2, 1, 5, 6, 3), mode='bilinear', align_corners=True); r.append(False)
            except Refused: r.append(True)
        return all(r), str(r)
    case('unsupported mode / align_corners / padding / 5-D are refused inside reproducible()', c_refuse)
    def c_restore():
        p0 = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, F.grid_sample)
        with reproducible():
            inside = (torch.are_deterministic_algorithms_enabled(), F.grid_sample is det_grid_sample)
            with reproducible(): pass
            still = (torch.are_deterministic_algorithms_enabled(), F.grid_sample is det_grid_sample)
        after = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, F.grid_sample)
        try:
            with reproducible(): raise ValueError('x')
        except ValueError: pass
        after2 = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, F.grid_sample)
        return inside == (True, True) and still == (True, True) and after == p0 and after2 == p0 and F.grid_sample is _NATIVE, 'nested and exception-safe'
    case('flags and grid_sample restored on exit (nested, after an exception)', c_restore)
    def c_cublas():
        return (cublas_ok({'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}) and cublas_ok({'CUBLAS_WORKSPACE_CONFIG': ':16:8'}) and not cublas_ok({}) and not cublas_ok({'CUBLAS_WORKSPACE_CONFIG': ':0:0'})
                and needs_cublas('cuda') and not needs_cublas('cpu')), 'CUBLAS rule'
    case('CUBLAS_WORKSPACE_CONFIG rule; needs_cublas by device', c_cublas)
    if HERE not in sys.path: sys.path.insert(0, HERE)
    import pa_read as PR, pa_energy as EN
    def c_warp():
        img = torch.randn(1, 2, 20, 24, generator=g, dtype=torch.float64); fl = torch.randn(1, 2, 20, 24, generator=g, dtype=torch.float64) * 3; R = torch.randn(1, 2, 20, 24, generator=g, dtype=torch.float64)
        def gw():
            a = img.clone().requires_grad_(True); b = fl.clone().requires_grad_(True); return torch.autograd.grad((PR.warp(a, b) * R).sum(), [a, b])
        g0 = gw(); c0 = det_grid_sample.calls
        with reproducible(): g1 = gw()
        used = det_grid_sample.calls > c0
        return used and rel(g1[0], g0[0]) <= 1e-12 and rel(g1[1], g0[1]) <= 1e-12, 'det path used %s; rel %.1e / %.1e' % (used, rel(g1[0], g0[0]), rel(g1[1], g0[1]))
    case('pa_read.warp inside reproducible(): det path used, gradients == native (float64)', c_warp)
    def c_phi():
        gg = torch.Generator().manual_seed(3); H_, W_ = 384, 672
        fb = torch.rand(2, 3, H_, W_, generator=gg); fa = (fb + 0.03 * torch.randn(2, 3, H_, W_, generator=gg)).clamp(0, 1)
        fa = torch.roll(fa, shifts=(2, -3), dims=(2, 3))
        def gp():
            a = fb.clone().requires_grad_(True); b = fa.clone().requires_grad_(True); ph = EN.phi_pairs(a, b)
            R = torch.randn(ph.shape, generator=torch.Generator().manual_seed(11)); return torch.autograd.grad((ph * R).sum(), [a, b])
        g0 = gp(); c0 = det_grid_sample.calls
        with reproducible(): g1 = gp(); g2 = gp()
        used = det_grid_sample.calls > c0
        r = max(rel(g1[0], g0[0]), rel(g1[1], g0[1]))
        return used and r <= 1e-5 and torch.equal(g1[0], g2[0]) and torch.equal(g1[1], g2[1]), 'det path used %s; rel %.2e vs native; repeat bitwise' % (used, r)
    case('pa_energy.phi_pairs inside reproducible() (real 384x672 frames): gradient == native, repeat bitwise', c_phi)
    print('PA_REPRO_SELFTEST_%s %d checks%s' % ('OK' if not fails else 'FAIL', n[0], '' if not fails else ' failed: %s' % fails), flush=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']: sys.exit(selftest())
    print(__doc__); sys.exit(2)
