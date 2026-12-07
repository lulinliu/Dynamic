"""model_obj.py -- LPD state organised by OBJECT, with explicit pairwise interaction (variant 'obj'; M11, 2026-12-05).

Why: the token variants (model.py v1 / v2 / v3) stall at ade68_c 2.0-2.2 whatever the source, also with the simulator's own kinematics as input.
Their state is one displacement per 32 px token: nothing says which tokens are one body, bodies that share a token get one answer, and a
collision has to be found by attention between tokens. Here the state is one node per rigid body:

  node b = (p 2, u 2, z d-4)   p = the body's COM in token coordinates, u = its velocity (tokens / frame), z = latent
  init    features of the extractor's S0 read at the body's COM (bilinear) + mean of S0 over the body's own tokens at the last context frame
          (+ optionally the body's observed context motion, --hist), -> u_0, z_0;  p_0 = the COM at the last context frame
  step    h = inp(u, z);  per layer:  h += W sum over the k nearest bodies j of GELU(A h_i + B h_j + R(relative position, relative velocity, distance))
                                      h += cross-attention to the static scene memory G on the token grid (rotary, relative to the current p)
                                      h += MLP(h)
          u += a(h) dt;  p += u dt;  z += dz(h)          (the same layers at every step, as v3)
          dt = 2 frames by default (v3 ran dt = 1; with up to 185 bodies x 8 neighbours per clip the unrolled graph is kept half as long)
  output  the body's displacement p_t - p_0 directly (no readout through a token field)

ORACLE INPUT, stated plainly: which tokens belong to which body at the last context frame (gt.npz 'tok') and the body's COM at that frame
come from the simulator. Both describe an OBSERVED frame (an instance segmentation of frame 16), nothing of the future. This file answers
'does the organisation help if the grouping is given'; learning the grouping is a separate, later step.
k = 0 removes the pairwise term (bodies see only the scene): the ablation of 'explicit interaction'.

geom '3d' (M13, 2026-12-06): the same model with the state in 3D instead of the image plane.
  frame   a NOMINAL pinhole camera, the same for every clip: x = GW / 2 + F3 X / d, y = GH / 2 + F3 Y / d (X right, Y down, d = depth > 0,
          F3 = 21 tokens). No intrinsics are needed: for a camera with other intrinsics, the 3D points that project correctly through the
          nominal one are a LINEAR map of the true points (depth unchanged), and a linear map keeps straight lines straight and constant
          accelerations constant. Supervision needs only the true depth of the body's COM (gt_tracks.py --depth), where it exists.
  state   p = (X, Y, d) metres, u metres / frame, z latent. d_0 = D0 exp(head(node)) (or given, z0), (X_0, Y_0) from the observed 2D COM and d_0.
  step    as above with 3D positions / velocities in the pairwise term (neighbours = nearest in 3D), cross-attention at the projected position,
          u += (AS3 a(h) + sigmoid(gate(h)) g) dt, g = one vector per clip read from the scene memory (gravity; the gate = how much of it is
          not cancelled by a support); p += u dt
  output  the projected displacement, so the 2D metric is unchanged; self.aux['dep'] (B, 1 + F, Q) the depths at frame 16 and the predicted frames.
Clips without depth (WISA) train through the projection only."""
import torch, torch.nn as nn
import model as M


class PairMP(nn.Module):
    """messages from the k nearest valid bodies (current positions), summed (forces add):
    out_i = W (sum_j GELU(A h_i + B h_j + R rel_ij)),  rel_ij = (dp / 4, du / US, |dp| / 4, exp(-|dp|)).  Width dm per pair keeps the memory of
    B x Q x k pairs x layers x steps small (Q up to 185 bodies)."""
    def __init__(self, d, k, us, dm=128, dim=2, ps=4.0):
        super().__init__(); self.k, self.us, self.ps = k, us, ps; self.a = nn.Linear(d, dm); self.b = nn.Linear(d, dm, bias=False); self.rel = nn.Linear(2 * dim + 2, dm, bias=False)
        self.out = nn.Linear(dm, d); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self, h, p, u, m):
        B, Q, d = h.shape; k = min(self.k, Q - 1)
        if k <= 0: return torch.zeros_like(h)
        with torch.no_grad():
            dist = torch.cdist(p, p); bad = ~(m[:, :, None] & m[:, None, :]) | torch.eye(Q, dtype=torch.bool, device=h.device)[None]
            dk, jk = dist.masked_fill(bad, float('inf')).topk(k, dim=-1, largest=False); ok = torch.isfinite(dk)             # (B, Q, k)
        nb = lambda x: torch.gather(x[:, None].expand(-1, Q, -1, -1), 2, jk[..., None].expand(-1, -1, -1, x.shape[-1]))      # (B, Q, k, C): x of the neighbours
        dp = nb(p) - p[:, :, None]; du = (nb(u) - u[:, :, None]) / self.us; dn = (dp.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
        x = nn.functional.gelu(self.a(h)[:, :, None] + nb(self.b(h)) + self.rel(torch.cat([dp / self.ps, du, dn / self.ps, torch.exp(-dn * (4.0 / self.ps))], -1)))
        return self.out((x * ok[..., None].to(x.dtype)).sum(2))


class ObjLayer(nn.Module):
    def __init__(self, d, heads, k, us, dim=2, ps=4.0):
        super().__init__(); self.mp = PairMP(d, k, us, dim=dim, ps=ps) if k > 0 else None; self.n1 = nn.LayerNorm(d); self.nc = nn.LayerNorm(d); self.ca = M.Attn(d, heads)
        self.n2 = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, h, p, u, m, G, rp, rg):
        if self.mp is not None: h = h + self.mp(self.n1(h), p, u, m)
        h = h + self.ca(self.nc(h), G, rp, rg)
        return h + self.mlp(self.n2(h))


class ObjDynamics(nn.Module):
    US, AS = M.Dynamics.US, M.Dynamics.AS
    F3, D0, US3, AS3, PS3, G0 = 21.0, 4.0, 0.02, 0.004, 0.75, 9.81 / 24.0 ** 2    # geom '3d': focal (tokens), depth / velocity / acceleration / distance scales (m, frames), gravity (m / frame^2)
    def __init__(self, d=256, heads=8, nlayer=4, step=2, k=8, hist=False, geom='2d', grav=True):
        super().__init__(); self.d, self.step, self.k, self.hist, self.geom, self.grav = d, step, k, hist, geom, grav; assert geom in ('2d', '3d'), geom; D = 3 if geom == '3d' else 2
        self.fin = nn.Linear(2 * d + 2, d); self.hin = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d)) if hist else None; self.fn = nn.LayerNorm(d)
        self.u0 = nn.Linear(d, D); self.z0 = nn.Linear(d, d - 4); self.inp = nn.Linear(d - 2 if D == 2 else d, d)
        self.layers = nn.ModuleList([ObjLayer(d, heads, k, self.US if D == 2 else self.US3, D, 4.0 if D == 2 else self.PS3) for _ in range(nlayer)]); self.gn = nn.LayerNorm(d); self.on = nn.LayerNorm(d)
        self.acc = nn.Linear(d, D); self.dz = nn.Linear(d, d - 4); self.rope = M.Rope(d // heads)
        for l in (self.acc, self.dz, self.u0): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        self.aux = None
        if D == 3:
            self.zh = nn.Linear(d, 1); self.gh = nn.Linear(d, 3); self.gg = nn.Linear(d, 1)
            for l in (self.zh, self.gh, self.gg): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
            with torch.no_grad(): self.gh.bias[1] = self.G0 / self.AS3; self.gg.bias.fill_(-7.0)       # starts as gravity straight down the image, almost fully cancelled

    def unproj(self, q, dep):
        """q (..., 2) tokens, dep (...) metres -> (..., 3) = (X, Y, d)"""
        return torch.stack([(q[..., 0] - M.GW / 2) * dep / self.F3, (q[..., 1] - M.GH / 2) * dep / self.F3, dep], -1)

    def proj(self, p):
        dep = p[..., 2].clamp(min=0.05); return torch.stack([M.GW / 2 + self.F3 * p[..., 0] / dep, M.GH / 2 + self.F3 * p[..., 1] / dep], -1)

    def frames(self, T): return list(range(self.step, T + 1, self.step))

    def nodes(self, S0, q, m, tok, hist=None):
        """S0 (B, N, d), q (B, Q, 2) COM at the last context frame, m (B, Q) valid bodies, tok (B, N) body index per token (< 0: none) -> (B, Q, d)"""
        B, N, d = S0.shape; Q = q.shape[1]; own = tok >= 0; assert int(tok.max()) < Q, (int(tok.max()), Q)
        idx = tok.clamp(min=0); sums = torch.zeros(B, Q, d, device=S0.device, dtype=S0.dtype).scatter_add_(1, idx[..., None].expand(-1, -1, d), S0 * own[..., None].to(S0.dtype))
        cnt = torch.zeros(B, Q, device=S0.device, dtype=S0.dtype).scatter_add_(1, idx, own.to(S0.dtype))
        rd = M.readout(S0[:, None], q)[:, :, 0]                                                           # (B, Q, d)
        o = self.fin(torch.cat([rd, sums / cnt.clamp(min=1)[..., None], torch.log1p(cnt)[..., None] / 3.0, (cnt > 0).to(S0.dtype)[..., None]], -1))
        if self.hin is not None: assert hist is not None and hist.shape == (B, Q, 4, 2), None if hist is None else hist.shape; o = o + self.hin(hist.flatten(2) / 2.0)
        return self.fn(o) * m[..., None].to(S0.dtype)

    def forward(self, S0, G, grid, q, m, tok, T, hist=None, z0=None):
        """-> D (B, len(frames(T)), Q, 2) displacement of every body since the last context frame (tokens), u0 (B, Q, 2) tokens / frame.
        z0 (B, Q) metres, geom '3d' only: the depth at the last context frame where it is given (> 0), the predicted one elsewhere"""
        B = S0.shape[0]; G = self.gn(G); rg = self.rope(grid[None].expand(B, -1, -1)); o = self.nodes(S0, q, m, tok, hist)
        if self.geom == '3d': return self.forward3(o, G, rg, q, m, T, z0)
        p = q; u0 = self.US * self.u0(o); u = u0; z = self.z0(o); dt = float(self.step); out = []
        for _ in range(T // self.step):
            h = self.inp(torch.cat([u / self.US, z], -1)); rp = self.rope(p)
            for l in self.layers: h = l(h, p, u, m, G, rp, rg)
            h = self.on(h); u = u + self.AS * self.acc(h) * dt; p = p + u * dt; z = z + self.dz(h); out.append(p - q)
        return torch.stack(out, 1), u0

    def forward3(self, o, G, rg, q, m, T, z0):
        d0 = self.D0 * torch.exp(self.zh(o)[..., 0].clamp(-4.0, 4.0))
        if z0 is not None: d0 = torch.where(z0 > 0, z0.to(d0.dtype), d0)
        p = self.unproj(q, d0); u = self.US3 * self.u0(o); z = self.z0(o); dt = float(self.step); out, deps = [], [d0]
        gv = self.AS3 * self.gh(G.mean(1)) if self.grav else None; u0 = self.proj(p + u) - q                                 # (B, 3) per clip; tokens / frame
        for _ in range(T // self.step):
            h = self.inp(torch.cat([u / self.US3, torch.log(p[..., 2:] / self.D0), z], -1)); rp = self.rope(self.proj(p))
            for l in self.layers: h = l(h, p, u, m, G, rp, rg)
            h = self.on(h); a = self.AS3 * self.acc(h)
            if gv is not None: a = a + torch.sigmoid(self.gg(h)) * gv[:, None]
            u = u + a * dt; p = p + u * dt; p = torch.cat([p[..., :2], p[..., 2:].clamp(min=0.05)], -1); z = z + self.dz(h)
            out.append(self.proj(p) - q); deps.append(p[..., 2])
        self.aux = dict(dep=torch.stack(deps, 1), g=gv); return torch.stack(out, 1), u0


class ObjLPD(nn.Module):
    def __init__(self, dims, tc, d=256, heads=8, ln=True, rgb=False, step=2, k=8, hist=False, ext_blocks=2, dyn_layers=4, mix='global', geom='2d', grav=True):
        super().__init__(); self.ext = M.Extractor(dims, tc, d, heads, ext_blocks, ln, rgb, mix); self.dyn = ObjDynamics(d, heads, dyn_layers, step, k, hist, geom, grav)
    def forward(self, xs, q, m, tok, T, hist=None, z0=None):
        grid = M.grid_xy(xs[0].device); S0, G = self.ext(xs, grid); return self.dyn(S0, G, grid, q, m, tok, T, hist, z0)


def body_field(D, tok):
    """D (F, Q, 2) body displacements, tok (N,) body index per token (< 0: none) -> (F, N, 2): every token of a body carries the body's
    displacement, every other token 0 (the field Render reads: tokens of one body move together, the rest does not move at all)"""
    own = tok >= 0; return D[:, tok.clamp(min=0)] * own[None, :, None].to(D.dtype)


def selftest(dev='cpu'):
    """geom '3d' on random tensors: the camera maps invert each other; constant 3D velocity gives the exact perspective path; a 2D run and a 3D
    run both give finite outputs and gradients on the new heads; given depth is used. Prints SELFTEST_OK."""
    torch.manual_seed(0); B, Q, N, d = 2, 7, M.GH * M.GW, 64; dyn = ObjDynamics(d, 4, 2, 2, 3, True, '3d').to(dev)
    q = torch.rand(B, Q, 2, device=dev) * torch.tensor([M.GW, M.GH], device=dev); dep = 1 + 5 * torch.rand(B, Q, device=dev)
    assert (dyn.proj(dyn.unproj(q, dep)) - q).abs().max() < 1e-4
    p = dyn.unproj(q, dep); v = torch.tensor([0.0, 0.0, -0.01], device=dev); x1 = dyn.proj(p + 50 * v) - q; c = torch.tensor([M.GW / 2, M.GH / 2], device=dev)
    assert ((x1 - (q - c) * (dep / (dep - 0.5) - 1)[..., None]).abs().max() < 1e-3), 'approach along the axis must scale the image about the centre'
    S0 = torch.randn(B, N, d, device=dev); G = torch.randn(B, N, d, device=dev); grid = M.grid_xy(dev); m = torch.ones(B, Q, dtype=torch.bool, device=dev); m[0, -1] = False
    tok = torch.randint(-1, Q, (B, N), device=dev); hist = torch.randn(B, Q, 4, 2, device=dev) * 0.1
    D, u0 = dyn(S0, G, grid, q, m, tok, 8, hist); assert D.shape == (B, 4, Q, 2) and torch.isfinite(D).all() and dyn.aux['dep'].shape == (B, 5, Q)
    assert (dyn.aux['dep'][:, 0] - dyn.D0).abs().max() < 1e-5, 'depth head starts at D0'
    (D.pow(2).mean() + dyn.aux['dep'].log().pow(2).mean()).backward()
    for n_ in ('zh', 'gh', 'gg', 'acc', 'u0'): assert getattr(dyn, n_).weight.grad is not None and float(getattr(dyn, n_).weight.grad.abs().sum()) > 0, n_
    z0 = dep.clone(); z0[1] = 0; D2, _ = dyn(S0, G, grid, q, m, tok, 8, hist, z0); assert (dyn.aux['dep'][0, 0] - dep[0]).abs().max() < 1e-6 and (dyn.aux['dep'][1, 0] - dyn.D0).abs().max() < 1e-5
    d2 = ObjDynamics(d, 4, 2, 2, 3, True, '2d').to(dev); D3, _ = d2(S0, G, grid, q, m, tok, 8, hist); assert float(D3.abs().max()) == 0.0, 'the 2D model starts at rest'
    print('SELFTEST_OK model_obj geom 3d (fall at start over 8 frames: %.4f token at depth %.1f m)' % (float(D[..., 1].abs().max()), dyn.D0))


if __name__ == '__main__':
    selftest('cuda' if torch.cuda.is_available() else 'cpu')
