"""model.py -- LPD experiment E0: Extract (context features -> S0, G) and Evolve (S0 -> future motion), three variants with the SAME blocks.

Common interface. Every variant returns, for the frames it predicts, the displacement field D[t, i] (tokens) of the material that sat in token
i at the last context frame: a Lagrangian field on the 12 x 21 grid of that frame. A body's predicted track = D sampled bilinearly at the body's
position in the last context frame (readout()). So the three variants share supervision, readout and metrics.

  v1  direct planner     K = T / 4 time tokens per spatial token (S0 + time embedding), one pass of the blocks over all K x N tokens, a head
                         gives the 4 frames of every time token. No recurrence, no shared transition.
  v2  recurrent latent   S_{t+1} = S_t + F(S_t, G), the same F at every step; D[t] = head(S_t). No explicit kinematics.
  v3  structured         state token = (p 2, u 2, z d-4); F gives an acceleration and dz; u += a dt, p += u dt, z += dz; D[t] = p_t - p_0.
                         Attention uses rotary encodings of the CURRENT positions p_t (relative-position aware, translation invariant), and
                         the token content holds no absolute position: scene layout comes only through cross-attention to G.
All attention is rotary in 2D token coordinates; v1 / v2 use the fixed grid. G = static scene memory (time-mean of the extractor's tokens)."""
import math
import torch, torch.nn as nn, torch.nn.functional as F

GH, GW = 12, 21


def grid_xy(device):
    y, x = torch.meshgrid(torch.arange(GH, device=device) + 0.5, torch.arange(GW, device=device) + 0.5, indexing='ij')
    return torch.stack([x, y], -1).reshape(-1, 2).float()          # (N, 2) token centres, (x, y)


class Rope(nn.Module):
    """continuous 2D rotary encoding: head dim Dh = 4 K, K wavelengths from 1.5 to 48 tokens for x and for y"""
    def __init__(self, head_dim):
        super().__init__(); assert head_dim % 4 == 0; K = head_dim // 4
        self.register_buffer('w', 2 * math.pi / torch.logspace(math.log10(1.5), math.log10(48.0), K), persistent=False)
    def forward(self, pos):                                            # (B, N, 2) -> cos, sin (B, 1, N, 2 K)
        a = torch.cat([pos[..., 0:1] * self.w, pos[..., 1:2] * self.w], -1)[:, None]
        return a.cos(), a.sin()


def rot(x, cs):
    c, s = cs; x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h = h; self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
    def forward(self, x, m, rx, rm):
        B, N, _ = x.shape; M = m.shape[1]
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2); k = self.k(m).view(B, M, self.h, -1).transpose(1, 2); v = self.v(m).view(B, M, self.h, -1).transpose(1, 2)
        o = F.scaled_dot_product_attention(rot(q, rx), rot(k, rm), v)
        return self.o(o.transpose(1, 2).reshape(B, N, -1))


class Block(nn.Module):
    def __init__(self, d, h, cross):
        super().__init__(); self.n1 = nn.LayerNorm(d); self.sa = Attn(d, h); self.cross = cross
        if cross: self.nc = nn.LayerNorm(d); self.ca = Attn(d, h)
        self.n2 = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, rx, mem=None, rm=None):
        y = self.n1(x); x = x + self.sa(y, y, rx, rx)
        if self.cross: x = x + self.ca(self.nc(x), mem, rx, rm)
        return x + self.mlp(self.n2(x))


class RGBStem(nn.Module):
    """(B, T, 192, 336, 3) uint8 -> (B, T, N, d): two stride-4 convolutions (a 16 px patch of the half-resolution frame = one 32 px token)"""
    def __init__(self, d):
        super().__init__(); self.c1 = nn.Conv2d(3, 96, 4, 4); self.c2 = nn.Conv2d(96, d, 4, 4)
    def forward(self, x):
        B, T = x.shape[:2]; x = (x.flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0 - 0.45) / 0.225
        x = self.c2(F.gelu(self.c1(x))); assert x.shape[-2:] == (GH, GW), x.shape
        return x.flatten(2).transpose(1, 2).reshape(B, T, GH * GW, -1)


class Extractor(nn.Module):
    """E_phi: a list of feature streams (B, Tc, N, C_l) (several layers of one source) -> S0 (B, N, d), G (B, N, d).
    H = sum_l softmax(alpha)_l P_l(h_l); 2 blocks of attention over all Tc x N tokens (temporal aggregation); S0 = the last frame's tokens.
    mix = 'token' (2026-12-06): the layer weights are chosen per token and per context frame, w = softmax_l(alpha + gate(cat_l P_l(h_l)));
    the gate starts at zero, so the model starts as the global mix. last_w keeps the weights of the last forward (B, Tc, N, L) for the statistics."""
    def __init__(self, dims, tc, d=256, heads=8, nblk=2, ln=True, rgb=False, mix='global'):
        super().__init__(); self.rgb = RGBStem(dims[0]) if rgb else None; assert mix in ('global', 'token'), mix; self.mix = mix; self.last_w = None
        if mix == 'token': self.gate = nn.Linear(len(dims) * d, len(dims)); nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(c) if ln else nn.Identity(), nn.Linear(c, d)) for c in dims])
        self.alpha = nn.Parameter(torch.zeros(len(dims))); self.temb = nn.Parameter(torch.randn(tc, 1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, False) for _ in range(nblk)]); self.norm = nn.LayerNorm(d); self.g = nn.Linear(d, d)
        self.rope = Rope(d // heads)
    def forward(self, xs, grid):
        if self.rgb is not None: xs = [self.rgb(xs[0])]
        ps = [self.proj[l](x.float()) for l, x in enumerate(xs)]
        if self.mix == 'token':
            w = (self.alpha + self.gate(torch.cat(ps, -1))).softmax(-1); self.last_w = w.detach(); h = sum(w[..., l:l + 1] * p for l, p in enumerate(ps)) + self.temb
        else: w = self.alpha.softmax(0); h = sum(w[l] * p for l, p in enumerate(ps)) + self.temb
        B, T, N, d = h.shape; r = self.rope(grid.repeat(T, 1)[None].expand(B, -1, -1)); h = h.reshape(B, T * N, d)
        for b in self.blocks: h = b(h, r)
        h = self.norm(h).view(B, T, N, d)
        return h[:, -1], self.g(h.mean(1))


class Dynamics(nn.Module):
    US, AS = 0.1, 0.02          # velocity (tokens / frame) and acceleration (tokens / frame^2) scales of v3
    def __init__(self, variant, d=256, heads=8, nblk=4, step=1, stride=4):
        super().__init__(); assert variant in ('v1', 'v2', 'v3'); self.variant, self.d, self.step, self.stride = variant, d, step, stride
        self.blocks = nn.ModuleList([Block(d, heads, True) for _ in range(nblk)]); self.gn = nn.LayerNorm(d); self.on = nn.LayerNorm(d)
        self.rope = Rope(d // heads)
        if variant == 'v3':
            self.u0 = nn.Linear(d, 2); self.z0 = nn.Linear(d, d - 4); self.inp = nn.Linear(d - 2, d)
            self.acc = nn.Linear(d, 2); self.dz = nn.Linear(d, d - 4)
            for m in (self.acc, self.dz, self.u0): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        elif variant == 'v2':
            self.ds = nn.Linear(d, d); nn.init.zeros_(self.ds.weight); nn.init.zeros_(self.ds.bias); self.hn = nn.LayerNorm(d); self.head = nn.Linear(d, 2)
        else:
            self.tm = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)); self.head = nn.Linear(d, 2 * stride)

    def frames(self, T):
        """the future frames (1-based) this variant predicts for a horizon of T frames"""
        if self.variant == 'v1': return list(range(1, T + 1))
        return list(range(self.step, T + 1, self.step))

    def forward(self, S0, G, grid, T, ret_z=False):
        """-> D (B, len(frames(T)), N, 2) displacement since the last context frame (tokens, (x, y)); u0 (B, N, 2) tokens / frame or None.
        ret_z: also Z (B, len(frames(T)), N, d), the latent content of every state token at every predicted frame (what Render reads):
        v1 the time token's features (shared by its 4 frames), v2 the normalised state S_t, v3 the block output the update of step t is made from."""
        B, N, d = S0.shape; G = self.gn(G); g = grid[None].expand(B, -1, -1); rg = self.rope(g)
        if self.variant == 'v1':
            K = (T + self.stride - 1) // self.stride; k = torch.arange(1, K + 1, device=S0.device).float()[:, None]
            f = torch.exp(-math.log(1000.0) * torch.arange(d // 2, device=S0.device).float() / (d // 2))[None]
            te = self.tm(torch.cat([(k * f).sin(), (k * f).cos()], -1))                                         # (K, d)
            h = (S0[:, None] + te[None, :, None]).reshape(B, K * N, d); r = self.rope(grid.repeat(K, 1)[None].expand(B, -1, -1))
            for b in self.blocks: h = b(h, r, G, rg)
            h = self.on(h); D = self.head(h).view(B, K, N, self.stride, 2).permute(0, 1, 3, 2, 4).reshape(B, K * self.stride, N, 2)
            if ret_z: return D[:, :T], None, h.view(B, K, N, d).repeat_interleave(self.stride, 1)[:, :T]
            return D[:, :T], None
        out = []; zs = []; n = T // self.step
        if self.variant == 'v2':
            S = S0
            for _ in range(n):
                h = S
                for b in self.blocks: h = b(h, rg, G, rg)
                S = S + self.ds(self.on(h)); hs = self.hn(S); out.append(self.head(hs)); zs.append(hs)
            return (torch.stack(out, 1), None, torch.stack(zs, 1)) if ret_z else (torch.stack(out, 1), None)
        p = g; u0 = self.US * self.u0(S0); u = u0; z = self.z0(S0); dt = float(self.step)
        for _ in range(n):
            h = self.inp(torch.cat([u / self.US, z], -1)); rx = self.rope(p)
            for b in self.blocks: h = b(h, rx, G, rg)
            h = self.on(h); u = u + self.AS * self.acc(h) * dt; p = p + u * dt; z = z + self.dz(h); out.append(p - g); zs.append(h)
        return (torch.stack(out, 1), u0, torch.stack(zs, 1)) if ret_z else (torch.stack(out, 1), u0)


class LPD(nn.Module):
    def __init__(self, dims, tc, variant, d=256, heads=8, ln=True, rgb=False, step=1, ext_blocks=2, dyn_blocks=4, mix='global'):
        super().__init__(); self.ext = Extractor(dims, tc, d, heads, ext_blocks, ln, rgb, mix); self.dyn = Dynamics(variant, d, heads, dyn_blocks, step)
    def forward(self, xs, T):
        grid = grid_xy(xs[0].device); S0, G = self.ext(xs, grid); return self.dyn(S0, G, grid, T)


def readout(field, q):
    """field (B, T, N, C) on the token grid, q (B, Q, 2) token coordinates (x, y) -> (B, Q, T, C), bilinear, border-clamped"""
    B, T, N, C = field.shape; f = field.permute(0, 1, 3, 2).reshape(B, T * C, GH, GW)
    gq = torch.stack([2 * q[..., 0] / GW - 1, 2 * q[..., 1] / GH - 1], -1)[:, :, None]                      # (B, Q, 1, 2)
    o = F.grid_sample(f, gq, mode='bilinear', padding_mode='border', align_corners=False)                    # (B, T C, Q, 1)
    return o.view(B, T, C, -1).permute(0, 3, 1, 2)
