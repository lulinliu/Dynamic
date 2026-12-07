#!/usr/bin/env python3
"""gen_dyn.py -- LPD experiment G1 (milestone M5): GENERATIVE Evolve. The state trajectory is SAMPLED by flow matching with its own noise
variable s (independent of the video's diffusion time), instead of regressed (train_dyn.py). One GPU, no video model: cached features as in E0.

Variable. X (K, 252, 2): the dense Lagrangian displacement field (the material that sat in token i at the last context frame) at K = 23 knots,
future frames KNOTS = 4, 8, .., 92, in units of XS = 4 tokens (X = D / 4). Other frames = linear interpolation, knot 0 = zero at frame 0:
interp(X, frames) (same units as X), to_D(X, frames) = XS * interp (tokens). Frame 90 (the end of the clip) lies between knots 88 and 92.
Clean target x0 (build_targets, from gt.npz; nothing is clipped):
  token owned by body b   the body's exact COM displacement (translation only, as render.py's gtd arm). Owner = tok (gt_tracks.py); with
                          --splat 1 (default) a token that tok leaves static / unknown is also owned by a body if it is one of the 4 tokens
                          the bilinear readout at that body's COM uses (weight > 0.02; moving bodies first, then the largest weight). Reason:
                          every metric is M.readout at the COM, and a body about one token wide has static neighbours there; without the
                          splat the clean field itself reads out too short (printed at start: 'target readout gap'), and the field the
                          sampler is trained on would differ from the field the readout loss asks for.
  static token (tok -1)   0;    unknown token (tok -2, not owned) 0, no loss
  a body after it left    its last valid displacement is held, no loss
  knot 92                 2 d(90) - d(88): the value that makes the interpolated frame 90 exact; supervised where frames 88 and 90 are valid
                          (the plan said 'masked'; an unsupervised knot would make frame 90, which Render reads, arbitrary).
Noise: x_s = (1 - s) x0 + s eps, s = 1 pure noise. The network gives an estimate of x0 (x-prediction, EDM-style preconditioning: the output is
c_skip(s) x_s + c_out(s) F, exactly x_s at s = 0 and sd F at s = 1). Loss = MSE (the sampler needs the conditional MEAN; no Huber), every term
a mean per clip, then over clips (TD.cmean): readout at the exact body COMs (moving 'mov', static 'sta'), knot-to-knot difference of that
readout ('vel'), dense static tokens ('dsta'), dense body tokens ('dbody'). s ~ U(0.02, 1), and s = 1 exactly for a fraction --p1.
Sampler (deterministic): x_{s'} = x0_hat + (s' / s) (x_s - x0_hat), s from 1 to 0 in n steps. n = 1 is the network's answer from pure noise =
the regression estimate of the same network ('one' in the results).

Two forms (--form), same blocks (model.Block), conditioning S0, G = model.Extractor trained jointly from scratch:
  traj  one denoiser over all K x 252 tokens: token = Linear(x_s) + S0 + knot embedding + s embedding (+ extra), 2D rotary on the grid,
        cross-attention to G, 6 blocks. Variable = X itself (data scale SD_TRAJ).
  rec   recurrent in physical time: S_k = S_{k-1} + F(S_{k-1}, emb(D_{k-1}, V_{k-1}), G) once per knot (4 blocks, the same F at every knot;
        attention at the CURRENT positions grid + D_{k-1}, --rec-pos), then a small denoising head (2 attention blocks over the 252 tokens,
        conditioned on S_k and s) samples the increment D_k - D_{k-1} (tokens per knot, data scale SD_INC; one s per knot). Trained with
        teacher forcing on the true D_{k-1} (+ --tf-noise from knot 2 on), evaluated by rolling out on its own samples.

Evaluation (EMA weights; --ks samples per clip, noise fixed by (seed, clip, sample), so paired across runs and forms). Frames 4..88 = knots
1..22, body classes and metric names of train_dyn.score:
  sample  mean over the samples of the per-sample metrics (what one draw is worth)
  best    the sample with the lowest clip-mean ADE of the dynamic bodies (frames 4..68), chosen per clip WITH the ground truth (joint best of K)
  mean    the average of the K samples (collapse check: if the samples differ, its speed ratio drops)
  one     n = 1 (regression estimate);  cv / zero  the parameter-free references
  extra   per class: minade68_body (per body, the best sample for that body: marginal) next to ade68_body (per body, mean over samples),
          disp20 / disp68 (mean pairwise distance between the samples of a body), sd68, cov2_68 (truth within 2 radial sd of the sample mean),
          z68_med
  n<k>    the same summary with k sampler steps (--alt-n).
Checkpoint = EMA weights at the best val 'sample' ade68_c of the dynamic bodies (--val-ks samples).
Output: <out>/<name>/{result.json, log.jsonl, ckpt.pt}.

API for the in-loop work (M7): GenDyn (.ext / .cond, .denoise for traj (ret_h: final hidden tokens), .sample), ddim_step, s_grid, interp, to_D,
KNOTS, K, XS, load(path, dev)."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, train_dyn as TD

DW = TD.DW; GH, GW = M.GH, M.GW; N = GH * GW
KNOTS = list(range(4, 93, 4)); K = len(KNOTS); XS = 4.0; TMAX = TD.NFR - 1 - TD.REF
SD_TRAJ, SD_INC = 0.5, 0.3          # data scales of the preconditioning: X (4 tokens) and increments (tokens per knot)
EVF, TTR = TD.EVF, TD.TTR
assert K == 23 and TMAX == 90 and KNOTS[-2] == 88 and KNOTS[-1] == 92 and EVF == KNOTS[:-1]


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ------------------------------------------------------------------ trajectory variable
def interp(X, frames):
    """X (..., K, N, C) at KNOTS (knot 0 = zero at frame 0) -> (..., len(frames), N, C) at the future frames `frames` (0 .. 92, 1-based after the
    last context frame), linear between knots, in the units of X"""
    assert X.shape[-3] == K, X.shape
    f = torch.as_tensor(frames, device=X.device, dtype=torch.float32); assert f.dim() == 1 and float(f.min()) >= 0 and float(f.max()) <= KNOTS[-1], frames
    X0 = torch.cat([torch.zeros_like(X[..., :1, :, :]), X], -3); u = f / 4.0; lo = u.floor().long().clamp(max=K - 1); w = (u - lo.float())[:, None, None]
    return X0.index_select(-3, lo) * (1 - w) + X0.index_select(-3, lo + 1) * w


def to_D(X, frames):
    """knots X (D / XS) -> displacement D in tokens at `frames`"""
    return XS * interp(X, frames)


def build_targets(g, splat=True):
    """-> dict: x0 (n, K, N, 2) clean field in X units, mb (n, K, N) dense body mask, ms (n, N) static mask, dk (n, Q, K, 2) body displacement at the
    knots in X units, vk (n, Q, K) its validity, owner (n, N) body index or -1"""
    d, val, q, qm, cls, tok = g['d'], g['val'], g['q'], g['qm'], g['cls'], g['tok']; n, Q, NT, _ = d.shape; dev = d.device
    assert NT == TMAX and tok.shape == (n, N) and int(tok.max()) < Q and int(tok.min()) >= -2, (d.shape, tok.shape)
    nv = val.sum(-1); assert bool((val == (torch.arange(NT, device=dev) < nv[..., None])).all()), 'val must be a prefix mask (valid until the body leaves)'
    last = torch.gather(d, 2, (nv - 1).clamp(min=0)[..., None, None].expand(-1, -1, 1, 2))[:, :, 0] * (nv > 0)[..., None]
    df = torch.where(val[..., None], d, last[:, :, None])                                              # held after the body left
    kf = torch.tensor([f - 1 for f in KNOTS[:-1]], device=dev)
    dk = torch.cat([df[:, :, kf], (2 * df[:, :, 89] - df[:, :, 87])[:, :, None]], 2); vk = torch.cat([val[:, :, kf], (val[:, :, 89] & val[:, :, 87])[:, :, None]], 2)
    owner = tok.clone()
    if splat:
        fx = (q[..., 0] - 0.5).clamp(0, GW - 1 - 1e-4); fy = (q[..., 1] - 0.5).clamp(0, GH - 1 - 1e-4); x0i, y0i = fx.floor().long(), fy.floor().long()
        idx, ws = [], []
        for dx in (0, 1):
            for dy in (0, 1):
                ws.append((1 - (fx - x0i - dx).abs()).clamp(0, 1) * (1 - (fy - y0i - dy).abs()).clamp(0, 1))
                idx.append((y0i + dy).clamp(max=GH - 1) * GW + (x0i + dx).clamp(max=GW - 1))
        idx = torch.stack(idx, -1).flatten(1); w = torch.stack(ws, -1).double(); bid = torch.arange(Q, device=dev)[None, :, None].expand(n, Q, 4)
        sc = torch.where(qm[..., None] & (w > 0.02), w + 2.0 * (cls > 0)[..., None] + 1e-9 * bid, -torch.ones_like(w)).flatten(1)   # 1e-9 bid: unique winner
        best = torch.full((n, N), -1.0, dtype=torch.float64, device=dev).scatter_reduce(1, idx, sc, 'amax', include_self=True)
        hit = (sc == best.gather(1, idx)) & (sc > 0)
        own = torch.full((n, N + 1), -1, dtype=torch.long, device=dev); own.scatter_(1, torch.where(hit, idx, torch.full_like(idx, N)), bid.flatten(1))
        owner = torch.where(tok >= 0, tok, own[:, :N])
    ob = owner.clamp(min=0); has = owner >= 0
    x0 = torch.gather(dk, 1, ob[:, :, None, None].expand(-1, -1, K, 2)).transpose(1, 2) * has[:, None, :, None] / XS
    mb = torch.gather(vk, 1, ob[:, :, None].expand(-1, -1, K)).transpose(1, 2) & has[:, None]
    return dict(x0=x0.contiguous(), mb=mb.contiguous(), ms=(tok == -1) & ~has, dk=dk / XS, vk=vk, owner=owner)


_OWN = {}


def gt_field(g, ci):
    """the ground-truth dense displacement field of clip ci for Render's reference arms: (90, N, 2) tokens at future frames 1..90, and the
    'unknown' flag (N,). Ownership = build_targets(splat=True) (a body about one token wide owns the tokens its COM readout uses; with tok
    alone the field reads out at about half the true displacement at the body COMs); a body that left the frame keeps its last valid
    displacement (TD.held_d). Translation only."""
    if id(g) not in _OWN: T = build_targets(g, True); _OWN[id(g)] = (T['owner'], T['ms'])
    own, ms = _OWN[id(g)]; own, ms = own[int(ci)], ms[int(ci)]
    Dd = TD.held_d(g, int(ci))[own.clamp(min=0)].transpose(0, 1) * (own >= 0)[None, :, None].float(); assert Dd.shape == (TMAX, N, 2), Dd.shape
    return Dd, ((own < 0) & ~ms).float()


def target_qa(T, g):
    """how well the clean field reads out at the body COMs (tokens): mean |readout(x0) - d| over valid knots of dynamic bodies, and the readout / truth
    length ratio at knot 68 (median)"""
    dyn = (g['cls'] > 0); m = (T['vk'] & dyn[..., None]).float(); o = []
    for i in range(0, len(T['x0']), 64):
        o.append(M.readout(T['x0'][i:i + 64], g['q'][i:i + 64]))
    pr = torch.cat(o); e = (pr - T['dk']).norm(dim=-1) * XS; a = KNOTS.index(68); s = (m[:, :, a] > 0) & (T['dk'][:, :, a].norm(dim=-1) * XS > 0.25)
    return dict(gap=float(TD.mmean(e, m)), gap_c=float(TD.cmean(e, m)), ratio68=float((pr[:, :, a][s].norm(dim=-1) / T['dk'][:, :, a][s].norm(dim=-1)).median()) if bool(s.any()) else float('nan'),
                frac_body=float((T['owner'] >= 0).float().mean()), frac_static=float(T['ms'].float().mean()), frac_unknown=float(((T['owner'] < 0) & ~T['ms']).float().mean()))


# ------------------------------------------------------------------ noise parametrisation
def semb(v, d, scale=1000.0):
    """sinusoidal embedding of v (...,) -> (..., d)"""
    f = torch.exp(-math.log(1000.0) * torch.arange(d // 2, device=v.device).float() / (d // 2)); a = v[..., None].float() * scale * f
    return torch.cat([a.sin(), a.cos()], -1)


def c_in(s, sd): return (s * s + sd * sd * (1 - s) ** 2).rsqrt()


def precond(xs, Fo, s, sd):
    """x0 estimate from the raw network output Fo: exactly xs at s = 0 and sd * Fo at s = 1 (s broadcastable to xs)"""
    den = s * s + sd * sd * (1 - s) ** 2
    return (sd * sd * (1 - s) / den) * xs + (s * sd * den.rsqrt()) * Fo


def ddim_step(xs, x0h, s, s2):
    """deterministic step of the sampler from noise level s to s2 < s, given the x0 estimate at s"""
    return x0h + (s2 / s) * (xs - x0h)


def s_grid(n, dev, shift=1.0):
    u = torch.linspace(1.0, 0.0, n + 1, device=dev); return shift * u / (1 + (shift - 1) * u)


# ------------------------------------------------------------------ model
class GenDyn(nn.Module):
    def __init__(self, dims, tc, form, d=256, heads=8, ln=True, rgb=False, blocks=0, rec_pos='cur', tf_noise=0.02):
        super().__init__(); assert form in ('traj', 'rec') and rec_pos in ('cur', 'grid'); self.form, self.d, self.rec_pos, self.tf_noise = form, d, rec_pos, tf_noise
        self.ext = M.Extractor(dims, tc, d, heads, 2, ln, rgb); self.rope = M.Rope(d // heads); self.gn = nn.LayerNorm(d)
        self.sm = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)); self.xin = nn.Linear(2, d); nb = blocks or (6 if form == 'traj' else 4)
        self.blocks = nn.ModuleList([M.Block(d, heads, True) for _ in range(nb)]); self.on = nn.LayerNorm(d); self.head = nn.Linear(d, 2)
        if form == 'traj':
            self.tm = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        else:
            self.kin = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d)); self.ds = nn.Linear(d, d); nn.init.zeros_(self.ds.weight); nn.init.zeros_(self.ds.bias)
            self.hn = nn.LayerNorm(d); self.hc = nn.Linear(d, d); self.hblocks = nn.ModuleList([M.Block(d, heads, False) for _ in range(2)]); self.hon = nn.LayerNorm(d)

    def cond(self, feats, grid):
        """feature streams (as model.Extractor) -> S0 (B, N, d), G (B, N, d)"""
        return self.ext(feats, grid)

    # ---- traj
    def denoise(self, xs, s, S0, G, grid, extra=None, ret_h=False):
        """traj. xs (B, K, N, 2) noisy trajectory (X units) at noise level s (B,) -> estimate of x0 (B, K, N, 2).
        extra: optional additive per-token conditioning (B, K, N, d) (e.g. features of the noisy video in the in-loop variant); None = not used.
        ret_h: also the denoiser's final hidden tokens (B, K, N, d) (after the last block's norm, before the head)"""
        assert self.form == 'traj'; B = xs.shape[0]; assert xs.shape[1:] == (K, N, 2) and s.shape == (B,), (xs.shape, s.shape)
        sb = s.view(B, 1, 1, 1); te = self.tm(semb(torch.arange(1, K + 1, device=xs.device), self.d, 1.0))
        h = self.xin(xs * c_in(sb, SD_TRAJ)) + S0[:, None] + te[None, :, None] + self.sm(semb(s, self.d))[:, None, None]
        if extra is not None: assert extra.shape == h.shape, (extra.shape, h.shape); h = h + extra
        h = h.reshape(B, K * N, self.d); r = self.rope(grid.repeat(K, 1)[None].expand(B, -1, -1)); Gn = self.gn(G); rg = self.rope(grid[None].expand(B, -1, -1))
        for b in self.blocks: h = b(h, r, Gn, rg)
        h = self.on(h); xh = precond(xs, self.head(h).view(B, K, N, 2), sb, SD_TRAJ)
        return (xh, h.view(B, K, N, self.d)) if ret_h else xh

    # ---- rec
    def _trans(self, S, Dp, Vp, Gn, rg, grid):
        """one physical step: S_{k-1} (B, N, d), D_{k-1} (B, N, 2) in X units, V_{k-1} (B, N, 2) tokens / knot -> S_k and the rotary of the positions"""
        B = S.shape[0]; rx = self.rope(grid[None] + Dp * XS) if self.rec_pos == 'cur' else self.rope(grid[None].expand(B, -1, -1))
        h = S + self.kin(torch.cat([Dp, Vp], -1))
        for b in self.blocks: h = b(h, rx, Gn, rg)
        return S + self.ds(self.on(h)), rx

    def _head(self, xs, s, C, rx):
        """xs (B', N, 2) noisy increment (tokens / knot) at noise level s (B',), C (B', N, d) = hn(S_k) -> estimate of the clean increment"""
        sb = s.view(-1, 1, 1); h = self.xin(xs * c_in(sb, SD_INC)) + self.hc(C) + self.sm(semb(s, self.d))[:, None]
        for b in self.hblocks: h = b(h, rx)
        return precond(xs, self.head(self.hon(h)), sb, SD_INC)

    def rec_train(self, x0, s, eps, S0, G, grid, gen=None):
        """rec, teacher forcing. x0 (B, K, N, 2) clean (X units), s (B, K), eps (B, K, N, 2) -> estimate of the increments (B, K, N, 2) in tokens / knot
        and the clean increments. The transition sees the true D_{k-1}, V_{k-1} (+ tf_noise from knot 2 on; knot 1 starts from exact zeros)."""
        assert self.form == 'rec'; B = x0.shape[0]; Gn = self.gn(G); rg = self.rope(grid[None].expand(B, -1, -1)); z = torch.zeros_like(x0[:, :1])
        Xp = torch.cat([z, x0[:, :-1]], 1); Vp = (Xp - torch.cat([z, Xp[:, :-1]], 1)) * XS; inc = (x0 - Xp) * XS
        if self.tf_noise > 0:
            nz = torch.randn(x0.shape[:1] + (2,) + x0.shape[1:], device=x0.device, generator=gen) * self.tf_noise; nz[:, :, 0] = 0
            Xp = Xp + nz[:, 0]; Vp = Vp + nz[:, 1] * XS
        S = S0; Cs, rc, rs = [], [], []
        for k in range(K):
            S, rx = self._trans(S, Xp[:, k], Vp[:, k], Gn, rg, grid); Cs.append(self.hn(S)); rc.append(rx[0]); rs.append(rx[1])
        sb = s[..., None, None]; xs = (1 - sb) * inc + sb * eps
        out = self._head(xs.flatten(0, 1), s.flatten(), torch.stack(Cs, 1).flatten(0, 1), (torch.stack(rc, 1).flatten(0, 1), torch.stack(rs, 1).flatten(0, 1)))
        return out.view(B, K, N, 2), inc

    # ---- sampling
    @torch.no_grad()
    def sample(self, S0, G, grid, n=16, gen=None, x_init=None, extra=None, shift=1.0, ret_h=False):
        """-> X (B, K, N, 2) in X units (D = XS * X at the knots; to_D for other frames). x_init: the starting noise (B, K, N, 2) (default: drawn
        from gen); traj: noise of the trajectory, rec: noise of the increment of every knot. n = 1 = the estimate from pure noise.
        ret_h: -> (X, H), H (B, K, N, d) = traj: the denoiser's final hidden tokens of the LAST sampler step; rec: the normalised states hn(S_k)."""
        B = S0.shape[0]; dev = S0.device; sg = s_grid(n, dev, shift)
        if x_init is None: x_init = torch.randn(B, K, N, 2, device=dev, generator=gen)
        assert x_init.shape == (B, K, N, 2), x_init.shape
        if self.form == 'traj':
            x = x_init
            for i in range(n): xh, h = self.denoise(x, sg[i].expand(B), S0, G, grid, extra, ret_h=True); x = ddim_step(x, xh, sg[i], sg[i + 1])
            return (x, h) if ret_h else x
        assert extra is None; Gn = self.gn(G); rg = self.rope(grid[None].expand(B, -1, -1)); S = S0; D = torch.zeros(B, N, 2, device=dev); V = torch.zeros_like(D); out = []; hs = []
        for k in range(K):
            S, rx = self._trans(S, D, V, Gn, rg, grid); C = self.hn(S); x = x_init[:, k]; hs.append(C)
            for i in range(n): x = ddim_step(x, self._head(x, sg[i].expand(B), C, rx), sg[i], sg[i + 1])
            V = x; D = D + x / XS; out.append(D)
        return (torch.stack(out, 1), torch.stack(hs, 1)) if ret_h else torch.stack(out, 1)


def load(path, dev):
    """checkpoint of this script -> GenDyn in eval mode (EMA weights of the best val step); .args = the run's arguments, .feat_stats = per stream
    (mu, sd) of the feature standardisation (None for sources that are not standardised)"""
    ck = torch.load(path, map_location='cpu', weights_only=True); a = ck['args']
    net = GenDyn(ck['dims'], ck['tc'], a['form'], a['dim'], 8, ck['ln'], ck['rgb'], a['blocks'], a['rec_pos'], a['tf_noise']).to(dev)
    net.load_state_dict(ck['state']); net.eval(); net.args = a; net.feat_stats = ck.get('feat_stats'); return net


# ------------------------------------------------------------------ losses (MSE, per-clip means)
def sq(e): return e.square().sum(-1)


def loss_traj(xh, T, g, idx, w):
    """xh (B, K, N, 2): estimate of x0 in X units"""
    q, cls = g['q'][idx], g['cls'][idx]; x0, mb, ms, dk, vk = T['x0'][idx], T['mb'][idx], T['ms'][idx], T['dk'][idx], T['vk'][idx]
    pr = M.readout(xh, q); e = sq(pr - dk); mv = (vk & (cls > 0)[..., None]).float(); st = (vk & (cls == 0)[..., None]).float()
    L = dict(mov=TD.cmean(e, mv), sta=TD.cmean(e, st))
    L['vel'] = TD.cmean(sq(((pr[:, :, 1:] - pr[:, :, :-1]) - (dk[:, :, 1:] - dk[:, :, :-1])) * XS), mv[:, :, 1:] * mv[:, :, :-1])
    L['dsta'] = TD.cmean(sq(xh), ms[:, None].float().expand(-1, K, -1)); L['dbody'] = TD.cmean(sq(xh - x0), mb.float())
    return sum(w.get(k, 0.0) * v for k, v in L.items()), {k: float(v.detach()) for k, v in L.items()}


def loss_rec(ih, inc, T, g, idx, w):
    """ih (B, K, N, 2): estimate of the increments (tokens / knot); inc: the clean increments of the dense field"""
    q, cls = g['q'][idx], g['cls'][idx]; mb, ms, dk, vk = T['mb'][idx], T['ms'][idx], T['dk'][idx], T['vk'][idx]
    dki = (dk - torch.cat([torch.zeros_like(dk[:, :, :1]), dk[:, :, :-1]], 2)) * XS; vki = vk & torch.cat([torch.ones_like(vk[:, :, :1]), vk[:, :, :-1]], 2)
    mbi = mb & torch.cat([torch.ones_like(mb[:, :1]), mb[:, :-1]], 1)
    e = sq(M.readout(ih, q) - dki); mv = (vki & (cls > 0)[..., None]).float(); st = (vki & (cls == 0)[..., None]).float()
    L = dict(mov=TD.cmean(e, mv), sta=TD.cmean(e, st), dsta=TD.cmean(sq(ih), ms[:, None].float().expand(-1, K, -1)), dbody=TD.cmean(sq(ih - inc), mbi.float()))
    return sum(w.get(k, 0.0) * v for k, v in L.items()), {k: float(v.detach()) for k, v in L.items()}


# ------------------------------------------------------------------ evaluation
def noise_for(clips, j, seed, dev):
    """starting noise (len(clips), K, N, 2) fixed by (seed, clip index, sample index): the same in every run and form"""
    o = []
    for ci in clips:
        gen = torch.Generator().manual_seed(1000003 * int(seed) + 7919 * int(ci) + 104729 * int(j) + 11); o.append(torch.randn(K, N, 2, generator=gen))
    return torch.stack(o).to(dev)


@torch.no_grad()
def collect(net, feats, g, idx, ks, n, seed, shift=1.0, bs=16):
    """-> preds (ks, len(idx), Q, len(EVF), 2): body tracks (tokens) of ks samples with n sampler steps; one (len(idx), Q, len(EVF), 2): n = 1"""
    dev = g['q'].device; grid = M.grid_xy(dev); idx_t = torch.as_tensor(idx, device=dev); P, O = [], []
    for i in range(0, len(idx_t), bs):
        j = idx_t[i:i + bs]; S0, G = net.cond([x[j] for x in feats], grid); q = g['q'][j]; cl = j.tolist()
        P.append(torch.stack([M.readout(to_D(net.sample(S0, G, grid, n, x_init=noise_for(cl, k, seed, dev), shift=shift), EVF), q) for k in range(ks)]))
        O.append(M.readout(to_D(net.sample(S0, G, grid, 1, x_init=noise_for(cl, 0, seed, dev)), EVF), q))
    return torch.cat(P, 1), torch.cat(O, 0)


def avg_scores(rs):
    """mean over samples of train_dyn.score dicts (NaN-aware; counts are copied)"""
    out = {}
    for c in rs[0]:
        out[c] = {}
        for k in rs[0][c]:
            v = np.array([r[c][k] for r in rs if k in r[c]], float)
            out[c][k] = rs[0][c][k] if k in ('n', 'nclip') else (float(np.nanmean(v)) if np.isfinite(v).any() else float('nan'))
    return out


def metrics(preds, one, g, idx):
    """preds (ks, n, Q, F, 2), one (n, Q, F, 2) at frames EVF for clips idx (tensor) -> result dict (see the file header)"""
    ks = preds.shape[0]; dev = preds.device; assert ks >= 2 and preds.shape[1] == len(idx)
    fi = torch.tensor([f - 1 for f in EVF], device=dev); tgt, val, cls = g['d'][idx][:, :, fi], g['val'][idx][:, :, fi], g['cls'][idx]
    a = torch.tensor(EVF, device=dev); w68 = a <= TTR; a68, a20 = EVF.index(68), EVF.index(20); err = (preds - tgt).norm(dim=-1)        # (ks, n, Q, F)
    R = dict(clips=len(idx), ks=ks, sample=avg_scores([TD.score(preds[j], g, idx) for j in range(ks)]), mean=TD.score(preds.mean(0), g, idx), one=TD.score(one, g, idx))
    md = (val & (cls > 0)[..., None] & w68).float(); cnt = md.sum((-1, -2)); ec = (err * md).sum((-1, -2)) / cnt.clamp(min=1); has = cnt > 0  # (ks, n), (n,)
    sel = ec.argmin(0); R['best'] = TD.score(preds[sel, torch.arange(len(sel), device=dev)], g, idx)
    R['bestK_ade68_c'] = float(ec.min(0).values[has].mean()) if bool(has.any()) else float('nan')
    R['sampleK_ade68_c'] = float(ec.mean(0)[has].mean()) if bool(has.any()) else float('nan')
    X = {}
    for name, c in (('moving', cls == 1), ('triggered', cls == 2), ('dyn', cls > 0), ('static', cls == 0)):
        m = val & c[..., None]; m68 = (m & w68).float(); cb = m68.sum(-1); hb = (cb > 0).float(); ab = (err * m68).sum(-1) / cb.clamp(min=1)   # (ks, n, Q)
        mn = ab.min(0).values; r = dict(n=int(hb.sum()), minade68_body=float(TD.mmean(mn, hb)), minade68_body_c=TD.cagg(mn, hb, g['grp'][idx])[0],
                                         ade68_body=float(TD.mmean(ab.mean(0), hb)), ade68_body_c=TD.cagg(ab.mean(0), hb, g['grp'][idx])[0])
        for f, at in ((20, a20), (68, a68)):
            p = preds[:, :, :, at].permute(1, 2, 0, 3); r['disp%d' % f] = float(TD.mmean(torch.cdist(p, p).sum((-1, -2)) / (ks * (ks - 1)), m[:, :, at].float()))
        p = preds[:, :, :, a68]; mu = p.mean(0); sd = ((p - mu).square().sum(-1).sum(0) / (ks - 1)).sqrt(); v68 = m[:, :, a68]
        if bool(v68.any()):
            z = (tgt[:, :, a68] - mu).norm(dim=-1) / sd.clamp(min=1e-6)
            r['sd68'] = float(sd[v68].mean()); r['cov2_68'] = float((z[v68] <= 2).float().mean()); r['z68_med'] = float(z[v68].median())
        X[name] = r
    R['extra'] = X
    fa = torch.tensor(EVF, device=dev).float()[None, None, :, None]; v0 = -g['hist'][idx][:, :, 0] / 4.0
    R['cv'] = TD.score(v0[:, :, None] * fa, g, idx); R['zero'] = TD.score(torch.zeros_like(one), g, idx)
    return R


BRIEF = ('ade68_c', 'ade68', 'fde68', 'spd20', 'spd68', 'moved68', 'cos20')


def brief(R):
    """the dynamic-body summary of a metrics() result (per-scene tables, other sampler step counts)"""
    o = dict(clips=R['clips'], n=R['sample']['dyn']['n'])
    for k in ('sample', 'best', 'mean', 'one', 'cv', 'zero'): o[k] = {m: R[k]['dyn'].get(m) for m in BRIEF if m in R[k]['dyn']}
    o['extra'] = R['extra']['dyn']; o['triggered'] = {k: {m: R[k]['triggered'].get(m) for m in ('ade68_c', 'spd68', 'moved68') if m in R[k]['triggered']} for k in ('sample', 'best', 'mean', 'one', 'zero')}
    return o


def evaluate(net, feats, g, idx, ks, n, seed, shift=1.0, scenes=None, alt_n=()):
    if len(idx) == 0: return None
    dev = g['q'].device; idx_t = torch.as_tensor(idx, device=dev); preds, one = collect(net, feats, g, idx, ks, n, seed, shift); R = metrics(preds, one, g, idx_t); R['n_steps'] = n
    if scenes is not None:
        sc = np.asarray(scenes)[np.asarray(idx)]; R['scene'] = {}
        for s_ in sorted(set(sc)):
            k = torch.as_tensor(np.nonzero(sc == s_)[0], device=dev); R['scene'][s_] = brief(metrics(preds[:, k], one[k], g, idx_t[k]))
    for m in alt_n:
        p2, o2 = collect(net, feats, g, idx, ks, m, seed, shift); R['n%d' % m] = brief(metrics(p2, o2, g, idx_t))
    return R


# ------------------------------------------------------------------ checks that run at every start (cheap; fail loudly)
def selftest(T, g, dev):
    X = torch.randn(2, K, N, 2, device=dev)
    assert torch.equal(interp(X, KNOTS), X) and torch.allclose(interp(X, [2])[:, 0], X[:, 0] / 2) and torch.allclose(interp(X, [90])[:, 0], (X[:, 21] + X[:, 22]) / 2, atol=1e-6)
    assert float(interp(X, [0]).abs().max()) == 0.0
    x = torch.randn_like(X); sg = s_grid(7, dev)
    for i in range(7): x = ddim_step(x, X, sg[i], sg[i + 1])
    assert torch.equal(x, X), 'sampler with the true x0 must return it'
    s0, s1 = torch.zeros(2, 1, 1, 1, device=dev), torch.ones(2, 1, 1, 1, device=dev); Fo = torch.randn_like(X)
    assert torch.allclose(precond(X, Fo, s0, SD_TRAJ), X) and torch.allclose(precond(X, Fo, s1, SD_TRAJ), SD_TRAJ * Fo)
    # the dense target against the source arrays: a body-owned token carries its body's displacement at the knot frames where the body is valid
    tok = g['tok']; ci, ti = torch.nonzero(tok >= 0, as_tuple=True); assert len(ci) > 0
    pick = torch.arange(0, len(ci), max(1, len(ci) // 500), device=dev); ci, ti = ci[pick], ti[pick]; b = tok[ci, ti]
    for kk in (0, 5, 16, 21):
        v = g['val'][ci, b, KNOTS[kk] - 1]; ref = g['d'][ci, b, KNOTS[kk] - 1] / XS
        assert torch.equal(T['mb'][ci, kk, ti], v) and torch.allclose(T['x0'][ci, kk, ti][v], ref[v]), 'dense target differs from gt.npz at knot %d' % kk
    assert not bool((T['ms'] & (T['owner'] >= 0)).any()) and bool(torch.isfinite(T['x0']).all())
    f90 = to_D(T['x0'], [90])[:, 0]; own = T['owner']; ok90 = torch.gather(g['val'][:, :, 89] & g['val'][:, :, 87], 1, own.clamp(min=0)) & (own >= 0)
    ref90 = torch.gather(g['d'][:, :, 89], 1, own.clamp(min=0)[..., None].expand(-1, -1, 2))
    assert torch.allclose(f90[ok90], ref90[ok90], atol=1e-3), 'interpolated frame 90 of the target must equal d(90)'
    log('selftest ok: interp, sampler, preconditioning, dense target vs gt.npz (%d tokens), frame 90' % len(ci))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--form', required=True, choices=['traj', 'rec']); ap.add_argument('--source', default='h3ctx')
    ap.add_argument('--layers', default='19,29,39'); ap.add_argument('--tag', default=''); ap.add_argument('--split', default='id')
    ap.add_argument('--cache', default=DW + '/data/nvsynth/mt3sub/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-g1')
    ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.05); ap.add_argument('--dim', type=int, default=256); ap.add_argument('--blocks', type=int, default=0, help='0 = 6 (traj) / 4 (rec)')
    ap.add_argument('--rec-pos', default='cur', choices=['cur', 'grid']); ap.add_argument('--tf-noise', type=float, default=0.02); ap.add_argument('--p1', type=float, default=0.15)
    ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--val-ks', type=int, default=4)
    ap.add_argument('--ks', type=int, default=8); ap.add_argument('--n', type=int, default=16); ap.add_argument('--alt-n', default='8,32'); ap.add_argument('--shift', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--splat', type=int, default=1)
    ap.add_argument('--w', default='mov=1,sta=0.3,vel=1,dsta=0.1,dbody=0.5'); ap.add_argument('--device', default='cuda')
    a = ap.parse_args(); dev = torch.device(a.device); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    g, stems, scene, held = TD.load_gt(a.cache, dev); feats, dims, tc, ln, rgb = TD.load_feats(a, g, dev); n = len(stems)
    assert all(len(x) == n for x in feats), ('feature / gt clip count mismatch', [len(x) for x in feats], n)
    T = build_targets(g, bool(a.splat)); qa = target_qa(T, g); qa0 = target_qa(build_targets(g, False), g) if a.splat else qa
    log('target: readout gap %.3f token pooled, %.3f per clip, readout / truth at 68 %.3f (tok only: %.3f, %.3f, %.3f); tokens body %.3f static %.3f unknown %.3f (tok only: body %.3f)'
        % (qa['gap'], qa['gap_c'], qa['ratio68'], qa0['gap'], qa0['gap_c'], qa0['ratio68'], qa['frac_body'], qa['frac_static'], qa['frac_unknown'], qa0['frac_body']))
    selftest(T, g, dev)
    sp = TD.splits(a.split, stems, scene, held, g)
    if a.limit: sp = {k: v[:a.limit] for k, v in sp.items()}
    if ln:
        feats = [TD.Feat(x, sp['train']) for x in feats]; log('standardised streams; near-constant channels per stream:', [x.sat for x in feats])
    log('run', a.name, 'form', a.form, 'source', a.source, 'split', a.split, {k: len(v) for k, v in sp.items()}, 'dims', dims, 'tc', tc)
    net = GenDyn(dims, tc, a.form, a.dim, 8, ln, rgb, a.blocks, a.rec_pos, a.tf_noise).to(dev); npar = sum(p.numel() for p in net.parameters())
    ema = copy.deepcopy(net).eval(); ema.requires_grad_(False)
    log('params %.2f M (extractor %.2f M)' % (npar / 1e6, sum(p.numel() for p in net.ext.parameters()) / 1e6))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd); warm = min(200, max(1, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    w = {k: float(v) for k, v in (kv.split('=') for kv in a.w.split(','))}; tr = torch.as_tensor(sp['train'], device=dev); grid = M.grid_xy(dev)
    gen = torch.Generator(device=dev).manual_seed(a.seed); best = (1e9, -1, None); lf = open(out + '/log.jsonl', 'a'); t0 = time.time(); acc = {}; na = 0
    for s in range(a.steps):
        idx = tr[torch.randint(len(tr), (a.bs,), device=dev, generator=gen)]; S0, G = net.cond([x[idx] for x in feats], grid); x0 = T['x0'][idx]
        shp = (a.bs,) if a.form == 'traj' else (a.bs, K)
        sv = 0.02 + 0.98 * torch.rand(shp, device=dev, generator=gen); sv = torch.where(torch.rand(shp, device=dev, generator=gen) < a.p1, torch.ones_like(sv), sv)
        eps = torch.randn(x0.shape, device=dev, generator=gen)
        if a.form == 'traj':
            sb = sv.view(-1, 1, 1, 1); loss, parts = loss_traj(net.denoise((1 - sb) * x0 + sb * eps, sv, S0, G, grid), T, g, idx, w)
        else:
            ih, inc = net.rec_train(x0, sv, eps, S0, G, grid, gen); loss, parts = loss_rec(ih, inc, T, g, idx, w)
        if not torch.isfinite(loss): log('non-finite loss at step', s, parts); break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        dec = min(a.ema, (1 + s) / (10 + s))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.lerp_(pn, 1 - dec)
        parts['loss'] = float(loss); na += 1
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        if (s + 1) % a.val_every == 0 or s + 1 == a.steps:
            pv, ov = collect(ema, feats, g, sp['val'], a.val_ks, a.n, a.seed, a.shift); it = torch.as_tensor(sp['val'], device=dev)
            rs = avg_scores([TD.score(pv[j], g, it) for j in range(a.val_ks)])['dyn']; ro = TD.score(ov, g, it)['dyn']; va = rs['ade68_c']
            rec = dict(step=s + 1, sec=round(time.time() - t0), train={k: round(v / na, 5) for k, v in acc.items()}, val_ade68_c=round(va, 4), val_spd68=round(rs.get('spd68', float('nan')), 3),
                       val_one_ade68_c=round(ro['ade68_c'], 4), val_one_spd68=round(ro.get('spd68', float('nan')), 3), alpha=[round(float(x), 3) for x in net.ext.alpha.softmax(0)])
            lf.write(json.dumps(rec) + '\n'); lf.flush(); log(json.dumps(rec)); acc = {}; na = 0
            if va < best[0]: best = (va, s + 1, copy.deepcopy(ema.state_dict()))
    assert best[2] is not None, 'no validation happened (non-finite loss before the first validation?)'
    ema.load_state_dict(best[2]); alt = [int(x) for x in a.alt_n.split(',') if x]
    res = dict(name=a.name, args=vars(a), params=npar, best_step=best[1], best_val_ade68_c=best[0], sizes={k: len(v) for k, v in sp.items()}, target=qa, target_tok_only=qa0,
               alpha=[float(x) for x in ema.ext.alpha.softmax(0)], train_sec=round(time.time() - t0))
    for k in ('val', 'test_id', 'test_ood'): res[k] = evaluate(ema, feats, g, sp[k], a.ks, a.n, a.seed, a.shift, scene if k != 'val' else None, alt if k != 'val' else ())
    ck = dict(state=ema.state_dict(), args=vars(a), dims=dims, tc=tc, ln=ln, rgb=rgb, feat_stats=[(x.mu.cpu(), x.sd.cpu()) for x in feats] if ln else None)
    torch.save(ck, out + '/ckpt.pt')
    # the saved file must give the same answer as the model in memory
    net2 = load(out + '/ckpt.pt', dev); chk = sp['val'][:4]
    d = float((collect(net2, feats, g, chk, 2, 2, a.seed)[0] - collect(ema, feats, g, chk, 2, 2, a.seed)[0]).abs().max()); assert d < 1e-4, 'reloaded checkpoint differs: %.3g' % d
    res['reload_maxdiff'] = d; res['sec'] = round(time.time() - t0)
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    for k in ('test_id', 'test_ood'):
        t = res[k]
        if t:
            S_, B_, M_, O_ = (t[x]['dyn'] for x in ('sample', 'best', 'mean', 'one'))
            log('RESULT %s %s dyn ade68_c: sample %.3f best-of-%d %.3f mean-of-samples %.3f one-step %.3f (cv %.3f, zero %.3f) | spd68: sample %.3f mean %.3f one-step %.3f | minade body %.3f vs %.3f, disp68 %.3f, cov2 %.3f'
                % (a.name, k, S_['ade68_c'], a.ks, B_['ade68_c'], M_['ade68_c'], O_['ade68_c'], t['cv']['dyn']['ade68_c'], t['zero']['dyn']['ade68_c'], S_.get('spd68', float('nan')),
                   M_.get('spd68', float('nan')), O_.get('spd68', float('nan')), t['extra']['dyn']['minade68_body'], t['extra']['dyn']['ade68_body'], t['extra']['dyn']['disp68'], t['extra']['dyn'].get('cov2_68', float('nan'))))
    log('reload max diff %.2g' % d); log('RUN_DONE', a.name)


if __name__ == '__main__':
    main()
