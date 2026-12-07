#!/usr/bin/env python3
"""render_if.py -- LPD experiment M6: HOW should the state be written back into the FROZEN MiniMax-H3? Three interfaces, the same state.
One GPU per arm. Everything that is not the interface is render.py's (R1): data, 'id' split, 3000 steps of one clip, the same clip / sigma /
noise generators and seeds, lr, warm-up + cosine, the extractor initialised from the E0 checkpoint and trained at --lr-dyn, flow-matching loss
on the 27 future latents, the paired evaluation (sigma 0.6 / 0.9 / 0.98; all / moving / rest; 'shuf' = the state of another clip). H3 comes
from h3rig.Rig (render.py's loading code moved out, same numbers). So these arms compare directly with R1's `gtd` / `ctrl` in runs/lpd-r1.

State (--arm), as in render.py: S0, G from the extractor on the cached context features; the displacement field D of the 252 tokens of the last
context frame at the future frames FUT[k]:   gtd = ground truth (gt.npz: body tokens move with their body's COM, static 0, unknown 0 + flag),
ctrl = 0 everywhere (the same parameters, no motion information). No Evolve here: the question is the interface alone.

Interfaces (--iface):
  xattn  R1's interface through this file's code path: render.Injector / PhysAdapter / MemEnc unchanged (cross-attention of every future
         video token to 252 state tokens at their CURRENT positions grid + D_k and 252 scene tokens). Sanity arm: must land on R1's gtd.
  splat  no attention. The state tokens are scattered bilinearly from grid + D_k onto the 12 x 21 grid of future latent k, in two layers
         (tokens that have moved more than --thr token / the rest), each normalised by its coverage; [layer A, layer B, coverage A, coverage B]
         + the scene memory -> one conditioning vector per video token (SplatMem). SplatAdapter = PhysAdapter with the cross-attention term
         replaced by '+ linear(that vector)': spatially aligned additive conditioning, same hooked blocks, same mu / sd calibration, output
         zero-initialised (step 0 = the base H3 exactly). Mass that lands outside the frame is dropped (nothing is clamped onto the border).
  seq    the state as EXTRA ROWS of H3's own packed sequence, read by the frozen self-attention; no adapter inside the blocks.
         One row per (future latent k, token i) whose state displacement |D_k,i| > --thr (moving material; the count M varies per clip and is
         logged; --seq-cap 0 = no cap). ctrl selects the same rows (by the ground-truth field) and sets D = 0 in positions and inputs.
           position  (t, h, w) = the position ids of video row (k, i) + (0, D_y u, D_x u): layout units, derived from build_packed_sequence
                     and asserted at start-up: one 32 px token = u = 64 / sqrt(24 * 42) = 2.01587 units on both axes, token (row j, col i)
                     sits at (h_0 + j u, w_0 + i u); t of latent k = n_text + 5/3 x (first clip frame of latent k). D = 0 -> exactly the
                     video row's position (asserted).
           modality  video tag; timestep = the clean-context level (the value the 5 context latents' rows carry, t = 0.999)
           content   written by a pre-hook on block 1's input: T.proj_in(clean latent of token i at the LAST context latent) (frozen: 'this
                     context patch, now located here') + sd0 * MLP(S0_i, D, velocity, flag), the MLP's output zero-initialised, sd0 = the
                     per-channel sd of block 1's input on the future rows (calibration). So step 0 is NOT the base H3: val_step0 vs val_base
                     in result.json says how far it is. --seq-gate g > 0: a learnable scalar log-gate (initialised log g) is added to the
                     attention logits of every block towards the extra rows (their attention weight starts ~g times smaller).
         Gradients go through all 50 blocks (activation checkpointing as in render.py); the sequence is M rows longer.
Evaluation extras: val_base / test_base = the same clips and noise with the interface switched off (the base H3 inside this run).
Zero-initialised interfaces (xattn, splat) must reproduce the base at step 0: checked, the run stops otherwise.
IfState rebuilds an arm from <run>/ckpt.pt on a Rig (h3rig.R1State's contract: arm(ci, D=None) -> D injected, disarm()); the sampler must call
IfState.forward(rig, video, audio, sig_v, sig_a) instead of rig.forward (seq changes the layout of the forward).
Output: <out>/<name>/{result.json, log.jsonl, ckpt.pt}.   render_if.py --report [<out>] [--r1 <runs/lpd-r1>] -> <out>/report.md (reads files only).
render_if.py --gate-decide <smoke dir> prints the --seq-gate value the long seq runs should use (lpd_if.sbatch)."""
import os, sys, json, time, math, glob, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, train_dyn as TD, render as RD, h3rig as HR, gen_dyn as GD
from h3rig import NC, NL, P, NF, TRO, CTX_T, FUT, NFU, VSHIFT, LH, LW, tf, log

DW = HR.DW; SUB = HR.SUB; GH, GW = M.GH, M.GW; assert GH * GW == P
GATE0, GATE_HURT = 0.1, 1.10


# ---------------------------------------------------------------- state (render.py's ctrl / gtd branches of state())
def build_state(net, xs, g, grid, kind, ci, grad, D=None, lat=None):
    """-> dict: S0 (252, d), G (1, 252, d), Zk (27, 252, d) = S0, Dk / Vk (27, 252, 2) at FUT, flag (252,), Dd (90, 252, 2) = the injected field,
    Dselk (27, 252, 2) = the field that SELECTS the seq rows (ground truth for gtd and ctrl), x0c (252, 96) clean rows of context latent 4.
    D given: that field is injected and selects (no unknown flag)."""
    dev = grid.device; ci = int(ci); it = torch.tensor([ci], device=dev)
    with torch.set_grad_enabled(grad and any(p.requires_grad for p in net.ext.parameters())): S0, G = net.ext([x[it] for x in xs], grid)
    Dgt, fgt = GD.gt_field(g, ci); assert Dgt.shape == (TRO, P, 2), Dgt.shape
    if D is not None:
        assert D.shape == (TRO, P, 2), D.shape; Dd = Dsel = D.to(dev).float(); flag = torch.zeros(P, device=dev)
    elif kind == 'gtd': Dd = Dsel = Dgt; flag = fgt
    else: assert kind == 'ctrl', kind; Dd = torch.zeros(TRO, P, 2, device=dev); Dsel = Dgt; flag = torch.zeros(P, device=dev)
    f = torch.tensor(FUT, device=dev); dl = f.clamp(max=4); z1 = torch.zeros(1, P, 2, device=dev)
    Dp = torch.cat([z1, Dd], 0); Dk = Dp[f]; Vk = (Dk - Dp[f - dl]) * (4.0 / dl.float())[:, None, None]
    st = dict(S0=S0[0], G=G, Zk=S0[0][None].expand(NFU, -1, -1), Dk=Dk, Vk=Vk, flag=flag, grid=grid, Dd=Dd, Dselk=torch.cat([z1, Dsel], 0)[f])
    if lat is not None: st['x0c'] = lat(ci)[(NC - 1) * P:NC * P]
    return st


# ---------------------------------------------------------------- splat
def splat(c, pos, w):
    """c (F, N, C) at token coordinates pos (F, N, 2) (x, y; cell j is centred at j + 0.5) with weights w (F, N) -> (F, GH GW, C) = sum of
    bilinear weight x content per cell, (F, GH GW) = sum of the weights. Mass falling outside the grid is dropped."""
    Fk, N, C = c.shape; fx, fy = pos[..., 0] - 0.5, pos[..., 1] - 0.5; x0, y0 = fx.floor(), fy.floor()
    out = torch.zeros(Fk, GH * GW, C, device=c.device, dtype=c.dtype); cov = torch.zeros(Fk, GH * GW, device=c.device, dtype=c.dtype)
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy; inside = ((xi >= 0) & (xi < GW) & (yi >= 0) & (yi < GH)).to(c.dtype)
            wt = (1 - (fx - xi).abs()).clamp(min=0) * (1 - (fy - yi).abs()).clamp(min=0) * w * inside
            idx = (yi.clamp(0, GH - 1) * GW + xi.clamp(0, GW - 1)).long()            # the clamp only keeps the index of zero-weight entries valid
            out.scatter_add_(1, idx[..., None].expand(-1, -1, C), c * wt[..., None]); cov.scatter_add_(1, idx, wt)
    return out, cov


class SplatMem(nn.Module):
    """state of the 27 future latents + scene memory -> one conditioning vector per future video token (27, 252, dq), spatially aligned"""
    def __init__(self, d, dq, thr):
        super().__init__(); self.thr = thr; self.z = nn.Linear(d, dq); self.k = nn.Sequential(nn.Linear(5, dq), nn.GELU(), nn.Linear(dq, dq)); self.g = nn.Linear(d, dq)
        self.fuse = nn.Linear(2 * dq + 2, dq); self.n = nn.LayerNorm(dq)
    def forward(self, Z, Dk, Vk, flag, G, grid):
        Fk, N, _ = Z.shape; kin = torch.cat([Dk / 4.0, Vk, flag[None, :, None].expand(Fk, N, 1)], -1); s = self.z(Z) + self.k(kin)
        mv = (Dk.norm(dim=-1) > self.thr).to(s.dtype); pos = grid[None] + Dk
        A, wa = splat(s, pos, 1.0 - mv); B, wb = splat(s, pos, mv)
        f = torch.cat([A / (wa[..., None] + 1e-6), B / (wb[..., None] + 1e-6), wa[..., None], wb[..., None]], -1)
        return self.n(self.fuse(f) + self.g(G))


class SplatAdapter(nn.Module):
    """render.PhysAdapter with the cross-attention term replaced by + mm(conditioning vector of the same token)"""
    def __init__(self, D, dq):
        super().__init__(); self.register_buffer('mu', torch.zeros(D)); self.register_buffer('sd', torch.ones(D))
        self.qin = nn.Linear(D, dq); self.n1 = nn.LayerNorm(dq); self.mm = nn.Linear(dq, dq); self.n2 = nn.LayerNorm(dq)
        self.mlp = nn.Sequential(nn.Linear(dq, 4 * dq), nn.GELU(), nn.Linear(4 * dq, dq)); self.n3 = nn.LayerNorm(dq); self.out = nn.Linear(dq, D)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self, x, m):
        Fk = m.shape[0]; h = self.qin((x - self.mu) / self.sd).view(Fk, P, -1)
        h = h + self.mm(self.n1(m)); h = h + self.mlp(self.n2(h))
        return (self.out(self.n3(h)) * self.sd).view(Fk * P, -1)


class BlockInjector:
    """render.Injector for any adapter(x, *mem): pre-hooks on H3 blocks (1-based) add the adapter output to the future video rows of the block
    input; mem = None -> no change; calib = dict -> collect the input statistics instead."""
    def __init__(self, T, blocks, make, vs, dev):
        self.blocks = blocks; self.ad = nn.ModuleDict({str(b): make() for b in blocks}).to(dev); self.mem = None; self.calib = None
        self.s, self.e = vs + NC * P, vs + NL * P
        for b in blocks: T.transformer_blocks[b - 1].register_forward_pre_hook(self.mk(b))
    def mk(self, b):
        def pre(mod, args):
            if self.calib is not None:
                x = args[0][0, self.s:self.e].detach().double(); c = self.calib.setdefault(b, [0.0, 0.0, 0]); c[0] = c[0] + x.sum(0); c[1] = c[1] + (x * x).sum(0); c[2] += x.shape[0]
                return None
            if self.mem is None: return None
            h = args[0]; x = h[0, self.s:self.e].float()
            new = (x + self.ad[str(b)](x, *self.mem)).to(h.dtype)
            return (torch.cat([h[:, :self.s], new[None], h[:, self.e:]], 1),) + tuple(args[1:])
        return pre
    def finish_calib(self):
        for b in self.blocks:
            s1, s2, n = self.calib[b]; mu = s1 / n; sd = (s2 / n - mu * mu).clamp(min=0).sqrt(); sd = sd.clamp(min=1e-2 * float(sd.median()) + 1e-8)
            self.ad[str(b)].mu.copy_(mu.float()); self.ad[str(b)].sd.copy_(sd.float())
            log('calib block %d: channel sd median %.3g max %.3g, |mu| max %.3g (%d rows)' % (b, float(sd.median()), float(sd.max()), float(mu.abs().max()), n))
        self.calib = None


# ---------------------------------------------------------------- seq
class SeqEnc(nn.Module):
    """trainable part of an extra row's content: sd0 * out(MLP(S0 token, D, velocity, flag)), out zero-initialised"""
    def __init__(self, d, dq, D):
        super().__init__(); self.register_buffer('sd0', torch.ones(D)); self.z = nn.Linear(d, dq); self.k = nn.Sequential(nn.Linear(5, dq), nn.GELU(), nn.Linear(dq, dq))
        self.n = nn.LayerNorm(dq); self.mlp = nn.Sequential(nn.Linear(dq, 4 * dq), nn.GELU(), nn.Linear(4 * dq, dq)); self.n2 = nn.LayerNorm(dq); self.out = nn.Linear(dq, D)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self, s0, kin):
        h = self.n(self.z(s0) + self.k(kin)); h = h + self.mlp(h); return self.out(self.n2(h)) * self.sd0


class SeqRows:
    """the extra rows: layout facts (asserted), the rows of one state, the forward with the longer sequence, the hooks that fill them"""
    def __init__(self, rig, thr, cap, gated):
        self.rig, self.thr, self.cap = rig, float(thr), int(cap); self.cur = None; self.live = False; self.calib = None; self.last_M = 0; self.ncap = 0
        self.s, self.e = rig.vs + NC * P, rig.vs + NL * P; T = rig.T
        vp = rig.lay['position_ids'][rig.vs:rig.vs + NL * P].double().view(NL, GH, GW, 3)
        assert bool((vp[..., 0] == vp[:, :1, :1, 0]).all()) and bool((vp[..., 1] == vp[:1, :, :1, 1]).all()) and bool((vp[..., 2] == vp[:1, :1, :, 2]).all()), 'video position ids are not (t per latent, h per row, w per column)'
        hh, ww, tt = vp[0, :, 0, 1], vp[0, 0, :, 2], vp[:, 0, 0, 0]; uh = float((hh[-1] - hh[0]) / (GH - 1)); uw = float((ww[-1] - ww[0]) / (GW - 1)); ue = 64.0 / math.sqrt(LH * LW)
        assert float((hh[1:] - hh[:-1] - uh).abs().max()) < 1e-9 and float((ww[1:] - ww[:-1] - uw).abs().max()) < 1e-9, 'non-uniform spatial position grid'
        assert abs(uh - ue) < 1e-9 and abs(uw - ue) < 1e-9, ('token pitch in position units', uh, uw, ue)
        nt = int(rig.ti.numel()); start = torch.tensor([tf(k) - (0, 3, 3, 3, 3)[k % 5] for k in range(NL)], dtype=torch.float64, device=vp.device)
        assert float((tt - (nt + 5.0 / 3.0 * start)).abs().max()) < 1e-6, 'latent time is not n_text + 5/3 x first frame of the latent'
        self.vpos = vp.reshape(NL, P, 3); self.uh, self.uw = uh, uw; self.vtag = int(rig.lay['token_tags'][rig.vs]); self.pdt = T.proj_in.weight.dtype
        assert T.proj_in.in_features == 96 and bool((rig.lay['token_tags'][rig.vs:rig.vs + NL * P] == self.vtag).all())
        log('seq layout: token pitch %.5f units (h0 %.4f, w0 %.4f), latent times %.3f .. %.3f (n_text %d), video tag %d' % (uh, float(hh[0]), float(ww[0]), float(tt[0]), float(tt[-1]), nt, self.vtag))
        T.transformer_blocks[0].register_forward_pre_hook(self.pre0)
        if gated:
            for blk in T.transformer_blocks: blk.register_forward_pre_hook(self.pre_bias)

    def rows(self, st, enc, lg, where=''):
        """-> None (no moving material) or dict pos (M, 3) float64, tags (M,), content (M, HD) float32, bias (1, 1, 1, S + M) or None"""
        dev = self.rig.dev; kk, ii = (st['Dselk'].norm(dim=-1) > self.thr).nonzero(as_tuple=True); Mx = int(kk.numel()); self.last_M = Mx
        if Mx == 0: return None
        if self.cap and Mx > self.cap:
            keep = torch.unique(torch.linspace(0, Mx - 1, self.cap, device=dev).round().long()); kk, ii = kk[keep], ii[keep]; self.ncap += 1
            log('seq cap: %d rows -> %d %s' % (Mx, int(kk.numel()), where)); Mx = int(kk.numel())
        Dk = st['Dk'][kk, ii]; base = self.vpos[NC + kk, ii]; pos = base.clone(); pos[:, 1] += Dk[:, 1].double() * self.uh; pos[:, 2] += Dk[:, 0].double() * self.uw
        z = (Dk == 0).all(-1); assert torch.equal(pos[z], base[z]), 'an extra row with D = 0 is not at its video row position'
        with torch.no_grad(): emb = self.rig.T.proj_in(st['x0c'][ii].to(self.pdt)).float()
        content = emb + enc(st['S0'][ii], torch.cat([Dk / 4.0, st['Vk'][kk, ii], st['flag'][ii, None]], -1))
        bias = None if lg is None else torch.cat([torch.zeros(self.rig.S, device=dev), lg.expand(Mx)]).view(1, 1, 1, -1)
        return dict(pos=pos, tags=torch.full((Mx,), self.vtag, dtype=torch.long, device=dev), content=content, bias=bias, M=Mx)

    def forward(self, video, audio, sig_v, sig_a, grad=False):
        """Rig.forward with the M extra rows appended (row timesteps: the extra rows carry the context rows' level)"""
        rig, cur, dev = self.rig, self.cur, self.rig.dev; Mx = cur['M']
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - CTX_T
        rt = torch.full((rig.S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
        rt = torch.cat([rt, rt[rig.vi[0]].expand(Mx)]); ts, tix = torch.unique(rt, sorted=True, return_inverse=True)
        lay = dict(rig.lay); lay['position_ids'] = torch.cat([rig.lay['position_ids'], cur['pos'].to(rig.lay['position_ids'].dtype)], 0)
        lay['token_tags'] = torch.cat([rig.lay['token_tags'], cur['tags']], 0); self.live = True
        try:
            with torch.set_grad_enabled(grad):
                o = rig.T(hidden_states=video[None], audio_hidden_states=audio[None], encoder_hidden_states=rig.prm, timestep=ts.to(dev),
                          timestep_indices=tix.to(dev), return_dict=False, **lay)
        finally: self.live = False
        return o[0][0].float(), o[1][0].float()

    def pre0(self, mod, args):
        if self.calib is not None:
            x = args[0][0, self.s:self.e].detach().double(); c = self.calib; c[0] = c[0] + x.sum(0); c[1] = c[1] + (x * x).sum(0); c[2] += x.shape[0]; return None
        if not self.live: return None
        h = args[0]; S = self.rig.S; c = self.cur['content']; assert h.shape[1] == S + c.shape[0], (h.shape, S, c.shape)
        return (torch.cat([h[:, :S], c[None].to(h.dtype)], 1),) + tuple(args[1:])

    def pre_bias(self, mod, args):
        if not self.live or self.cur['bias'] is None: return None
        assert len(args) == 4, len(args); return tuple(args) + (self.cur['bias'].to(args[0].dtype),)       # 5th positional argument = attention_mask


# ---------------------------------------------------------------- the interface as one object
class Iface(nn.Module):
    def __init__(self, kind, rig, dq, blocks, thr=0.25, cap=0, gate=0.0):
        super().__init__(); assert kind in ('xattn', 'splat', 'seq'), kind
        self.kind = kind; self._rig = [rig]; dev = rig.dev; self.inj = self.seq = None; self.lg = None
        if kind == 'xattn': self.inj = RD.Injector(rig.T, blocks, rig.HD, dq, 8, rig.vs, dev); self.ad = self.inj.ad; self.menc = RD.MemEnc(256, dq).to(dev)
        elif kind == 'splat':
            self.inj = BlockInjector(rig.T, blocks, lambda: SplatAdapter(rig.HD, dq), rig.vs, dev); self.ad = self.inj.ad; self.menc = SplatMem(256, dq, thr).to(dev)
        else:
            self.seq = SeqRows(rig, thr, cap, gate > 0); self.menc = SeqEnc(256, dq, rig.HD).to(dev)
            if gate > 0: self.lg = nn.Parameter(torch.tensor(math.log(gate), device=dev))
    rig = property(lambda self: self._rig[0])
    @property
    def calibrating(self): return (self.seq.calib if self.kind == 'seq' else self.inj.calib) is not None
    def calib_begin(self):
        if self.kind == 'seq': self.seq.calib = [0.0, 0.0, 0]
        else: self.inj.calib = {}
    def calib_end(self):
        if self.kind != 'seq': self.inj.finish_calib(); return
        s1, s2, n = self.seq.calib; mu = s1 / n; sd = (s2 / n - mu * mu).clamp(min=0).sqrt(); sd = sd.clamp(min=1e-2 * float(sd.median()) + 1e-8); self.menc.sd0.copy_(sd.float())
        log('calib block 1 input: channel sd median %.3g max %.3g (%d rows)' % (float(sd.median()), float(sd.max()), n)); self.seq.calib = None
    def set(self, st, where=''):
        """arm the interface with a state (call under the grad mode the state should have)"""
        if self.kind == 'xattn':
            mem, mpos = self.menc(st['Zk'], st['Dk'], st['Vk'], st['flag'], st['G'], st['grid']); self.inj.mem = (mem, mpos, st['grid'][None].expand(NFU, -1, -1))
        elif self.kind == 'splat': self.inj.mem = (self.menc(st['Zk'], st['Dk'], st['Vk'], st['flag'], st['G'], st['grid']),)
        else: self.seq.cur = self.seq.rows(st, self.menc, self.lg, where)
    def clear(self):
        if self.kind == 'seq': self.seq.cur = None
        else: self.inj.mem = None
    def forward(self, video, audio, sig_v, sig_a, grad=False):
        if self.kind == 'seq' and self.seq.cur is not None: return self.seq.forward(video, audio, sig_v, sig_a, grad)
        return self.rig.forward(video, audio, sig_v, sig_a, grad)


class IfState:
    """an arm of this file rebuilt from <run>/ckpt.pt on a Rig. arm(ci, D=None) -> the displacement field injected (90, 252, 2); D given: that
    field instead of the arm's own (seq: it also selects the rows). disarm() -> the base H3. Sampling must go through
    IfState.forward(rig, video, audio, sig_v, sig_a) (for seq the forward has M more rows; for xattn / splat it is rig.forward)."""
    def __init__(self, rig, ckpt, cache, g, train_idx):
        ck = torch.load(ckpt, map_location='cpu', weights_only=True); a = ck['args']; dev = rig.dev; self.rig, self.g, self.args, self.kind = rig, g, a, a['arm']
        self.xs = [RD.FeatCPU('%s/feat_h3ctx_l%02d.npy' % (cache, int(l)), train_idx, dev) for l in a['layers'].split(',')]; assert all(x.shape[1] == NC for x in self.xs)
        self.net = M.LPD([x.shape[-1] for x in self.xs], NC, a['variant'], 256, 8, True, False, 1).to(dev); self.net.load_state_dict(ck['net']); self.net.eval()
        self.iface = Iface(a['iface'], rig, a['dq'], [int(x) for x in a['blocks'].split(',')], a['thr'], a['seq_cap'], a['seq_gate']); self.iface.load_state_dict(ck['iface']); self.iface.eval()
        self.grid = M.grid_xy(dev); self.lat = HR.lat_loader(cache, len(self.xs[0]), dev) if a['iface'] == 'seq' else None
        log('M6 arm %s (%s / %s) loaded from %s' % (a['name'], a['iface'], self.kind, ckpt))
    @torch.no_grad()
    def arm(self, ci, D=None):
        st = build_state(self.net, self.xs, self.g, self.grid, self.kind, ci, False, D, self.lat); self.iface.set(st, 'clip %d' % int(ci)); return st['Dd']
    def disarm(self): self.iface.clear()
    @torch.no_grad()
    def forward(self, rig, video, audio, sig_v, sig_a):
        assert rig is self.rig; return self.iface.forward(video, audio, sig_v, sig_a, False)


# ---------------------------------------------------------------- report / smoke helpers (files only)
def _pair(x, y, c, j):
    x = np.array(x, float)[:, j, c]; y = np.array(y, float)[:, j, c]; k = np.isfinite(x) & np.isfinite(y)
    if k.sum() < 2: return 'n/a'
    d = (x - y)[k]; b = y[k].mean(); return '%+.2f +- %.2f' % (100 * d.mean() / b, 100 * d.std(ddof=1) / np.sqrt(k.sum()) / b)


def report(out, r1):
    R = {}
    for f in sorted(glob.glob(out + '/*/result.json')): r = json.load(open(f)); R[r['name']] = r
    Q = {}
    for nm in ('base', 'ctrl', 'gtd'):
        f = '%s/%s/result.json' % (r1, nm)
        if os.path.exists(f): Q[nm] = json.load(open(f))
    H = ['run', 'iface', 'arm', 'sigma', 'all', 'moving', 'rest', 'moving vs own base %', 'moving vs R1 base %', 'moving vs same-iface ctrl %', 'moving vs R1 gtd %', 'rest vs own base %',
         'shuf moving vs own base %', 'step0 moving vs base %']
    L = ['| ' + ' | '.join(H) + ' |', '|' + ' --- |' * len(H)]
    for name in sorted(R, key=lambda k: (R[k]['args']['iface'], R[k]['args']['arm'], k)):
        r = R[name]; a = r['args']; ctrl = next((q for q in R.values() if q['args']['iface'] == a['iface'] and q['args']['arm'] == 'ctrl' and q['args']['seq_gate'] == a['seq_gate']
                                                 and q['clips_test'] == r['clips_test']), None)
        same = lambda q: q is not None and q.get('clips_test') == r['clips_test']
        for j, sg in enumerate(r['sigmas']):
            t = r['test']['s%.2f' % sg]; v0, vb = r['val_step0']['s%.2f' % sg]['mov'], r['val_base']['s%.2f' % sg]['mov']
            L.append('| ' + ' | '.join([name, a['iface'] + (' gate' if a['seq_gate'] > 0 else ''), a['arm'], '%.2f' % sg, '%.5f' % t['all'], '%.5f' % t['mov'], '%.5f' % t['rest'],
                                        _pair(r['test_clip'], r['test_base_clip'], 1, j), _pair(r['test_clip'], Q['base']['test_clip'], 1, j) if same(Q.get('base')) else 'n/a',
                                        _pair(r['test_clip'], ctrl['test_clip'], 1, j) if ctrl is not None and ctrl is not r else ('0' if ctrl is r else 'n/a'),
                                        _pair(r['test_clip'], Q['gtd']['test_clip'], 1, j) if same(Q.get('gtd')) else 'n/a', _pair(r['test_clip'], r['test_base_clip'], 2, j),
                                        _pair(r['test_shuf_clip'], r['test_base_clip'], 1, j), '%+.2f' % (100 * (v0 - vb) / vb)]) + ' |')
    L += ['', '| run | trainable interface M | extractor M | s / step | peak GB | seq rows per clip (train mean / max; test mean) | steps without gradient | gate |', '|' + ' --- |' * 8]
    for name, r in sorted(R.items()):
        q = r.get('seq', {}); L.append('| %s | %.2f | %.2f | %.2f | %.1f | %s | %s | %s |' % (name, r['params_iface'] / 1e6, r['params_net'] / 1e6, r.get('s_per_step', float('nan')), r['peak_gb'],
                                       '%.0f / %d; %.0f' % (q['train_mean'], q['train_max'], q['test_mean']) if q else '-', q.get('nograd', '-') if q else '-',
                                       '%.3f -> %.3f' % (r['args']['seq_gate'], q['gate_final']) if q and r['args']['seq_gate'] > 0 else '-'))
    if 'base' in Q and R:
        r = next(iter(R.values()))
        if r['clips_test'] == Q['base']['clips_test']:
            d = np.abs(np.array(r['test_base_clip'], float) - np.array(Q['base']['test_clip'], float)); L += ['', 'Parity of the base H3 in this file vs render.py (run %s): max |difference| of the per-clip errors %.3g.' % (r['name'], np.nanmax(d))]
    txt = '\n'.join(L) + '\n\nError = mean squared error of the predicted velocity on the future rows, held-out clips, fixed noise (render.py\'s paired evaluation).\n' \
          'own base = the same run with the interface switched off; R1 = runs of render.py in %s. +- = standard error over clips. Negative = lower error.\n' % r1
    print(txt); open(out + '/report.md', 'w').write(txt)


def gate_decide(sm):
    """prints the --seq-gate value for the long seq runs: GATE0 if the un-gated seq interface hurts the base at step 0 by more than 10 %
    (any sigma; all or moving tokens; smoke run sm-seq-gtd) and the gated smoke run finished, else 0"""
    r = json.load(open(sm + '/sm-seq-gtd/result.json')); rat = [r['val_step0'][k][c] / r['val_base'][k][c] for k in r['val_step0'] for c in ('all', 'mov') if r['val_base'][k][c] == r['val_base'][k][c]]
    hurt = max(rat) > GATE_HURT; ok = os.path.exists(sm + '/sm-seq-gtd-gate/result.json'); msg = 'seq step 0 / base: max ratio %.4f (rows per val clip %s)' % (max(rat), r['seq'].get('val_M'))
    if ok:
        q = json.load(open(sm + '/sm-seq-gtd-gate/result.json')); msg += '; gated (%.2f): max ratio %.4f' % (GATE0, max(q['val_step0'][k][c] / q['val_base'][k][c] for k in q['val_step0'] for c in ('all', 'mov') if q['val_base'][k][c] == q['val_base'][k][c]))
    print(msg, file=sys.stderr); print(GATE0 if hurt and ok else 0)


# ---------------------------------------------------------------- training / evaluation (render.py's main, interface swapped)
def main():
    if '--report' in sys.argv:
        ap = argparse.ArgumentParser(); ap.add_argument('--report', nargs='?', const=DW + '/runs/lpd-if'); ap.add_argument('--r1', default=DW + '/runs/lpd-r1'); a = ap.parse_args(); report(a.report, a.r1); return
    if '--gate-decide' in sys.argv: gate_decide(sys.argv[sys.argv.index('--gate-decide') + 1]); return
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--iface', required=True, choices=['xattn', 'splat', 'seq']); ap.add_argument('--arm', required=True, choices=['gtd', 'ctrl'])
    ap.add_argument('--variant', default='v3'); ap.add_argument('--ckpt', default='', help="E0 checkpoint for the extractor; '' = random init"); ap.add_argument('--layers', default='19,29,39')
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr-dyn', type=float, default=3e-5)
    ap.add_argument('--wd', type=float, default=0.01); ap.add_argument('--blocks', default='8,14,20,26,32,38'); ap.add_argument('--dq', type=int, default=384)
    ap.add_argument('--thr', type=float, default=0.25, help='token: displacement above which material counts as moved (splat layer B, seq rows)')
    ap.add_argument('--seq-cap', type=int, default=0, help='seq: at most this many extra rows per clip (0 = no cap; deterministic subsampling, every use is logged)')
    ap.add_argument('--seq-gate', type=float, default=0.0, help='seq: initial attention gate g of the extra rows (0 = no gate)')
    ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--nval', type=int, default=24); ap.add_argument('--sig', default='0.6,0.9,0.98')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--cache', default=SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-if'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    SIG = [float(x) for x in a.sig.split(',')]; BL = [int(x) for x in a.blocks.split(',')]

    # ---------------- data (render.py)
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); spf = TD.splits('id', stems, scene, held, g)
    sp = {k: (v[:a.limit] if a.limit else v) for k, v in spf.items()}; sp['val'] = sp['val'][:a.nval]
    lat = HR.lat_loader(a.cache, n, dev); mov = HR.MovLabels(stems, dev); grid = M.grid_xy(dev)

    # ---------------- Extract (E0 module; the dynamics are not used) -- created before H3 and the interface, the order of render.py
    xs = [RD.FeatCPU('%s/feat_h3ctx_l%02d.npy' % (a.cache, int(l)), spf['train'], dev) for l in a.layers.split(',')]; dims = [x.shape[-1] for x in xs]
    assert all(len(x) == n and x.shape[1] == NC for x in xs)
    net = M.LPD(dims, NC, a.variant, 256, 8, True, False, 1).to(dev)
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location='cpu', weights_only=True); ca = ck['args']
        assert ca['source'] == 'h3ctx' and ca['layers'] == a.layers and ca['variant'] == a.variant and ca['split'] == 'id' and ck['dims'] == dims and ck['tc'] == NC, ca
        net.load_state_dict(ck['state']); log('loaded E0 checkpoint', a.ckpt, 'seed', ca['seed'])
    net.dyn.requires_grad_(False)

    # ---------------- H3 + interface
    rig = HR.Rig(a.model, dev); ifc = Iface(a.iface, rig, a.dq, BL, a.thr, a.seq_cap, a.seq_gate); seqM = dict(train=[], val=[], test=[])

    def fm(ci, sig_v, gen, sci=None, grad=False, base=False, tag=None):
        """render.py's fm(): one forward at future noise level sig_v -> squared error of the velocity per future token (27, 252)"""
        sig_a = rig.audio_sigma(sig_v); x0 = lat(ci); eps, na_ = rig.draw(gen)
        if not base and not ifc.calibrating:
            with torch.set_grad_enabled(grad): ifc.set(build_state(net, xs, g, grid, a.arm, ci if sci is None else sci, grad, None, lat if a.iface == 'seq' else None), 'clip %d' % ci)
            if a.iface == 'seq' and tag: seqM[tag].append(ifc.seq.last_M)
        try: pv, _ = ifc.forward(rig.noised(x0, eps, sig_v), sig_a * na_, sig_v, sig_a, grad)
        finally: ifc.clear()
        return (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean(-1).view(NFU, P)

    @torch.no_grad()
    def eval_fm(idx, mode='own', tag=None):
        """-> (clips, sigmas, 3): mean error over all / moving / other future tokens; noise fixed by (clip, sigma), the same in every arm and in render.py"""
        o = np.full((len(idx), len(SIG), 3), np.nan); gen = torch.Generator(device=dev)
        for i, ci in enumerate(idx):
            ci = int(ci); sci = int(idx[(i + len(idx) // 2) % len(idx)]) if mode == 'shuf' else None; mk = mov(ci)
            for j, sg in enumerate(SIG):
                gen.manual_seed(HR.eval_seed(ci, j)); err = fm(ci, sg, gen, sci, base=mode == 'base', tag=tag if j == 0 else None)
                o[i, j] = [float(err.mean()), float(err[mk].mean()) if bool(mk.any()) else np.nan, float(err[~mk].mean())]
        return o
    summ = lambda o: {('s%.2f' % sg): dict(zip(('all', 'mov', 'rest'), [round(float(x), 6) for x in np.nanmean(o[:, j], 0)])) for j, sg in enumerate(SIG)}

    res = dict(name=a.name, args=vars(a), sizes={k: len(v) for k, v in sp.items()}, sigmas=SIG, clips_val=[int(i) for i in sp['val']], clips_test=[int(i) for i in sp['test_id']],
               state_test_before=None, state_test_after=None)
    lf = open(out + '/log.jsonl', 'a'); t0 = time.time(); gen = torch.Generator(device=dev).manual_seed(a.seed * 7919 + 5)
    # ---------------- calibration of the input statistics (base H3, no injection): render.py's 16 forwards
    ifc.calib_begin(); cg = torch.Generator(device=dev).manual_seed(12345); ids = sp['train'][:: max(1, len(sp['train']) // 16)][:16]
    with torch.no_grad():
        for i, ci in enumerate(ids): uu = 0.02 + 0.96 * (i + 0.5) / len(ids); fm(int(ci), VSHIFT * uu / (1 + (VSHIFT - 1) * uu), cg)
    ifc.calib_end()
    pa = [p for p in ifc.parameters() if p.requires_grad]; pn = [p for p in net.parameters() if p.requires_grad]
    res['params_iface'] = sum(p.numel() for p in pa); res['params_net'] = sum(p.numel() for p in pn)
    log('interface %s / %s: trainable interface %.2f M, extractor %.2f M' % (a.iface, a.arm, res['params_iface'] / 1e6, res['params_net'] / 1e6))
    opt = torch.optim.AdamW([dict(params=pa, lr=a.lr)] + ([dict(params=pn, lr=a.lr_dyn)] if pn else []), weight_decay=a.wd); warm = min(100, max(1, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))
    vb = eval_fm(sp['val'], 'base'); res['val_base'] = summ(vb); v0 = eval_fm(sp['val'], tag='val'); res['val_step0'] = summ(v0)
    log('val base  ', json.dumps(res['val_base'])); log('val step 0', json.dumps(res['val_step0']))
    dz = float(np.nanmax(np.abs(v0 - vb) / vb)); res['step0_vs_base_maxrel'] = dz; log('step 0 vs base: max relative difference of the per-clip errors %.3g' % dz)
    if a.iface != 'seq': assert dz < 5e-3, 'a zero-initialised interface changed the base H3 at step 0 (max relative difference %.3g)' % dz

    # ---------------- training (render.py's loop)
    tr = sp['train']; perm = []; acc = {}; cgen = torch.Generator().manual_seed(a.seed); tl = time.time(); nograd = 0; sps = []
    for s in range(a.steps):
        if not perm: perm = [int(tr[i]) for i in torch.randperm(len(tr), generator=cgen)]
        ci = perm.pop(); u = min(max(float(torch.rand((), device=dev, generator=gen)), 0.02), 0.98); sig = VSHIFT * u / (1 + (VSHIFT - 1) * u)
        err = fm(ci, sig, gen, grad=True, tag='train'); loss = err.mean(); parts = dict(fm=float(loss), sigma=sig)
        if not torch.isfinite(loss): log('non-finite loss at step', s, parts); res['nonfinite_step'] = s; break
        opt.zero_grad(set_to_none=True)
        if loss.requires_grad:
            loss.backward(); torch.nn.utils.clip_grad_norm_(pa, 1.0)
            if pn: torch.nn.utils.clip_grad_norm_(pn, 1.0)
            opt.step()
        else: nograd += 1; assert a.iface == 'seq', 'no gradient'          # seq: a clip without moving material has no extra row
        sched.step()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        acc['n'] = acc.get('n', 0) + 1
        if (s + 1) % a.log_every == 0 or s + 1 == a.steps:
            sps.append((time.time() - tl) / acc['n'])
            rec = dict(step=s + 1, sec=round(time.time() - t0), s_per_step=round(sps[-1], 2), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                       **{k: round(v / acc['n'], 5) for k, v in acc.items() if k != 'n'})
            if a.iface == 'seq': rec['M'] = round(float(np.mean(seqM['train'][-acc['n']:])), 1); rec['nograd'] = nograd
            if ifc.lg is not None: rec['gate'] = round(float(ifc.lg.exp()), 4)
            if (s + 1) % a.val_every == 0 or s + 1 == a.steps: rec['val'] = summ(eval_fm(sp['val']))
            lf.write(json.dumps(rec) + '\n'); lf.flush(); log(json.dumps(rec)); acc = {}; tl = time.time()

    # ---------------- final evaluation
    te = eval_fm(sp['test_id'], tag='test'); res['test'] = summ(te); res['test_clip'] = np.round(te, 6).tolist(); res['val_final'] = summ(eval_fm(sp['val']))
    ts_ = eval_fm(sp['test_id'], 'shuf'); res['test_shuf'] = summ(ts_); res['test_shuf_clip'] = np.round(ts_, 6).tolist()
    tb = eval_fm(sp['test_id'], 'base'); res['test_base'] = summ(tb); res['test_base_clip'] = np.round(tb, 6).tolist()
    if a.iface == 'seq':
        mm = lambda v: float(np.mean(v)) if v else 0.0
        res['seq'] = dict(train_mean=mm(seqM['train']), train_max=int(max(seqM['train'] or [0])), test_mean=mm(seqM['test']), test_max=int(max(seqM['test'] or [0])), val_M=seqM['val'][:len(sp['val'])],
                          nograd=nograd, capped=ifc.seq.ncap, gate_final=float(ifc.lg.exp()) if ifc.lg is not None else None, rows_base=rig.S)
    torch.save(dict(iface=ifc.state_dict(), net=net.state_dict(), args=vars(a)), out + '/ckpt.pt')
    if sps: res['s_per_step'] = round(float(np.median(sps)), 3)
    res['sec'] = round(time.time() - t0); res['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    if a.limit:                                                                                       # smoke runs: the checkpoint must rebuild the same arm
        st2 = IfState(rig, out + '/ckpt.pt', a.cache, g, spf['train']); ci = int(sp['test_id'][0]); ge = torch.Generator(device=dev).manual_seed(HR.eval_seed(ci, 0))
        x0 = lat(ci); eps, na_ = rig.draw(ge); sa = rig.audio_sigma(SIG[0]); Dj = st2.arm(ci); pv, _ = st2.forward(rig, rig.noised(x0, eps, SIG[0]), sa * na_, SIG[0], sa); st2.disarm()
        e2 = float((pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean()); res['reload_check'] = [e2, float(te[0, 0, 0])]
        assert Dj.shape == (TRO, P, 2) and abs(e2 - te[0, 0, 0]) < 1e-3 * abs(te[0, 0, 0]) + 1e-7, ('IfState does not reproduce the trained arm', e2, te[0, 0, 0])
        log('reload check passed: %.6f vs %.6f' % (e2, te[0, 0, 0]))
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    log('RESULT %s test fm' % a.name, json.dumps(res['test']), 'shuf', json.dumps(res['test_shuf']), 'base', json.dumps(res['test_base']))
    log('RUN_DONE', a.name)


if __name__ == '__main__':
    main()
