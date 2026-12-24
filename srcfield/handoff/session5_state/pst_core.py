#!/usr/bin/env python3
"""pst_core.py -- session 5: Physical State Tokens (PST) inside MiniMax-H3, the STATE PATHWAY (design: handoff/review/state_design.md §3).

What runs where (one clip):
  mirror   M = the context as H3 itself represents it, computed ONCE per clip with a clip-fixed noise draw (eps_M, never the sampling
           noise): mode 's1' = the official layout at sigma = 1 (future rows = eps_M, text, audio; the regime of every sigma-1 probe of
           EXPERIMENTS.md), mode 'ctx' = the 5 context latents alone, mode 'none' = no memory. Only the K / V of the CONTEXT rows at every
           block are kept (frozen H3 weights, no adapter): M depends on (context latents, eps_M) and nothing else -- not on sigma, not on
           the sampling noise, not on future frames (they enter at sigma = 1 with weight 0, and are not even passed in).
  S rows   one row per (body, k), k = 0 the anchor at the last context latent, k = 1..27 the future latents (rotary time of that latent,
           rotary place = the body's current position estimate p_hat). Content = centre-token appearance of the body (block-0 embedding of
           the context, constant) + emb_rms * (type + time + identity code + U(LN(h_prev)) + [k = 0] W_a(kinematics)).
           They run through H3's OWN blocks 1..max(read) with an S-only adapter (LoRA_S) that touches S rows only; keys of an S row:
           every M row + the S rows of ALL bodies at k' in [k - win + 1, k] (Markov window: across bodies = interaction, along k =
           evolution in physical time). M rows never see S rows (they are finished before the S pass).
  readout  the S rows after blocks `read` -> per-channel standardisation -> h (DH = 256, the carried state) -> r = (displacement at the 4
           frames the latent stands for, velocity, 'left its place' logit, log depth ratio). Displacement is residual to the row's input
           position: refinement round n corrects round n - 1.
  carried  C = (h, p_hat) is refined N_ref times BEFORE any denoising step and is then fixed (state_design.md §3.5): 'fixed across
           denoising steps'. C is a function of (M, kinematics, C_prev) only, so 'interleaved' refinement inside the sampler gives the
           same C bit for bit; 'corrected from the rendered video' (ablation M1) is NOT implemented here.
The functions are generic over a MiniMaxH3Transformer3DModel T and a layout dict, so the CPU self-test runs them on a tiny random H3."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

NC, NL, P, NFU, TRO = 5, 32, 252, 27, 90
GH, GW = 12, 21
NK = NFU + 1                       # S rows per body
NSLOT = 4                          # displacement slots per row: the frames f1 - 3 .. f1 the latent stands for
CTX_T = 0.999
OFF = [0, 4, 8, 12, 16]
EVF = list(range(4, 89, 4))        # the 22 scored frames of train_dyn.score
NOUT = 2 * NSLOT + 2 + 1 + 1       # dp (4 x 2), velocity (2), left logit (1), log depth ratio (1)
NKIN = 10                          # kinematics = probe_h3 'aux': hist / 2 (4 x 2) + q / (GW, GH)


def tf(k): return 17 * (k // 5) + OFF[k % 5]


def rows_frames():
    """copy of motw.rows_frames (asserted equal in the self-tests): [(f0, f1)] per future latent, frames 1..90"""
    o = []
    for k in range(NC, NL):
        f1 = tf(k) - 16; f0 = f1 if k % 5 == 0 else f1 - 3; o.append((f0, f1))
    return o


RF = rows_frames()
F1 = [0] + [f1 for _, f1 in RF]                                    # F1[k]: the frame row k stands for (k = 0: frame 0 = clip frame 16)
FR_ROW = torch.zeros(TRO, dtype=torch.long); FR_SLOT = torch.zeros(TRO, dtype=torch.long)
for _j, (_f0, _f1) in enumerate(RF):
    for _f in range(_f0, _f1 + 1): FR_ROW[_f - 1] = _j + 1; FR_SLOT[_f - 1] = _f - (_f1 - NSLOT + 1)
assert int(FR_ROW.min()) == 1 and int(FR_SLOT.min()) >= 0 and int(FR_SLOT.max()) == NSLOT - 1 and F1[-1] == TRO
EVI = [f - 1 for f in EVF]


def clean_t():
    """the context rows' timestep exactly as h3rig.Rig.forward computes it (float32 1 - (1 - CTX_T))"""
    sr = torch.tensor([1.0 - CTX_T], dtype=torch.float32); return 1.0 - sr


# ------------------------------------------------------------------ masks
def s_mask(nb, nm, win=3, causal='markov', dev='cpu'):
    """(nb * NK, nm + nb * NK) bool, True = may attend. Row order of S: b * NK + k. Every S row sees all nm memory rows; among S rows:
    markov = k' in [k - win + 1, k] of every body, full = k' <= k, bidir = everything (a LEAKING variant, only for the self-test)"""
    k = torch.arange(NK, device=dev).repeat(nb); dk = k[:, None] - k[None, :]
    if causal == 'markov': ss = (dk >= 0) & (dk < win)
    elif causal == 'full': ss = dk >= 0
    else: assert causal == 'bidir', causal; ss = torch.ones_like(dk, dtype=torch.bool)
    return torch.cat([torch.ones(nb * NK, nm, dtype=torch.bool, device=dev), ss], 1)


# ------------------------------------------------------------------ S-only adapter
def lora_lin(mod, x, ad=None):
    """the FROZEN base of mod (an nn.Linear, or the .base of a render LoRALinear: the render adapter never acts on S / M rows) plus the
    S-pathway adapter ad = (A, B, scale), the formula of lora_render.LoRALinear"""
    base = getattr(mod, 'base', mod); y = base(x)
    if ad is not None: A, B, sc = ad; y = y + (((x.float() @ A.t()) @ B.t()) * sc).to(y.dtype)
    return y


class LoRAS(nn.Module):
    """rank-r adapters on to_q / to_k / to_v / to_out.0 of blocks 0..nblk-1, applied to S rows only (B zero-initialised: identity at start)"""
    PROJ = ('q', 'k', 'v', 'o')

    def __init__(self, blocks, nblk, r, alpha):
        super().__init__(); self.r, self.nblk, self.sc = r, nblk, (alpha / r if r else 0.0); self.A = nn.ParameterList(); self.B = nn.ParameterList()
        if r == 0: return
        for l in range(nblk):
            at = blocks[l].attn
            for p in self.PROJ:
                base = getattr(self._mod(at, p), 'base', self._mod(at, p)); dev = base.weight.device
                A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev)); nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                self.A.append(A); self.B.append(nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev)))

    @staticmethod
    def _mod(at, p): return at.to_out[0] if p == 'o' else getattr(at, 'to_' + p)

    def get(self, l):
        if self.r == 0: return {}
        i = 4 * l; return {p: (self.A[i + j], self.B[i + j], self.sc) for j, p in enumerate(self.PROJ)}


# ------------------------------------------------------------------ H3 block pieces
def _rot():
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
    return _apply_rotary_emb


def block_mod(blk, temb, row=0):
    """the six AdaLN tensors (1, HD) of timestep row `row` of temb, video tag (0): what MiniMaxH3TransformerBlock selects per row"""
    return [m[3 * row:3 * row + 1] for m in blk.adaln_proj(temb)]


def time_emb(T, ts):
    """T's shared timestep embedding for the timesteps ts (n,) (MiniMaxH3Transformer3DModel.forward, step 2)"""
    from diffusers.models.modeling_utils import get_parameter_dtype
    dev = next(T.parameters()).device; e = T.time_proj(ts.to(dev)); return T.time_embedder(e.to(get_parameter_dtype(T.time_embedder)))


def kv_mem(blk, h, mod, rope):
    """keys (rotary applied) and values of memory rows h (1, n, HD) at this block, frozen weights -> ((1, n, H, D), (1, n, H, D))"""
    at = blk.attn; assert not at.fused_projections; sm, cm = mod[0], mod[1]; nx = blk.norm1(h) * (1.0 + cm) + sm
    k = at.norm_k(lora_lin(at.to_k, nx).unflatten(-1, (at.heads, -1))); v = lora_lin(at.to_v, nx).unflatten(-1, (at.heads, -1))
    return _rot()(k, *rope), v


def s_block(blk, x, kv, mod, rope, mask, ad, qchunk=0):
    """MiniMaxH3TransformerBlock.forward for the S rows x (1, nS, HD) only, with the memory keys / values kv prepended (or None) and the
    boolean mask (nS, nm + nS). ad: the S adapter of this block ({} = frozen). qchunk > 0 splits the queries (exact; no-grad use)."""
    at = blk.attn; sm, cm, gm, sf, cf, gf = mod; rot = _rot(); H = at.heads
    nx = blk.norm1(x) * (1.0 + cm) + sm
    q = at.norm_q(lora_lin(at.to_q, nx, ad.get('q')).unflatten(-1, (H, -1))); k = at.norm_k(lora_lin(at.to_k, nx, ad.get('k')).unflatten(-1, (H, -1)))
    v = lora_lin(at.to_v, nx, ad.get('v')).unflatten(-1, (H, -1)); q = rot(q, *rope); k = rot(k, *rope)
    if kv is not None: k = torch.cat([kv[0], k], 1); v = torch.cat([kv[1], v], 1)
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2); assert mask.shape == (x.shape[1], kt.shape[2]), (mask.shape, x.shape, kt.shape)
    if qchunk and x.shape[1] > qchunk:
        o = torch.cat([F.scaled_dot_product_attention(qt[:, :, i:i + qchunk], kt, vt, attn_mask=mask[None, None, i:i + qchunk]) for i in range(0, x.shape[1], qchunk)], 2)
    else: o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask[None, None])
    o = lora_lin(at.to_out[0], o.transpose(1, 2).flatten(2, 3).type_as(q), ad.get('o')); x = x + gm * o
    nx = blk.norm2(x) * (1.0 + cf) + sf
    return x + gf * blk.ff(nx)


def render_lora_scale(T, s):
    """set the scale of every render LoRALinear (lora_render.inject) in T; returns the old scales (to restore). Used so that the mirror
    pass is the FROZEN H3 even when a render adapter is injected (P series). Only for no-grad passes."""
    old = []
    for blk in T.transformer_blocks:
        for m in blk.modules():
            if hasattr(m, 'base') and hasattr(m, 'scale') and hasattr(m, 'A'): old.append((m, m.scale)); m.scale = s
    return old


def restore_scale(old):
    for m, sc in old: m.scale = sc


# ------------------------------------------------------------------ mirror (context memory)
def geometry(lay, vs):
    """rotary geometry of the video rows: per-latent time, and h / w origin and unit per token (the checks of dit_carry.Carry.__init__)"""
    vp = lay['position_ids'][vs:vs + NL * P].double().view(NL, GH, GW, 3)
    assert bool((vp[..., 0] == vp[:, :1, :1, 0]).all()) and bool((vp[..., 1] == vp[:1, :, :1, 1]).all()) and bool((vp[..., 2] == vp[:1, :1, :, 2]).all()), 'video position ids are not (t, h, w)'
    hh, ww, tt = vp[0, :, 0, 1], vp[0, 0, :, 2], vp[:, 0, 0, 0]
    return dict(tt=[float(t) for t in tt], h0=float(hh[0]), w0=float(ww[0]), uh=float((hh[-1] - hh[0]) / (GH - 1)), uw=float((ww[-1] - ww[0]) / (GW - 1)))


def s_positions(ph, geo):
    """ph (B, NK, 2) body positions in token units (x, y; token centre at index + 0.5) -> rotary (B * NK, 3) float32"""
    B = ph.shape[0]; t = torch.tensor([geo['tt'][NC - 1 + k] for k in range(NK)], device=ph.device, dtype=torch.float32)
    pos = torch.stack([t[None].expand(B, NK), geo['h0'] + (ph[..., 1] - 0.5) * geo['uh'], geo['w0'] + (ph[..., 0] - 0.5) * geo['uw']], -1)
    return pos.reshape(B * NK, 3).float()


@torch.no_grad()
def mirror(T, lay, x0_ctx, eps, na, prm, mode, nblk, sig_a1=1.0):
    """the context memory of one clip: dict(kv = [(K, V)] per block 0..nblk-1 of the CONTEXT rows or None, h0 = their block-0 input
    (NC P, HD), cap = {l: input of block l (0-based; = h3rig.Rig.tap block l + 1) on the context rows} for l in lay['_cap'] (parity checks)).
    x0_ctx (NC P, 96) clean context rows; eps (NL P, 96), na (audio rows, 32): the clip-fixed noise draw; prm: text embeddings input.
    s1: the official packed layout at video sigma 1 (Rig.forward(video, audio, 1, sig_a(1))); the future rows are eps itself."""
    from diffusers.models.modeling_utils import get_parameter_dtype
    vs = lay['vs']; dev = x0_ctx.device; held = CTX_T * x0_ctx + (1.0 - CTX_T) * eps[:NC * P]; bdt = next(T.transformer_blocks.parameters()).dtype
    h0 = T.proj_in(held[None].to(get_parameter_dtype(T.proj_in)))[0].to(bdt)                     # the block-0 input of the context rows (cast as in T.forward)
    out = dict(kv=None, h0=h0, cap={}); cap = set(lay.get('_cap', ()))
    if mode == 'none': return out
    if mode == 'ctx':
        pos = lay['position_ids'][vs:vs + NC * P]; rope = T.rope(pos); ts = clean_t().to(dev); temb = time_emb(T, ts)
        h = h0[None].clone()
        ada = torch.zeros(NC * P, dtype=torch.long, device=dev); kv = []; row = 0; ropec = rope; sl = slice(0, NC * P)
    else:
        assert mode == 's1', mode
        S = lay['position_ids'].shape[0]; vi, ai = lay['vi_cpu'], lay['ai_cpu']
        video = torch.cat([held, eps[NC * P:]], 0)                                                    # sigma 1: (1 - 1) x0 + 1 eps; x0's future is never passed in
        sr = torch.full((NL * P, 1), 1.0, device=dev); sr[:NC * P] = 1.0 - CTX_T
        rt = torch.full((S,), 1.0 - 1.0, dtype=torch.float32); rt[vi] = (1.0 - sr[:, 0]).cpu(); rt[ai] = 1.0 - float(sig_a1)
        ts, tix = torch.unique(rt, sorted=True, return_inverse=True); ts, tix = ts.to(dev), tix.to(dev)
        rope = T.rope(lay['position_ids']); temb = time_emb(T, ts)
        ve = T.proj_in(video[None].to(get_parameter_dtype(T.proj_in))); ae = T.audio_proj_in((sig_a1 * na)[None].to(get_parameter_dtype(T.audio_proj_in)))
        te = T.token_refiner(T.context_embedder(prm.to(get_parameter_dtype(T.context_embedder))))
        h = te.new_zeros((1, S, te.shape[-1])).index_copy(1, lay['text_indices'], te).index_copy(1, lay['video_indices'], ve.to(te.dtype)).index_copy(1, lay['audio_indices'], ae.to(te.dtype))
        ada = tix * 3 + lay['token_tags']; kv = []; sl = slice(vs, vs + NC * P); ropec = (rope[0][sl], rope[1][sl])
        row = int(tix[vs]); assert bool((tix[sl] == row).all()) and abs(float(ts[row]) - float(clean_t())) < 1e-7, 'context rows are not at the clean timestep'
    for l in range(nblk):
        blk = T.transformer_blocks[l]
        if l in cap: out['cap'][l] = h[0, sl].detach().float().clone()
        kv.append(kv_mem(blk, h[:, sl], block_mod(blk, temb, row), ropec))
        if l + 1 < nblk or (nblk in cap): h = blk(h, temb, ada, rope)
    if nblk in cap: out['cap'][nblk] = h[0, sl].detach().float().clone()
    out['kv'] = kv; return out


# ------------------------------------------------------------------ the trainable state pathway
class SPath(nn.Module):
    def __init__(self, T, read=(36, 42), r=16, alpha=16.0, dh=256, win=3, causal='markov', s_app='centre', nid=512, seed=0):
        super().__init__(); HD = int(T.transformer_blocks[0].norm1.weight.shape[0]); dev = next(T.parameters()).device
        self.read = sorted(int(x) for x in read); self.nblk = self.read[-1]; self.win, self.causal, self.s_app, self.dh, self.HD = win, causal, s_app, dh, HD
        assert self.nblk <= len(T.transformer_blocks) and s_app in ('centre', 'none') and causal in ('markov', 'full', 'bidir')
        self.lora = LoRAS(T.transformer_blocks, self.nblk, r, alpha)
        f32 = dict(device=dev, dtype=torch.float32)
        self.typ = nn.Parameter(torch.zeros(HD, **f32)); self.tk = nn.Parameter(torch.zeros(NK, HD, **f32)); self.cid = nn.Parameter(torch.tensor(0.25, **f32))
        self.hln = nn.LayerNorm(dh).to(dev); self.U = nn.Linear(dh, HD).to(dev); self.Wa = nn.Linear(NKIN, HD).to(dev)
        for m in (self.U, self.Wa): nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        g = torch.Generator().manual_seed(1000 + seed); e = torch.randn(nid, HD, generator=g); self.register_buffer('eid', (e / e.pow(2).mean(1, keepdim=True).sqrt()).to(dev))
        nr = len(self.read); self.register_buffer('emb_rms', torch.ones((), **f32)); self.register_buffer('ch_mu', torch.zeros(nr, HD, **f32)); self.register_buffer('ch_sd', torch.ones(nr, HD, **f32))
        self.register_buffer('kin_mu', torch.zeros(NKIN, **f32)); self.register_buffer('kin_sd', torch.ones(NKIN, **f32)); self.register_buffer('calibrated', torch.zeros((), **f32))
        dp = 192; self.proj = nn.ModuleList([nn.Linear(HD, dp) for _ in self.read]).to(dev); self.rln = nn.LayerNorm(dp * nr).to(dev)
        self.mlp = nn.Sequential(nn.Linear(dp * nr, 512), nn.GELU(), nn.Linear(512, dh)).to(dev); self.hn = nn.LayerNorm(dh).to(dev); self.head = nn.Linear(dh, NOUT).to(dev)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias); self._mods = None; self._T = [T]

    # groups for the optimiser: adapters / everything else
    def groups(self): return [p for p in self.lora.parameters()], [p for n, p in self.named_parameters() if not n.startswith('lora.')]

    def mods(self):
        if self._mods is None:
            T = self._T[0]
            with torch.no_grad(): temb = time_emb(T, clean_t()); self._mods = [[m.detach() for m in block_mod(T.transformer_blocks[l], temb, 0)] for l in range(self.nblk)]
        return self._mods

    def s_input(self, base, kin, hprev, perm):
        """base (B, HD) appearance (or None), kin (B, NKIN) raw, hprev (B, NK, dh) float or None, perm (B,) identity-code rows -> (1, B NK, HD)"""
        B = kin.shape[0]; dev = kin.device; kn = (kin - self.kin_mu) / self.kin_sd
        hp = hprev if hprev is not None else torch.zeros(B, NK, self.dh, device=dev)
        z = self.typ[None, None] + self.tk[None] + self.cid * self.eid[perm][:, None] + self.U(self.hln(hp))
        z = torch.cat([z[:, :1] + self.Wa(kn)[:, None], z[:, 1:]], 1) * self.emb_rms
        if base is not None and self.s_app == 'centre': z = z + base.float()[:, None]
        dt = next(self._T[0].transformer_blocks.parameters()).dtype
        return z.reshape(1, B * NK, self.HD).to(dt)

    def run_blocks(self, x, kv, rope, mask, grad, qchunk=0):
        T = self._T[0]; taps = []; mods = self.mods()
        for l in range(self.nblk):
            blk = T.transformer_blocks[l]; kvl = kv[l] if kv is not None else None; ad = self.lora.get(l)
            if grad: x = checkpoint(s_block, blk, x, kvl, mods[l], rope, mask, ad, 0, use_reentrant=False)
            else: x = s_block(blk, x, kvl, mods[l], rope, mask, ad, qchunk)
            if l + 1 in self.read: taps.append(x[0])
        return taps

    def readout(self, taps):
        z = [self.proj[i]((t.float() - self.ch_mu[i]) / self.ch_sd[i]) for i, t in enumerate(taps)]
        h = self.mlp(self.rln(torch.cat(z, -1))); return h, self.head(self.hn(h))

    def s_pass(self, mem, base, kin, perm, hprev, ph, geo, grad=False, qchunk=0, ret_taps=False):
        """one refinement round -> h (B, NK, dh), raw outputs (B, NK, NOUT); ph (B, NK, 2) the positions the rows sit at"""
        T = self._T[0]; B = kin.shape[0]; dev = kin.device; kv = mem['kv'] if mem is not None else None; nm = kv[0][0].shape[1] if kv is not None else 0
        with torch.set_grad_enabled(grad):
            x = self.s_input(base, kin, hprev, perm); rope = T.rope(s_positions(ph, geo)); mask = s_mask(B, nm, self.win, self.causal, dev)
            taps = self.run_blocks(x, kv, rope, mask, grad, qchunk)
            if ret_taps: return taps
            h, o = self.readout(taps)
        return h.view(B, NK, self.dh), o.view(B, NK, NOUT)

    @torch.no_grad()
    def calibrate(self, tap_lists):
        """tap_lists: [taps of one S pass with the initial parameters] -> per-channel mean / sd of the S rows at the read blocks (sd clamped
        as train_dyn.Feat: a few H3 channels are orders of magnitude larger than the rest)"""
        nr = len(self.read); cat = [torch.cat([t[i].float() for t in tap_lists], 0) for i in range(nr)]
        for i in range(nr):
            mu = cat[i].mean(0); sd = cat[i].std(0); self.ch_mu[i] = mu; self.ch_sd[i] = sd.clamp(min=1e-2 * float(sd.median()) + 1e-8)
        self.calibrated.fill_(1.0)

    @torch.no_grad()
    def set_static(self, emb_rms, kin_mu, kin_sd):
        self.emb_rms.fill_(float(emb_rms)); self.kin_mu.copy_(kin_mu); self.kin_sd.copy_(kin_sd.clamp(min=1e-3))


def decode(o, ph_in, q, clamp=6.0):
    """raw outputs o (B, NK, NOUT), the positions the rows sat at ph_in (B, NK, 2), anchors q (B, 2) ->
    dp (B, NK, NSLOT, 2) displacement from q, vel (B, NK, 2), left (B, NK), ddep (B, NK), ph_out (B, NK, 2) (k = 0 stays at q)"""
    B = o.shape[0]; base = (ph_in - q[:, None])[:, :, None]; dp = base + o[..., :2 * NSLOT].view(B, NK, NSLOT, 2)
    ph = q[:, None] + dp[:, :, NSLOT - 1]; ph = torch.cat([q[:, None], ph[:, 1:]], 1)
    lo = torch.tensor([-clamp, -clamp], device=o.device); hi = torch.tensor([GW + clamp, GH + clamp], device=o.device)
    return dp, o[..., 2 * NSLOT:2 * NSLOT + 2], o[..., 2 * NSLOT + 2], o[..., 2 * NSLOT + 3], torch.maximum(torch.minimum(ph, hi), lo)


def frames_of(dp):
    """dp (B, NK, NSLOT, 2) -> (B, 90, 2): frame f from row FR_ROW[f - 1], slot FR_SLOT[f - 1]"""
    return dp[:, FR_ROW.to(dp.device), FR_SLOT.to(dp.device)]


def clip_loss(dp, vel, left, ddep, tg, w):
    """the per-clip loss (every term a mean over this clip's selected bodies). tg: D (B, 90, 2) held displacement (train_dyn.held_d),
    val (B, 90), dep (B, 91) metres (0 unknown), still (B,) bool = context speed v0 <= 0.015 (context only). -> total, parts"""
    D, val, dep, still = tg['D'], tg['val'], tg['dep'], tg['still']; dev = dp.device; f1 = torch.tensor(F1[1:], device=dev)
    pf = frames_of(dp); Lt = F.huber_loss(pf, D)                                                   # every frame 1..90, held after leaving (= probe_h3 Ytr)
    Df = D[:, f1 - 1]; vm = val[:, f1 - 1]; mv = (Df.norm(dim=-1) > 0.5).float(); sm = (vm & still[:, None]).float()
    Ll = (F.binary_cross_entropy_with_logits(left[:, 1:], mv, reduction='none') * sm).sum() / sm.sum().clamp(min=1)
    Dp = torch.where((f1 > 1)[None, :, None], D[:, (f1 - 2).clamp(min=0)], torch.zeros_like(Df)); vp_ok = vm & torch.where(f1 > 1, val[:, (f1 - 2).clamp(min=0)], torch.ones_like(vm))
    vt = (Df - Dp) * 4.0; vmf = vp_ok.float(); Lv = (F.huber_loss(vel[:, 1:], vt, reduction='none').sum(-1) * vmf).sum() / vmf.sum().clamp(min=1)
    d0 = dep[:, :1]; dk = dep[:, f1]; dm = ((d0 > 0) & (dk > 0)).float(); dt = torch.log(dk.clamp(min=1e-6) / d0.clamp(min=1e-6)) * dm
    Ld = (F.huber_loss(4.0 * ddep[:, 1:], 4.0 * dt, reduction='none') * dm).sum() / dm.sum().clamp(min=1)
    tot = Lt + w['left'] * Ll + w['vel'] * Lv + w['dep'] * Ld
    return tot, dict(traj=float(Lt), left=float(Ll), vel=float(Lv), dep=float(Ld))


# ------------------------------------------------------------------ the matched kinematic control (no H3)
class KAtt(nn.Module):
    def __init__(s, d, h): super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)

    def forward(s, x, pos=None):
        N, T_, d = x.shape; q, k, v = s.qkv(x).view(N, T_, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        if pos is not None: q, k = _rope1(q, pos), _rope1(k, pos)
        return s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(N, T_, d))


def _rope1(x, pos):
    d = x.shape[-1]; fr = 1.0 / (100.0 ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)); a = pos.float()[:, None] * fr[None]; c, s = a.cos(), a.sin(); x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class KBlk(nn.Module):
    """probe_h3.STBlk: attention along time within a body (rotary), then across the bodies at the same time, then an MLP (one clip)"""
    def __init__(s, d, h):
        super().__init__(); s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d); s.ta, s.sa = KAtt(d, h), KAtt(d, h)
        s.m = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(s, x, pos):
        x = x + s.ta(s.n1(x), pos); x = x + s.sa(s.n2(x).transpose(0, 1)).transpose(0, 1); return x + s.m(s.n3(x))


class KinNet(nn.Module):
    """the same rows (body x NK), the same inputs as the S anchor (standardised kinematics, no image), the same outputs and loss: the
    setst-style head trained on the same clip stream. It answers 'what do kinematics + interaction give with this exact pipeline'."""
    def __init__(s, d=256, nb=3):
        super().__init__(); s.inp = nn.Sequential(nn.Linear(NKIN, 512), nn.GELU(), nn.Linear(512, d)); s.tk = nn.Parameter(torch.randn(NK, d) * 0.02)
        s.blk = nn.ModuleList([KBlk(d, 4) for _ in range(nb)]); s.nf = nn.LayerNorm(d); s.out = nn.Linear(d, NOUT); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)

    def forward(s, kn):
        e = s.inp(kn); x = e[:, None] + s.tk[None]; pos = torch.arange(NK, device=kn.device).float()
        for b in s.blk: x = b(x, pos)
        return s.out(s.nf(x))


# ------------------------------------------------------------------ bodies, metrics
def select_bodies(qm, v0, cap, gen):
    """CONTEXT ONLY: every valid body if at most cap; otherwise the cap // 2 fastest at the last context frame (v0) and a random draw of the
    rest. qm, v0 (Q,) on any device; gen: a CPU generator. -> sorted LongTensor of body indices (CPU)"""
    ix = qm.nonzero()[:, 0].cpu()
    if cap <= 0 or len(ix) <= cap: return ix
    vv = v0.cpu()[ix]; order = torch.argsort(vv, descending=True, stable=True); fast = ix[order[:cap // 2]]; rest = ix[order[cap // 2:]]
    pick = rest[torch.randperm(len(rest), generator=gen)[:cap - len(fast)]]; return torch.sort(torch.cat([fast, pick])).values


def auc(score, pos):
    """rank AUC (ties count half), score / pos 1-d tensors"""
    s = score.double().cpu(); p = pos.bool().cpu(); npos, nneg = int(p.sum()), int((~p).sum())
    if npos == 0 or nneg == 0: return float('nan')
    r = torch.empty_like(s); o = torch.argsort(s); sv = s[o]; i = 0; n = len(s)
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0; i = j + 1
    return float((r[p].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
