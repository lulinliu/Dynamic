#!/usr/bin/env python3
"""pst_render.py -- session 5: the RENDER side of the P series (state_design.md §3.1, §3.6, §4.1). Nothing here changes a shared file.

  RenderH3.forward  the packed H3 forward of h3rig.Rig.forward, written out (so that it can carry two additions), returning the video output:
                    (a) R rows appended to the sequence, the carrier mechanism of dit_carry.Carry (content = H3's block-0 embedding of a context
                        token + a type vector + an optional per-row injection U_R(inj), clean timestep, video tag, own rotary position);
                    (b) skv: per block, keys / values of the STATE rows (from the state pathway's S pass, pst_core.SPath.run_blocks(ret_kv))
                        that every render query may attend to -- the video reads the internal state directly (arm P3'). The state rows
                        themselves never attend to the video (they are not in this sequence), so nothing flows from the noisy video back
                        into the state.
                    The extra keys reach the attention through MiniMaxH3TransformerBlock's attention_mask argument, which KVProc (installed on
                    every block) interprets; h3rig's activation checkpointing passes that argument to the recomputation unchanged.
  rrows             the R rows of a clip: EVERY valid body (static ones too), for each future latent k = 1..27: its frame-16 tokens (own16:
                    the body with >= 25 % of the token's 32 x 32 px in the frame-16 instance mask; a body with no such token: its centre token;
                    a body with more than MAXTOK tokens -- floors, ramps -- one row at its centre token), each moved by the body's
                    displacement p_hat(k) - q. Rows that leave the picture are dropped (dit_carry.Carry.rows). Positions are the arm's own state.
  EPhys             the pixel-free posterior encoder of P3 / P3': per (body, k) the TRUE per-row physics (4-frame displacement, velocity,
                    'left its place', log depth ratio, validity) + the context kinematics at k = 0 -> h* (DH). Causal along k, all bodies
                    attend to each other at each k. Never sees a pixel, so the posterior state cannot be a texture cache.
  Arms (inj): P1 none | P2 r = the 12 explicit read-outs | P3 h (256) on the R rows | P3' no injection, the video attends to the state rows.
"""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import pst_core as PC
from pst_core import NC, NL, P, NK, GH, GW, CTX_T

MAXTOK = 60
NR = 12                                   # explicit read-out per row: dp slots (8), velocity (2), sigmoid(left) (1), log depth ratio (1)


class KVProc:
    """MiniMaxH3AttnProcessor + optional extra keys / values: attention_mask = ('kv', K (1, n, H, D) rotated, V (1, n, H, D)) or None"""
    def __init__(self, orig): self.orig = orig

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if attention_mask is None: return self.orig(attn, hidden_states, rotary_emb, None)
        tag, eK, eV = attention_mask; assert tag == 'kv' and not attn.fused_projections
        H = attn.heads; q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (H, -1))); k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (H, -1)))
        v = attn.to_v(hidden_states).unflatten(-1, (H, -1)); rot = PC._rot(); q = rot(q, *rotary_emb); k = rot(k, *rotary_emb)
        k = torch.cat([k, eK.to(k.dtype)], 1); v = torch.cat([v, eV.to(v.dtype)], 1)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(2, 3).type_as(q)
        return attn.to_out[1](attn.to_out[0](o))


def install_kvproc(T):
    for blk in T.transformer_blocks:
        if not isinstance(blk.attn.processor, KVProc): blk.attn.processor = KVProc(blk.attn.processor)


class RenderH3(nn.Module):
    """forward(video, audio, sig_v, sig_a, R, skv, grad) on the Rig's layout; R = dict(src (M,) video-row index of the carried context token,
    pos (M, 3) rotary, add (M, HD) or None) or None; skv = [(K, V)] per block or None. typ_R is this module's parameter."""
    def __init__(self, rig):
        super().__init__(); self.rig = [rig]; T = rig.T; install_kvproc(T); HD = rig.HD
        self.typ = nn.Parameter(torch.zeros(HD, device=rig.dev, dtype=torch.float32)); self.vtag = int(rig.lay['token_tags'][rig.vs]); self.calls = 0; self.maxrows = 0

    def forward(self, video, audio, sig_v, sig_a, R=None, skv=None, grad=False):
        from diffusers.models.modeling_utils import get_parameter_dtype
        rig = self.rig[0]; T = rig.T; dev = rig.dev; lay = rig.lay; S = rig.S
        with torch.set_grad_enabled(grad):
            sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - CTX_T
            rt = torch.full((S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
            pos, tags = lay['position_ids'], lay['token_tags']; M = 0
            if R is not None and len(R['src']):
                M = len(R['src']); rt = torch.cat([rt, torch.full((M,), float(rt[rig.vi[0]]), dtype=torch.float32)])
                pos = torch.cat([pos, R['pos'].to(pos.dtype)], 0); tags = torch.cat([tags, torch.full((M,), self.vtag, dtype=torch.long, device=dev)], 0)
            ts, tix = torch.unique(rt, sorted=True, return_inverse=True); ts, tix = ts.to(dev), tix.to(dev)
            rope = T.rope(pos); temb = PC.time_emb(T, ts); ada = tix * 3 + tags
            ve = T.proj_in(video[None].to(get_parameter_dtype(T.proj_in))); ae = T.audio_proj_in(audio[None].to(get_parameter_dtype(T.audio_proj_in)))
            te = T.token_refiner(T.context_embedder(rig.prm.to(get_parameter_dtype(T.context_embedder))))
            h = te.new_zeros((1, S, te.shape[-1])).index_copy(1, lay['text_indices'], te).index_copy(1, lay['video_indices'], ve.to(te.dtype)).index_copy(1, lay['audio_indices'], ae.to(te.dtype))
            if M:
                c = h[0, rig.vs + R['src'].to(dev)] + self.typ.to(h.dtype)
                if R.get('add') is not None: c = c + R['add'].to(h.dtype)
                h = torch.cat([h, c[None]], 1); self.calls += 1; self.maxrows = max(self.maxrows, M)
            for l, blk in enumerate(T.transformer_blocks):
                ex = ('kv',) + tuple(skv[l]) if (skv is not None and l < len(skv) and skv[l] is not None) else None
                h = blk(h, temb, ada, rope, ex)
            h = T.norm_out(h, temb, tix).to(get_parameter_dtype(T.proj_out)); out = T.proj_out(h[:, :S]).index_select(1, lay['video_indices'])
        return out[0].float()


# ------------------------------------------------------------------ R rows
def own16_of(mask, Q):
    """mask (384, 672) uint16 (body + 1, 0 none) at clip frame 16 -> (252,) int64 owner or -1 (>= 25 % of the token's pixels), the rule of
    four_pick2.py. Frame 16 only: no class, no future frame."""
    m = np.asarray(mask).astype(np.int64).reshape(GH, 32, GW, 32).transpose(0, 2, 1, 3).reshape(GH * GW, 1024); own = np.full(GH * GW, -1, np.int64)
    for p in range(GH * GW):
        cnt = np.bincount(m[p], minlength=Q + 2)[1:Q + 1]
        if cnt.size and cnt.max() >= 256: own[p] = int(cnt.argmax())
    return own


def body_tokens(own, q, bodies):
    """per selected body: the context tokens it is carried by (list of LongTensors): own16 tokens, the centre token when it has none, the centre
    token alone when it has more than MAXTOK (floors, ramps, table tops)"""
    out = []
    for j, b in enumerate(bodies.tolist()):
        t = np.nonzero(own == b)[0]; cx = int(min(max(float(q[j, 0]), 0.0), GW - 1e-3)); cy = int(min(max(float(q[j, 1]), 0.0), GH - 1e-3)); ctr = cy * GW + cx
        out.append(torch.from_numpy(t if 0 < len(t) <= MAXTOK else np.array([ctr])).long())
    return out


def rrows(toks, ph, q, geo, inj=None):
    """toks: per body its token list; ph (B, NK, 2) the arm's positions (k = 1..27 used); q (B, 2); inj (B, NK, C) or None ->
    dict(src (M,) video-row index of the carried token (last context latent), pos (M, 3), bi (M,) body, ki (M,) row k, inj_rows (M, C) or None)"""
    dev = ph.device; src, pos, bi, ki = [], [], [], []
    d = (ph - q[:, None]).detach()
    for b, t in enumerate(toks):
        t = t.to(dev); cx = (t % GW).float() + 0.5; cy = (t // GW).float() + 0.5
        for k in range(1, NK):
            x = cx + d[b, k, 0]; y = cy + d[b, k, 1]; ok = (x > 0) & (x < GW) & (y > 0) & (y < GH)
            if not bool(ok.any()): continue
            n = int(ok.sum()); src.append((NC - 1) * P + t[ok]); bi.append(torch.full((n,), b, device=dev)); ki.append(torch.full((n,), k, device=dev))
            pos.append(torch.stack([torch.full((n,), geo['tt'][NC - 1 + k], device=dev), geo['h0'] + (y[ok] - 0.5) * geo['uh'], geo['w0'] + (x[ok] - 0.5) * geo['uw']], 1))
    if not src: return dict(src=torch.zeros(0, dtype=torch.long, device=dev), pos=torch.zeros(0, 3, device=dev), bi=None, ki=None, inj_rows=None)
    src, pos, bi, ki = torch.cat(src), torch.cat(pos).double(), torch.cat(bi), torch.cat(ki)
    return dict(src=src, pos=pos, bi=bi, ki=ki, inj_rows=inj[bi, ki] if inj is not None else None)


# ------------------------------------------------------------------ explicit read-out and the posterior encoder
RSC = torch.tensor([1.0] * 8 + [1.0, 1.0, 1.0, 4.0])          # scales of the 12 explicit numbers (tokens, tokens / 4 frames, prob, 4 x log ratio)


def explicit_prior(dp, vel, left, ddep):
    """the prior's 12 numbers per row: dp slots (8), velocity (2), sigmoid(left) (1), log depth ratio (1)"""
    B = dp.shape[0]; return torch.cat([dp.reshape(B, NK, 8), vel, torch.sigmoid(left)[..., None], ddep[..., None]], -1) * RSC.to(dp.device)


def explicit_true(tg):
    """the same 12 numbers from the simulator (posterior input, P2 / P3): -> r (B, NK, 12), valid (B, NK)"""
    D, val, dep = tg['D'], tg['val'], tg['dep']; B = D.shape[0]; dev = D.device; r = torch.zeros(B, NK, NR, device=dev); vv = torch.zeros(B, NK, dtype=torch.bool, device=dev)
    for k in range(1, NK):
        f1 = PC.F1[k]
        for s in range(PC.NSLOT):
            f = f1 - (PC.NSLOT - 1 - s)
            if f >= 1: r[:, k, 2 * s:2 * s + 2] = D[:, f - 1]
        Dp = D[:, f1 - 2] if f1 > 1 else torch.zeros_like(D[:, 0]); r[:, k, 8:10] = (D[:, f1 - 1] - Dp) * 4.0; r[:, k, 10] = (D[:, f1 - 1].norm(dim=-1) > 0.5).float()
        d0, dk = dep[:, 0], dep[:, f1]; ok = (d0 > 0) & (dk > 0); r[:, k, 11] = torch.where(ok, torch.log(dk.clamp(min=1e-6) / d0.clamp(min=1e-6)), torch.zeros_like(d0)); vv[:, k] = val[:, f1 - 1]
    return r * RSC.to(dev), vv


class EPhys(nn.Module):
    """pixel-free posterior encoder: (true 12 numbers + validity) per row, kinematics at k = 0 -> h* (B, NK, dh); dec(h*) -> the 12 numbers"""
    def __init__(s, dh=256, d=256, nb=3):
        super().__init__(); s.inp = nn.Sequential(nn.Linear(NR + 1, 256), nn.GELU(), nn.Linear(256, d)); s.kin = nn.Linear(PC.NKIN, d); s.tk = nn.Parameter(torch.randn(NK, d) * 0.02)
        s.blk = nn.ModuleList([KBlkC(d, 4) for _ in range(nb)]); s.nf = nn.LayerNorm(d); s.out = nn.Linear(d, dh); s.dec = nn.Sequential(nn.LayerNorm(dh), nn.Linear(dh, 256), nn.GELU(), nn.Linear(256, NR))

    def forward(s, r, vv, kn):
        x = s.inp(torch.cat([r, vv.float()[..., None]], -1)) + s.tk[None]; x = torch.cat([x[:, :1] + s.kin(kn)[:, None], x[:, 1:]], 1); pos = torch.arange(NK, device=r.device).float()
        for b in s.blk: x = b(x, pos, causal=True)
        h = s.out(s.nf(x)); return h, s.dec(h)


# ------------------------------------------------------------------ extensions of the (locked) G1 pathway for the P series, by subclassing
def s_block_kv(blk, x, kv, mod, rope, mask, ad, qchunk=0):
    """pst_core.s_block that also returns the S rows' own rotated keys and values (1, nS, H, D): what the render queries read in P3'"""
    at = blk.attn; sm, cm, gm, sf, cf, gf = mod; rot = PC._rot(); H = at.heads
    nx = blk.norm1(x) * (1.0 + cm) + sm
    q = at.norm_q(PC.lora_lin(at.to_q, nx, ad.get('q')).unflatten(-1, (H, -1))); k = at.norm_k(PC.lora_lin(at.to_k, nx, ad.get('k')).unflatten(-1, (H, -1)))
    v = PC.lora_lin(at.to_v, nx, ad.get('v')).unflatten(-1, (H, -1)); q = rot(q, *rope); k = rot(k, *rope); ks, vs = k, v
    if kv is not None: k = torch.cat([kv[0], k], 1); v = torch.cat([kv[1], v], 1)
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if qchunk and x.shape[1] > qchunk:
        o = torch.cat([F.scaled_dot_product_attention(qt[:, :, i:i + qchunk], kt, vt, attn_mask=mask[None, None, i:i + qchunk]) for i in range(0, x.shape[1], qchunk)], 2)
    else: o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask[None, None])
    o = PC.lora_lin(at.to_out[0], o.transpose(1, 2).flatten(2, 3).type_as(q), ad.get('o')); x = x + gm * o
    nx = blk.norm2(x) * (1.0 + cf) + sf
    return x + gf * blk.ff(nx), ks, vs


class SPathKV(PC.SPath):
    """the G1 state pathway (same parameters: a G1 checkpoint loads unchanged) whose s_pass can also return the state rows' keys / values per
    block (ret_kv): the internal state tokens as the render forward sees them"""
    def run_blocks(self, x, kv, rope, mask, grad, qchunk=0, ret_kv=False):
        if not ret_kv: return super().run_blocks(x, kv, rope, mask, grad, qchunk)
        T = self._T[0]; taps = []; skv = []; mods = self.mods()
        for l in range(self.nblk):
            blk = T.transformer_blocks[l]; kvl = kv[l] if kv is not None else None; ad = self.lora.get(l)
            if grad: x, ks, vs = checkpoint(s_block_kv, blk, x, kvl, mods[l], rope, mask, ad, 0, use_reentrant=False)
            else: x, ks, vs = s_block_kv(blk, x, kvl, mods[l], rope, mask, ad, qchunk)
            skv.append((ks, vs))
            if l + 1 in self.read: taps.append(x[0])
        return taps, skv

    def s_pass(self, mem, base, kin, perm, hprev, ph, geo, grad=False, qchunk=0, ret_taps=False, ret_kv=False):
        if not ret_kv: return super().s_pass(mem, base, kin, perm, hprev, ph, geo, grad, qchunk, ret_taps)
        T = self._T[0]; B = kin.shape[0]; dev = kin.device; kv = mem['kv'] if mem is not None else None; nm = kv[0][0].shape[1] if kv is not None else 0
        with torch.set_grad_enabled(grad):
            x = self.s_input(base, kin, hprev, perm); rope = T.rope(PC.s_positions(ph, geo)); mask = PC.s_mask(B, nm, self.win, self.causal, dev)
            taps, skv = self.run_blocks(x, kv, rope, mask, grad, qchunk, ret_kv=True); h, o = self.readout(taps)
        return h.view(B, NK, self.dh), o.view(B, NK, PC.NOUT), skv


class KAttC(PC.KAtt):
    def forward(s, x, pos=None, causal=False):
        N, T_, d = x.shape; q, k, v = s.qkv(x).view(N, T_, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        if pos is not None: q, k = PC._rope1(q, pos), PC._rope1(k, pos)
        return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=causal).transpose(1, 2).reshape(N, T_, d))


class KBlkC(nn.Module):
    """pst_core.KBlk with an optional CAUSAL time axis (the posterior state at k sees the physics at k' <= k only)"""
    def __init__(s, d, h):
        super().__init__(); s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d); s.ta, s.sa = KAttC(d, h), KAttC(d, h)
        s.m = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(s, x, pos, causal=False):
        x = x + s.ta(s.n1(x), pos, causal); x = x + s.sa(s.n2(x).transpose(0, 1)).transpose(0, 1); return x + s.m(s.n3(x))
