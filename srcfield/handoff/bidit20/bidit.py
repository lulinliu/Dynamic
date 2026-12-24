#!/usr/bin/env python3
"""bidit20/bidit.py -- session 1 (2026-12-20): first real wiring of a BIDIRECTIONAL physics <-> video exchange INSIDE one H3 render (R) forward,
on M141 V step 200 (1542948; ckpt c0c3e32f...). New files only; no old job file / checkpoint is changed. Training runs only.

Base (loaded unchanged): H3 (frozen, activation checkpointing of h3rig), the M141 render LoRA (lora_render on attn.to_q/k/v/out.0 of all 50
blocks, rank 16), typ_R, the state pathway S (LoRA_S at read blocks 36/42, read-out, head) and U_R. S / U_R / typ stay FROZEN (fixed prior, as
the lead asked for the first version); the carrier prior (R rows: B0 carriers + U_R(h) at ph_ref positions, geometry A) is the M141 one.
TRAINABLE: the loaded render LoRA A / B (all 50 blocks; no subset needed at smoke scale) + PhysBranch (below). Loss: the M141 video FM loss on
the future rows (clean_fm_target.fm_batch, schedule sigma / noise). Nothing future-derived enters any condition: h_prior from the prefix-only
state path, kin_raw = prefix motion history, positions = ph_ref (prefix-history extrapolation, session 2 clean_ph_ref; out-of-fold fit).

PhysBranch, called once inside the R forward after block L_MID (1-based 32 of 50, i.e. after transformer_blocks[31]):
  physics stream  P0[b, k] = W_in h_prior[b, k] + W_kin kin_raw[b] + E_k[k], bodies b (valid prefix bodies) x future rows k = 1..27
  READ   (video -> physics)  per k: multi-head cross-attention of P[b, k] over the 252 hidden tokens of future latent NC-1+k (the noisy video hidden
         at this depth); keys = W_k LN(hidden) + E_row + E_col; logit bias -|centre(token) - pos[b, k]|^2 / (2 s^2), s learned (init 2 tokens)
  INTERACT  same-k cross-body self-attention, then same-body attention along k, then an MLP (pre-LN residuals)
  WRITE  (physics -> video)  per k: every hidden token of future latent NC-1+k queries the B physics states of that k (same spatial bias); output
         W_o (zero-initialised) times a learned gate -> residual added ONLY to the future video rows (latents 5..31). Prefix video rows, text,
         audio and the R rows are never written.
Modes (same parameters): 'bi' (as above); 'uni' (control arm: the READ keys / values are the physics self-input U_R(h_prior[., k]) of the B bodies
at that k instead of the video hidden -- no video -> physics observation; WRITE kept); interventions under trained 'bi' weights: 'cut' (no write;
token counts unchanged), 'wrong' (positions of the bodies deranged within k for READ and WRITE; counts / masks unchanged).
Modes: selftest (CPU synthetic; last line BIDIT_SELFTEST_OK <n> checks) | smoke (GPU; paired bi / uni steps on training clips)."""
import os, sys, json, time, math, hashlib, argparse, traceback, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; HERE = DW + '/srcfield/handoff/bidit20'
for p in (DW + '/srcfield/lpd', S5, S5 + '/clean_train_short_v1', S5 + '/clean_film_v2', HERE):
    if p not in sys.path: sys.path.insert(0, p)
VERSION = 'bidit20_v1'
SELF = 'srcfield/handoff/bidit20/bidit.py'
TAG = 'bidit20/v1'
NC, NL, P, NK, GH, GW = 5, 32, 252, 28, 12, 21
NFU = NL - NC
L_MID = 32                                   # 1-based: the branch runs after transformer_blocks[L_MID - 1]
OUT_ROOT = DW + '/runs/lpd-s5/bidit20/'
RUN_DIR = DW + '/runs/lpd-s5/clean_train_short_v1/short_r1'
PINS = dict(accept='1fce3b4543b44c48a51d6c91bf89f2fce25f251aaf6c31e3e6216f502cc70986', calib='5750c10b059ff0e6004bf8702ac99f6cd109359ad9bc4708758cfbfc98da3a84',
            verify_json=DW + '/runs/lpd-s5/clean_train_short_v1/verify_1542860/verify_inputs.json', verify='33b66cc460c9c5d4e2f1949bb6518bbc09daeaae4443041ec5ce58d8bc2c32c7',
            ckpt_V='c0c3e32f86facd24e92e7e754191d0be4f8e8bb77066b8cc29bad3b5b5efdbad', film_py='5578d297692aef2e7f2f84f541c950b849d03d660f5953594bcb1fc338286061',
            ho1_list=DW + '/data/nvsynth/nvx/lists/md5_heldout_nv.txt')


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- the physics branch (pure torch; tested on CPU)
def token_centres(dev):
    r = torch.arange(GH, device=dev).repeat_interleave(GW).float() + 0.5; c = torch.arange(GW, device=dev).repeat(GH).float() + 0.5
    return torch.stack([c, r], 1)                                                                # (P, 2) x, y in token units


def derange(n, seed):
    """a permutation of n with no fixed point (n >= 2): a cyclic shift of a seeded shuffle"""
    g = torch.Generator().manual_seed(int(seed)); p = torch.randperm(n, generator=g); out = torch.empty(n, dtype=torch.long); out[p] = torch.roll(p, 1); return out


class MHA(nn.Module):
    def __init__(s, dq, dkv, d, heads):
        super().__init__(); s.h = heads; s.q = nn.Linear(dq, d); s.k = nn.Linear(dkv, d); s.v = nn.Linear(dkv, d); s.o = nn.Linear(d, d)

    def forward(s, xq, xkv, bias=None, kv_add=None):
        """xq (G, Nq, dq), xkv (G, Nk, dkv), bias (G, Nq, Nk) or None, kv_add (G, Nk, d) added to keys -> (G, Nq, d)"""
        G, Nq, _ = xq.shape; Nk = xkv.shape[1]; d = s.q.out_features; hd = d // s.h
        q = s.q(xq).view(G, Nq, s.h, hd).transpose(1, 2); k = s.k(xkv); k = (k + kv_add) if kv_add is not None else k
        k = k.view(G, Nk, s.h, hd).transpose(1, 2); v = s.v(xkv).view(G, Nk, s.h, hd).transpose(1, 2)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        if bias is not None: a = a + bias[:, None]
        return s.o((a.softmax(-1) @ v).transpose(1, 2).reshape(G, Nq, d))


class PhysBranch(nn.Module):
    def __init__(s, HD, dh=256, d=256, heads=4, nkin=10, seed=0):
        super().__init__(); torch.manual_seed(int(seed))
        s.HD, s.d = HD, d
        s.inp = nn.Linear(dh, d); s.kin = nn.Linear(nkin, d); s.kemb = nn.Embedding(NK, d)
        s.r_lnq = nn.LayerNorm(d); s.r_lnk = nn.LayerNorm(HD); s.read = MHA(d, HD, d, heads); s.row = nn.Embedding(GH, d); s.col = nn.Embedding(GW, d)
        s.log_s = nn.Parameter(torch.tensor(math.log(2.0)))
        s.b_ln = nn.LayerNorm(d); s.b_att = MHA(d, d, d, heads); s.t_ln = nn.LayerNorm(d); s.t_att = MHA(d, d, d, heads)
        s.m_ln = nn.LayerNorm(d); s.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        s.w_lnq = nn.LayerNorm(HD); s.w_lnk = nn.LayerNorm(d); s.write = MHA(HD, d, d, heads); s.w_out = nn.Linear(d, HD); s.gate = nn.Parameter(torch.ones(()))
        with torch.no_grad(): s.w_out.weight.zero_(); s.w_out.bias.zero_()

    def groups(s):
        g = dict(inp=[s.inp, s.kin, s.kemb], read=[s.r_lnq, s.r_lnk, s.read, s.row, s.col], interact=[s.b_ln, s.b_att, s.t_ln, s.t_att, s.m_ln, s.mlp], write=[s.w_lnq, s.w_lnk, s.write], write_out=[s.w_out])
        out = {k: [p for m in v for p in m.parameters()] for k, v in g.items()}; out['read'].append(s.log_s); out['write_out'].append(s.gate); return out

    def sbias(s, posq, posk):
        """posq (G, Nq, 2), posk (G, Nk, 2) token units -> -(dist^2) / (2 s^2)"""
        d2 = (posq[:, :, None, :] - posk[:, None, :, :]).square().sum(-1); return -d2 / (2.0 * torch.exp(s.log_s) ** 2)

    def self_field(s, uself_k, pq):
        """the physics self-input as a 252-token spatial field per k, from h only (U_R(h)) and fixed coordinates: token t of latent k gets
        sum_b w(t, b) U_R(h[b, k]) / max(sum_b w, 1), w = exp(-|centre(t) - pos[b, k]|^2 / (2 * 1.5^2)) -> (27, P, HD)"""
        ctr = token_centres(pq.device); d2 = (ctr[None, :, None, :] - pq.transpose(0, 1)[:, None, :, :]).square().sum(-1); w = torch.exp(-d2 / (2 * 1.5 ** 2))   # (27, P, B)
        return (w @ uself_k.transpose(0, 1)) / w.sum(-1, keepdim=True).clamp_min(1.0)

    def physics(s, Hread, h_prior, kin, pos, mode='bi', uself=None, perm=None):
        """the READ + INTERACT part -> (P4 (B, 27, d), read output (B, 27, d)). READ keys / values are ALWAYS 252 tokens per k with the same
        row / col embeddings and the same spatial bias; their content: the video hidden Hread ('bi', 'wrong', 'noisekv') or the physics self field
        ('uni', 'noread_self'); 'noread_zero' zeroes the read residual; 'wrong' deranges the bodies' positions on the READ side only"""
        dev = h_prior.device; ks = torch.arange(1, NK, device=dev); pq = pos[:, 1:].float()
        pr = pq[perm.to(dev)] if mode == 'wrong' else pq
        P0 = s.inp(h_prior[:, 1:].float()) + s.kin(kin.float())[:, None] + s.kemb(ks)[None]
        ctr = token_centres(dev); xq = s.r_lnq(P0).transpose(0, 1)
        content = s.self_field(uself[:, 1:].float(), pq) if mode in ('uni', 'noread_self') else Hread.float()
        kadd = (s.row(torch.arange(GH, device=dev)).repeat_interleave(GW, 0) + s.col(torch.arange(GW, device=dev)).repeat(GH, 1))[None].expand(NFU, -1, -1)
        rd = s.read(xq, s.r_lnk(content), s.sbias(pr.transpose(0, 1), ctr[None].expand(NFU, -1, -1)), kadd).transpose(0, 1)
        if mode == 'noread_zero': rd = rd * 0.0
        P1 = P0 + rd
        x = s.b_ln(P1).transpose(0, 1); P2 = P1 + s.b_att(x, x).transpose(0, 1)
        x = s.t_ln(P2); P3 = P2 + s.t_att(x, x)
        return P3 + s.mlp(s.m_ln(P3)), rd

    def forward(s, Hfut, h_prior, kin, pos, mode='bi', uself=None, perm=None, read_src=None):
        """Hfut (NFU, P, HD) the future video hidden at this depth (graph kept); h_prior (B, NK, dh); kin (B, nkin); pos (B, NK, 2); uself (B, NK, HD)
        U_R(h_prior); perm (B,) for 'wrong'; read_src (NFU, P, HD) another-noise hidden for 'noisekv' -> (delta (NFU, P, HD) float32, stats).
        WRITE always uses the true positions, the current Hfut as queries and the trained weights; 'cut' writes nothing."""
        B = h_prior.shape[0]; dev = Hfut.device
        if B == 0: return torch.zeros(NFU, P, s.HD, device=dev), dict(B=0)
        P4, rd = s.physics(read_src if mode == 'noisekv' else Hfut, h_prior, kin, pos, mode, uself, perm)
        if mode == 'cut': return torch.zeros(NFU, P, s.HD, device=dev), dict(B=B, read_norm=float(rd.detach().norm()), write_norm=0.0, mode=mode)
        pq = pos[:, 1:].float(); ctr = token_centres(dev); kv = s.w_lnk(P4).transpose(0, 1)
        wr = s.write(s.w_lnq(Hfut.float()), kv, s.sbias(ctr[None].expand(NFU, -1, -1), pq.transpose(0, 1))); delta = s.w_out(wr) * s.gate
        return delta, dict(B=B, read_norm=float(rd.detach().norm()), phys_norm=float(P4.detach().norm()), write_norm=float(delta.detach().norm()), mode=mode)


def add_future(h, delta, vs):
    """h (1, S', HD): add delta (NFU, P, HD) to the future video rows only (vs + NC P .. vs + NL P), out of place"""
    a, b = vs + NC * P, vs + NL * P
    return torch.cat([h[:, :a], h[:, a:b] + delta.reshape(1, NFU * P, -1).to(h.dtype), h[:, b:]], 1)


# ---------------------------------------------------------------- the bidirectional render forward (RenderH3.forward + the mid hook)
def bi_forward(R3, video, audio, sig_v, sig_a, R, branch, ctx, grad):
    """pst_render.RenderH3.forward line for line (skv None) with branch(...) applied after block L_MID; ctx = dict(h_prior, kin, pos, mode,
    uself, perm) or None (= the original forward). -> (out (NL P, 96) float32, stats)"""
    from diffusers.models.modeling_utils import get_parameter_dtype
    import pst_core as PC
    rig = R3.rig[0]; T = rig.T; dev = rig.dev; lay = rig.lay; S = rig.S; st = {}
    with torch.set_grad_enabled(grad):
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - PC.CTX_T
        rt = torch.full((S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
        pos, tags = lay['position_ids'], lay['token_tags']; M = 0
        if R is not None and len(R['src']):
            M = len(R['src']); rt = torch.cat([rt, torch.full((M,), float(rt[rig.vi[0]]), dtype=torch.float32)])
            pos = torch.cat([pos, R['pos'].to(pos.dtype)], 0); tags = torch.cat([tags, torch.full((M,), R3.vtag, dtype=torch.long, device=dev)], 0)
        ts, tix = torch.unique(rt, sorted=True, return_inverse=True); ts, tix = ts.to(dev), tix.to(dev)
        rope = T.rope(pos); temb = PC.time_emb(T, ts); ada = tix * 3 + tags
        ve = T.proj_in(video[None].to(get_parameter_dtype(T.proj_in))); ae = T.audio_proj_in(audio[None].to(get_parameter_dtype(T.audio_proj_in)))
        te = T.token_refiner(T.context_embedder(rig.prm.to(get_parameter_dtype(T.context_embedder))))
        h = te.new_zeros((1, S, te.shape[-1])).index_copy(1, lay['text_indices'], te).index_copy(1, lay['video_indices'], ve.to(te.dtype)).index_copy(1, lay['audio_indices'], ae.to(te.dtype))
        if M:
            c = h[0, rig.vs + R['src'].to(dev)] + R3.typ.to(h.dtype)
            if R.get('add') is not None: c = c + R['add'].to(h.dtype)
            h = torch.cat([h, c[None]], 1)
        for l, blk in enumerate(T.transformer_blocks):
            h = blk(h, temb, ada, rope, None)
            if l == L_MID - 1 and ctx is not None:
                Hf = h[0, rig.vs + NC * P:rig.vs + NL * P].reshape(NFU, P, -1)
                if ctx.get('capture'): return Hf.detach().clone(), dict(captured=True)                   # the hidden at L_MID only (for 'noisekv')
                delta, st = branch(Hf, ctx['h_prior'], ctx['kin'], ctx['pos'], ctx['mode'], ctx.get('uself'), ctx.get('perm'), ctx.get('read_src'))
                h = add_future(h, delta, rig.vs); st['delta_rows'] = int(NFU * P)
        h = T.norm_out(h, temb, tix).to(get_parameter_dtype(T.proj_out)); out = T.proj_out(h[:, :S]).index_select(1, lay['video_indices'])
    return out[0].float(), st


# ---------------------------------------------------------------- synthetic self-test (CPU)
def selftest():
    ok = []; g = torch.Generator().manual_seed(5)

    def case(name, good, info=''):
        ok.append((name, bool(good))); print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    HD, B = 64, 3
    br = PhysBranch(HD, dh=16, d=32, heads=4, nkin=10, seed=1)
    Hf = torch.randn(NFU, P, HD, generator=g, requires_grad=True); hp = torch.randn(B, NK, 16, generator=g); kin = torch.randn(B, 10, generator=g)
    pos = torch.rand(B, NK, 2, generator=g) * torch.tensor([GW, GH]); us = torch.randn(B, NK, HD, generator=g)
    d0, s0 = br(Hf, hp, kin, pos, 'bi', uself=us)
    case('zero_init_write_is_exact_zero', bool((d0 == 0).all()) and s0['read_norm'] > 0, json.dumps(s0))
    L = (d0 * torch.randn(NFU, P, HD, generator=g)).sum(); gr = torch.autograd.grad(L, list(br.parameters()) + [Hf], allow_unused=True)
    names = [n for n, _ in br.named_parameters()] + ['Hf']; nz = {n for n, t in zip(names, gr) if t is not None and bool((t != 0).any())}
    case('step0_only_w_out_has_grad_branch_upstream_blocked', nz == {'w_out.weight', 'w_out.bias'}, str(sorted(nz)))
    with torch.no_grad(): br.w_out.weight.normal_(0, 0.02); br.w_out.bias.normal_(0, 0.02)
    d1, _ = br(Hf, hp, kin, pos, 'bi', uself=us); tgt = torch.randn(NFU, P, HD, generator=g); L = (d1 * tgt).sum()
    gr = torch.autograd.grad(L, list(br.parameters()) + [Hf], allow_unused=True); nz = {n for n, t in zip(names, gr) if t is not None and bool((t != 0).any())}
    want = {'inp.weight', 'kin.weight', 'kemb.weight', 'read.q.weight', 'read.k.weight', 'read.v.weight', 'read.o.weight', 'row.weight', 'col.weight', 'log_s', 'b_att.q.weight', 't_att.q.weight',
            'mlp.0.weight', 'write.q.weight', 'write.k.weight', 'w_out.weight', 'gate', 'Hf'}
    case('after_update_grads_reach_read_interact_write_and_video', want <= nz, 'missing %s' % sorted(want - nz))
    Hf2 = torch.randn(NFU, P, HD, generator=g)
    Pu1, _ = br.physics(Hf, hp, kin, pos, 'uni', us); Pu2, _ = br.physics(Hf2, hp, kin, pos, 'uni', us); Pb1, _ = br.physics(Hf, hp, kin, pos, 'bi', us); Pb2, _ = br.physics(Hf2, hp, kin, pos, 'bi', us)
    case('uni_physics_independent_of_video_bi_depends', torch.equal(Pu1, Pu2) and not torch.allclose(Pb1, Pb2))
    fld = br.self_field(us[:, 1:], pos[:, 1:]); case('self_field_252_tokens_per_k', tuple(fld.shape) == (NFU, P, HD))
    gu = torch.autograd.grad(br.physics(Hf, hp, kin, pos, 'uni', us)[0].sum(), [br.row.weight, br.log_s])
    case('uni_read_uses_same_pos_emb_and_bias', bool((gu[0] != 0).any()) and bool((gu[1] != 0).any()))
    du, _ = br(Hf, hp, kin, pos, 'uni', uself=us); dn, _ = br(Hf, hp, kin, pos, 'noread_self', uself=us)
    case('noread_self_equals_uni_computation', torch.equal(du, dn) and not torch.allclose(du, d1))
    dz, sz = br(Hf, hp, kin, pos, 'noread_zero', uself=us); Pz, rz = br.physics(Hf, hp, kin, pos, 'noread_zero', us); Pz2, _ = br.physics(Hf2, hp, kin, pos, 'noread_zero', us)
    case('noread_zero_keeps_write_and_ignores_video_read', float(dz.abs().sum()) > 0 and bool((rz == 0).all()) and torch.equal(Pz, Pz2))
    dc, sc = br(Hf, hp, kin, pos, 'cut', uself=us); case('cut_writes_nothing', bool((dc == 0).all()) and sc['write_norm'] == 0.0)
    pm = derange(B, 3); dw, _ = br(Hf, hp, kin, pos, 'wrong', uself=us, perm=pm)
    Pw, _ = br.physics(Hf, hp, kin, pos, 'wrong', us, pm)
    kvw = br.w_lnk(Pw).transpose(0, 1); wr = br.write(br.w_lnq(Hf.float()), kvw, br.sbias(token_centres('cpu')[None].expand(NFU, -1, -1), pos[:, 1:].transpose(0, 1))); dref = br.w_out(wr) * br.gate
    case('wrong_changes_read_only_write_uses_true_positions', torch.allclose(dw, dref) and not torch.allclose(dw, d1) and not bool((pm == torch.arange(B)).any()), str(pm.tolist()))
    dk, _ = br(Hf, hp, kin, pos, 'noisekv', uself=us, read_src=Hf2)
    Pk, _ = br.physics(Hf2, hp, kin, pos, 'bi', us); kvk = br.w_lnk(Pk).transpose(0, 1); wr = br.write(br.w_lnq(Hf.float()), kvk, br.sbias(token_centres('cpu')[None].expand(NFU, -1, -1), pos[:, 1:].transpose(0, 1)))
    case('noisekv_reads_other_hidden_writes_with_current', torch.allclose(dk, br.w_out(wr) * br.gate) and not torch.allclose(dk, d1))
    S_ = 400; vs = 37; h = torch.randn(1, S_ + NL * P + 9, HD, generator=g); d = torch.randn(NFU, P, HD, generator=g); h2 = add_future(h, d, vs)
    a_, b_ = vs + NC * P, vs + NL * P
    case('add_future_only_future_video_rows', torch.equal(h2[:, :a_], h[:, :a_]) and torch.equal(h2[:, b_:], h[:, b_:]) and torch.allclose(h2[:, a_:b_], h[:, a_:b_] + d.reshape(1, -1, HD)))
    b0, _ = br(Hf, hp[:0], kin[:0], pos[:0], 'bi'); case('no_bodies_zero_delta', bool((b0 == 0).all()))
    hp2 = hp.clone(); hp2[:, 0] += 100.0; dd, _ = br(Hf, hp2, kin, pos, 'bi', uself=us); case('anchor_row_k0_not_used', torch.allclose(dd, d1))
    case('same_seed_same_init', all(torch.equal(x, y) for x, y in zip(PhysBranch(HD, dh=16, d=32, heads=4, nkin=10, seed=1).parameters(), PhysBranch(HD, dh=16, d=32, heads=4, nkin=10, seed=1).parameters())))
    bad = [n for n, gd in ok if not gd]
    print('BIDIT_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- GPU smoke
def setup():
    import film as FM
    TS = FM.TS
    if sha256_file(os.path.join(DW, FM.SELF)) != PINS['film_py']: raise RuntimeError('film.py is not the pinned file')
    flags = TS.set_flags(); nthr = TS.thread_gate()
    cfg = TS.run_config(dict(arm='V', write_mode='A', seed=0, steps=200, ckpt_steps=(50, 100, 150, 200))); bind, _ = TS.bind_check(PINS['verify_json'], PINS['verify'], cfg)
    FM.lock_accept(os.path.join(RUN_DIR, 'accept', 'accept.json'), PINS['accept'], RUN_DIR); ck, ck_sha = FM.final_ckpt(RUN_DIR, 'V', cfg, PINS['ckpt_V'])
    ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, target_index=TS.TARGET_INDEX, target_index_sha=TS.TARGET_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
    rd = TS.RealData(ext, 'A'); data = TS.Audited(rd); model = TS.Model(TS.real_rig(ext), cfg)
    aud = TS.import_audit({'__main__': SELF, 'film': FM.SELF}); cons = TS.audit_consistent(aud, bind['code_hashes'])
    if not cons['ok']: raise RuntimeError('loaded modules not the bound files: %s %s' % (cons['problems'], cons['sha_mismatch']))
    TS.load_calib(model, os.path.join(RUN_DIR, 'calib.pt'), PINS['calib']); TS.load_ckpt(model, data, ck, ck_sha)
    return FM, TS, rd, data, model, cfg, dict(ckpt=ck, ckpt_sha=ck_sha, flags=flags, threads=nthr, imports=aud)


def smoke(out, n_steps):
    import film as FM
    FM_, TS, rd, data, model, cfg, meta = setup(); CA = TS.CA; dev = model.dev; t0 = time.time()
    lora = [p for k in sorted(model.lmods) for p in (model.lmods[k].A, model.lmods[k].B)]
    frozen_named = dict([('typ', model.R.typ)] + [('sp.' + n, p) for n, p in model.sp.named_parameters()] + [('inj.' + n, p) for n, p in model.inj.named_parameters()])
    for p in frozen_named.values(): p.requires_grad_(False)
    for p in lora: p.requires_grad_(True)
    base_req = [n for n, p in model.T.named_parameters() if p.requires_grad and not (n.endswith('.A') or n.endswith('.B'))]
    T = model.T; probe_base = {n: p.detach().clone() for n, p in T.named_parameters() if n in ('transformer_blocks.0.attn.to_q.base.weight', 'transformer_blocks.31.attn.to_out.0.base.weight',
                                                                                              'transformer_blocks.49.ff.net.0.proj.weight', 'proj_out.weight')}
    frozen0 = {n: p.detach().clone() for n, p in frozen_named.items()}; lora0 = [p.detach().clone() for p in lora]
    HD = int(model.rig.HD); arms = {}
    for a in ('bi', 'uni'):
        br = PhysBranch(HD, dh=256, d=256, heads=4, nkin=10, seed=u32(TAG, 'branch')).to(dev)     # identical init for both arms
        opt = torch.optim.AdamW([dict(params=lora, lr=1e-4, weight_decay=0.0), dict(params=list(br.parameters()), lr=1e-4, weight_decay=0.0)])
        arms[a] = dict(br=br, opt=opt, lora=[x.clone() for x in lora0], recs=[])
    same_init = all(torch.equal(x, y) for x, y in zip(arms['bi']['br'].parameters(), arms['uni']['br'].parameters()))
    train_runs = list(rd.train_runs); ho1 = set(l.strip() for l in open(PINS['ho1_list']) if l.strip())
    def load_lora(xs):
        with torch.no_grad():
            for p, x in zip(lora, xs): p.copy_(x)
    def clip_inputs(s):
        sc = TS.schedule(cfg, train_runs, s); run = sc['run']
        if run not in train_runs or ('nv_' + run) in ho1 or run in ho1: raise RuntimeError('not a training run: %s' % run)
        with TS.Expect(data, run):
            e = TS.state_entry(model, data, run); b = TS.batch(model, data, sc, e)
            perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(sc['perm_seed'])))[:e['B']].to(dev)
            with torch.no_grad():
                st = CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], int(sc['rounds']), perm)
                ph_ref = data.ph_ref(run, e['body_ids'], e['q_np']).to(dev); R = CA.make_rows(model.inj, st, e['q'], model.geo, 'A', ph_ref, e['carrier'])
                us = model.inj.U(st['h'].float())
        ctx = dict(h_prior=st['h'].detach().float(), kin=e['kin'].float(), pos=ph_ref.float(), uself=us.detach(), perm=derange(e['B'], u32(TAG, 'wrong', run)) if e['B'] >= 2 else None)
        return sc, e, b, R, ctx
    def fm_loss(out, b): return (out[NC * P:] - (b['x0'] - b['eps'])[NC * P:]).float().square().mean()
    C = {}; rec_init = {}
    # ---- init reproduction (no grad): original R forward vs bi / uni wrapper with zero-initialised write
    sc, e, b, R, ctx = clip_inputs(0)
    with torch.no_grad():
        o_ref = model.R(b['video'], b['aud'], b['sig'], b['sa'], R, None, False)
        o_bi, s_bi = bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, arms['bi']['br'], dict(ctx, mode='bi'), False)
        o_un, s_un = bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, arms['uni']['br'], dict(ctx, mode='uni'), False)
        o_none, _ = bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, None, None, False)
    C['init_bi_equals_original_R'] = bool(torch.equal(o_bi, o_ref)); C['init_uni_equals_original_R'] = bool(torch.equal(o_un, o_ref)); C['wrapper_no_ctx_equals_original_R'] = bool(torch.equal(o_none, o_ref))
    rec_init = dict(run=sc['run'], sig=sc['sig'], B=e['B'], nR=int(len(R['src'])), L_ref=float(fm_loss(o_ref, b)), read_norm_bi=s_bi.get('read_norm'), read_norm_uni=s_un.get('read_norm'))
    print('BD_INIT %s' % json.dumps(dict(rec_init, **C)), flush=True); data.take()
    # ---- paired steps
    ckpt_path = os.path.join(out, 'ckpt_bi_step%d.pt' % (n_steps - 1))
    for s in range(n_steps):
        sc, e, b, R, ctx = clip_inputs(s)
        for a in ('bi', 'uni'):
            A = arms[a]; load_lora(A['lora']); br, opt = A['br'], A['opt']
            if a == 'bi' and s == n_steps - 1:                                                     # checkpoint before the last step (restore test)
                torch.save(dict(lora=[x.detach().cpu() for x in lora], branch=br.state_dict(), opt=opt.state_dict(), step=s), ckpt_path)
            opt.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats()
            hooks = []
            if s == 0 and a == 'bi':
                cnt = [0] * len(T.transformer_blocks)
                for li, blk_ in enumerate(T.transformer_blocks): hooks.append(blk_.attn.register_forward_hook(lambda m_, i_, o_, li=li: cnt.__setitem__(li, cnt[li] + 1)))
            o, stt = bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, br, dict(ctx, mode=a), True); L = fm_loss(o, b)
            if hooks: fwd_calls = list(cnt)
            L.backward()
            if hooks:
                for hk in hooks: hk.remove()
                ac = dict(forward_calls_per_block=sorted(set(fwd_calls)), total_calls_per_block_after_backward=sorted(set(cnt)), ok=set(fwd_calls) == {1} and all(c_ == 2 for c_ in cnt[1:]) and cnt[0] in (1, 2), block0_calls=cnt[0],
                          note='attn forward hooks fire in the forward and again in the checkpoint recomputation; block 0 is checkpointed only if its input requires grad (typ / S frozen here -> it does not; its LoRA still gets gradients)')
                print('BD_ACKPT %s' % json.dumps(ac), flush=True)
            gg = {k: float(torch.stack([p.grad.float().norm() for p in v if p.grad is not None]).norm()) if any(p.grad is not None for p in v) else 0.0 for k, v in br.groups().items()}
            gg['render_lora'] = float(torch.stack([p.grad.float().norm() for p in lora if p.grad is not None]).norm()) if any(p.grad is not None for p in lora) else 0.0
            gl_nonzero = sum(1 for p in lora if p.grad is not None and bool((p.grad != 0).any())); gn = float(torch.nn.utils.clip_grad_norm_(lora + list(br.parameters()), 1.0))
            before = dict(lora=[p.detach().clone() for p in lora], **{k: [p.detach().clone() for p in v] for k, v in br.groups().items()})
            opt.step()
            chg = {k: float(torch.stack([(p.detach() - q).float().norm() for p, q in zip(v, before[k])]).norm()) for k, v in dict(lora=lora, **br.groups()).items()}
            A['lora'] = [p.detach().clone() for p in lora]
            r = dict(step=s, arm=a, run=sc['run'], sig=sc['sig'], rounds=sc['rounds'], mode_schedule=sc['mode'], B=e['B'], nR=int(len(R['src'])), L=float(L), grad=gg, lora_tensors_with_grad=gl_nonzero,
                     lora_tensors=len(lora), grad_norm_total=gn, param_change=chg, stats=stt, peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
            A['recs'].append(r); print('BD_STEP %d %s L %.5f | grad lora %.3g read %.3g inter %.3g write %.3g w_out %.3g | chg lora %.3g w_out %.3g read %.3g | read %.3g write %.3g | %.1f GiB' % (
                s, a, r['L'], gg['render_lora'], gg['read'], gg['interact'], gg['write'], gg['write_out'], chg['lora'], chg['write_out'], chg['read'], stt.get('read_norm', 0), stt.get('write_norm', 0), r['peak_GiB']), flush=True)
            del o, L
    # ---- restore test: reload the bi checkpoint before the last step and recompute that step's forward loss
    sc, e, b, R, ctx = clip_inputs(n_steps - 1); ckd = torch.load(ckpt_path, map_location='cpu')
    br_r = PhysBranch(HD, dh=256, d=256, heads=4, nkin=10, seed=0).to(dev); br_r.load_state_dict(ckd['branch']); load_lora([x.to(dev) for x in ckd['lora']])
    with torch.no_grad(): o_r, _ = bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, br_r, dict(ctx, mode='bi'), False)
    L_r = float(fm_loss(o_r, b)); L_last = arms['bi']['recs'][-1]['L']
    C['restore_forward_loss_equal'] = L_r == L_last; restore = dict(L_reloaded=L_r, L_step=L_last, ckpt=os.path.basename(ckpt_path), ckpt_sha256=sha256_file(ckpt_path))
    # ---- interventions under the trained bi weights (no grad), step-0's clip, FIXED-noise sigma = 1 (pure-noise future: no true future in the input)
    load_lora(arms['bi']['lora']); sc, e, b, R, ctx = clip_inputs(0); inter = {}; run0 = sc['run']
    def sig1(seed):
        with TS.Role(data, 'fm'):
            gq = torch.Generator(device=dev); gq.manual_seed(int(seed)); return TS.CFT.fm_batch(model.rig, data.prefix_rows(run0), data.future_rows(run0), gq, 1.0, torch)
    b1 = sig1(u32(TAG, 'sigma1', run0)); b2 = sig1(u32(TAG, 'sigma1_other', run0))
    inter['sigma1_future_input_is_noise'] = bool(torch.equal(b1['video'][NC * P:], b1['eps'][NC * P:])) and bool(torch.equal(b2['video'][NC * P:], b2['eps'][NC * P:]))
    with torch.no_grad():
        Hf2, _ = bi_forward(model.R, b2['video'], b2['aud'], b2['sig'], b2['sa'], R, arms['bi']['br'], dict(ctx, mode='bi', capture=True), False)
        outs = {}
        for m in ('bi', 'cut', 'noread_zero', 'noread_self', 'wrong', 'noisekv'):
            if m == 'wrong' and ctx['perm'] is None: continue
            outs[m], st_ = bi_forward(model.R, b1['video'], b1['aud'], b1['sig'], b1['sa'], R, arms['bi']['br'], dict(ctx, mode=m, read_src=Hf2), False); inter[m] = dict(L_sigma1=float(fm_loss(outs[m], b1)), **st_)
        o_lora = model.R(b1['video'], b1['aud'], b1['sig'], b1['sa'], R, None, False)
    rel = lambda x, y: float((x[NC * P:] - y[NC * P:]).double().norm() / y[NC * P:].double().norm())
    for m in outs:
        if m != 'bi': inter['%s_vs_bi_rel' % m] = rel(outs[m], outs['bi'])
    inter['cut_equals_lora_only_R'] = bool(torch.equal(outs['cut'], o_lora)); inter['bi_vs_lora_only_rel'] = rel(outs['bi'], o_lora)
    inter['note'] = 'sigma = 1, fixed noise: the future input rows are the noise itself; training FM at sigma < 1 contains the noised TRUE future as the denoising input (standard), which is separate from the conditions (h_prior / kin / ph_ref / carriers: prefix only)'
    # ---- checks
    fin = all(math.isfinite(r['L']) for a in arms.values() for r in a['recs'])
    B0 = arms['bi']['recs'][0]; B1 = arms['bi']['recs'][1] if n_steps > 1 else None
    C.update(finite=fin, same_branch_init_both_arms=same_init, frozen_sp_inj_typ_unchanged=all(torch.equal(p, frozen0[n]) for n, p in frozen_named.items()),
             frozen_base_probe_unchanged=all(torch.equal(p, probe_base[n]) for n, p in T.named_parameters() if n in probe_base), no_base_param_requires_grad=not base_req,
             lora_changed=all(r['param_change']['lora'] > 0 for a in arms.values() for r in a['recs']), lora_all_tensors_got_grad=all(r['lora_tensors_with_grad'] == r['lora_tensors'] for a in arms.values() for r in a['recs']),
             step0_upstream_grad_zero=B0['grad']['read'] == 0.0 and B0['grad']['interact'] == 0.0 and B0['grad']['write'] == 0.0 and B0['grad']['write_out'] > 0,
             step1_upstream_grad_nonzero=(B1 is not None and B1['grad']['read'] > 0 and B1['grad']['interact'] > 0 and B1['grad']['write'] > 0),
             video_read_nonzero=all(r['stats'].get('read_norm', 0) > 0 for r in arms['bi']['recs']), write_nonzero_after_update=(B1 is not None and B1['stats'].get('write_norm', 0) > 0),
             uni_write_nonzero_after_update=(n_steps > 1 and arms['uni']['recs'][1]['stats'].get('write_norm', 0) > 0),
             cut_intervention_effect=inter['cut_vs_bi_rel'] > 0, noread_zero_effect=inter['noread_zero_vs_bi_rel'] > 0, noread_self_effect=inter['noread_self_vs_bi_rel'] > 0,
             wrong_intervention_effect=('wrong_vs_bi_rel' not in inter) or inter['wrong_vs_bi_rel'] > 0, noisekv_effect=inter['noisekv_vs_bi_rel'] > 0, cut_equals_lora_only=inter['cut_equals_lora_only_R'],
             sigma1_input_is_noise=inter['sigma1_future_input_is_noise'], act_ckpt_recompute=ac['ok'], step0_lora_grad_nonzero=B0['lora_tensors_with_grad'] == B0['lora_tensors'] and B0['grad']['render_lora'] > 0)
    ra = data.take(); C['no_future_in_state_role'] = not [m for m in ra['calls'].get('state', {}) if m in ('future_rows', 'object_loss', 'n_obj')]
    rec = dict(version=VERSION, base=dict(ckpt=meta['ckpt_sha'], step=model.step), L_MID=L_MID, act_ckpt=ac, n_steps=n_steps, trainable=dict(render_lora_tensors=len(lora), render_lora_params=int(sum(p.numel() for p in lora)),
               branch_params=int(sum(p.numel() for p in arms['bi']['br'].parameters())), frozen='H3 base, S (LoRA_S, read-out, head), U_R, typ'), init=rec_init, steps={a: arms[a]['recs'] for a in arms},
               restore=restore, interventions=inter, checks=C, ok=all(v is not False for v in C.values()), read_audit=ra, imports=meta['imports'], flags=meta['flags'],
               self_sha256=sha256_file(os.path.join(DW, SELF)), sec=round(time.time() - t0, 1), peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'))
    p = os.path.join(out, 'smoke.json')
    with open(p, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True, default=str)
    os.remove(ckpt_path)                                                                           # the smoke checkpoint is not kept (no weights left behind); its sha is recorded
    print('BD_DONE %s checks %s sha256=%s' % ('OK' if rec['ok'] else 'CHECK_FAILED', json.dumps(C, sort_keys=True), sha256_file(p)), flush=True); return rec['ok']


def rel_prefix(a, b):
    """the prefix rows of the output: relative difference (the write never touches prefix rows; attention spreads it, so this is descriptive)"""
    return float((a[:NC * P] - b[:NC * P]).double().norm() / b[:NC * P].double().norm())


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'smoke')); ap.add_argument('--out'); ap.add_argument('--steps', type=int, default=3)
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)) or os.path.lexists(os.path.join(a.out, 'smoke.json')): print('BD_REFUSED out'); return 7
        if not 2 <= a.steps <= 5: print('BD_REFUSED steps must be 2..5'); return 7
        os.makedirs(a.out, exist_ok=True); return 0 if smoke(a.out, a.steps) else 8
    except Exception as e:
        traceback.print_exc(); print('BD_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
