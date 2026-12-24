#!/usr/bin/env python3
"""selftest_cpu.py -- session 5: CPU self-test of the state pathway (no GPU, no data, no H3 weights). A TINY random MiniMax-H3 (the real
diffusers classes, hidden 64, 3 blocks) in the REAL packed layout (the empty prompt's text rows, audio rows, 32 x 252 video rows):
  T1  frame bookkeeping: rows_frames == motw.rows_frames, every frame 1..90 read from exactly one (row, slot), the 22 scored frames
  T2  the mirror is H3's own forward at sigma 1 (block inputs of the context rows captured by hooks on T.forward == pst_core.mirror)
  T3  s_block (memory K / V + S queries, adapter on S rows only) == H3's own block on the joint sequence with the boolean mask
  T4  Markov mask: perturbing the carried state of rows k >= 14 leaves h of rows k < 14 EXACTLY unchanged (full causal too); the
      bidirectional mask does not (the test can fail); one block = a window of win latents
  T5  leak: the state is a function of (context rows, mirror noise, kinematics) only -- the same under another global RNG state, the same
      when the clip's future latents change, different when the mirror noise changes
  T6  adapters: lora_lin == merged weights; a render LoRALinear never acts on S / M rows; render_lora_scale / restore
  T7  gradients: H3 gets none; the S adapter's B gets gradients once the zero-initialised head has moved
  T8  loss and targets: perfect prediction -> 0 trajectory loss; body selection reads context only (changing every future field keeps it)
  T9  checkpoint / resume of the pathway (state_dict with buffers, AdamW, LambdaLR, generator): 4 steps == 2 + save / load + 2, bitwise
  T10 AUC == brute force
Prints SELFTEST_OK pst on success; any failure raises (exit code 1)."""
import os, sys, math, copy, tempfile
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, HERE)
import pst_core as PC
from pst_core import NC, NL, P, NK


def tiny():
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
    torch.manual_seed(0)
    T = MiniMaxH3Transformer3DModel(num_attention_heads=4, attention_head_dim=16, hidden_size=64, num_layers=3, num_refiner_layers=1, ffn_dim=128, text_dim=5120, freq_dim=32,
                                    time_embed_hidden_dim=64, time_embed_dim=32, rope_freq_dim=2).eval()
    with torch.no_grad():                                                                             # random AdaLN: gates / scales are not zero
        for blk in T.transformer_blocks: nn.init.normal_(blk.adaln_proj.linear.weight, std=0.2); nn.init.normal_(blk.adaln_proj.linear.bias, std=0.2)
    T.requires_grad_(False)
    e = torch.load(DW + '/probe_prep/bundle/h3train/empty_space_t2va.pt', map_location='cpu', weights_only=True); prm = e['prompt_embeds']; prm = (prm[0] if prm.dim() == 3 else prm).float()[None]
    tags = e['text_token_tags'].reshape(-1).long(); na = audio_latent_num_frames(107)
    pos, tg, vi, ai, ti, ncond, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, NL, 24, 42, na, (1, 2, 2), 2, 2, 0, ()); vs = int(vi[0])
    assert ncond == 0 and torch.equal(vi, torch.arange(vs, vs + NL * P))
    lay = dict(position_ids=pos, token_tags=tg, video_indices=vi, audio_indices=ai, text_indices=ti, vs=vs, vi_cpu=vi, ai_cpu=ai)
    return T, lay, prm, int(ai.numel())


def ref_forward_caps(T, lay, x0c, eps, na, prm, blocks):
    """T.forward exactly as h3rig.Rig.forward at sigma 1; hooks capture the inputs of `blocks` (0-based) on the context rows"""
    vs = lay['vs']; caps = {}; hs = []
    for l in blocks:
        def mk(l):
            def pre(mod, args): caps[l] = args[0][0, vs:vs + NC * P].detach().clone(); return None
            return pre
        hs.append(T.transformer_blocks[l].register_forward_pre_hook(mk(l)))
    video = torch.cat([PC.CTX_T * x0c + (1 - PC.CTX_T) * eps[:NC * P], eps[NC * P:]], 0); S = lay['position_ids'].shape[0]
    sr = torch.full((NL * P, 1), 1.0); sr[:NC * P] = 1.0 - PC.CTX_T; rt = torch.full((S,), 0.0, dtype=torch.float32); rt[lay['vi_cpu']] = 1.0 - sr[:, 0]; rt[lay['ai_cpu']] = 0.0
    ts, tix = torch.unique(rt, sorted=True, return_inverse=True)
    with torch.no_grad(): T(hidden_states=video[None], audio_hidden_states=(1.0 * na)[None], encoder_hidden_states=prm, timestep=ts, timestep_indices=tix, return_dict=False,
                            position_ids=lay['position_ids'], token_tags=lay['token_tags'], video_indices=lay['video_indices'], audio_indices=lay['audio_indices'], text_indices=lay['text_indices'])
    for h in hs: h.remove()
    return caps


def main():
    import motw as MW
    # T1
    assert PC.rows_frames() == MW.rows_frames(), 'rows_frames differs from motw'
    cov = torch.zeros(PC.TRO, dtype=torch.long)
    for j, (f0, f1) in enumerate(PC.RF):
        for f in range(f0, f1 + 1): cov[f - 1] += 1; assert int(PC.FR_ROW[f - 1]) == j + 1 and int(PC.FR_SLOT[f - 1]) == f - (f1 - PC.NSLOT + 1)
    assert bool((cov == 1).all()) and PC.EVF == list(range(4, 89, 4)) and len(PC.F1) == NK
    dp = torch.zeros(2, NK, PC.NSLOT, 2)
    for k in range(1, NK):
        for s in range(PC.NSLOT): dp[:, k, s, 0] = PC.F1[k] - (PC.NSLOT - 1 - s)                    # slot s of row k stands for frame F1[k] - 3 + s
    assert torch.equal(PC.frames_of(dp)[0, :, 0], torch.arange(1, PC.TRO + 1).float()), 'frames_of does not return frame f at index f - 1'
    print('T1 ok: 27 rows cover frames 1..90 once; frames_of maps frame f to (row, slot) correctly')
    m = PC.s_mask(3, 5, 3, 'markov'); assert m.shape == (3 * NK, 5 + 3 * NK) and bool(m[:, :5].all())
    r = 1 * NK + 10; assert m[r, 5 + 2 * NK + 8] and m[r, 5 + 0 * NK + 10] and not m[r, 5 + NK + 11] and not m[r, 5 + NK + 7]
    # T2
    T, lay, prm, nar = tiny(); g = torch.Generator().manual_seed(3); x0 = torch.randn(NL * P, 96, generator=g); eps = torch.randn(NL * P, 96, generator=g); na = torch.randn(nar, 32, generator=g)
    caps = ref_forward_caps(T, lay, x0[:NC * P], eps, na, prm, [0, 1, 2]); mm = PC.mirror(T, dict(lay, _cap=[0, 1, 2]), x0[:NC * P], eps, na, prm, 's1', 3)
    d2 = max(float((mm['cap'][l] - caps[l].float()).abs().max()) for l in (0, 1, 2)); assert d2 < 1e-5, d2
    assert len(mm['kv']) == 3 and mm['kv'][0][0].shape == (1, NC * P, 4, 16)
    print('T2 ok: mirror s1 block inputs == T.forward hooks (max diff %.2e)' % d2)
    # T3
    geo = PC.geometry(lay, lay['vs']); blk = T.transformer_blocks[1]; hM = mm['cap'][1][None]; B = 3; xs = torch.randn(1, B * NK, 64, generator=g)
    ph = torch.rand(B, NK, 2, generator=g) * torch.tensor([21.0, 12.0]); posS = PC.s_positions(ph, geo); posM = lay['position_ids'][lay['vs']:lay['vs'] + NC * P].float()
    temb = PC.time_emb(T, PC.clean_t()); mod = PC.block_mod(blk, temb, 0); maskS = PC.s_mask(B, NC * P, 3, 'markov')
    with torch.no_grad():
        ys = PC.s_block(blk, xs, PC.kv_mem(blk, hM, mod, T.rope(posM)), mod, T.rope(posS), maskS, {})
        L = NC * P + B * NK; mf = torch.zeros(L, L, dtype=torch.bool); mf[:NC * P, :NC * P] = True; mf[NC * P:] = maskS
        yj = blk(torch.cat([hM, xs], 1), temb, torch.zeros(L, dtype=torch.long), T.rope(torch.cat([posM, posS], 0)), mf[None, None])[:, NC * P:]
        ysc = PC.s_block(blk, xs, PC.kv_mem(blk, hM, mod, T.rope(posM)), mod, T.rope(posS), maskS, {}, qchunk=20)
    d3 = float((ys - yj).abs().max()); d3c = float((ys - ysc).abs().max()); assert d3 < 1e-4 and d3c < 1e-5, (d3, d3c)
    print('T3 ok: s_block == H3 block with mask (max diff %.2e; query chunking %.2e)' % (d3, d3c))
    # T4
    sp = PC.SPath(T, read=(2, 3), r=4, alpha=4.0, dh=16, win=3, causal='markov'); sp.set_static(1.0, torch.zeros(PC.NKIN), torch.ones(PC.NKIN))
    base = mm['h0'][:B]; kin = torch.randn(B, PC.NKIN, generator=g); pe = torch.arange(B); hp = torch.randn(B, NK, 16, generator=g); hp2 = hp.clone(); hp2[:, 14:] += 1.0
    with torch.no_grad():
        for causal in ('markov', 'full'):
            sp.causal = causal; ha, _ = sp.s_pass(mm, base, kin, pe, hp, ph, geo); hb, _ = sp.s_pass(mm, base, kin, pe, hp2, ph, geo)
            fu = float((ha[:, 14:] - hb[:, 14:]).abs().max()); assert float((ha[:, :14] - hb[:, :14]).abs().max()) <= 1e-6 * fu and fu > 0, causal
        sp.causal = 'bidir'; hc, _ = sp.s_pass(mm, base, kin, pe, hp, ph, geo); hd, _ = sp.s_pass(mm, base, kin, pe, hp2, ph, geo); assert float((hc[:, :14] - hd[:, :14]).abs().max()) > 0, 'bidir must leak'
        sp.causal = 'markov'
        x = sp.s_input(base, kin, hp, pe); x2 = x.clone(); x2[0, 0 * NK + 5] += 1.0; rope = T.rope(PC.s_positions(ph, geo)); mk = PC.s_mask(B, NC * P, 3, 'markov')
        y1 = PC.s_block(blk, x, mm['kv'][1], mod, rope, mk, {}); y2 = PC.s_block(blk, x2, mm['kv'][1], mod, rope, mk, {}); ch = (y1 - y2).abs().amax(-1)[0].view(B, NK) > 0
        assert ch[:, 5:8].all() and not ch[:, :5].any() and not ch[:, 8:].any(), ch.int()
    print('T4 ok: Markov / causal masks keep past rows exactly; bidir leaks; one block reaches k..k+2 of every body')
    # T5
    def state(x0_, eps_, seed):
        torch.manual_seed(seed); m_ = PC.mirror(T, lay, x0_[:NC * P], eps_, na, prm, 's1', 3); hh = None; pp = ph.clone()
        with torch.no_grad():
            for _ in range(3): hh, o = sp.s_pass(m_, m_['h0'][:B], kin, pe, hh, pp, geo); pp = PC.decode(o, pp, ph[:, 0])[4]
        return hh
    s1 = state(x0, eps, 1); s2 = state(x0, eps, 2); x0f = x0.clone(); x0f[NC * P:] = torch.randn(NL * P - NC * P, 96) * 5; s3 = state(x0f, eps, 1); s4 = state(x0, torch.randn(NL * P, 96), 1)
    d4 = float((s1 - s4).abs().max()); assert float((s1 - s2).abs().max()) <= 1e-6 * d4 and float((s1 - s3).abs().max()) <= 1e-6 * d4 and d4 > 0
    print('T5 ok: state identical under another RNG state and other future latents; changes with the mirror noise')
    # T6
    lin = nn.Linear(64, 32); A = torch.randn(4, 64); Bm = torch.randn(32, 4); xx = torch.randn(7, 64)
    assert torch.allclose(PC.lora_lin(lin, xx, (A, Bm, 0.5)), xx @ (lin.weight + 0.5 * Bm @ A).t() + lin.bias, atol=1e-4)
    import lora_render as LR
    T2_, lay2, prm2, _ = tiny(); mods = LR.inject(T2_, r'^attn\.to_(q|k|v|out\.0)$', 4, 4.0)
    with torch.no_grad():
        for mo in mods.values(): mo.B.normal_()
    m0 = list(mods.values())[0]; assert torch.equal(PC.lora_lin(m0, xx), m0.base(xx)) and not torch.allclose(m0(xx), m0.base(xx))
    old = PC.render_lora_scale(T2_, 0.0); assert torch.equal(m0(xx), m0.base(xx)); PC.restore_scale(old); assert not torch.allclose(m0(xx), m0.base(xx))
    print('T6 ok: adapter formula; render adapter never acts on S / M rows; scale switch restores')
    # T7 + T9: a few training steps of the pathway on synthetic targets
    def make(seed):
        torch.manual_seed(seed); s_ = PC.SPath(T, read=(2, 3), r=4, alpha=4.0, dh=16, win=3, causal='markov', seed=seed); s_.set_static(1.0, torch.zeros(PC.NKIN), torch.ones(PC.NKIN))
        gl, go = s_.groups(); o_ = torch.optim.AdamW([dict(params=gl, lr=1e-2, weight_decay=0.0), dict(params=go, lr=1e-2, weight_decay=0.01)])
        sc_ = torch.optim.lr_scheduler.LambdaLR(o_, lambda s: min(1.0, (s + 1) / 2)); return s_, o_, sc_, torch.Generator().manual_seed(seed)
    q0 = ph[:, 0]; tg = dict(D=torch.cumsum(torch.randn(B, PC.TRO, 2, generator=g) * 0.05, 1), val=torch.ones(B, PC.TRO, dtype=torch.bool), dep=torch.rand(B, PC.TRO + 1, generator=g) + 1.0, still=torch.tensor([True, False, True]))
    W = dict(left=0.5, vel=0.25, dep=0.25)
    def step(s_, o_, sc_, gen):
        n = int(torch.randint(3, (1,), generator=gen)); perm = torch.randperm(512, generator=gen)[:B]; hh = None; pp = q0[:, None].expand(B, NK, 2).contiguous()
        for j in range(n + 1):
            gr = j == n; hn, o = s_.s_pass(mm, mm['h0'][:B], kin, perm, hh, pp, geo, grad=gr)
            if not gr: pp = PC.decode(o, pp, q0)[4]; hh = hn
        d_, v_, l_, e_, _ = PC.decode(o, pp, q0); loss, _ = PC.clip_loss(d_, v_, l_, e_, tg, W); o_.zero_grad(set_to_none=True); loss.backward(); o_.step(); sc_.step(); return float(loss)
    s_, o_, sc_, gen = make(5); w_before = [p.clone() for p in T.parameters()]; l1 = step(s_, o_, sc_, gen); l2 = step(s_, o_, sc_, gen)
    assert all(p.grad is None for p in T.parameters()) and all(torch.equal(a_, b_) for a_, b_ in zip(w_before, T.parameters())), 'H3 must not change'
    nB = sum(int(b.grad is not None and float(b.grad.abs().sum()) > 0) for b in s_.lora.B); assert nB == len(s_.lora.B), (nB, len(s_.lora.B))
    print('T7 ok: H3 unchanged, no H3 gradient; all %d S-adapter B matrices get gradients at step 2 (loss %.4f -> %.4f)' % (nB, l1, l2))
    sa, oa, sca, ga = make(9)
    for _ in range(2): step(sa, oa, sca, ga)
    ck = dict(sp=copy.deepcopy(sa.state_dict()), opt=copy.deepcopy(oa.state_dict()), sch=sca.state_dict(), gen=ga.get_state())
    path = os.path.join(tempfile.mkdtemp(), 'ck.pt'); torch.save(ck, path)
    for _ in range(2): step(sa, oa, sca, ga)
    sb, ob, scb, gb = make(123); ck2 = torch.load(path, weights_only=False); sb.load_state_dict(ck2['sp']); ob.load_state_dict(ck2['opt']); scb.load_state_dict(ck2['sch']); gb.set_state(ck2['gen'])
    for _ in range(2): step(sb, ob, scb, gb)
    dmax = max(float((sa.state_dict()[k].float() - sb.state_dict()[k].float()).abs().max()) for k in sa.state_dict()); assert dmax <= 1e-6, dmax
    print('T9 ok: 4 steps == 2 + checkpoint (other seed rebuilt, then loaded) + 2 (max diff %.1e; buffers included: eid, kin / channel stats)' % dmax)
    # T8
    dpp = torch.zeros(B, NK, PC.NSLOT, 2)
    for k in range(1, NK):
        for s in range(PC.NSLOT):
            f = PC.F1[k] - (PC.NSLOT - 1 - s)
            if f >= 1: dpp[:, k, s] = tg['D'][:, f - 1]
    _, parts = PC.clip_loss(dpp, torch.zeros(B, NK, 2), torch.zeros(B, NK), torch.zeros(B, NK), tg, W); assert parts['traj'] == 0.0, parts
    Q = 30; qm = torch.zeros(Q, dtype=torch.bool); qm[:26] = True; v0 = torch.rand(Q); sel1 = PC.select_bodies(qm, v0, 8, torch.Generator().manual_seed(1)); sel2 = PC.select_bodies(qm, v0, 8, torch.Generator().manual_seed(1))
    assert torch.equal(sel1, sel2) and len(sel1) == 8 and set(torch.argsort(v0[:26], descending=True)[:4].tolist()) <= set(sel1.tolist())
    assert 'cls' not in PC.select_bodies.__code__.co_varnames and PC.select_bodies.__code__.co_argcount == 4, 'select_bodies must take (qm, v0, cap, gen) only'
    print('T8 ok: perfect prediction -> trajectory loss 0; body selection = f(valid, context speed, cap, generator) only')
    # T10
    sc = torch.tensor([0.1, 0.4, 0.4, 0.8, 0.2, 0.9]); ps = torch.tensor([0, 1, 0, 1, 0, 1]).bool(); bf = 0.0
    for i in range(6):
        for j in range(6):
            if ps[i] and not ps[j]: bf += 1.0 if sc[i] > sc[j] else (0.5 if sc[i] == sc[j] else 0.0)
    assert abs(PC.auc(sc, ps) - bf / 9.0) < 1e-12
    print('T10 ok: AUC')
    print('SELFTEST_OK pst')


if __name__ == '__main__': main()
