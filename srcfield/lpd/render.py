#!/usr/bin/env python3
"""render.py -- LPD experiment R1: Render. The evolved state S_{1:T} is injected into the FROZEN MiniMax-H3 by physics cross-attention adapters,
trained with H3's flow-matching loss on video continuation (V2V). One GPU per arm. Needs the E0 caches (gt.npz, feat_h3ctx_l*.npy) + lat_full.npy.

Sample = one clip (107 frames = 32 latent frames x 252 tokens), the trainer's v2v layout (h3_train_k.Sample, mode v2v without keyframe):
[text | audio | video], the 5 context latents held clean (row t = 0.999), the 27 future latents at sigma = 12 u / (1 + 11 u), u ~ U(0.02, 0.98)
(H3's shift-12 curve, the trainer's draw), audio = zero placeholder noised on the shift-3 curve (no audio loss), text = the EMPTY prompt
(empty_space_t2va.pt: no text encoder, and no caption that could describe the outcome). Target x0 - eps, loss on the future rows only.

Extract and Evolve are the E0 modules (model.py), on the SAME context-only inputs as E0: the cached H3 block inputs of a forward pass that saw
only the 5 context latents (feat_h3ctx_l19/29/39, standardised as in train_dyn.Feat). So the state never sees a future frame, whatever sigma is:
physical time (the rollout index) and diffusion time (sigma) are separate. Rollout = 90 frames (to the end of the clip).

Render. Future latent k (5..31) ends at clip frame tf(k) = 17 (k // 5) + [0, 4, 8, 12, 16][k % 5], i.e. future frame FUT[k] = tf(k) - 16 (1, 5, .., 90).
Its 252 video tokens cross-attend to a memory of 504 tokens:
  252 state tokens at frame FUT[k]: content Z (model.Dynamics ret_z) + an embedding of their displacement D and velocity; their attention
      position is WHERE THEY ARE NOW, grid + D (2D rotary, model.Rope): a video token finds the material that has moved onto it
  252 scene tokens G (the extractor's static memory) at the grid positions
PhysAdapter (one per hooked H3 block, on the block INPUT of the future video rows): h += sd * out(x), x = qin((h - mu) / sd) -> cross-attention
to the memory -> MLP; out is zero-initialised (step 0 = the base H3 exactly). mu / sd = per-channel statistics of that block's input, measured on
16 training samples before training (H3's hidden states have channels 1e3 .. 1e6 x larger than the rest; nothing is clipped).

Arms (--arm):
  base   no adapter, no training: the frozen H3 (evaluation only)
  ctrl   adapters + extractor, but NO evolution: every future latent sees the state of the last context frame (Z = S0, D = 0). Controls for
         'more parameters, fine-tuned on these clips'.
  gtd    as ctrl, but D = the GROUND-TRUTH displacement field (gt.npz: body tokens move with their body's COM, static tokens 0, unknown tokens
         0 + a flag). What Render could gain from a perfect Evolve (upper reference; translation only).
         Since 2026-12-03 (before any R1 run): gen_dyn.gt_field = the same field with (1) a body that left the frame keeping its last
         displacement instead of snapping back to 0 and (2) bodies about one token wide owning the tokens their COM readout uses.
  lpd    Extract + Evolve (--variant v1 / v2 / v3, initialised from an E0 checkpoint --ckpt, or from scratch) trained JOINTLY: flow matching
         + --w-state x the E0 state / rollout loss (train_dyn.loss_fn, horizon 90). --freeze-dyn: E0 weights frozen, only the adapters learn.
         --w-state 0 without --ckpt: the state is a free latent with no physical supervision (the 'generated feature' control).
Evaluation (no sampling, paired across arms: the same clips, sigmas and noise in every arm): flow-matching error of the future rows at
sigma 0.6 / 0.9 / 0.98 on val (every --val-every steps, --nval clips) and on the 73 held-out test clips at the end; for all future tokens, for
'moving' tokens (simulator labels: a moving object covers the token at this or the previous latent) and for the rest. Test also with the state
of ANOTHER clip ('shuf'): if the arm really uses the state, this must hurt. lpd arms: the E0 track metrics of the state before / after.
Output: <out>/<name>/{result.json, log.jsonl, ckpt.pt (adapters + extractor + dynamics only)}."""
import os, sys, json, time, math, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, train_dyn as TD, cache_lat as CL, gen_dyn as GD

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); SUB = os.environ.get('LPD_SUB', DW + '/data/nvsynth/mt3sub')
NC, NL, P, NF, TRO, CTX_T = 5, 32, 252, 107, 90, 0.999
OFF = [0, 4, 8, 12, 16]; tf = lambda k: 17 * (k // 5) + OFF[k % 5]
FUT = [tf(k) - 16 for k in range(NC, NL)]; NFU = NL - NC; assert FUT[0] == 1 and FUT[-1] == TRO and len(FUT) == NFU == 27
VSHIFT, ASHIFT = 12.0, 3.0


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


class FeatCPU:
    """train_dyn.Feat with the cached stream left on disk (memory-mapped): the GPU is needed for H3. Same statistics as Feat (same clips)."""
    def __init__(self, path, train_idx, dev):
        self.x = np.load(path, mmap_mode='r'); self.shape = self.x.shape; self.dev = dev
        ids = np.asarray(train_idx)[:: max(1, len(train_idx) // 96)][:96]
        v = torch.from_numpy(np.stack([np.asarray(self.x[int(i)]) for i in ids])).to(dev).float().flatten(0, 2); self.mu = v.mean(0); sd = v.std(0)
        self.sd = sd.clamp(min=1e-2 * float(sd.median()) + 1e-8); del v
    def __len__(self): return self.shape[0]
    def __getitem__(self, j):
        j = np.atleast_1d(j.detach().cpu().numpy() if torch.is_tensor(j) else np.asarray(j))
        x = torch.from_numpy(np.stack([np.asarray(self.x[int(i)]) for i in j])).to(self.dev).float(); return (x - self.mu) / self.sd


class MemEnc(nn.Module):
    """state of the 27 future latents + scene memory -> memory tokens (27, 504, dq) and their positions (27, 504, 2)"""
    def __init__(self, d, dq):
        super().__init__(); self.z = nn.Linear(d, dq); self.k = nn.Sequential(nn.Linear(5, dq), nn.GELU(), nn.Linear(dq, dq)); self.g = nn.Linear(d, dq)
        self.ty = nn.Parameter(torch.randn(2, dq) * 0.02); self.n = nn.LayerNorm(dq)
    def forward(self, Z, Dk, Vk, flag, G, grid):
        Fk, N, _ = Z.shape; kin = torch.cat([Dk / 4.0, Vk, flag[None, :, None].expand(Fk, N, 1)], -1)
        s = self.z(Z) + self.k(kin) + self.ty[0]; gg = (self.g(G) + self.ty[1]).expand(Fk, -1, -1)
        return self.n(torch.cat([s, gg], 1)), torch.cat([grid[None] + Dk, grid[None].expand(Fk, -1, -1)], 1)


class PhysAdapter(nn.Module):
    def __init__(self, D, dq, heads):
        super().__init__(); self.register_buffer('mu', torch.zeros(D)); self.register_buffer('sd', torch.ones(D))
        self.qin = nn.Linear(D, dq); self.n1 = nn.LayerNorm(dq); self.ca = M.Attn(dq, heads); self.n2 = nn.LayerNorm(dq)
        self.mlp = nn.Sequential(nn.Linear(dq, 4 * dq), nn.GELU(), nn.Linear(4 * dq, dq)); self.n3 = nn.LayerNorm(dq); self.out = nn.Linear(dq, D)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias); self.rope = M.Rope(dq // heads)
    def forward(self, x, mem, mpos, qpos):
        """x (27 * 252, D) float32 block input of the future video rows -> the addition to it, same shape"""
        Fk = mem.shape[0]; h = self.qin((x - self.mu) / self.sd).view(Fk, P, -1)
        h = h + self.ca(self.n1(h), mem, self.rope(qpos), self.rope(mpos)); h = h + self.mlp(self.n2(h))
        return (self.out(self.n3(h)) * self.sd).view(Fk * P, -1)


class Injector:
    """forward pre-hooks on H3 blocks (1-based): add the adapter output to the future video rows of the block input. mem = None -> no change."""
    def __init__(self, T, blocks, D, dq, heads, vs, dev):
        self.blocks = blocks; self.ad = nn.ModuleDict({str(b): PhysAdapter(D, dq, heads) for b in blocks}).to(dev); self.mem = None; self.calib = None
        self.s, self.e = vs + NC * P, vs + NL * P
        for b in blocks: T.transformer_blocks[b - 1].register_forward_pre_hook(self.mk(b))
    def mk(self, b):
        def pre(mod, args):
            if self.calib is not None:
                x = args[0][0, self.s:self.e].detach().double(); c = self.calib.setdefault(b, [0.0, 0.0, 0]); c[0] = c[0] + x.sum(0); c[1] = c[1] + (x * x).sum(0); c[2] += x.shape[0]
                return None
            if self.mem is None: return None
            h = args[0]; x = h[0, self.s:self.e].float(); mem, mpos, qpos = self.mem
            new = (x + self.ad[str(b)](x, mem, mpos, qpos)).to(h.dtype)
            return (torch.cat([h[:, :self.s], new[None], h[:, self.e:]], 1),) + tuple(args[1:])
        return pre
    def finish_calib(self):
        for b in self.blocks:
            s1, s2, n = self.calib[b]; mu = s1 / n; sd = (s2 / n - mu * mu).clamp(min=0).sqrt(); sd = sd.clamp(min=1e-2 * float(sd.median()) + 1e-8)
            self.ad[str(b)].mu.copy_(mu.float()); self.ad[str(b)].sd.copy_(sd.float())
            log('calib block %d: channel sd median %.3g max %.3g, |mu| max %.3g (%d rows)' % (b, float(sd.median()), float(sd.max()), float(mu.abs().max()), n))
        self.calib = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--arm', required=True, choices=['base', 'ctrl', 'gtd', 'lpd'])
    ap.add_argument('--variant', default='v3'); ap.add_argument('--ckpt', default='', help="E0 checkpoint (runs/lpd-e0*/<run>/ckpt.pt); '' = random init")
    ap.add_argument('--freeze-dyn', action='store_true'); ap.add_argument('--w-state', type=float, default=0.1)
    ap.add_argument('--w', default='mov=1,sta=0.3,vel=1,dsta=0.1,dbody=0.5,u0=1'); ap.add_argument('--layers', default='19,29,39')
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr-dyn', type=float, default=3e-5)
    ap.add_argument('--wd', type=float, default=0.01); ap.add_argument('--blocks', default='8,14,20,26,32,38'); ap.add_argument('--dq', type=int, default=384)
    ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--nval', type=int, default=24); ap.add_argument('--sig', default='0.6,0.9,0.98')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--cache', default=SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-r1'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    SIG = [float(x) for x in a.sig.split(',')]; BL = [int(x) for x in a.blocks.split(',')]; w = {k: float(v) for k, v in (kv.split('=') for kv in a.w.split(','))}
    use_state = a.arm != 'base'; train_dyn = a.arm == 'lpd' and not a.freeze_dyn

    # ---------------- data
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); spf = TD.splits('id', stems, scene, held, g)
    sp = {k: (v[:a.limit] if a.limit else v) for k, v in spf.items()}; sp['val'] = sp['val'][:a.nval]
    need = sorted(set(int(i) for k in ('train', 'val', 'test_id') for i in sp[k]))
    fl = a.cache + '/lat_full.npy'
    if os.path.exists(fl):
        lat_mm = np.load(fl, mmap_mode='r'); assert lat_mm.shape == (n, NL, P, 96), lat_mm.shape
        lat = lambda ci: torch.from_numpy(np.asarray(lat_mm[ci])).to(dev).view(NL * P, 96)
    else:                                                                # smoke test before the cache exists: encode the few clips needed
        assert a.limit and len(need) <= 64, 'lat_full.npy missing: run cache_lat.py first (live encoding is for --limit runs only)'
        smp = CL.load_sampler(a.model, dev); live = {ci: CL.encode_rows(smp, stems[ci]).cpu() for ci in need}; del smp; torch.cuda.empty_cache()
        lat = lambda ci: live[ci].to(dev).view(NL * P, 96); log('encoded %d clips live (no lat_full.npy)' % len(need))
    movc = {}
    def mov(ci):
        if ci not in movc:
            m = np.load('%s/labels_simgt/nvpool/labels/%s.npz' % (SUB, stems[ci]))['m'].astype(bool); assert m.shape == (31, P), m.shape
            movc[ci] = torch.from_numpy(np.stack([m[min(k, 30)] | m[k - 1] for k in range(NC, NL)])).to(dev)
        return movc[ci]
    grid = M.grid_xy(dev)

    # ---------------- Extract + Evolve (E0 modules)
    net = None
    if use_state:
        xs = [FeatCPU('%s/feat_h3ctx_l%02d.npy' % (a.cache, int(l)), spf['train'], dev) for l in a.layers.split(',')]; dims = [x.shape[-1] for x in xs]
        assert all(len(x) == n and x.shape[1] == NC for x in xs)
        net = M.LPD(dims, NC, a.variant, 256, 8, True, False, 1).to(dev)
        if a.ckpt:
            ck = torch.load(a.ckpt, map_location='cpu', weights_only=True); ca = ck['args']
            assert ca['source'] == 'h3ctx' and ca['layers'] == a.layers and ca['variant'] == a.variant and ca['split'] == 'id' and ck['dims'] == dims and ck['tc'] == NC, ca
            net.load_state_dict(ck['state']); log('loaded E0 checkpoint', a.ckpt, 'seed', ca['seed'])
        if not train_dyn: net.dyn.requires_grad_(False)
        if a.arm == 'lpd' and a.freeze_dyn: net.requires_grad_(False)

    # ---------------- H3
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
    e = torch.load(DW + '/probe_prep/bundle/h3train/empty_space_t2va.pt', map_location='cpu', weights_only=True)
    prm = e['prompt_embeds']; prm = (prm[0] if prm.dim() == 3 else prm).to(dev, torch.bfloat16)[None]; tags = e['text_token_tags'].reshape(-1).long()
    T = MiniMaxH3Transformer3DModel.from_pretrained(a.model, subfolder='transformer', torch_dtype=torch.bfloat16).to(dev).eval(); T.requires_grad_(False)
    HD = int(T.transformer_blocks[0].norm1.weight.shape[0]); na = audio_latent_num_frames(NF)
    # Activation checkpointing of every H3 block whose input carries a gradient (all blocks after the first adapter): without it one training
    # forward keeps > 75 GB of activations next to the 64 GB of weights (out of memory on a 140 GB H200). The adapters are forward PRE-hooks, so
    # they run outside the checkpointed block.forward: their parameters get their gradients directly and are not recomputed.
    from torch.utils.checkpoint import checkpoint
    def ckpt_forward(orig):
        def fwd(h, *rest):
            if torch.is_grad_enabled() and h.requires_grad: return checkpoint(orig, h, *rest, use_reentrant=False)
            return orig(h, *rest)
        return fwd
    for blk in T.transformer_blocks: blk.forward = ckpt_forward(blk.forward)
    pos, tg, vi, ai, ti, ncond, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, NL, 24, 42, na, (1, 2, 2), 2, 2, 0, ())
    vs = int(vi[0]); assert ncond == 0 and vi.numel() == NL * P and torch.equal(vi, torch.arange(vs, vs + NL * P)), 'video rows must be one contiguous block'
    lay = dict(position_ids=pos.to(dev), token_tags=tg.to(dev), video_indices=vi.to(dev), audio_indices=ai.to(dev), text_indices=ti.to(dev)); S = int(pos.shape[0])
    log('H3 loaded: hidden %d, sequence %d rows (text %d, audio %d, video %d)' % (HD, S, ti.numel(), ai.numel(), vi.numel()))
    inj = menc = None
    if use_state: inj = Injector(T, BL, HD, a.dq, 8, vs, dev); menc = MemEnc(256, a.dq).to(dev)

    def state(ci, grad):
        """-> memory (mem, mpos, qpos) of clip ci, and (D, u0) of the rollout for the state loss (lpd only)"""
        it = torch.tensor([ci], device=dev)
        with torch.set_grad_enabled(grad):
            with torch.set_grad_enabled(grad and any(p.requires_grad for p in net.ext.parameters())): S0, G = net.ext([x[it] for x in xs], grid)
            D = u0 = None; flag = torch.zeros(P, device=dev)
            if a.arm == 'lpd':
                with torch.set_grad_enabled(grad and train_dyn): D, u0, Z = net.dyn(S0, G, grid, TRO, ret_z=True)
                Dd = D[0]; Zf = Z[0]
            else:
                Zf = S0[0][None].expand(TRO, -1, -1)
                if a.arm == 'gtd':
                    Dd, flag = GD.gt_field(g, ci)
                else: Dd = torch.zeros(TRO, P, 2, device=dev)
            Dp = torch.cat([torch.zeros(1, P, 2, device=dev), Dd], 0); f = torch.tensor(FUT, device=dev); dl = f.clamp(max=4)
            Dk = Dp[f]; Vk = (Dk - Dp[f - dl]) * (4.0 / dl.float())[:, None, None]; Zk = Zf[f - 1]
            mem, mpos = menc(Zk, Dk, Vk, flag, G, grid)
        return (mem, mpos, grid[None].expand(NFU, -1, -1)), (D, u0)

    def fm(ci, sig_v, gen, sci=None, grad=False):
        """one forward at future noise level sig_v -> squared error of the velocity per future token (27, 252), state-loss inputs"""
        u = sig_v / (VSHIFT - (VSHIFT - 1.0) * sig_v); sig_a = ASHIFT * u / (1.0 + (ASHIFT - 1.0) * u)
        x0 = lat(ci); eps = torch.randn(NL * P, 96, device=dev, generator=gen); na_ = torch.randn(int(ai.numel()), 32, device=dev, generator=gen)
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - CTX_T
        video = (1.0 - sr) * x0 + sr * eps; audio = sig_a * na_
        rt = torch.full((S,), 1.0 - float(sig_v), dtype=torch.float32); rt[vi] = (1.0 - sr[:, 0]).cpu(); rt[ai] = 1.0 - float(sig_a)
        ts, tix = torch.unique(rt, sorted=True, return_inverse=True); st = (None, None)
        if inj is not None and inj.calib is None: inj.mem, st = state(ci if sci is None else sci, grad)
        with torch.set_grad_enabled(grad):
            pv = T(hidden_states=video[None], audio_hidden_states=audio[None], encoder_hidden_states=prm, timestep=ts.to(dev), timestep_indices=tix.to(dev),
                   return_dict=False, **lay)[0]
        if inj is not None: inj.mem = None
        err = (pv[0, NC * P:].float() - (x0 - eps)[NC * P:]).square().mean(-1).view(NFU, P)
        return err, st

    @torch.no_grad()
    def eval_fm(idx, mode='own'):
        """-> (clips, sigmas, 3): mean error over all / moving / other future tokens; noise fixed by (clip, sigma), the same in every arm"""
        o = np.full((len(idx), len(SIG), 3), np.nan); gen = torch.Generator(device=dev)
        for i, ci in enumerate(idx):
            ci = int(ci); sci = int(idx[(i + len(idx) // 2) % len(idx)]) if mode == 'shuf' else None; mk = mov(ci)
            for j, sg in enumerate(SIG):
                gen.manual_seed(1000003 * ci + 7919 * j + 17); err, _ = fm(ci, sg, gen, sci)
                o[i, j] = [float(err.mean()), float(err[mk].mean()) if bool(mk.any()) else np.nan, float(err[~mk].mean())]
        return o
    summ = lambda o: {('s%.2f' % sg): dict(zip(('all', 'mov', 'rest'), [round(float(x), 6) for x in np.nanmean(o[:, j], 0)])) for j, sg in enumerate(SIG)}
    def state_eval(idx):
        if a.arm != 'lpd' or len(idx) == 0: return None
        r = TD.evaluate(net, xs, g, idx, bs=8); return {k: r[k]['dyn'] for k in ('model', 'cv', 'zero')} | {'triggered': r['model']['triggered'], 'zero_triggered': r['zero']['triggered']}

    res = dict(name=a.name, args=vars(a), sizes={k: len(v) for k, v in sp.items()}, sigmas=SIG, clips_val=[int(i) for i in sp['val']], clips_test=[int(i) for i in sp['test_id']])
    lf = open(out + '/log.jsonl', 'a'); t0 = time.time(); gen = torch.Generator(device=dev).manual_seed(a.seed * 7919 + 5)
    if use_state:
        # ---------------- calibration of the adapters' input statistics (base H3, no injection)
        inj.calib = {}; cg = torch.Generator(device=dev).manual_seed(12345); ids = sp['train'][:: max(1, len(sp['train']) // 16)][:16]
        with torch.no_grad():
            for i, ci in enumerate(ids): uu = 0.02 + 0.96 * (i + 0.5) / len(ids); fm(int(ci), VSHIFT * uu / (1 + (VSHIFT - 1) * uu), cg)
        inj.finish_calib()
        pa = list(inj.ad.parameters()) + list(menc.parameters()); pn = [p for p in net.parameters() if p.requires_grad]
        log('trainable: adapters + memory %.2f M, extractor / dynamics %.2f M' % (sum(p.numel() for p in pa) / 1e6, sum(p.numel() for p in pn) / 1e6))
        opt = torch.optim.AdamW([dict(params=pa, lr=a.lr)] + ([dict(params=pn, lr=a.lr_dyn)] if pn else []), weight_decay=a.wd); warm = min(100, max(1, a.steps // 10))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))
        res['state_test_before'] = state_eval(sp['test_id'])
    v0 = eval_fm(sp['val']); res['val_step0'] = summ(v0); log('val step 0', json.dumps(res['val_step0']))

    # ---------------- training
    if use_state:
        tr = sp['train']; perm = []; acc = {}; cgen = torch.Generator().manual_seed(a.seed); tl = time.time()
        for s in range(a.steps):
            if not perm: perm = [int(tr[i]) for i in torch.randperm(len(tr), generator=cgen)]
            ci = perm.pop(); u = min(max(float(torch.rand((), device=dev, generator=gen)), 0.02), 0.98); sig = VSHIFT * u / (1 + (VSHIFT - 1) * u)
            err, (D, u0) = fm(ci, sig, gen, grad=True); l_fm = err.mean(); loss = l_fm; parts = dict(fm=float(l_fm), sigma=sig)
            if a.arm == 'lpd' and train_dyn and a.w_state > 0:
                l_st, sp_ = TD.loss_fn(D, u0, list(range(1, TRO + 1)), g, torch.tensor([ci], device=dev), TRO, w, 'clip'); loss = loss + a.w_state * l_st
                parts['state'] = float(l_st)
            if not torch.isfinite(loss): log('non-finite loss at step', s, parts); res['nonfinite_step'] = s; break
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(pa, 1.0)
            if pn: torch.nn.utils.clip_grad_norm_(pn, 1.0)
            opt.step(); sched.step()
            for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
            acc['n'] = acc.get('n', 0) + 1
            if (s + 1) % a.log_every == 0 or s + 1 == a.steps:
                rec = dict(step=s + 1, sec=round(time.time() - t0), s_per_step=round((time.time() - tl) / acc['n'], 2), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                           **{k: round(v / acc['n'], 5) for k, v in acc.items() if k != 'n'})
                if (s + 1) % a.val_every == 0 or s + 1 == a.steps: rec['val'] = summ(eval_fm(sp['val']))
                lf.write(json.dumps(rec) + '\n'); lf.flush(); log(json.dumps(rec)); acc = {}; tl = time.time()

    # ---------------- final evaluation
    te = eval_fm(sp['test_id']); res['test'] = summ(te); res['test_clip'] = np.round(te, 6).tolist(); res['val_final'] = summ(eval_fm(sp['val']))
    if use_state:
        ts_ = eval_fm(sp['test_id'], 'shuf'); res['test_shuf'] = summ(ts_); res['test_shuf_clip'] = np.round(ts_, 6).tolist(); res['state_test_after'] = state_eval(sp['test_id'])
        torch.save(dict(adapters=inj.ad.state_dict(), menc=menc.state_dict(), net=net.state_dict(), args=vars(a)), out + '/ckpt.pt')
    res['sec'] = round(time.time() - t0); res['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    log('RESULT %s test fm' % a.name, json.dumps(res['test']), 'shuf', json.dumps(res.get('test_shuf')))
    log('RUN_DONE', a.name)


if __name__ == '__main__':
    main()
