#!/usr/bin/env python3
"""h3rig.py -- the frozen MiniMax-H3 in the R1 layout as a reusable object: flow-matching forward, SAMPLING, hidden-state taps, VAE decode.
Shared by everything after R1 (sampling evaluation, interface comparison, state inside the denoising loop). GPU only.

It is render.py's H3 code moved out of main() without changing a number (render.py itself is left untouched: queued jobs run it):
  layout    the trainer's v2v layout, [text | audio | video], no keyframe rows, EMPTY prompt (empty_space_t2va.pt), 107 frames = 32 latent
            frames x 252 tokens (12 x 21), the 5 context latents held clean (row t = CTX_T = 0.999), the 27 future latents at sigma
  rows      video = (1 - sr) x0 + sr eps per row (sr = 0.001 on context rows, sigma on future rows); audio = sigma_a * noise (a zero
            placeholder on the shift-3 curve at the same u); text rows inherit the video timestep (= official build_row_timesteps)
  target    x0 - eps (the model output v); x_sigma' = x_sigma + (sigma - sigma') v  (= MiniMaxH3Scheduler.step)
  RNG       Rig.draw(gen) draws eps (NL P, 96) then the audio noise, the order of render.py's fm(): with eval_seed(ci, j) the noise of the
            paired evaluation is the same here and there.
Sampling (Rig.sample): the official grid, sigma_i = 12 b / (1 + 11 b), b = linspace(1, 0, steps + 1), 30 forwards by default, no CFG (the
checkpoint is guidance-distilled); context rows re-set every step to their clean value (h3e_core.Sampler.sample, ctx_mode 'clean');
audio 'zero' = the training placeholder sigma_a(u) * fixed noise (what the adapters were trained with), 'gen' = stepped with the model's
audio output as in the official sampler. cb(i, sigma, x) is called before every forward: set the injection memory / advance a state there.

R1State rebuilds an arm of render.py from its checkpoint (adapters, memory encoder, Extract + Evolve) and arms the injection for a clip;
memory() is render.py's state() verbatim."""
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_lat as CL

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); SUB = os.environ.get('LPD_SUB', DW + '/data/nvsynth/mt3sub')   # LPD_SUB: another set of the same form (mt3sub30: native 30 fps)
NC, NL, P, NF, TRO, CTX_T = 5, 32, 252, 107, 90, 0.999
OFF = [0, 4, 8, 12, 16]; tf = lambda k: 17 * (k // 5) + OFF[k % 5]
FUT = [tf(k) - 16 for k in range(NC, NL)]; NFU = NL - NC; assert FUT[0] == 1 and FUT[-1] == TRO and len(FUT) == NFU == 27
VSHIFT, ASHIFT = 12.0, 3.0
H, W, LH, LW = 384, 672, 24, 42


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
def sig_of_u(u, shift): return shift * u / (1.0 + (shift - 1.0) * u)
def u_of_sig(sig, shift): return sig / (shift - (shift - 1.0) * sig)
def eval_seed(ci, j): return 1000003 * int(ci) + 7919 * int(j) + 17          # render.py's paired-evaluation seed (clip, sigma index)


def sigma_grid(steps):
    """the official sampling grid: steps + 1 sigmas from 1 to 0 (MiniMaxH3Scheduler.set_timesteps(steps + 1), shift 12)"""
    b = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32); s = torch.unique_consecutive(VSHIFT * b / (1 + (VSHIFT - 1) * b))
    assert len(s) == steps + 1 and float(s[0]) == 1.0 and float(s[-1]) == 0.0, s; return [float(x) for x in s]


class Rig:
    def __init__(self, model=DW + '/models/MiniMaxAI__MiniMax-H3', dev='cuda', act_ckpt=True):
        from diffusers import MiniMaxH3Transformer3DModel
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
        self.dev = dev = torch.device(dev); self.model = model; self.smp = None; self.anchor = None
        e = torch.load(DW + '/probe_prep/bundle/h3train/empty_space_t2va.pt', map_location='cpu', weights_only=True)
        prm = e['prompt_embeds']; self.prm = (prm[0] if prm.dim() == 3 else prm).to(dev, torch.bfloat16)[None]; tags = e['text_token_tags'].reshape(-1).long()
        T = MiniMaxH3Transformer3DModel.from_pretrained(model, subfolder='transformer', torch_dtype=torch.bfloat16).to(dev).eval(); T.requires_grad_(False)
        self.T = T; self.HD = int(T.transformer_blocks[0].norm1.weight.shape[0]); na = audio_latent_num_frames(NF)
        if act_ckpt:
            # activation checkpointing of every block whose input carries a gradient (see render.py): pre-hooks run outside block.forward,
            # so adapters hooked there get their gradients directly and are not recomputed
            from torch.utils.checkpoint import checkpoint
            def ckpt_forward(orig):
                def fwd(h, *rest):
                    if torch.is_grad_enabled() and h.requires_grad: return checkpoint(orig, h, *rest, use_reentrant=False)
                    return orig(h, *rest)
                return fwd
            for blk in T.transformer_blocks: blk.forward = ckpt_forward(blk.forward)
        pos, tg, vi, ai, ti, ncond, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, NL, LH, LW, na, (1, 2, 2), 2, 2, 0, ())
        self.vs = int(vi[0]); assert ncond == 0 and vi.numel() == NL * P and torch.equal(vi, torch.arange(self.vs, self.vs + NL * P)), 'video rows must be one contiguous block'
        self.lay = dict(position_ids=pos.to(dev), token_tags=tg.to(dev), video_indices=vi.to(dev), audio_indices=ai.to(dev), text_indices=ti.to(dev))
        self.vi, self.ai, self.ti = vi, ai, ti; self.S = int(pos.shape[0]); self.na_rows = int(ai.numel()); self.taps = {}; self._tap_on = False
        log('H3 loaded: hidden %d, sequence %d rows (text %d, audio %d, video %d)' % (self.HD, self.S, ti.numel(), ai.numel(), vi.numel()))

    # ---------------- rows
    def draw(self, gen):
        """-> eps (NL P, 96), audio noise (rows, 32): render.py's draw order"""
        eps = torch.randn(NL * P, 96, device=self.dev, generator=gen); return eps, torch.randn(self.na_rows, 32, device=self.dev, generator=gen)

    def audio_sigma(self, sig_v): return sig_of_u(u_of_sig(sig_v, VSHIFT), ASHIFT)

    def forward(self, video, audio, sig_v, sig_a, grad=False):
        """video (NL P, 96) rows with the context rows at 1 - CTX_T noise and the future rows at sig_v; audio rows at sig_a.
        -> (video output (NL P, 96) float32, audio output float32). Row timesteps exactly as render.py's fm()."""
        sr = torch.full((NL * P, 1), float(sig_v), device=self.dev); sr[:NC * P] = 1.0 - CTX_T
        rt = torch.full((self.S,), 1.0 - float(sig_v), dtype=torch.float32); rt[self.vi] = (1.0 - sr[:, 0]).cpu(); rt[self.ai] = 1.0 - float(sig_a)
        ts, tix = torch.unique(rt, sorted=True, return_inverse=True)
        with torch.set_grad_enabled(grad):
            o = self.T(hidden_states=video[None], audio_hidden_states=audio[None], encoder_hidden_states=self.prm, timestep=ts.to(self.dev),
                       timestep_indices=tix.to(self.dev), return_dict=False, **self.lay)
        return o[0][0].float(), o[1][0].float()

    def noised(self, x0, eps, sig_v):
        sr = torch.full((NL * P, 1), float(sig_v), device=self.dev); sr[:NC * P] = 1.0 - CTX_T; return (1.0 - sr) * x0 + sr * eps

    def fm_err(self, x0, sig_v, gen, grad=False):
        """one forward at future noise level sig_v -> squared error of the velocity per future token (27, 252), eps (render.py's fm())"""
        sig_a = self.audio_sigma(sig_v); eps, na_ = self.draw(gen)
        pv, _ = self.forward(self.noised(x0, eps, sig_v), sig_a * na_, sig_v, sig_a, grad)
        return (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean(-1).view(NFU, P), eps

    # ---------------- sampling
    @torch.no_grad()
    def sample(self, x0_ctx, gen, steps=30, cb=None, audio='zero'):
        """x0_ctx (NC P, 96) clean context rows -> (NL P, 96) float32: context rows = x0_ctx, future rows = the sample.
        cb(i, sigma, x): called before forward i with the current rows (read-only use of x)."""
        assert audio in ('zero', 'gen') and x0_ctx.shape == (NC * P, 96), x0_ctx.shape
        sig = sigma_grid(steps); eps, na_ = self.draw(gen); x = eps.clone(); held = CTX_T * x0_ctx + (1.0 - CTX_T) * eps[:NC * P]; aud = na_.clone()
        for i in range(steps):
            s, s2 = sig[i], sig[i + 1]; sa, sa2 = self.audio_sigma(s), self.audio_sigma(s2); x[:NC * P] = held
            if self.anchor is not None:                                              # transport.py: the carried content is held on the preview while sigma > its threshold
                xa, am, sl = self.anchor; assert xa.shape == (NFU * P, 96) and am.shape == (NFU * P,), (xa.shape, am.shape)
                am = (am & (sl < float(s))) if torch.is_tensor(sl) else (am if float(s) > sl else None)      # sl: one threshold, or one per token (NFU P,)
                if am is not None and bool(am.any()): x[NC * P:][am] = ((1.0 - float(s)) * xa + float(s) * eps[NC * P:])[am].to(x.dtype)
            if cb is not None: cb(i, s, x)
            pv, pa = self.forward(x, aud if audio == 'gen' else sa * na_, s, sa)
            x[NC * P:] = x[NC * P:] + (s - s2) * pv[NC * P:]
            if audio == 'gen': aud = aud + (sa - sa2) * pa
        assert bool(torch.isfinite(x).all()), 'non-finite sample'
        x[:NC * P] = x0_ctx; return x

    # ---------------- hidden-state taps
    def tap(self, blocks):
        """from now on every forward stores the INPUT of these blocks (1-based) on the 27 future latents: self.taps[b] (27, 252, HD) float32,
        detached (context rows: self.taps_ctx[b] (5, 252, HD)). Register taps BEFORE adapters hooked on the same block if the tap must see
        the un-injected input (pre-hooks run in registration order)."""
        self.taps_ctx = {}
        def mk(b):
            def pre(mod, args):
                if self._tap_on:
                    h = args[0][0, self.vs:self.vs + NL * P].detach().float()
                    self.taps_ctx[b] = h[:NC * P].view(NC, P, -1); self.taps[b] = h[NC * P:].view(NFU, P, -1)
                return None
            return pre
        for b in blocks: self.T.transformer_blocks[b - 1].register_forward_pre_hook(mk(b))
        self._tap_on = True

    # ---------------- VAE
    @torch.no_grad()
    def decode(self, rows):
        """(NL P, 96) rows -> (107, 384, 672, 3) uint8 (the VAE is loaded on first use, float32)"""
        if self.smp is None: self.smp = CL.load_sampler(self.model, self.dev)
        lat = self.smp.unpatchify(rows.view(1, NL * P, 96).float(), NL, LH, LW); assert lat.shape == (1, 24, NL, LH, LW), lat.shape
        fr = self.smp.decode(lat); assert fr.shape == (NF, H, W, 3), fr.shape; return fr


def lat_loader(cache, n, dev):
    """-> f(ci) = the clean rows (NL P, 96) float32 of clip ci from lat_full.npy (memory-mapped)"""
    mm = np.load(cache + '/lat_full.npy', mmap_mode='r'); assert mm.shape == (n, NL, P, 96), mm.shape
    return lambda ci: torch.from_numpy(np.asarray(mm[int(ci)])).to(dev).view(NL * P, 96)


class MovLabels:
    """simulator 'moving' labels per future latent (27, 252) bool: a moving object covers the token at this or the previous latent (render.py)"""
    def __init__(self, stems, dev): self.stems, self.dev, self.c = stems, dev, {}
    def __call__(self, ci):
        ci = int(ci)
        if ci not in self.c:
            m = np.load('%s/labels_simgt/nvpool/labels/%s.npz' % (SUB, self.stems[ci]))['m'].astype(bool); assert m.shape == (31, P), m.shape
            self.c[ci] = torch.from_numpy(np.stack([m[min(k, 30)] | m[k - 1] for k in range(NC, NL)])).to(self.dev)
        return self.c[ci]


class R1State:
    """an arm of render.py rebuilt from <run>/ckpt.pt on a Rig (one R1State per Rig: the adapters' hooks stay registered).
    arm(ci) computes the state of clip ci (Extract + Evolve on the cached context features, or ctrl / gtd) and sets the injection memory;
    disarm() -> the base H3. arm() returns the displacement field D (90, 252, 2) that was injected (tokens; for the adherence metrics)."""
    def __init__(self, rig, ckpt, cache, g, train_idx):
        import model as M, render as RD, train_dyn as TD
        ck = torch.load(ckpt, map_location='cpu', weights_only=True); a = ck['args']; dev = rig.dev
        self.rig, self.g, self.args, self.kind = rig, g, a, a['arm']; assert self.kind in ('ctrl', 'gtd', 'lpd'), self.kind
        self.xs = [RD.FeatCPU('%s/feat_h3ctx_l%02d.npy' % (cache, int(l)), train_idx, dev) for l in a['layers'].split(',')]
        assert all(x.shape[1] == NC for x in self.xs)
        self.net = M.LPD([x.shape[-1] for x in self.xs], NC, a['variant'], 256, 8, True, False, 1).to(dev); self.net.load_state_dict(ck['net']); self.net.eval()
        self.inj = RD.Injector(rig.T, [int(x) for x in a['blocks'].split(',')], rig.HD, a['dq'], 8, rig.vs, dev); self.inj.ad.load_state_dict(ck['adapters']); self.inj.ad.eval()
        self.menc = RD.MemEnc(256, a['dq']).to(dev); self.menc.load_state_dict(ck['menc']); self.menc.eval(); self.grid = M.grid_xy(dev)
        log('R1 arm %s (%s) loaded from %s' % (a['name'], self.kind, ckpt))

    @torch.no_grad()
    def memory(self, ci, D=None):
        """render.py's state(): -> (mem, mpos, qpos), D (90, 252, 2). D given: that displacement field is injected instead of the arm's own
        (Z stays the arm's): for counterfactual / adherence tests."""
        dev, g, grid = self.rig.dev, self.g, self.grid; it = torch.tensor([int(ci)], device=dev); S0, G = self.net.ext([x[it] for x in self.xs], grid)
        flag = torch.zeros(P, device=dev)
        if self.kind == 'lpd':
            Dd, _, Z = self.net.dyn(S0, G, grid, TRO, ret_z=True); Dd = Dd[0]; Zf = Z[0]
        else:
            Zf = S0[0][None].expand(TRO, -1, -1)
            if self.kind == 'gtd':
                import gen_dyn as GD; Dd, flag = GD.gt_field(g, ci)
            else: Dd = torch.zeros(TRO, P, 2, device=dev)
        if D is not None: assert D.shape == (TRO, P, 2), D.shape; Dd = D.to(dev).float()
        Dp = torch.cat([torch.zeros(1, P, 2, device=dev), Dd], 0); f = torch.tensor(FUT, device=dev); dl = f.clamp(max=4)
        Dk = Dp[f]; Vk = (Dk - Dp[f - dl]) * (4.0 / dl.float())[:, None, None]; Zk = Zf[f - 1]
        mem, mpos = self.menc(Zk, Dk, Vk, flag, G, grid)
        return (mem, mpos, grid[None].expand(NFU, -1, -1)), Dd

    def arm(self, ci, D=None): self.inj.mem, Dd = self.memory(ci, D); return Dd
    def disarm(self): self.inj.mem = None
