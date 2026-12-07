#!/usr/bin/env python3
"""inloop.py -- LPD experiment L1 (milestone M7): the state INSIDE the denoising loop of the frozen MiniMax-H3. One GPU.

Two noise variables. The video has H3's sigma (shift 12). The state has its own s: the generative Evolve of gen_dyn.py (form 'traj'), X = the
dense Lagrangian displacement field at 23 knots, x_s = (1 - s) x0 + s eps, the denoiser gives an estimate of x0. Training draws s and sigma
INDEPENDENTLY (plus mass on s = 1 and s = 0), so ONE checkpoint supports every schedule of the two at sampling time.

  Render reads   the denoiser's current ESTIMATE x0_hat(X_s, s) (not the noisy X_s), through render.py's cross-attention adapters (same hooked
                 blocks, same memory encoder; token content = S0 + an embedding of s, kinematics = D, V of the estimate at the 27 future
                 latents, positions = grid + D). s = 1: the estimate from pure noise = the conditional mean = what R1 injects today.
                 s = 0: a sampled (or, in training, the true) trajectory. The displacement fed to Render is detached: flow matching trains
                 the adapters (and the extractor), the state losses train the state model.
  State reads    `extra` of gen_dyn.GenDyn.denoise: H3's hidden states of THIS forward at the input of blocks 19 / 29 / 39 on the 27 noisy
                 future latents (H3's own belief about the future at this sigma), standardised per channel, projected, taken for every
                 knot from its nearest future latent, both at the token's home cell (Eulerian) and at the place the state currently puts
                 that material, grid + D_hat (Lagrangian, bilinear) -- the mirror image of Render's moving positions. TapEnc.
  One step       x_a = den(X_s, s) without extra -> state loss a; memory(x_a) -> H3 forward at sigma -> flow-matching loss (future rows) and
                 the taps; x_b = den(X_s, s, extra(taps)) -> state loss b.   loss = fm + w_state (a + b).   One H3 forward per step.
The state model starts from a gen_dyn.py checkpoint (--gen-ckpt, form traj, source h3ctx, split id): one clip per step is far too little to
train a trajectory model from scratch (gen_dyn uses 6000 steps x 32 clips), here it is only fine-tuned (--lr-dyn) and learns to read.

Sampling schedules (LoopSampler, a callback for h3rig.Rig.sample; no extra H3 forward: step i reads the taps of forward i - 1):
  none          the base H3
  fixed-mean    s = 1 at every step, no reading: the regression estimate held fixed (R1's design)
  fixed-sample  the state is sampled completely first (no reading), then held (generative Evolve -> Render)
  loop-mean     s = 1 at every step, but the estimate is re-made every step WITH reading (isolates 'reading the video')
  ahead         s falls from 1 to 0 within the first rho * steps video steps, reading every step: the state is always cleaner than the video
  sync          s falls linearly over all video steps, reading every step
Evaluation inside this script (no sampling; paired noise = render.py's, so 'none' must reproduce R1's base arm): flow-matching error of the
future rows at sigma 0.6 / 0.9 / 0.98 (all / moving / rest tokens) with the state none / mean / samp / gt (/ shuf on test), and the STATE-READ
table: track error (train_dyn.score, dynamic bodies, ade68_c) of the estimate from pure noise without reading (a) and with reading the taps
of a forward at that sigma (b). If b < a, H3's hidden states on the noisy future add information to the state. The schedules themselves are
compared on generated video by the sampling evaluation (sample.py) with InLoop.load + LoopSampler.
Output: <out>/<name>/{result.json, log.jsonl, ckpt.pt}."""
import os, sys, json, time, math, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, train_dyn as TD, render as RD, gen_dyn as GD, h3rig as HR
from h3rig import NC, P, TRO, FUT, NFU, VSHIFT, log

DW = HR.DW; SUB = HR.SUB; K = GD.K
JK = [min(range(NFU), key=lambda j: (abs(FUT[j] - f), j)) for f in GD.KNOTS]         # the future latent nearest in time to each knot
assert len(JK) == K and JK[0] == FUT.index(5) and JK[-1] == NFU - 1 and all(abs(FUT[j] - f) <= 2 for j, f in zip(JK, GD.KNOTS)), JK
SCHED = ('none', 'fixed-mean', 'fixed-sample', 'loop-mean', 'ahead', 'sync')


class TapEnc(nn.Module):
    """H3 hidden states of the 27 noisy future latents -> `extra` (1, K, 252, d) for GenDyn.denoise. The last layer starts at zero: at step 0
    the reading denoiser equals the plain one."""
    def __init__(self, HD, blocks, d):
        super().__init__(); self.blocks = list(blocks); self.d = d
        for b in self.blocks: self.register_buffer('mu%d' % b, torch.zeros(HD)); self.register_buffer('sd%d' % b, torch.ones(HD))
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(HD), nn.Linear(HD, d)) for _ in self.blocks]); self.alpha = nn.Parameter(torch.zeros(len(self.blocks)))
        self.sg = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)); self.n = nn.LayerNorm(d)
        self.mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d)); nn.init.zeros_(self.mix[2].weight); nn.init.zeros_(self.mix[2].bias)
        self.register_buffer('jk', torch.tensor(JK), persistent=False)

    def forward(self, taps, sig_v, Dk, grid):
        """taps {block: (27, 252, HD) float32}, sig_v the video noise level of that forward, Dk (K, 252, 2) the state's displacement estimate
        at the knots (tokens)"""
        assert Dk.shape == (K, P, 2), Dk.shape; w = self.alpha.softmax(0)
        h = sum(w[l] * self.proj[l]((taps[b] - getattr(self, 'mu%d' % b)) / getattr(self, 'sd%d' % b)) for l, b in enumerate(self.blocks))   # (27, 252, d)
        h = self.n(h + self.sg(GD.semb(torch.tensor([float(sig_v)], device=h.device), self.d))[0]); hk = h[self.jk]                         # (K, 252, d)
        lag = M.readout(hk[:, None], grid[None] + Dk)[:, :, 0]                                                                               # at grid + D
        return self.mix(torch.cat([hk, lag], -1))[None]


class InLoop(nn.Module):
    """everything trainable around the frozen H3: the state model (gen_dyn.GenDyn, traj), Render's memory encoder + s embedding, TapEnc.
    The adapters live in the injector (hooks on the Rig's transformer): self.inj.ad."""
    def __init__(self, rig, gen, blocks, taps, dq):
        super().__init__(); self.rig, self.gen, self.d = rig, gen, gen.d; dev = rig.dev
        rig.tap(taps)                                                     # before the adapters' hooks (different blocks anyway)
        self.inj = RD.Injector(rig.T, blocks, rig.HD, dq, 8, rig.vs, dev); self.ad = self.inj.ad
        self.menc = RD.MemEnc(self.d, dq); self.sr = nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, self.d))
        nn.init.zeros_(self.sr[2].weight); nn.init.zeros_(self.sr[2].bias); self.tapenc = TapEnc(rig.HD, taps, self.d); self.to(dev)
        self.grid = M.grid_xy(dev); self.fut = torch.tensor(FUT, device=dev); self.s_const = None      # set: Render is told this s whatever the state is

    def memory(self, xh, S0, G, s):
        """xh (K, 252, 2) estimate of x0 (X units), s float -> (mem, mpos, qpos) for the injector, D (90, 252, 2) tokens (frames 1..90)"""
        assert xh.shape == (K, P, 2), xh.shape; dev = xh.device; s = s if self.s_const is None else self.s_const; Da = GD.to_D(xh, list(range(0, TRO + 1)))                 # frame 0 = zeros
        f = self.fut; dl = f.clamp(max=4); Dk = Da[f]; Vk = (Dk - Da[f - dl]) * (4.0 / dl.float())[:, None, None]
        Zk = (S0[0] + self.sr(GD.semb(torch.tensor([float(s)], device=dev), self.d))[0])[None].expand(NFU, -1, -1)
        mem, mpos = self.menc(Zk, Dk, Vk, torch.zeros(P, device=dev), G, self.grid)
        return (mem, mpos, self.grid[None].expand(NFU, -1, -1)), Da[1:]

    def read(self, sig_v, xh):
        """`extra` from the taps of the last H3 forward (run at video noise sig_v), read at the positions of the estimate xh (K, 252, 2)"""
        return self.tapenc(self.rig.taps, sig_v, GD.XS * xh, self.grid)

    def state_dict_all(self):
        return dict(adapters=self.inj.ad.state_dict(), menc=self.menc.state_dict(), sr=self.sr.state_dict(), tapenc=self.tapenc.state_dict(), gen=self.gen.state_dict())

    @staticmethod
    def load(rig, ckpt, cache, train_idx):
        """a checkpoint of this script on a Rig -> (InLoop in eval mode, feature streams). One InLoop per Rig (hooks stay registered)."""
        ck = torch.load(ckpt, map_location='cpu', weights_only=True); a = ck['args']; dev = rig.dev
        xs = [RD.FeatCPU('%s/feat_h3ctx_l%02d.npy' % (cache, int(l)), train_idx, dev) for l in a['layers'].split(',')]
        ga = ck['gen_args']; gen = GD.GenDyn(ck['dims'], NC, 'traj', ga['dim'], 8, True, False, ga['blocks']).to(dev)
        L = InLoop(rig, gen, [int(x) for x in a['blocks'].split(',')], [int(x) for x in a['taps'].split(',')], a['dq'])
        L.inj.ad.load_state_dict(ck['adapters']); L.menc.load_state_dict(ck['menc']); L.sr.load_state_dict(ck['sr']); L.tapenc.load_state_dict(ck['tapenc'])
        L.gen.load_state_dict(ck['gen']); L.eval(); L.inj.ad.eval(); L.args = a; L.s_const = 0.0 if a.get('inject', 'est') == 'gt' else None; log('in-loop model %s loaded from %s' % (a['name'], ckpt)); return L, xs


class LoopSampler:
    """the state side of one sampling run: cb(i, sigma, x) is h3rig.Rig.sample's callback (called before forward i). begin() -> cb -> end()."""
    def __init__(self, L, xs): self.L, self.xs = L, xs

    @torch.no_grad()
    def begin(self, ci, sched, steps=30, seed=0, sample_k=0, rho=0.4, n_state=16):
        assert sched in SCHED, sched; L = self.L; dev = L.rig.dev; self.sched, self.steps, self.i_seen = sched, steps, -1
        it = torch.tensor([int(ci)], device=dev); self.S0, self.G = L.gen.cond([x[it] for x in self.xs], L.grid)
        self.X = GD.noise_for([int(ci)], sample_k, seed, dev); self.xh = None; self.sig_prev = None; self.trace = []
        i = torch.arange(steps + 1, dtype=torch.float32)
        if sched in ('fixed-mean', 'loop-mean'): self.sg = torch.ones(steps + 1)
        elif sched == 'ahead': self.sg = (1.0 - i / max(1.0, rho * steps)).clamp(min=0.0)
        elif sched == 'sync': self.sg = 1.0 - i / steps
        else: self.sg = torch.zeros(steps + 1)
        if sched == 'fixed-sample': self.xh = L.gen.sample(self.S0, self.G, L.grid, n_state, x_init=self.X)[0]
        elif sched == 'fixed-mean': self.xh = L.gen.denoise(self.X, torch.ones(1, device=dev), self.S0, self.G, L.grid)[0]

    @torch.no_grad()
    def cb(self, i, sigma, x):
        L = self.L; dev = L.rig.dev; assert i == self.i_seen + 1, 'callback out of order'; self.i_seen = i
        if self.sched == 'none': L.inj.mem = None; return
        s = float(self.sg[i]); s2 = float(self.sg[i + 1])
        if self.sched in ('loop-mean', 'ahead', 'sync') and s > 0:
            ex = L.read(self.sig_prev, self.xh) if i > 0 else None                       # taps of forward i - 1, read at the previous estimate
            self.xh = L.gen.denoise(self.X, torch.full((1,), s, device=dev), self.S0, self.G, L.grid, extra=ex)[0]
            if s2 < s: self.X = GD.ddim_step(self.X, self.xh[None], s, s2)                # s2 = 0 -> X = the estimate: the state is final
        s_in = s if self.sched not in ('fixed-sample',) else 0.0
        L.inj.mem, _ = L.memory(self.xh, self.S0, self.G, s_in); self.sig_prev = sigma; self.trace.append((s, float(self.xh.norm())))

    def end(self):
        """-> the final state estimate (K, 252, 2) in X units (None for 'none'); disarms the injection"""
        self.L.inj.mem = None; return self.xh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--gen-ckpt', required=True, help='gen_dyn.py checkpoint (form traj, source h3ctx, split id)')
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr-dyn', type=float, default=3e-5)
    ap.add_argument('--wd', type=float, default=0.01); ap.add_argument('--w-state', type=float, default=1.0); ap.add_argument('--w', default='mov=1,sta=0.3,vel=1,dsta=0.1,dbody=0.5')
    ap.add_argument('--p1', type=float, default=0.25, help='fraction of steps with s = 1 (estimate from pure noise)')
    ap.add_argument('--p0', type=float, default=0.25, help='fraction of steps with s = 0 (the true trajectory)')
    ap.add_argument('--inject', default='est', choices=['est', 'gt'], help="what Render is trained on: est = the denoiser's estimate at the drawn s (it learns how far to trust the state); gt = always the TRUE trajectory (it learns that the state decides the motion; at sampling it follows whatever state it is given)")
    ap.add_argument('--blocks', default='8,14,20,26,32,38'); ap.add_argument('--taps', default='19,29,39'); ap.add_argument('--dq', type=int, default=384)
    ap.add_argument('--n-state', type=int, default=16); ap.add_argument('--val-every', type=int, default=1000); ap.add_argument('--nval', type=int, default=24)
    ap.add_argument('--sig', default='0.6,0.9,0.98'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=50); ap.add_argument('--loop-smoke', type=int, default=0, help='sampler steps of a smoke run of every schedule on one clip (0 = off)')
    ap.add_argument('--cache', default=SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-l1'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    SIG = [float(x) for x in a.sig.split(',')]; BL = [int(x) for x in a.blocks.split(',')]; TP = [int(x) for x in a.taps.split(',')]
    w = {k: float(v) for k, v in (kv.split('=') for kv in a.w.split(','))}

    # ---------------- data
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); spf = TD.splits('id', stems, scene, held, g)
    sp = {k: (v[:a.limit] if a.limit else v) for k, v in spf.items()}; sp['val'] = sp['val'][:a.nval]
    lat = HR.lat_loader(a.cache, n, dev); mov = HR.MovLabels(stems, dev); T = GD.build_targets(g, True); GD.selftest(T, g, dev)

    # ---------------- the state model (gen_dyn checkpoint) and its inputs
    gen = GD.load(a.gen_ckpt, dev); ga = gen.args
    assert gen.form == 'traj' and ga['source'] == 'h3ctx' and ga['split'] == 'id' and int(ga['splat']) == 1 and not ga['limit'], ga
    xs = [RD.FeatCPU('%s/feat_h3ctx_l%02d.npy' % (a.cache, int(l)), spf['train'], dev) for l in ga['layers'].split(',')]; dims = [x.shape[-1] for x in xs]
    assert all(len(x) == n and x.shape[1] == NC for x in xs)
    for x, (mu, sd) in zip(xs, gen.feat_stats):                              # the standardisation must be the one the checkpoint was trained with
        dm = float(((x.mu.cpu() - mu).abs() / sd).max()); ds = float((x.sd.cpu() / sd - 1).abs().max()); assert dm < 1e-2 and ds < 1e-2, ('feature statistics differ from the checkpoint', dm, ds)
    gen.train(); gen.requires_grad_(True); a.layers = ga['layers']

    # ---------------- H3 + everything around it
    rig = HR.Rig(a.model, dev); L = InLoop(rig, gen, BL, TP, a.dq); inj = L.inj; grid = L.grid; L.s_const = 0.0 if a.inject == 'gt' else None
    idt = lambda ci: torch.tensor([int(ci)], device=dev)

    @torch.no_grad()
    def state_of(ci, mode):
        """-> (estimate (K, 252, 2), s, S0, G) of clip ci for an evaluation mode; the state noise is fixed by (seed, clip)"""
        S0, G = gen.cond([x[idt(ci)] for x in xs], grid); z = GD.noise_for([int(ci)], 0, a.seed, dev)
        if mode == 'mean': return gen.denoise(z, torch.ones(1, device=dev), S0, G, grid)[0], 1.0, S0, G
        if mode == 'samp': return gen.sample(S0, G, grid, a.n_state, x_init=z)[0], 0.0, S0, G
        assert mode == 'gt', mode; return T['x0'][int(ci)], 0.0, S0, G

    MODES = ['none', 'mean', 'samp', 'gt']

    @torch.no_grad()
    def eval_fm(idx, modes):
        """-> fm (clips, sigmas, modes, 3): mean error over all / moving / other future tokens (noise = render.py's paired evaluation noise);
        state-read: body tracks (frames EVF) of the estimate from pure noise without reading (a) and with reading the taps of the 'mean'
        forward at each sigma (b): pa (clips, Q, F, 2), pb (sigmas, clips, Q, F, 2)"""
        o = np.full((len(idx), len(SIG), len(modes), 3), np.nan); rng = torch.Generator(device=dev); pa, pb = [], [[] for _ in SIG]
        for i, ci in enumerate(idx):
            ci = int(ci); mk = mov(ci); x0 = lat(ci); q = g['q'][idt(ci)]
            for m, mode in enumerate(modes):
                if mode == 'none': mem = None
                else:
                    src = int(idx[(i + len(idx) // 2) % len(idx)]) if mode == 'shuf' else ci
                    xh, s, S0, G = state_of(src, 'samp' if mode == 'shuf' else mode); mem, _ = L.memory(xh, S0, G, s)
                    if mode == 'mean': pa.append(M.readout(GD.to_D(xh[None], GD.EVF), q)[0])
                for j, sg in enumerate(SIG):
                    rng.manual_seed(HR.eval_seed(ci, j)); inj.mem = mem; err, _ = rig.fm_err(x0, sg, rng); inj.mem = None
                    o[i, j, m] = [float(err.mean()), float(err[mk].mean()) if bool(mk.any()) else np.nan, float(err[~mk].mean())]
                    if mode == 'mean':
                        z = GD.noise_for([ci], 0, a.seed, dev); xb = gen.denoise(z, torch.ones(1, device=dev), S0, G, grid, extra=L.read(sg, xh))
                        pb[j].append(M.readout(GD.to_D(xb, GD.EVF), q)[0])
        return o, (torch.stack(pa) if pa else None), ([torch.stack(p) for p in pb] if pa else None)

    def summ(o, modes):
        return {mode: {('s%.2f' % sg): dict(zip(('all', 'mov', 'rest'), [round(float(x), 6) for x in np.nanmean(o[:, j, m], 0)])) for j, sg in enumerate(SIG)} for m, mode in enumerate(modes)}

    def read_table(idx, pa, pb):
        if pa is None: return None
        it = torch.as_tensor(np.asarray(idx), device=dev); pick = lambda r: {k: r['dyn'].get(k) for k in ('ade68_c', 'ade68', 'spd68', 'moved68')} | {'trig_ade68_c': r['triggered'].get('ade68_c')}
        return dict(a=pick(TD.score(pa, g, it)), b={('s%.2f' % sg): pick(TD.score(pb[j], g, it)) for j, sg in enumerate(SIG)}, zero=pick(TD.score(torch.zeros_like(pa), g, it)))

    res = dict(name=a.name, args=vars(a), gen_args=ga, sizes={k: len(v) for k, v in sp.items()}, sigmas=SIG, clips_val=[int(i) for i in sp['val']], clips_test=[int(i) for i in sp['test_id']])
    lf = open(out + '/log.jsonl', 'a'); t0 = time.time(); rng = torch.Generator(device=dev).manual_seed(a.seed * 7919 + 5)

    # ---------------- calibration of the per-channel statistics (base H3, no injection): adapters' inputs and the taps
    inj.calib = {}; cg = torch.Generator(device=dev).manual_seed(12345); ids = sp['train'][:: max(1, len(sp['train']) // 16)][:16]; acc_t = {b: [0.0, 0.0, 0] for b in TP}
    with torch.no_grad():
        for i, ci in enumerate(ids):
            uu = 0.02 + 0.96 * (i + 0.5) / len(ids); rig.fm_err(lat(int(ci)), VSHIFT * uu / (1 + (VSHIFT - 1) * uu), cg)
            for b in TP:
                t = rig.taps[b].double().flatten(0, 1); acc_t[b][0] = acc_t[b][0] + t.sum(0); acc_t[b][1] = acc_t[b][1] + (t * t).sum(0); acc_t[b][2] += t.shape[0]
    inj.finish_calib()
    for b in TP:
        s1, s2, cnt = acc_t[b]; mu = s1 / cnt; sd = (s2 / cnt - mu * mu).clamp(min=0).sqrt(); sd = sd.clamp(min=1e-2 * float(sd.median()) + 1e-8)
        getattr(L.tapenc, 'mu%d' % b).copy_(mu.float()); getattr(L.tapenc, 'sd%d' % b).copy_(sd.float())
        log('tap block %d: channel sd median %.3g max %.3g (%d rows)' % (b, float(sd.median()), float(sd.max()), cnt))

    pa = list(inj.ad.parameters()) + list(L.menc.parameters()) + list(L.sr.parameters()); pt = list(L.tapenc.parameters()); pn = list(gen.parameters())
    log('trainable: adapters + memory %.2f M, tap encoder %.2f M, state model %.2f M' % tuple(sum(p.numel() for p in ps) / 1e6 for ps in (pa, pt, pn)))
    opt = torch.optim.AdamW([dict(params=pa, lr=a.lr), dict(params=pt, lr=a.lr), dict(params=pn, lr=a.lr_dyn)], weight_decay=a.wd); warm = min(100, max(1, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))

    def validate(tag):
        o, qa, qb = eval_fm(sp['val'], MODES); r = dict(fm=summ(o, MODES), read=read_table(sp['val'], qa, qb)); log('val', tag, json.dumps(r)); return r
    res['val_step0'] = validate('step 0')
    f0 = res['val_step0']['fm']; assert all(abs(f0[m][k]['all'] - f0['none'][k]['all']) < 1e-3 * f0['none'][k]['all'] for m in MODES for k in f0['none']), ('zero-initialised adapters must leave the base H3 unchanged at step 0', f0)
    rb = DW + '/runs/lpd-r1/base/result.json'
    if os.path.exists(rb) and not a.limit:                                   # 'none' must be R1's base arm on the same clips (render.py's val_step0)
        r1 = json.load(open(rb))
        if r1.get('clips_val') == res['clips_val']:
            d = max(abs(r1['val_step0'][k][c] - f0['none'][k][c]) / max(1e-9, r1['val_step0'][k][c]) for k in f0['none'] for c in ('all', 'mov', 'rest'))
            res['parity_r1_base'] = d; log('parity with R1 base (val step 0), max relative difference %.3g' % d)

    # ---------------- training
    tr = sp['train']; perm = []; acc = {}; cgen = torch.Generator().manual_seed(a.seed); tl = time.time(); res['val'] = {}
    for s_ in range(a.steps):
        if not perm: perm = [int(tr[i]) for i in torch.randperm(len(tr), generator=cgen)]
        ci = perm.pop(); it = idt(ci); u = min(max(float(torch.rand((), device=dev, generator=rng)), 0.02), 0.98); sig = VSHIFT * u / (1 + (VSHIFT - 1) * u)
        r = float(torch.rand((), device=dev, generator=rng)); sv = 1.0 if r < a.p1 else (0.0 if r < a.p1 + a.p0 else 0.02 + 0.98 * float(torch.rand((), device=dev, generator=rng)))
        x0s = T['x0'][ci]; Xs = ((1 - sv) * x0s + sv * torch.randn(x0s.shape, device=dev, generator=rng))[None]; st = torch.full((1,), sv, device=dev)
        S0, G = gen.cond([x[it] for x in xs], grid)
        xa = gen.denoise(Xs, st, S0, G, grid); la, _ = GD.loss_traj(xa, T, g, it, w)
        inj.mem, _ = L.memory(x0s if a.inject == 'gt' else xa[0].detach(), S0, G, sv); err, _ = rig.fm_err(lat(ci), sig, rng, grad=True); inj.mem = None; l_fm = err.mean()
        xb = gen.denoise(Xs, st, S0, G, grid, extra=L.read(sig, xa[0].detach())); lb, _ = GD.loss_traj(xb, T, g, it, w)
        loss = l_fm + a.w_state * (la + lb); parts = dict(fm=float(l_fm), st_a=float(la), st_b=float(lb), sigma=sig, s=sv)
        if not torch.isfinite(loss): log('non-finite loss at step', s_, parts); res['nonfinite_step'] = s_; break
        opt.zero_grad(set_to_none=True); loss.backward()
        for ps in (pa, pt, pn): torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step(); sched.step()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        acc['n'] = acc.get('n', 0) + 1
        if (s_ + 1) % a.log_every == 0 or s_ + 1 == a.steps:
            rec = dict(step=s_ + 1, sec=round(time.time() - t0), s_per_step=round((time.time() - tl) / acc['n'], 2), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                       **{k: round(v / acc['n'], 5) for k, v in acc.items() if k != 'n'}, alpha_tap=[round(float(x), 3) for x in L.tapenc.alpha.softmax(0)])
            if (s_ + 1) % a.val_every == 0 and s_ + 1 < a.steps: rec['val'] = validate('step %d' % (s_ + 1)); res['val'][str(s_ + 1)] = rec['val']
            lf.write(json.dumps(rec) + '\n'); lf.flush(); log(json.dumps({k: v for k, v in rec.items() if k != 'val'})); acc = {}; tl = time.time()

    # ---------------- final evaluation + checkpoint (and a reload check)
    L.eval(); TM = MODES + ['shuf']; o, qa, qb = eval_fm(sp['test_id'], TM); res['test'] = summ(o, TM); res['test_clip'] = np.round(o, 6).tolist(); res['test_modes'] = TM
    res['test_read'] = read_table(sp['test_id'], qa, qb); res['val_final'] = validate('final')
    torch.save(dict(L.state_dict_all(), args=vars(a), gen_args=ga, dims=dims), out + '/ckpt.pt')
    if a.loop_smoke:                                                         # every schedule once on one clip (few steps): the sampler path must run
        S = LoopSampler(L, xs); ci = int(sp['test_id'][0]); x0 = lat(ci); res['loop_smoke'] = {}
        for sc in SCHED:
            S.begin(ci, sc, steps=a.loop_smoke, seed=a.seed); x = rig.sample(x0[:NC * P], torch.Generator(device=dev).manual_seed(4242), steps=a.loop_smoke, cb=S.cb); xh = S.end()
            res['loop_smoke'][sc] = dict(lat_mse=float((x[NC * P:] - x0[NC * P:]).square().mean()), state_norm=None if xh is None else float(xh.norm()), s_trace=[round(t[0], 3) for t in S.trace])
        log('loop smoke', json.dumps(res['loop_smoke']))
    res['sec'] = round(time.time() - t0); res['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    log('RESULT %s test fm' % a.name, json.dumps(res['test']), 'read', json.dumps(res['test_read']))
    log('RUN_DONE', a.name)


if __name__ == '__main__':
    main()
