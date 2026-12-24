#!/usr/bin/env python3
"""mix21_joint/arm_joint.py -- session 10 (2026-12-20): arm `joint` of mix21 (TRAIN_CONTRACT ADD2 §A row 'joint'): the PLAN and the VIDEO are
denoised TOGETHER. Each has its own noisy state and its own velocity; one forward gives both velocities; both states move at every sampler step;
each side reads the other inside that forward.

Shared with session 9 (runs/mix21/pa/INTERFACE.md v1, sha 05dd1ae7...a54d): the plan space p (27, 252, CP) = (future latent k <-> video latent
NC + k) x (video token i) x CP channels (pa_plan.CP; v1: vx, vy, r; v2 per session 9's ADD1), its target p*, w* = pa_plan.plan_target (= Read(cat(prefix_rows, future_rows)), loss side, no grad),
the distance D(a, b; w*), lambda_p = 1.0, the plan noise convention and rules, the conditions (prefix_rows + the sample's prompt rows), the
30-step grid. Imported from srcfield/handoff/mix21_pa/pa_plan.py (never copied); `ReadCodec` is the only place that touches it.

State and velocities
  video  x_sigma = (1 - sigma) x0 + sigma eps    (rows (NL P, 96); prefix rows held at CTX_T)  v_x = H3 output,  target x0 - eps
  plan   p_tau   = (1 - tau)   p* + tau  eps_p   (27, 252, 3)                                    v_p = plan head, target p* - eps_p
  sampler step i ('sync', the arm's inference; sigma_i on the official 30-step grid, tau_i = sigma_i):
         (v_x, v_p) = F(x, p, sigma_i, tau_i);   x[future] += (sigma_i - sigma_i+1) v_x;   p += (tau_i - tau_i+1) v_p
One forward (`joint_forward`) = arm_fm.render_forward (= pst_render.RenderH3.forward, R None, skv None) line for line, the SAME 8,420-row H3
sequence as fm, with a PLAN STREAM interleaved at the inputs of H3 blocks READ_AT (1-based taps 8 / 16 / 24 / 32 / 40 / 48 = inputs of
transformer_blocks[7 / 15 / 23 / 31 / 39 / 47]); it writes at WRITE_AT = 8 / 16 / 24 / 32 (the block inputs of session 9's PlanWrite):
  embed   P0[k, i] = W_in p_tau[k, i] + W_ctx (the 5 context rows of token i) + W_txt (mean prompt row) + E_k + E_row + E_col + emb(tau) + emb(sigma)
  READ    video -> plan: plan cell (k, i) cross-attends to the hidden of the 2 x 252 video tokens of latents NC + k - 1 and NC + k (the pair
          whose change the plan describes) at this depth; keys W_k LN(hidden) + row / col / which-latent embeddings; logit bias
          -|token - cell|^2 / (2 s^2), s learned per stage
  MIX     attention over the 252 cells of each k, then over the 27 k of each cell, then an MLP (pre-LN residuals)
  WRITE   plan -> video (WRITE_AT only): every hidden token of future latent NC + k cross-attends to the 252 plan cells of k (same bias); output
          W_out (ZERO-initialised) x gate, added to the FUTURE video rows only through AddExact (forward where(d != 0, h + d, h): bitwise h
          when d == 0; backward = a plain add, so W_out gets its gradient at step 0)
  head    v_p = Linear(GELU(Linear(LN(P_final) + W_t emb(tau))))
Why not extra H3 rows: an extra row inside H3's softmax changes every video output even with zero content (keys from the adaLN shift +
RoPE), breaking ADD2's step-0 rule (video output == fm's bitwise). Here, at step 0 every W_out is zero, each write is an exact no-op, and the
video output equals render_forward's bitwise (checked on CPU and GPU). Video -> plan is open from step 0 (the plan loss reads the video hidden
with the graph kept: its gradient also reaches the render LoRA -- declared); plan -> video opens after the first update.

Training (one (step, rank); all randomness from x['draw']: sigma / fm_seed from session 1's schedule, tau / eps_p from aux_seed):
  tau   u32(TAG, 'tau', aux_seed): 75 % tau = sigma (the sampling diagonal), 25 % tau = 1 (plan pure noise: the plan must come from the prefix
        + the noisy video; the video gets no plan information). Never tau < sigma (session 1 ruling: the plan is never cleaner than the
        video, so the video cannot learn to copy future information it will not have at inference); sigma = 1 -> tau = 1.
        [declared difference to pa's independent s]
  eps_p torch.Generator(dev).manual_seed(u32('mix21/plan_noise_v1', 'train', aux_seed))  (session 9's rule, for pairing)
  p*, w* = codec.target(prefix_rows, x['loss'].future_rows('loss')): LOSS SIDE; p* enters the forward only noised as p_tau with tau >= sigma
        (the plan analogue of x_sigma, the legal training noising); tau = 1 -> p_tau == eps_p exactly (asserted); the forward never receives
        p*, w* or eps_p. Conditions only from mix21_data.cond_view(x); future rows only through x['loss'] (roles fm_target / loss).
  loss  = fm + LAMBDA_PLAN * D(v_p, p* - eps_p; w*);  fm = mean((o - (x0 - eps))[future]^2) (session 1 / bidit20)
Sampling: video eps, audio noise = rig.draw(gen) EXACTLY as bidit_run.Sampler (paired with every arm); plan eps_p from its OWN generator
  torch.Generator(dev).manual_seed(u32('mix21/plan_noise_v1', key)) (nothing drawn from gen). Schedules with the same weights: 'sync'
  (inference: 30 forwards), 'video_only' (tau = 1 throughout, the plan never updated; in the training distribution), ('serial', 30, 30)
  (diagnostic mirror of pa: 30 plan updates at sigma = 1 with the video input = eps, then 30 video updates with the plan held at tau = 0;
  OUTSIDE the training distribution since tau < sigma is never trained -- the trained serial design is pa0).
Modes of joint_forward (same weights): 'joint'; 'cut' (no write: video == render_forward); 'noread' (the plan stream reads zeros: v_p does not
  depend on the video); 'shift:<d>' (time mismatch: plan k reads video latents of k + d and is written into latent k + d, clamped at the ends);
  'capture' (also returns the read hidden).
  python3 arm_joint.py selftest   -> arm_joint_selftest.py (CPU, synthetic; last line ARM_SELFTEST_OK <n> checks)"""
import os, sys, json, math, hashlib

import torch, torch.nn as nn

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (DW + '/srcfield/lpd', DW + '/srcfield/handoff/session5_state', DW + '/srcfield/handoff/session3_B/clean_fm_target_v1',
           DW + '/srcfield/handoff/bidit20', DW + '/srcfield/handoff/mix21', DW + '/srcfield/handoff/mix21_fm', DW + '/srcfield/handoff/mix21_pa', HERE):
    if _p not in sys.path: sys.path.insert(0, _p)

VERSION = 'mix21_joint_v1'
SELF = 'srcfield/handoff/mix21_joint/arm_joint.py'
TAG = 'mix21/joint_v1'                       # fixed tag for every seed of this arm (never derived from VERSION)
PLAN_NOISE_TAG = 'mix21/plan_noise_v1'       # session 9's rule (INTERFACE v1 §3)
NAME = 'joint'
NC, NL, P, GH, GW = 5, 32, 252, 12, 21
NFU = NL - NC
READ_AT = (8, 16, 24, 32, 40, 48)            # 1-based taps: the plan stream reads the INPUT of transformer_blocks[t - 1]
WRITE_AT = (8, 16, 24, 32)                   # ... and writes there (session 9's PlanWrite block inputs)
LAMBDA_PLAN = 1.0
LR_LORA, LR_PLAN = 1e-4, 1e-4
TAU_MIX = (('sync', 0.75), ('one', 0.25))     # session 1 ruling 2026-12-20: tau in {sigma, 1} only -- the plan is never cleaner than the video
DRAW_KEYS = ('step', 'rank', 'id', 'sig', 'fm_seed', 'txt_drop', 'aux_seed')
PARENT = DW + '/runs/lpd-s5/bidit20/train_formal_v2/arm_bi_step200.pt'
PARENT_SHA = '75c7db9364b107a8b1c593094583e5e531229459f1c4c97e031cb43e5e245c5a'


class Refused(Exception):
    pass


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def sig_of_u(u, shift=12.0): return shift * u / (1.0 + (shift - 1.0) * u)


def sigma_grid(steps):
    """h3rig.sigma_grid, re-implemented (no h3rig import at module level); equality with h3rig is a self-test case"""
    b = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32); s = torch.unique_consecutive(12.0 * b / (1 + 11.0 * b))
    assert len(s) == steps + 1 and float(s[0]) == 1.0 and float(s[-1]) == 0.0, s; return [float(x) for x in s]


def tensor_digest(items):
    h = hashlib.sha256()
    for n, t in items:
        a = t.detach().to('cpu', torch.float32).contiguous(); h.update(('%s|%s|' % (n, tuple(a.shape))).encode()); h.update(a.numpy().tobytes())
    return h.hexdigest()


class AddExact(torch.autograd.Function):
    """forward where(d != 0, h + d, h) (bitwise h where d == 0, also for -0.0); backward = a plain add (grad to both)"""
    @staticmethod
    def forward(ctx, h, d): return torch.where(d != 0, h + d, h)

    @staticmethod
    def backward(ctx, g): return g, g


def add_future(h, delta, vs):
    """h (1, S, HD): + delta (NFU, P, HD) on the future video rows only (vs + NC P .. vs + NL P), out of place, AddExact"""
    a, b = vs + NC * P, vs + NL * P
    return torch.cat([h[:, :a], AddExact.apply(h[:, a:b], delta.reshape(1, NFU * P, -1).to(h.dtype)), h[:, b:]], 1)


# ------------------------------------------------------------------ plan space (session 9's, imported)
def plan_distance(a, b, w):
    """INTERFACE v1 §1: D(a, b; w*) = sum_k,i [w ((a_vx - b_vx)^2 + (a_vy - b_vy)^2) + (a_r - b_r)^2] / sum_k,i (2 w + 1); a, b (27, 252, 3), w (27, 252)"""
    d2 = (a.float() - b.float()).square(); w = w.float()
    return (w * (d2[..., 0] + d2[..., 1]) + d2[..., 2]).sum() / (2.0 * w + 1.0).sum()


class ReadCodec:
    """the shared plan space through session 9's pa_plan (Read / plan_target / plan_distance). `mod` = an object with the same functions
    (CPU self-test only; refused in real runs by the caller's check of codec.real)."""
    Np = P

    def __init__(self, mod=None, fake=False):
        if mod is None:
            import pa_plan as mod; self.real = True
        else: self.real = False
        self.mod = mod; self.pinned = bool(getattr(mod, 'PINNED', False)); self.Cp = int(getattr(mod, 'CP', 3))       # plan channels from pa_plan.CP (v1: 3)
        self.fake = bool(fake)                                   # checks only: pa_plan.fake_target(id) (the cache layout) instead of the target cache
        if self.fake and not hasattr(mod, 'fake_target'): raise Refused('fake targets requested but the plan module has no fake_target')

    def spec(self): return dict(name='pa_plan.read', version=getattr(self.mod, 'VERSION', 'synthetic'), real=self.real, fake=self.fake, shape=(NFU, P, self.Cp),
                                constants={k: (list(v) if isinstance(v, tuple) else v) for k, v in ((k, getattr(self.mod, k)) for k in ('CP', 'CHANNELS', 'PHI_SCALES', 'V_S', 'R_S', 'S_S', 'PINNED', 'TAU', 'WIN', 'PA_READ_SHA', 'READER_SHA')
                                                                                                 if hasattr(self.mod, k))})

    def target_for(self, x, prefix_rows, dev):
        """p*, w* of sample x, LOSS SIDE only (called by extra_rows): pa_plan v2 plan_target(x) (session 9's target cache keyed by id, clip sha
        re-verified there) when plan_target takes ONE argument; else v1 plan_target(prefix_rows, x['loss'].future_rows('loss'))"""
        import inspect
        if self.fake or len(inspect.signature(self.mod.plan_target).parameters) == 1:
            with torch.no_grad(): p, w = self.mod.fake_target(str(x['id'])) if self.fake else self.mod.plan_target(x)
            p, w = torch.as_tensor(p).float(), torch.as_tensor(w).float()
            if tuple(p.shape) != (NFU, P, self.Cp) or tuple(w.shape) != (NFU, P): raise Refused('plan_target shapes %s %s' % (tuple(p.shape), tuple(w.shape)))
            return p.detach().to(dev), w.detach().to(dev)
        p, w = self.target(torch.as_tensor(prefix_rows).to(dev), future_rows_of(x, 'loss').to(dev)); return p.to(dev), w.to(dev)

    def target(self, prefix_rows, future_rows):
        """pa_plan.plan_target(prefix_rows, future_rows) -> (p* (27, 252, 3), w* (27, 252)) float32, no grad (loss side)"""
        with torch.no_grad():
            p, w = self.mod.plan_target(prefix_rows.float(), future_rows.float())
        p, w = p.float(), w.float()
        if tuple(p.shape) != (NFU, P, self.Cp) or tuple(w.shape) != (NFU, P): raise Refused('plan_target shapes %s %s' % (tuple(p.shape), tuple(w.shape)))
        return p.detach(), w.detach()

    def distance(self, a, b, w):
        f = getattr(self.mod, 'plan_distance', None)
        if f is not None: return f(a, b, w)
        if self.Cp != 3: raise Refused('no plan_distance in the plan module and CP != 3 (the local formula is v1\'s)')
        return plan_distance(a, b, w)

    def inputs(self, prefix_rows, prm):
        """the prefix-only conditions: pa_plan.plan_inputs (ctx (252, 480), txt (5120,)) when the module has it, else cond_inputs (same content)"""
        f = getattr(self.mod, 'plan_inputs', None)
        if f is None: return cond_inputs(prefix_rows, prm)
        pm = torch.as_tensor(prm); d = f(torch.as_tensor(prefix_rows).float(), pm[0] if pm.dim() == 3 else pm); return d['ctx'], d['txt']


def future_rows_of(x, role):
    """future rows ONLY through the loss-side object (mix21_data.LossSide; roles 'fm_target' / 'loss')"""
    ls = x.get('loss') if isinstance(x, dict) else None
    if ls is None or not hasattr(ls, 'future_rows'): raise Refused('x has no loss-side object x["loss"]')
    return torch.as_tensor(ls.future_rows(role))


def token_centres(dev):
    r = torch.arange(GH, device=dev).repeat_interleave(GW).float() + 0.5; c = torch.arange(GW, device=dev).repeat(GH).float() + 0.5
    return torch.stack([c, r], 1)


def plan_noise(key, dev, cp=3):
    """evaluation plan noise (27, 252, cp): torch.Generator(dev) seeded u32(PLAN_NOISE_TAG, key) -- separate from the video generator"""
    g = torch.Generator(device=dev); g.manual_seed(u32(PLAN_NOISE_TAG, str(key))); return torch.randn(NFU, P, int(cp), generator=g, device=dev)


def train_plan_noise(aux_seed, dev, cp=3):
    g = torch.Generator(device=dev); g.manual_seed(u32(PLAN_NOISE_TAG, 'train', int(aux_seed))); return torch.randn(NFU, P, int(cp), generator=g, device=dev)


def tau_draw(aux_seed, sig):
    """training plan noise level for one (step, rank) -> (tau, branch); deterministic in aux_seed; sig = the schedule's video sigma.
    tau = sigma (75 %, the sampling diagonal) or tau = 1 (25 %, plan pure noise); never tau < sigma (session 1 ruling); sigma = 1 -> tau = 1"""
    g = torch.Generator().manual_seed(u32(TAG, 'tau', int(aux_seed))); um = float(torch.rand((), generator=g)); acc = 0.0
    name = TAU_MIX[-1][0]
    for nm, pr in TAU_MIX:
        acc += pr
        if um < acc: name = nm; break
    return (float(sig), name) if name == 'sync' else (1.0, name)


def cond_inputs(prefix_rows, prm):
    """the prefix-only plan conditions (same raw content as session 9's plan_inputs): per token the 5 context rows of that token (252, 5 x 96)
    and the mean prompt row (5120,)"""
    pr = torch.as_tensor(prefix_rows).float()
    if tuple(pr.shape) != (NC * P, 96): raise Refused('prefix rows shape %s' % (tuple(pr.shape),))
    tok = pr.view(NC, P, 96).transpose(0, 1).reshape(P, NC * 96)
    pm = torch.as_tensor(prm).float(); pm = pm[0] if pm.dim() == 3 else pm
    return tok, pm.mean(0)


# ------------------------------------------------------------------ the plan stream (pure torch; CPU-tested)
def semb(t, d):
    half = d // 2; f = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half); a = float(t) * 1000.0 * f
    return torch.cat([torch.sin(a), torch.cos(a)])


class MHA(nn.Module):
    def __init__(s, dq, dkv, d, heads):
        super().__init__(); s.h = heads; s.q = nn.Linear(dq, d); s.k = nn.Linear(dkv, d); s.v = nn.Linear(dkv, d); s.o = nn.Linear(d, d)

    def attend(s, q, k, v, bias=None):
        """q (G, Nq, d), k / v (G, Nk, d) already projected -> (G, Nq, d)"""
        G, Nq, d = q.shape; Nk = k.shape[1]; hd = d // s.h
        q = q.view(G, Nq, s.h, hd).transpose(1, 2); k = k.view(G, Nk, s.h, hd).transpose(1, 2); v = v.view(G, Nk, s.h, hd).transpose(1, 2)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        if bias is not None: a = a + bias[:, None]
        return s.o((a.softmax(-1) @ v).transpose(1, 2).reshape(G, Nq, d))

    def forward(s, xq, xkv, bias=None, kv_add=None):
        k = s.k(xkv); k = k + kv_add if kv_add is not None else k
        return s.attend(s.q(xq), k, s.v(xkv), bias)


class Stage(nn.Module):
    def __init__(s, HD, d, heads, write):
        super().__init__()
        s.r_lnq, s.r_lnk, s.read = nn.LayerNorm(d), nn.LayerNorm(HD), MHA(d, HD, d, heads)
        s.row, s.col, s.which = nn.Embedding(GH, d), nn.Embedding(GW, d), nn.Embedding(2, d); s.log_s = nn.Parameter(torch.tensor(math.log(2.0)))
        s.s_ln, s.s_att, s.t_ln, s.t_att = nn.LayerNorm(d), MHA(d, d, d, heads), nn.LayerNorm(d), MHA(d, d, d, heads)
        s.f_ln = nn.LayerNorm(d); s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        s.has_write = bool(write)
        if write:
            s.w_lnq, s.w_lnk, s.write = nn.LayerNorm(HD), nn.LayerNorm(d), MHA(HD, d, d, heads); s.w_out = nn.Linear(d, HD); s.gate = nn.Parameter(torch.ones(()))
            with torch.no_grad(): s.w_out.weight.zero_(); s.w_out.bias.zero_()


class PlanStream(nn.Module):
    def __init__(s, HD, d=384, heads=6, seed=None, read_at=READ_AT, write_at=WRITE_AT, ntxt=5120, cp=3):
        super().__init__(); torch.manual_seed(u32(TAG, 'plan_stream_init') if seed is None else int(seed))
        if not set(write_at) <= set(read_at): raise Refused('every write tap must also be a read tap')
        s.HD, s.d, s.heads, s.ntxt, s.cp, s.read_at, s.write_at = int(HD), int(d), int(heads), int(ntxt), int(cp), tuple(read_at), tuple(write_at)
        s.inp = nn.Linear(s.cp, d); s.ctx = nn.Linear(NC * 96, d); s.txt = nn.Linear(ntxt, d)
        s.k_emb, s.row, s.col = nn.Embedding(NFU, d), nn.Embedding(GH, d), nn.Embedding(GW, d)
        s.t_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)); s.s_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.st = nn.ModuleList([Stage(HD, d, heads, t in s.write_at) for t in s.read_at])
        s.h_ln, s.h_t = nn.LayerNorm(d), nn.Linear(d, d); s.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, s.cp))
        with torch.no_grad(): s.head[2].weight.mul_(0.1); s.head[2].bias.zero_()
        s.register_buffer('tc', token_centres('cpu'), persistent=False)

    def groups(s):
        out = dict(embed=[p for m in (s.inp, s.ctx, s.txt, s.k_emb, s.row, s.col, s.t_mlp, s.s_mlp) for p in m.parameters()],
                   head=[p for m in (s.h_ln, s.h_t, s.head) for p in m.parameters()])
        for j, st in enumerate(s.st):
            out['read%d' % j] = [p for m in (st.r_lnq, st.r_lnk, st.read, st.row, st.col, st.which) for p in m.parameters()] + [st.log_s]
            out['mix%d' % j] = [p for m in (st.s_ln, st.s_att, st.t_ln, st.t_att, st.f_ln, st.ff) for p in m.parameters()]
            if st.has_write:
                out['write%d' % j] = [p for m in (st.w_lnq, st.w_lnk, st.write) for p in m.parameters()]
                out['wout%d' % j] = list(st.w_out.parameters()) + [st.gate]
        n = sum(len(v) for v in out.values()); assert n == len(list(s.parameters())), (n, len(list(s.parameters())))
        return out

    def pos_emb(s, dev):
        return s.row(torch.arange(GH, device=dev)).repeat_interleave(GW, 0) + s.col(torch.arange(GW, device=dev)).repeat(GH, 1)       # (P, d)

    def embed(s, p_tau, tau, sig, ctx_tok, txt):
        dev = s.inp.weight.device; p = p_tau.to(dev).float()
        if tuple(p.shape) != (NFU, P, s.cp): raise Refused('plan input shape %s' % (tuple(p.shape),))
        e = s.t_mlp(semb(tau, s.d).to(dev)) + s.s_mlp(semb(sig, s.d).to(dev))
        c = s.ctx(ctx_tok.to(dev).float()) + s.txt(txt.to(dev).float())[None]                                                         # (P, d)
        return s.inp(p) + c[None] + s.k_emb.weight[:, None] + s.pos_emb(dev)[None] + e[None, None], e

    def bias(s, st, a, b):
        d2 = (a[:, None, :] - b[None, :, :]).square().sum(-1); return (-d2 / (2.0 * torch.exp(st.log_s) ** 2))[None]

    def read(s, j, Pst, Hpair_k, Hpair_v):
        """Pst (NFU, P, d); Hpair_k / _v (NFU, 2P, d): projected keys / values of the latent pair (NC + k - 1, NC + k) -> Pst + rd"""
        st = s.st[j]; dev = Pst.device; tc = s.tc.to(dev)
        rd = st.read.attend(st.read.q(st.r_lnq(Pst)), Hpair_k, Hpair_v, s.bias(st, tc, torch.cat([tc, tc], 0))); return Pst + rd, rd

    def project_kv(s, j, Hall):
        """Hall (NFU + 1, P, HD) the video hidden of latents NC - 1 .. NL - 1 -> keys / values (NFU, 2P, d) per latent pair"""
        st = s.st[j]; dev = Hall.device; x = st.r_lnk(Hall.float()); k = st.read.k(x) + s_pos(st, dev)[None]; v = st.read.v(x)
        wk = st.which.weight
        kp = torch.cat([k[:-1] + wk[0], k[1:] + wk[1]], 1); vp = torch.cat([v[:-1], v[1:]], 1); return kp, vp

    def mix(s, j, Pst):
        st = s.st[j]; Pst = Pst + st.s_att(st.s_ln(Pst), st.s_ln(Pst))                                    # over the 252 cells of each k
        x = st.t_ln(Pst).transpose(0, 1); Pst = Pst + st.t_att(x, x).transpose(0, 1)                        # over the 27 k of each cell
        return Pst + st.ff(st.f_ln(Pst))

    def write(s, j, Pst, Hf):
        """Hf (NFU, P, HD) the future video hidden -> delta (NFU, P, HD) float32 (exactly zero at init: w_out = 0)"""
        st = s.st[j]; tc = s.tc.to(Pst.device)
        wr = st.write(st.w_lnq(Hf.float()), st.w_lnk(Pst), s.bias(st, tc, tc)); return st.w_out(wr) * st.gate

    def out(s, Pst, e): return s.head(s.h_ln(Pst) + s.h_t(e)[None, None])


def s_pos(st, dev):
    return st.row(torch.arange(GH, device=dev)).repeat_interleave(GW, 0) + st.col(torch.arange(GW, device=dev)).repeat(GH, 1)


def _shift_index(d, n=NFU):
    return torch.tensor([min(max(k + d, 0), n - 1) for k in range(n)], dtype=torch.long)


def joint_forward(R3, video, audio, sig_v, sig_a, plan_in, tau, stream, cond, grad, mode='joint'):
    """arm_fm.render_forward line for line (R None, skv None), with the plan stream at READ_AT / WRITE_AT. plan_in (NFU, P, 3) = p_tau;
    cond = (ctx_tok (P, 480), txt (5120,)) from ReadCodec.inputs (= pa_plan.plan_inputs). -> (video out (NL P, 96) float32, v_plan (NFU, P, 3) float32, stats)"""
    from diffusers.models.modeling_utils import get_parameter_dtype
    import pst_core as PC
    rig = R3.rig[0]; T = rig.T; dev = rig.dev; lay = rig.lay; S = rig.S; vs = rig.vs
    shift = int(mode.split(':', 1)[1]) if mode.startswith('shift:') else 0
    if mode not in ('joint', 'cut', 'noread', 'capture') and not mode.startswith('shift:'): raise Refused('mode %r' % mode)
    rix = _shift_index(shift).to(dev) if shift else None                         # plan k reads the pair of latent k + d (clamped)
    st_ = dict(mode=mode, read_norm=[], write_norm=[]); caps = {}
    with torch.set_grad_enabled(grad):
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - PC.CTX_T
        rt = torch.full((S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
        pos, tags = lay['position_ids'], lay['token_tags']
        ts, tix = torch.unique(rt, sorted=True, return_inverse=True); ts, tix = ts.to(dev), tix.to(dev)
        rope = T.rope(pos); temb = PC.time_emb(T, ts); ada = tix * 3 + tags
        ve = T.proj_in(video[None].to(get_parameter_dtype(T.proj_in))); ae = T.audio_proj_in(audio[None].to(get_parameter_dtype(T.audio_proj_in)))
        te = T.token_refiner(T.context_embedder(rig.prm.to(get_parameter_dtype(T.context_embedder))))
        h = te.new_zeros((1, S, te.shape[-1])).index_copy(1, lay['text_indices'], te).index_copy(1, lay['video_indices'], ve.to(te.dtype)).index_copy(1, lay['audio_indices'], ae.to(te.dtype))
        Pst, e = stream.embed(plan_in, tau, sig_v, cond[0], cond[1]); jr = {t: j for j, t in enumerate(stream.read_at)}
        for l, blk in enumerate(T.transformer_blocks):
            j = jr.get(l + 1)
            if j is not None:
                Hall = h[0, vs + (NC - 1) * P:vs + NL * P].reshape(NFU + 1, P, -1)                 # latents NC - 1 .. NL - 1 at this depth
                if mode == 'capture': caps[l + 1] = Hall.detach().float().clone()
                if mode == 'noread': Hall = torch.zeros_like(Hall)
                kp, vp_ = stream.project_kv(j, Hall)
                if shift: kp, vp_ = kp.index_select(0, rix), vp_.index_select(0, rix)
                Pst, rd = stream.read(j, Pst, kp, vp_); Pst = stream.mix(j, Pst); st_['read_norm'].append(float(rd.detach().norm()))
                if stream.st[j].has_write:
                    if mode in ('cut', 'capture'): st_['write_norm'].append(0.0)
                    else:
                        Hf = Hall[1:]
                        if shift:                                                                     # plan k is written into video latent k + d
                            Hq = Hf.index_select(0, rix); dl = stream.write(j, Pst, Hq)
                            delta = torch.zeros_like(dl).index_add(0, rix, dl * (torch.bincount(rix, minlength=NFU).float()[rix] ** -1)[:, None, None])
                        else: delta = stream.write(j, Pst, Hf)
                        h = add_future(h, delta, vs); st_['write_norm'].append(float(delta.detach().norm()))
            h = blk(h, temb, ada, rope, None)
        h = T.norm_out(h, temb, tix).to(get_parameter_dtype(T.proj_out)); out = T.proj_out(h[:, :S]).index_select(1, lay['video_indices'])
        vp = stream.out(Pst, e)
    if mode == 'capture': st_['captured'] = caps
    return out[0].float(), vp.float(), st_


def fm_loss(o, b):
    return (o[NC * P:] - (b['x0'] - b['eps'])[NC * P:]).float().square().mean()


# ------------------------------------------------------------------ the arm (TRAIN_CONTRACT ADD1 §B + ADD2 §B)
class Arm:
    name = NAME; version = VERSION; tap_blocks = (); inference_noop = False

    def __init__(self, E, codec=None, stream=None, allow_synthetic=False, allow_unpinned=False, allow_fake=False):
        import arm_fm as AF
        self.AF = AF; self.model, self.rig, self.TS = E['model'], E['rig'], E['TS']
        self.names, self.lora, self.dev, self.HD = list(E['names']), list(E['lora']), E['dev'], int(E['HD'])
        self.world, self.rank = int(E['world']), int(E['rank']); self.CFT = self.TS.CFT; self.R3 = self.model.R
        if self.R3.rig[0] is not self.rig: raise Refused('RenderH3 is bound to another rig')
        AF.check_lora(self.rig.T, self.names, self.lora, AF.LORA)
        self.codec = codec or ReadCodec()
        if not self.codec.real and not allow_synthetic: raise Refused('a synthetic plan codec is for the CPU self-test only')
        if self.codec.real and not self.codec.pinned and not allow_unpinned: raise Refused('pa_plan scales are not pinned (PINNED False): no training run')
        if self.codec.fake and not allow_fake: raise Refused('fake plan targets are for checks only: no training run')
        self.stream = (stream or PlanStream(self.HD, cp=self.codec.Cp)).to(self.dev).float(); self.stream.train()
        if self.stream.cp != self.codec.Cp: raise Refused('plan stream channels %d != plan codec CP %d' % (self.stream.cp, self.codec.Cp))
        AF.check_frozen(self.model, self.rig, self.lora + list(self.stream.parameters()))
        self._pend = None; self.init_digest = self.digest()

    def param_groups(self):
        return [dict(name='render_lora', params=list(self.lora), lr=LR_LORA, clip_group='lora'),
                dict(name='joint_plan', params=list(self.stream.parameters()), lr=LR_PLAN, clip_group='joint')]

    def _items(self):
        return [(k + s, self.lora[2 * i + j]) for i, k in enumerate(self.names) for j, s in enumerate(('.A', '.B'))] + [('plan.' + n, p) for n, p in self.stream.named_parameters()]

    def digest(self): return tensor_digest(self._items())

    def state_dict(self):
        return dict(arm=NAME, version=VERSION, names=list(self.names), lora=self.AF.lora_state(self.names, self.lora),
                    plan_stream={k: v.detach().cpu().clone() for k, v in self.stream.state_dict().items()}, codec=self.codec.spec(),
                    read_at=list(self.stream.read_at), write_at=list(self.stream.write_at), d=self.stream.d, heads=self.stream.heads, ntxt=self.stream.ntxt, cp=self.stream.cp)

    def load_state_dict(self, d):
        if d.get('arm') != NAME or d.get('version') != VERSION or list(d.get('names') or []) != self.names: raise Refused('state is for %r %r' % (d.get('arm'), d.get('version')))
        if list(d.get('read_at') or []) != list(self.stream.read_at) or list(d.get('write_at') or []) != list(self.stream.write_at) or int(d.get('d', -1)) != self.stream.d \
                or int(d.get('heads', -1)) != self.stream.heads or int(d.get('ntxt', -1)) != self.stream.ntxt or int(d.get('cp', -1)) != self.stream.cp:
            raise Refused('plan stream layout differs from the state')
        if d.get('codec') != self.codec.spec(): raise Refused('plan codec differs from the state')
        self.AF.put_lora(self.names, self.lora, d['lora']); self.stream.load_state_dict(d['plan_stream'])

    def _check(self, x, draw):
        """-> cv = mix21_data.cond_view(x) (the only view of x the conditions use); refuses a wrong draw / rank / id / rig text"""
        import mix21_data as MD
        miss = [k for k in DRAW_KEYS if k not in draw]
        if miss: raise Refused('draw lacks %s' % miss)
        cv = MD.cond_view(x)
        if int(draw['rank']) != self.rank or draw['id'] != cv['id']: raise Refused('draw is not this rank / sample')
        p = torch.as_tensor(cv['prm']); p = p[0] if p.dim() == 3 else p; rp = self.rig.prm[0]
        if tuple(rp.shape) != tuple(p.shape) or not torch.equal(rp, p.to(rp.device, rp.dtype)): raise Refused('the rig text is not this sample\'s prompt (TextSwitch.set first)')
        return cv


    def extra_rows(self, x, draw):
        """ADD2: no H3 sequence rows (returns None). Prepares this sample's plan side: p*, w* (loss side, kept inside the arm), tau, eps_p, p_tau,
        and the prefix-only conditions"""
        cv = self._check(x, draw)
        tau, br = tau_draw(draw['aux_seed'], draw['sig']); eps_p = train_plan_noise(draw['aux_seed'], self.dev, self.codec.Cp)
        if tau < float(draw['sig']): raise Refused('tau < sigma')
        p0, w0 = self.codec.target_for(x, cv['prefix_rows'], self.dev)
        p0, w0 = p0.to(self.dev), w0.to(self.dev); p_tau = ((1.0 - tau) * p0 + tau * eps_p).detach()
        if tau == 1.0 and not torch.equal(p_tau, eps_p): raise Refused('tau = 1 plan input is not the noise')
        cond = self.codec.inputs(cv['prefix_rows'], self.rig.prm)
        self._pend = dict(key=(int(draw['step']), int(draw['rank']), draw['id']), tau=tau, branch=br, p0=p0, w0=w0, eps_p=eps_p, p_tau=p_tau, cond=cond)
        return None

    def forward(self, ctx, video, audio, sig, sa, extra, grad, mode='joint'):
        """ADD2: (out_rows, aux); only p_tau, tau and the prefix-only conditions enter"""
        if self._pend is None: raise Refused('forward before extra_rows')
        if extra is not None: raise Refused('joint takes no R rows')
        R3 = ctx['R3'] if isinstance(ctx, dict) and 'R3' in ctx else self.R3
        pd = self._pend; o, vp, st = joint_forward(R3, video, audio, sig, sa, pd['p_tau'], pd['tau'], self.stream, pd['cond'], grad, mode)
        pd['video_sha'] = hashlib.sha256(video.detach().float().cpu().numpy().tobytes()).hexdigest()
        return o, dict(v_plan=vp, stats=st, key=pd['key'])

    def step_loss(self, x, draw, fm_out=None, aux=None, taps=None):
        """ADD2 step_loss(x, draw, fm_out, aux, taps) after extra_rows + forward, or ADD1 step_loss(x, draw) doing all three.
        The FM batch is re-made from the draw (fm_seed, sig: the trainer's rule) and checked against the video the forward saw."""
        cv = self._check(x, draw); g = torch.Generator(device=self.dev); g.manual_seed(int(draw['fm_seed']))
        b = self.CFT.fm_batch(self.rig, torch.as_tensor(cv['prefix_rows']), future_rows_of(x, 'fm_target'), g, float(draw['sig']), torch)
        if float(draw['sig']) == 1.0 and not torch.equal(b['video'][NC * P:], b['eps'][NC * P:]): raise Refused('sigma = 1 video input is not the noise')
        if fm_out is None:
            self.extra_rows(x, draw); fm_out, aux = self.forward(None, b['video'], b['aud'], b['sig'], b['sa'], None, True)
        pd = self._pend
        if pd is None or aux.get('key') != pd['key'] or pd['key'] != (int(draw['step']), int(draw['rank']), draw['id']): raise Refused('plan side is not this (step, rank, id)')
        if pd.get('video_sha') != hashlib.sha256(b['video'].detach().float().cpu().numpy().tobytes()).hexdigest(): raise Refused('the forward saw another video input than the draw gives')
        L_fm = fm_loss(fm_out, b); L_p = self.codec.distance(aux['v_plan'], pd['p0'] - pd['eps_p'], pd['w0']); loss = L_fm + LAMBDA_PLAN * L_p
        st = aux['stats']; self._pend = None
        logs = dict(fm=float(L_fm.detach()), plan=float(L_p.detach()), tau=float(pd['tau']), sig=float(draw['sig']), tau_is_one=float(pd['tau'] == 1.0),
                    read_norm=float(sum(st['read_norm'])), write_norm=float(sum(st['write_norm'])), w_mean=float(pd['w0'].mean()), txt_drop=float(bool(draw['txt_drop'])))
        return dict(loss=loss, fm=float(L_fm.detach()), extra=dict(plan=float(L_p.detach())), logs=logs, taps_used=(), pred=fm_out[NC * P:].detach(), pred_plan=aux['v_plan'].detach())

    def sampler_spec(self):
        return dict(arm=NAME, version=VERSION, code=SELF, sequence='the fm H3 sequence (no extra rows); plan stream reads taps %s, writes %s' % (list(READ_AT), list(WRITE_AT)),
                    sampler='JointSampler(rig, prefix_rows, gen, key, steps=30, schedule="sync"): 30 forwards; each gives v_x and v_p; both states updated every step',
                    video_noise='eps, audio noise = rig.draw(gen) exactly (bidit_run.Sampler order); context rows held at CTX_T x0 + (1 - CTX_T) eps',
                    plan_noise='eps_p = randn((27, 252, %d), torch.Generator(dev) seeded u32(%r, key)); nothing drawn from gen' % (self.codec.Cp, PLAN_NOISE_TAG),
                    conditions='prefix_rows + the rig prompt rows (pa_plan.plan_inputs via ReadCodec.inputs); no state, no R rows, no future', plan_from_prefix_function='ReadCodec.inputs(prefix_rows, prm) = pa_plan.plan_inputs, read by the plan stream; the plan state starts at eps_p',
                    plan_codec=self.codec.spec(), second_pass=None, plan_output='final plan returned as a diagnostic (not decoded, not used after the last step)', lora=dict(self.AF.LORA))


# ------------------------------------------------------------------ sampler
class JointSampler:
    """bidit_run.Sampler extended with the plan state. F(x, audio, sig, sa, p, tau) -> (v_x (NL P, 96), v_p (NFU, P, 3)).
    schedule: 'sync' (inference), ('serial', n_plan, n_video), 'video_only'"""
    def __init__(self, rig, x0_ctx, gen, key, steps=30, schedule='sync', cp=3):
        import h3rig as H3
        if getattr(rig, 'anchor', None) is not None: raise Refused('anchor not supported')
        if tuple(x0_ctx.shape) != (NC * P, 96): raise Refused('prefix rows shape %s' % (tuple(x0_ctx.shape),))
        self.rig, self.steps, self.schedule, self.key = rig, int(steps), schedule, str(key)
        self.eps, self.na = rig.draw(gen); self.x0c = x0_ctx; self.held = H3.CTX_T * x0_ctx + (1.0 - H3.CTX_T) * self.eps[:NC * P]
        self.eps_p = plan_noise(key, self.eps.device, cp); self.trace = []

    def run(self, F):
        rig = self.rig; x = self.eps.clone(); p = self.eps_p.clone(); n = [0]; first = []
        def call(s, t):
            sa = rig.audio_sigma(s); x[:NC * P] = self.held
            if not first: first.append(dict(video_future_is_eps=bool(torch.equal(x[NC * P:], self.eps[NC * P:])), plan_is_eps=bool(torch.equal(p, self.eps_p)), sig=s, tau=t))
            vx, vp = F(x, sa * self.na, s, sa, p, t); n[0] += 1; return vx, vp
        if self.schedule == 'sync':
            sg = sigma_grid(self.steps)
            for i in range(self.steps):
                s, s2 = sg[i], sg[i + 1]; vx, vp = call(s, s)
                x[NC * P:] = x[NC * P:] + (s - s2) * vx[NC * P:]; p = p + (s - s2) * vp; self.trace.append((s, s, float(p.norm()), float(vp.norm())))
        elif self.schedule == 'video_only':
            sg = sigma_grid(self.steps)
            for i in range(self.steps):
                s, s2 = sg[i], sg[i + 1]; vx, vp = call(s, 1.0); x[NC * P:] = x[NC * P:] + (s - s2) * vx[NC * P:]; self.trace.append((s, 1.0, float(p.norm()), float(vp.norm())))
        elif isinstance(self.schedule, tuple) and self.schedule[0] == 'serial':
            npl, nvi = int(self.schedule[1]), int(self.schedule[2]); tg = sigma_grid(npl)
            for i in range(npl):                                                       # plan first; the video input stays eps (sigma = 1)
                t, t2 = tg[i], tg[i + 1]; _, vp = call(1.0, t); p = p + (t - t2) * vp; self.trace.append((1.0, t, float(p.norm()), float(vp.norm())))
            sg = sigma_grid(nvi)
            for i in range(nvi):                                                       # then the video under the finished plan (tau = 0)
                s, s2 = sg[i], sg[i + 1]; vx, _ = call(s, 0.0); x[NC * P:] = x[NC * P:] + (s - s2) * vx[NC * P:]; self.trace.append((s, 0.0, float(p.norm()), 0.0))
        else: raise Refused('schedule %r' % (self.schedule,))
        if not (bool(torch.isfinite(x).all()) and bool(torch.isfinite(p).all())): raise Refused('non-finite sample')
        x[:NC * P] = self.x0c; self.forwards, self.first = n[0], first[0]; return x, p


def make_F(R3, stream, cond, mode='joint'):
    def F(x, audio, s, sa, p, t):
        with torch.no_grad():
            o, vp, _ = joint_forward(R3, x, audio, s, sa, p, t, stream, cond, False, mode); return o, vp
    return F


# ------------------------------------------------------------------ evaluation interface (session 4)
def as_uint8(fr):
    """film.as_uint8 (the frames path of bidit_run.sample)"""
    import numpy as np
    fr = fr.detach().cpu().numpy() if torch.is_tensor(fr) else np.asarray(fr)
    return fr if fr.dtype == np.uint8 else np.clip(fr, 0, 255).astype(np.uint8)


HANDOFF_KEYS = ('arm', 'step', 'ckpt', 'ckpt_sha256', 'base_model', 'parent_sha256', 'code_sha256', 'whitelist_sha256')


def load_handoff(path):
    """runs/mix21/eval_handoff/joint/HANDOFF.json -> dict; refuses any step but the scheduled final 2500 and a checkpoint whose sha differs"""
    d = json.load(open(path))
    miss = [k for k in HANDOFF_KEYS if k not in d]
    if miss: raise Refused('handoff lacks %s' % miss)
    if d['arm'] != NAME or isinstance(d['step'], bool) or int(d['step']) != 2500: raise Refused('joint handoff must be arm joint, step 2500 (got %r %r)' % (d['arm'], d['step']))
    import bidit as BD
    if BD.sha256_file(d['ckpt']) != d['ckpt_sha256']: raise Refused('checkpoint sha256 differs from the handoff')
    return d


class JointWindow:
    def __init__(self, base, arm_state, codec):
        self.rig, self.R3, self.codec = base['rig'], base['R3'], codec
        if arm_state['codec'] != codec.spec(): raise Refused('the plan codec of the checkpoint differs from the loaded pa_plan (%s vs %s)' % (arm_state['codec'], codec.spec()))
        self.stream = PlanStream(int(self.rig.HD), d=int(arm_state['d']), heads=int(arm_state['heads']), read_at=tuple(arm_state['read_at']), write_at=tuple(arm_state['write_at']),
                                 ntxt=int(arm_state['ntxt']), cp=int(arm_state['cp'])).to(self.rig.dev).float().eval()
        if self.stream.cp != codec.Cp: raise Refused('checkpoint plan channels %d != pa_plan CP %d' % (self.stream.cp, codec.Cp))
        self.stream.load_state_dict(arm_state['plan_stream'])

    def window(self, frames17, prefix_rows, gen, key, schedule='sync'):
        """-> dict(rows (8064, 96) float32, frames (107, 384, 672, 3) uint8, plan (27, 252, 3), ...). Reads ONLY prefix_rows (+ the rig prompt,
        set by the caller: the empty prompt for PIQ) and the noise; frames17 is checked for shape only."""
        import numpy as np
        fr = np.asarray(frames17)
        if fr.shape != (17, 384, 672, 3) or fr.dtype != np.uint8: raise Refused('frames17 must be (17, 384, 672, 3) uint8')
        x0c = torch.as_tensor(prefix_rows).float().to(self.rig.dev); cond = self.codec.inputs(prefix_rows, self.rig.prm)
        S = JointSampler(self.rig, x0c, gen, key, 30, schedule, self.stream.cp); x, p = S.run(make_F(self.R3, self.stream, cond))
        frames = as_uint8(self.rig.decode(x))
        return dict(rows=x.detach().float().cpu(), frames=frames, plan=p.detach().float().cpu(), forwards=S.forwards, first_call=S.first, trace=S.trace,
                    video_eps_sha256=hashlib.sha256(S.eps.detach().cpu().numpy().tobytes()).hexdigest(),
                    plan_eps_sha256=hashlib.sha256(S.eps_p.detach().cpu().numpy().tobytes()).hexdigest(), frames17_used=False)


def arm_state_from_ckpt(ck):
    """the joint arm state inside a trainer checkpoint (key 'arm_state' or 'arm') or the state itself"""
    if isinstance(ck, dict):
        for k in ('arm_state', 'arm'):
            v = ck.get(k)
            if isinstance(v, dict) and v.get('arm') == NAME and 'plan_stream' in v: return v
        if ck.get('arm') == NAME and 'plan_stream' in ck: return ck
    raise Refused('no %s arm state in the checkpoint' % NAME)


def _put_lora(names, lora, st):
    """arm_fm(_v2).put_lora: the render LoRA state {name: {A, B}} into the modules (names sorted, every name present)"""
    if sorted(st) != list(names): raise Refused('render LoRA keys differ from the state')
    with torch.no_grad():
        for i, k in enumerate(names): lora[2 * i].copy_(st[k]['A']); lora[2 * i + 1].copy_(st[k]['B'])


def _lora_equal(a, b):
    return sorted(a) == sorted(b) and all(torch.equal(torch.as_tensor(a[k]['A']).cpu(), torch.as_tensor(b[k]['A']).cpu()) and torch.equal(torch.as_tensor(a[k]['B']).cpu(), torch.as_tensor(b[k]['B']).cpu()) for k in a)


def build_sampler(handoff, dev=None, base=None, codec=None, main_self=None, extra_mods=None, set_empty_prompt=True):
    """-> JointWindow. handoff: session 1's mix21_eval_api(_r4).load_handoff dict (with 'arm_state' and 'lora' already loaded from ckpt_step2500.pt)
    or a dict with 'ckpt' / 'ckpt_path'. base = dict(rig, R3, names, lora) of an evaluation harness; None -> arm_fm_v2.build_E(main_self=main_self,
    extra_mods=extra_mods + {arm_joint}) unpacked (E, meta) -- the training base; main_self (the caller's __main__ file relative to the project) is
    then required, because bidit_run.setup audits __main__. The checkpoint's render LoRA and plan stream are put in; a handoff 'lora' that differs
    from arm_state['lora'] is refused; codec None -> pa_plan (its constants must equal the checkpoint's). With the built base the rig text is set to
    the empty prompt (mix21_data.empty_prompt, session 4's protocol)."""
    H = handoff
    st = H.get('arm_state') if isinstance(H.get('arm_state'), dict) else None
    if st is None:
        ck = H.get('ckpt_path') or H.get('ckpt')
        ck = ck if os.path.isabs(ck) else os.path.join(DW, ck)
        st = torch.load(ck, map_location='cpu', weights_only=False)
    st = arm_state_from_ckpt(st)
    if st.get('version') != VERSION: raise Refused('checkpoint is not a %s %s state' % (NAME, VERSION))
    if H.get('lora') is not None and not _lora_equal(H['lora'], st['lora']): raise Refused('handoff lora differs from arm_state lora')
    meta = None
    if base is None:
        if not main_self: raise Refused('build_sampler(base=None) needs main_self (the caller __main__ path relative to the project; bidit_run.setup audits it)')
        import arm_fm_v2 as AF2
        mods = dict(extra_mods or {}); mods.setdefault('arm_joint', SELF)
        E, meta = AF2.build_E(main_self=main_self, extra_mods=mods)
        base = dict(rig=E['rig'], R3=E['model'].R, names=E['names'], lora=E['lora'])
        if set_empty_prompt:
            import mix21_text as MT, mix21_data as MD
            pr, tg = MD.empty_prompt(); MT.TextSwitch(E['rig'], E['model'], E['TS'].PC).set(pr, tg, key='empty')
    _put_lora(list(base['names']), list(base['lora']), st['lora'])
    w = JointWindow(base, st, codec or ReadCodec()); w.build_meta = meta; return w


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        import arm_joint_selftest as AJS; sys.exit(0 if AJS.selftest() else 3)
    print(__doc__); sys.exit(2)
