#!/usr/bin/env python3
"""mix21_z13/arm_z.py -- session 13 (2026-12-22): two NEW arms OUTSIDE the seven formal mix21 groups (never in launch ARMS / the
release REGISTRY): `zcarry` and `zrebuild`. They are identical (H3 + the arm_bi_step200 render LoRA, inputs, conditions, sampling, budget, the
module set and parameter count, the six-channel PHI of pa_plan v3, the optimizer, the 2-step unrolled loss) EXCEPT for one thing:
  zcarry    a high-dimensional state Z is CARRIED between denoising steps: Z_{i+1} = U(Z_i, reads_i, P_{i+1}, sigma_{i+1})
  zrebuild  Z is REBUILT before every step from the prefix and the current plan only:  Z_{i+1} = U(Z0, -, P_{i+1}, sigma_{i+1})
Both start every trajectory (and every training unroll) at Z_in = U(Z0, -, P, sigma).

Single window (17 + 90 frames; rows 8064 = 32 latents x 252 tokens): X (video rows) and P (plan, (27, 252, 6) PHI units of pa_plan v3) each have
their own noise and are denoised together over the official 30-step grid (tau_i = sigma_i, the joint 'sync' rule). Z never crosses a window:
window 2 of the 5 s evaluation is built only from its own prefix (the generated last 17 frames, re-encoded) and Z is rebuilt from it.

Z (27 physical times x NS = 12 slots x DZ = 256). Z0 = an INDEPENDENT prefix encoder (the 5 context latents' rows only) + a rollout in REAL time:
  z_k = z_{k-1} + Roll(z_{k-1}, dt_k), dt_k = (tf(NC + k) - tf(NC + k - 1)) / clip_fps seconds (h3rig latent clock tf; clip_fps from the cond view;
  evaluation: EVAL_FPS = 30, the Verified conditioning rate). Nothing else enters Z0.
One forward (z_forward) = arm_fm.render_forward line for line (the 8,420-row H3 sequence of fm, no extra rows) with:
  WRITE  at the block INPUTS of WRITE_AT = 8 / 16 / 24 / 32 (1-based taps): every hidden token of future latent NC + k is the QUERY (always from the
         video stream itself); keys / values come ONLY from the Z that ENTERED this step, Z_in[k] (12 slots) plus one STATIC null key whose value is
         exactly 0 (a token that matches no slot can take a zero write: static regions are kept); output W_out (ZERO-initialised) x gate, added to
         the FUTURE rows only through arm_joint.AddExact (bitwise h where the bf16 delta is 0; backward a plain add, so W_out learns from step 0).
  READ   at READ_AT = 8 / 16 / 24 / 32 / 40 / 48: the hidden of the latent pair (NC + k - 1, NC + k) is projected ONCE per depth (shared by the plan
         head and U). The plan head (both arms) reads it to give v_P inside this forward; U (zcarry only) reads it AFTER the forward, so a read can
         only change the NEXT step: no same-step / same-layer shortcut (the writes of a step see only Z_in; asserted in the self-test).
  plan head (both arms): P_in, the prefix condition (pa_plan.plan_inputs ctx), the C1 text (pa_textnull_r7, joint's rule), tau / sigma, a read of
         Z_in, then a read + mix at each READ_AT depth -> v_P (27, 252, 6).
Training (TRAIN_CONTRACT ADD1 / ADD2 call shape step_loss(x, draw); all randomness from draw: sig, fm_seed, aux_seed, txt_drop):
  step 1  sigma = draw['sig'], tau in {sigma (75 %), 1 (25 %)} from aux_seed (TAG); X = fm_batch(...)['video']; P = (1 - tau) p* + tau eps_p
          (eps_p: joint's plan-noise rule, pairing); Z_in1 = U(Z0, -, P, sigma); (o1, v_P1) = z_forward(X, P, Z_in1)
  step 2  sigma' = one grid step down: sig_of_u(max(u(sigma) - 1/30, U_MIN2)); tau' = sigma' if tau = sigma else 1;
          X' = X + (sigma - sigma') o1 (future rows; prefix rows held), P' = P + (tau - tau') v_P1 (the ACTUAL model transitions, graph kept);
          Z_in2 = U(Z_in1, reads_1, P', sigma') [zcarry] / U(Z0, -, P', sigma') [zrebuild]; (o2, v_P2) = z_forward(X', P', Z_in2)
  targets video x0 - eps (step 1, = the standard FM target), (x0 - X'.detach()) / sigma' (step 2: the x0-consistent velocity from the actual X');
          plan p* - eps_p, (p* - P'.detach()) / tau'. p*, w* = pa_plan.plan_target(x) (LOSS SIDE; the forward never receives them).
  loss = 0.5 (FM1 + FM2) + LAMBDA_PLAN 0.5 (PL1 + PL2) + LAMBDA_PF L_pf + L_ac
          L_pf  independent prefix-future prediction: D(Dec(Z0), p*; w*) (Z0 alone predicts the future PHI)
          L_ac  anti-collapse on Z0, Z_in1, Z_in2: LAMBDA_VAR mean_c relu(1 - std_c) + LAMBDA_COV mean offdiag(cov)^2 (rows = 324 slot-times)
Diagnostics: write residuals (fp32 ||delta|| / ||h|| and the fraction of bf16 elements that ACTUALLY change after AddExact) per write;
  interventions on the SAME weights with X' / P' fixed (reset, read-back off, write off, matched history swap); Z effective rank and step change.
  Open-door rehearsals (seeded non-zero W_out, isolated AdamW copies) are controls for quantisation, never effects.
  python3 arm_z.py selftest -> arm_z_selftest.py (CPU, synthetic rig of the frozen arm_joint_selftest; last line Z_SELFTEST_OK <n> checks)"""
import os, sys, json, math, time, hashlib, importlib.util

import torch, torch.nn as nn

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
MJ = DW + '/srcfield/handoff/mix21_joint'
if MJ not in sys.path: sys.path.insert(0, MJ)
import arm_joint as AJ                                                                                    # noqa: E402  frozen joint v1 helpers (sha checked below)

SELF = 'srcfield/handoff/mix21_z13/arm_z.py'
VERSION = 'mix21_z13_v1'
TAG = 'mix21/z13_v1'                                     # fixed for both arms (tau draw, init seed); never derived from the arm name
NAMES = ('zcarry', 'zrebuild')
V1_SHA = '4a337dc976580f7f109775a3084f178e56418fa8b5a0a2383ac64e42875a416d'
TN_REL = 'srcfield/handoff/mix21_pa/pa_textnull_r7.py'
TN_SHA = '32e537638900bd987b41995e8d54924162190dfa10fa705cb86839ec828963c5'
NC, NL, P, NFU, GH, GW = AJ.NC, AJ.NL, AJ.P, AJ.NFU, AJ.GH, AJ.GW
READ_AT, WRITE_AT = (8, 16, 24, 32, 40, 48), (8, 16, 24, 32)
NS, DZ, DR, DP, HZ, HPL = 12, 256, 256, 384, 4, 6
LAMBDA_PLAN, LAMBDA_PF, LAMBDA_VAR, LAMBDA_COV = 1.0, 0.5, 0.05, 0.01
LR_LORA, LR_Z = 1e-4, 1e-4
U_STEP, U_MIN2 = 1.0 / 30.0, 0.005
EVAL_FPS = 30.0
DIAG_EVERY, WSTATS_EVERY = 250, 10
TAU_MIX = (('sync', 0.75), ('one', 0.25))
DRAW_KEYS = ('step', 'rank', 'id', 'sig', 'fm_seed', 'txt_drop', 'aux_seed')
OFF = (0, 4, 8, 12, 16)
Refused = AJ.Refused
u32, semb, AddExact, MHA = AJ.u32, AJ.semb, AJ.AddExact, AJ.MHA


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


if _sha(os.path.join(MJ, 'arm_joint.py')) != V1_SHA or os.path.realpath(AJ.__file__) != os.path.realpath(os.path.join(MJ, 'arm_joint.py')):
    raise Refused('arm_z needs the frozen arm_joint.py %s... from the main tree' % V1_SHA[:12])
_tp = os.path.join(DW, TN_REL)
if _sha(_tp) != TN_SHA: raise Refused('the shared text-null module is not the pinned file %s...' % TN_SHA[:12])
TN_NAME = os.path.basename(_tp)[:-3]
if TN_NAME in sys.modules and os.path.realpath(getattr(sys.modules[TN_NAME], '__file__', '')) == os.path.realpath(_tp): TN = sys.modules[TN_NAME]
else:
    _sp = importlib.util.spec_from_file_location(TN_NAME, _tp); TN = importlib.util.module_from_spec(_sp); sys.modules[TN_NAME] = TN; _sp.loader.exec_module(TN)


# ------------------------------------------------------------------ clocks, noise levels, draws
def tf(k): return 17 * (k // 5) + OFF[k % 5]                   # h3rig.tf (equality is a self-test case)


def dt_seconds(clip_fps):
    fps = float(clip_fps)
    if not (fps == fps) or fps <= 0: raise Refused('clip_fps %r' % (clip_fps,))
    return [(tf(NC + k) - tf(NC + k - 1)) / fps for k in range(NFU)]


def u_of_sig(s): return float(s) / (12.0 - 11.0 * float(s))


def next_sigma(s):
    """one step of the official 30-step grid below s (in the shift-12 u space), floored at u = U_MIN2"""
    return AJ.sig_of_u(max(u_of_sig(s) - U_STEP, U_MIN2))


def tau_draw(aux_seed, sig):
    g = torch.Generator().manual_seed(u32(TAG, 'tau', int(aux_seed))); um = float(torch.rand((), generator=g)); acc = 0.0; name = TAU_MIX[-1][0]
    for nm, pr in TAU_MIX:
        acc += pr
        if um < acc: name = nm; break
    return (float(sig), name) if name == 'sync' else (1.0, name)


def attend(q, k, v, heads, bias=None):
    """q (G, Nq, d), k / v (G, Nk, d) projected -> (G, Nq, d)"""
    G, Nq, d = q.shape; Nk = k.shape[1]; hd = d // heads
    q = q.reshape(G, Nq, heads, hd).transpose(1, 2); k = k.reshape(G, Nk, heads, hd).transpose(1, 2); v = v.reshape(G, Nk, heads, hd).transpose(1, 2)
    a = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
    if bias is not None: a = a + bias[:, None]
    return (a.softmax(-1) @ v).transpose(1, 2).reshape(G, Nq, d)


class Cross(nn.Module):
    """pre-LN cross attention: query from dq (projected to dk), keys / values given ALREADY projected (dk); output projected back to dq"""
    def __init__(s, dq, dk, heads):
        super().__init__(); s.ln, s.q, s.o, s.h = nn.LayerNorm(dq), nn.Linear(dq, dk), nn.Linear(dk, dq), heads

    def forward(s, x, k, v, bias=None): return s.o(attend(s.q(s.ln(x)), k, v, s.h, bias))


class SelfMix(nn.Module):
    """pre-LN attention within each group, across groups (transposed), then an MLP; residual"""
    def __init__(s, d, heads):
        super().__init__(); s.a_ln, s.a, s.t_ln, s.t, s.f_ln = nn.LayerNorm(d), MHA(d, d, d, heads), nn.LayerNorm(d), MHA(d, d, d, heads), nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(s, x):
        y = s.a_ln(x); x = x + s.a(y, y)
        y = s.t_ln(x).transpose(0, 1); x = x + s.t(y, y).transpose(0, 1)
        return x + s.ff(s.f_ln(x))


def mlp(d): return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))


class ZNet(nn.Module):
    """every trainable module of both Z arms (same construction, same seed, same parameter count in zcarry and zrebuild).
    In zrebuild the U read branch (u_read) is never called: its parameters exist (equal count) and receive no gradient (declared)."""
    def __init__(s, HD, seed=None, ntxt=5120, cp=6):
        super().__init__(); torch.manual_seed(u32(TAG, 'znet_init') if seed is None else int(seed))
        s.HD, s.ntxt, s.cp = int(HD), int(ntxt), int(cp)
        nr, nw = len(READ_AT), len(WRITE_AT)
        # shared read projection of the video hidden (per read depth)
        s.rd_ln = nn.ModuleList([nn.LayerNorm(HD) for _ in range(nr)]); s.rd_k = nn.ModuleList([nn.Linear(HD, DR) for _ in range(nr)])
        s.rd_v = nn.ModuleList([nn.Linear(HD, DR) for _ in range(nr)]); s.rd_row, s.rd_col, s.rd_which = nn.Embedding(GH, DR), nn.Embedding(GW, DR), nn.Embedding(2, DR)
        # independent prefix encoder + real-time rollout -> Z0
        s.pe_tok = nn.Linear(NC * 96, DZ); s.pe_row, s.pe_col = nn.Embedding(GH, DZ), nn.Embedding(GW, DZ); s.pe_kln = nn.LayerNorm(DZ)
        s.pe_k, s.pe_v = nn.Linear(DZ, DR), nn.Linear(DZ, DR); s.slot0 = nn.Parameter(0.02 * torch.randn(NS, DZ)); s.pe_att = Cross(DZ, DR, HZ)
        s.pe_fln = nn.LayerNorm(DZ); s.pe_ff = mlp(DZ)
        s.ro_dt = mlp(DZ); s.ro_ln, s.ro_att, s.ro_fln, s.ro_ff = nn.LayerNorm(DZ), MHA(DZ, DZ, DZ, HZ), nn.LayerNorm(DZ), mlp(DZ)
        s.k_emb = nn.Embedding(NFU, DZ); s.z_ln = nn.LayerNorm(DZ)
        # updater U
        s.u_sig = mlp(DZ); s.u_read = nn.ModuleList([Cross(DZ, DR, HZ) for _ in range(nr)])
        s.u_pin = nn.Linear(cp, DZ); s.u_prow, s.u_pcol = nn.Embedding(GH, DZ), nn.Embedding(GW, DZ); s.u_pln = nn.LayerNorm(DZ)
        s.u_pk, s.u_pv = nn.Linear(DZ, DR), nn.Linear(DZ, DR); s.u_patt = Cross(DZ, DR, HZ); s.u_mix = SelfMix(DZ, HZ)
        # plan head (both arms)
        s.p_inp, s.p_ctx, s.txt = nn.Linear(cp, DP), nn.Linear(NC * 96, DP), nn.Linear(ntxt, DP)
        s.p_kemb, s.p_row, s.p_col = nn.Embedding(NFU, DP), nn.Embedding(GH, DP), nn.Embedding(GW, DP); s.p_t, s.p_s = mlp(DP), mlp(DP)
        s.p_zln = nn.LayerNorm(DZ); s.p_zk, s.p_zv = nn.Linear(DZ, DR), nn.Linear(DZ, DR); s.p_zread = Cross(DP, DR, HZ)     # DR / HZ = 64 per head
        s.p_read = nn.ModuleList([Cross(DP, DR, HZ) for _ in range(nr)]); s.p_logs = nn.Parameter(torch.full((nr,), math.log(2.0)))
        s.p_mix = nn.ModuleList([SelfMix(DP, HPL) for _ in range(nr)])
        s.p_hln, s.p_ht = nn.LayerNorm(DP), nn.Linear(DP, DP); s.p_head = nn.Sequential(nn.Linear(DP, DP), nn.GELU(), nn.Linear(DP, cp))
        # writes (Z -> video)
        s.w_ln = nn.ModuleList([nn.LayerNorm(HD) for _ in range(nw)]); s.w_q = nn.ModuleList([nn.Linear(HD, DR) for _ in range(nw)])
        s.w_zln = nn.ModuleList([nn.LayerNorm(DZ) for _ in range(nw)]); s.w_k = nn.ModuleList([nn.Linear(DZ, DR) for _ in range(nw)])
        s.w_v = nn.ModuleList([nn.Linear(DZ, DR) for _ in range(nw)]); s.w_null = nn.Parameter(torch.zeros(nw, DR))
        s.w_out = nn.ModuleList([nn.Linear(DR, HD) for _ in range(nw)]); s.w_gate = nn.Parameter(torch.ones(nw))
        # prefix-future decoder (L_pf)
        s.d_row, s.d_col = nn.Embedding(GH, DZ), nn.Embedding(GW, DZ); s.d_zln = nn.LayerNorm(DZ); s.d_k, s.d_v = nn.Linear(DZ, DR), nn.Linear(DZ, DR)
        s.d_att = Cross(DZ, DR, HZ); s.d_hln = nn.LayerNorm(DZ); s.d_head = nn.Sequential(nn.Linear(DZ, DZ), nn.GELU(), nn.Linear(DZ, cp))
        with torch.no_grad():
            for m in s.w_out: m.weight.zero_(); m.bias.zero_()
            s.p_head[2].weight.mul_(0.1); s.p_head[2].bias.zero_(); s.d_head[2].weight.mul_(0.1); s.d_head[2].bias.zero_()
        s.register_buffer('tc', AJ.token_centres('cpu'), persistent=False)

    # ---------------- helpers
    def _pos(s, row, col, dev): return row(torch.arange(GH, device=dev)).repeat_interleave(GW, 0) + col(torch.arange(GW, device=dev)).repeat(GH, 1)

    def read_kv(s, j, Hall):
        """Hall (NFU + 1, P, HD) video hidden of latents NC - 1 .. NL - 1 at read depth j -> keys / values (NFU, 2P, DR) per latent pair"""
        dev = Hall.device; x = s.rd_ln[j](Hall.float()); k = s.rd_k[j](x) + s._pos(s.rd_row, s.rd_col, dev)[None]; v = s.rd_v[j](x); w = s.rd_which.weight
        return torch.cat([k[:-1] + w[0], k[1:] + w[1]], 1), torch.cat([v[:-1], v[1:]], 1)

    def bias(s, j, dev):
        tc = s.tc.to(dev); d2 = (tc[:, None, :] - torch.cat([tc, tc], 0)[None, :, :]).square().sum(-1)
        return (-d2 / (2.0 * torch.exp(s.p_logs[j]) ** 2))[None]

    # ---------------- Z0 (prefix only + real time)
    def encode(s, prefix_rows, clip_fps):
        dev = s.pe_tok.weight.device; pr = torch.as_tensor(prefix_rows).to(dev).float()
        if tuple(pr.shape) != (NC * P, 96): raise Refused('prefix rows shape %s' % (tuple(pr.shape),))
        tok = pr.view(NC, P, 96).transpose(0, 1).reshape(P, NC * 96)
        t = s.pe_kln(s.pe_tok(tok) + s._pos(s.pe_row, s.pe_col, dev)); kt, vt = s.pe_k(t)[None], s.pe_v(t)[None]
        z = s.slot0[None]; z = z + s.pe_att(z, kt, vt); z = z + s.pe_ff(s.pe_fln(z)); z = z[0]                                # (NS, DZ)
        out = []
        for dt in dt_seconds(clip_fps):
            e = s.ro_dt(semb(dt, DZ).to(dev)); y = s.ro_ln(z + e)[None]; z = z + s.ro_att(y, y)[0]; z = z + s.ro_ff(s.ro_fln(z)); out.append(z)
        return s.z_ln(torch.stack(out, 0) + s.k_emb.weight[:, None])                                                         # (NFU, NS, DZ)

    # ---------------- U
    def update(s, Zp, reads, P_next, sig_next):
        """Zp (NFU, NS, DZ); reads: list of (kp, vp) per READ_AT depth (or None); P_next (NFU, P, cp) -> Z (NFU, NS, DZ)"""
        dev = Zp.device; z = Zp + s.u_sig(semb(sig_next, DZ).to(dev))[None, None] + s.k_emb.weight[:, None]
        if reads is not None:
            if len(reads) != len(READ_AT): raise Refused('U needs one read per READ_AT depth')
            for j, (kp, vp) in enumerate(reads): z = z + s.u_read[j](z, kp, vp)
        pe = s.u_pln(s.u_pin(torch.as_tensor(P_next).to(dev).float()) + s._pos(s.u_prow, s.u_pcol, dev)[None])
        z = z + s.u_patt(z, s.u_pk(pe), s.u_pv(pe)); z = s.u_mix(z)
        return s.z_ln(z)

    # ---------------- plan head
    def plan_embed(s, p_in, tau, sig, ctx, txt, Zw):
        dev = s.p_inp.weight.device; p = torch.as_tensor(p_in).to(dev).float()
        if tuple(p.shape) != (NFU, P, s.cp): raise Refused('plan input shape %s' % (tuple(p.shape),))
        e = s.p_t(semb(tau, DP).to(dev)) + s.p_s(semb(sig, DP).to(dev))
        c = s.p_ctx(torch.as_tensor(ctx).to(dev).float()) + s.txt(torch.as_tensor(txt).to(dev).float())[None]
        x = s.p_inp(p) + c[None] + s.p_kemb.weight[:, None] + s._pos(s.p_row, s.p_col, dev)[None] + e[None, None]
        zz = s.p_zln(Zw); x = x + s.p_zread(x, s.p_zk(zz), s.p_zv(zz)); return x, e

    def plan_read(s, j, x, kp, vp): return s.p_mix[j](x + s.p_read[j](x, kp, vp, s.bias(j, x.device)))

    def plan_out(s, x, e): return s.p_head(s.p_hln(x) + s.p_ht(e)[None, None])

    # ---------------- write
    def write(s, j, Hf, Zw):
        """Hf (NFU, P, HD) future video hidden (queries), Zw (NFU, NS, DZ) the Z that entered the step -> delta (NFU, P, HD) float32"""
        q = s.w_q[j](s.w_ln[j](Hf.float())); z = s.w_zln[j](Zw)
        k = torch.cat([s.w_k[j](z), s.w_null[j].expand(NFU, 1, DR)], 1); v = torch.cat([s.w_v[j](z), z.new_zeros(NFU, 1, DR)], 1)
        return s.w_out[j](attend(q, k, v, HZ)) * s.w_gate[j]

    # ---------------- L_pf decoder
    def decode_pf(s, Z0):
        dev = Z0.device; q = s._pos(s.d_row, s.d_col, dev)[None].expand(NFU, P, DZ) + s.k_emb.weight[:, None]
        zz = s.d_zln(Z0); c = q + s.d_att(q, s.d_k(zz), s.d_v(zz)); return s.d_head(s.d_hln(c))

    def groups(s):
        names = [n for n, _ in s.named_parameters()]; assert len(set(names)) == len(names); return dict(z13=[p for _, p in s.named_parameters()])


def anti_collapse(Zs):
    v, c = [], []
    for Z in Zs:
        x = Z.reshape(-1, Z.shape[-1]).float(); x = x - x.mean(0, keepdim=True); sd = (x.var(0, unbiased=True) + 1e-4).sqrt()
        v.append(torch.relu(1.0 - sd).mean()); cov = (x.t() @ x) / (x.shape[0] - 1); off = cov - torch.diag(torch.diag(cov)); c.append(off.square().sum() / (x.shape[1] * (x.shape[1] - 1)))
    lv, lc = torch.stack(v).mean(), torch.stack(c).mean(); return LAMBDA_VAR * lv + LAMBDA_COV * lc, float(lv.detach()), float(lc.detach())


def eff_rank(Z):
    """participation ratio of the singular values of the centred (324, DZ) slot-time matrix"""
    x = Z.detach().reshape(-1, Z.shape[-1]).double(); x = x - x.mean(0, keepdim=True); s2 = torch.linalg.svdvals(x).square()
    return float(s2.sum() ** 2 / s2.square().sum()) if float(s2.sum()) > 0 else 0.0


def _wstats(hs, delta):
    """fp32 write residual and the bf16 elements that ACTUALLY change (AddExact's forward on the cast delta)"""
    with torch.no_grad():
        d = delta.reshape(hs.shape).to(hs.dtype); hn = torch.where(d != 0, hs + d, hs); hf = hs.float(); nh = float(hf.norm())
        return dict(rel_fp32=float(delta.detach().float().norm()) / nh if nh > 0 else None, frac_delta_nonzero=float((d != 0).float().mean()),
                    frac_changed=float((hn != hs).float().mean()), rel_effective=float((hn.float() - hf).norm()) / nh if nh > 0 else None,
                    delta_absmax=float(delta.detach().abs().max()))


def z_forward(R3, video, audio, sig_v, sig_a, plan_in, tau, net, cond, Zw, grad, mode='z', want_reads=False, wstats=False):
    """arm_fm.render_forward line for line (R None) with the plan head reads at READ_AT and the Z writes at WRITE_AT (from Zw only).
    mode 'z' | 'nowrite' (writes off: the video output is render_forward's, bitwise). -> (out (NL P, 96) f32, v_P (NFU, P, cp) f32, reads, stats)"""
    from diffusers.models.modeling_utils import get_parameter_dtype
    import pst_core as PC
    if mode not in ('z', 'nowrite'): raise Refused('mode %r' % mode)
    rig = R3.rig[0]; T = rig.T; dev = rig.dev; lay = rig.lay; S = rig.S; vs = rig.vs
    rj = {t: j for j, t in enumerate(READ_AT)}; wj = {t: j for j, t in enumerate(WRITE_AT)}; reads = []; st = dict(mode=mode, write_norm=[], wstats=[])
    with torch.set_grad_enabled(grad):
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - PC.CTX_T
        rt = torch.full((S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
        pos, tags = lay['position_ids'], lay['token_tags']
        ts, tix = torch.unique(rt, sorted=True, return_inverse=True); ts, tix = ts.to(dev), tix.to(dev)
        rope = T.rope(pos); temb = PC.time_emb(T, ts); ada = tix * 3 + tags
        ve = T.proj_in(video[None].to(get_parameter_dtype(T.proj_in))); ae = T.audio_proj_in(audio[None].to(get_parameter_dtype(T.audio_proj_in)))
        te = T.token_refiner(T.context_embedder(rig.prm.to(get_parameter_dtype(T.context_embedder))))
        h = te.new_zeros((1, S, te.shape[-1])).index_copy(1, lay['text_indices'], te).index_copy(1, lay['video_indices'], ve.to(te.dtype)).index_copy(1, lay['audio_indices'], ae.to(te.dtype))
        x, e = net.plan_embed(plan_in, tau, sig_v, cond[0], cond[1], Zw)
        for l, blk in enumerate(T.transformer_blocks):
            t = l + 1
            if t in rj or t in wj:
                Hall = h[0, vs + (NC - 1) * P:vs + NL * P].reshape(NFU + 1, P, -1)                 # the INPUT of transformer_blocks[l]
                if t in wj and mode == 'z':                                                         # write first: from Zw only (no read of this layer)
                    delta = net.write(wj[t], Hall[1:], Zw)
                    if wstats: st['wstats'].append(dict(tap=t, **_wstats(h[:, vs + NC * P:vs + NL * P], delta)))
                    h = AJ.add_future(h, delta, vs); st['write_norm'].append(float(delta.detach().norm()))
                if t in rj:
                    kp, vp = net.read_kv(rj[t], Hall)                                                # the hidden BEFORE this layer's write
                    x = net.plan_read(rj[t], x, kp, vp)
                    if want_reads: reads.append((kp, vp))
            h = blk(h, temb, ada, rope, None)
        h = T.norm_out(h, temb, tix).to(get_parameter_dtype(T.proj_out)); out = T.proj_out(h[:, :S]).index_select(1, lay['video_indices'])
        vp_ = net.plan_out(x, e)
    return out[0].float(), vp_.float(), (reads if want_reads else None), st


# ------------------------------------------------------------------ the arm
class Arm:
    tap_blocks = (); inference_noop = False; version = VERSION

    def __init__(self, E, name, codec=None, net=None, allow_synthetic=False, allow_unpinned=False, allow_fake=False):
        if name not in NAMES: raise Refused('arm %r (zcarry / zrebuild only)' % (name,))
        import arm_fm as AF
        self.name, self.carry, self.AF = name, name == 'zcarry', AF
        self.model, self.rig, self.TS = E['model'], E['rig'], E['TS']
        self.names, self.lora, self.dev, self.HD = list(E['names']), list(E['lora']), E['dev'], int(E['HD'])
        self.world, self.rank = int(E['world']), int(E['rank']); self.CFT = self.TS.CFT; self.R3 = self.model.R
        if self.R3.rig[0] is not self.rig: raise Refused('RenderH3 is bound to another rig')
        AF.check_lora(self.rig.T, self.names, self.lora, AF.LORA)
        self.codec = codec or AJ.ReadCodec()
        if not self.codec.real and not allow_synthetic: raise Refused('a synthetic plan codec is for the CPU self-test only')
        if self.codec.real and not self.codec.pinned and not allow_unpinned: raise Refused('pa_plan is not pinned: no training run')
        if self.codec.fake and not allow_fake: raise Refused('fake plan targets are for checks only')
        self.net = (net or ZNet(self.HD, cp=self.codec.Cp)).to(self.dev).float()
        if not isinstance(self.net.txt, TN.TxtMaskC1):
            try: TN.install(self.net)
            except TN.Refused as e: raise Refused('C1: %s' % e)
        self.net.train()
        if self.net.cp != self.codec.Cp: raise Refused('Z net plan channels %d != codec CP %d' % (self.net.cp, self.codec.Cp))
        AF.check_frozen(self.model, self.rig, self.lora + list(self.net.parameters()))
        self.init_digest = self.digest()

    # ---------------- contract
    def param_groups(self):
        return [dict(name='render_lora', params=list(self.lora), lr=LR_LORA, clip_group='lora'),
                dict(name='z13', params=list(self.net.parameters()), lr=LR_Z, clip_group='z13')]

    def _items(self): return [(k + s, self.lora[2 * i + j]) for i, k in enumerate(self.names) for j, s in enumerate(('.A', '.B'))] + [('z.' + n, p) for n, p in self.net.named_parameters()]

    def digest(self): return AJ.tensor_digest(self._items())

    def n_params(self): return dict(lora=sum(p.numel() for p in self.lora), z=sum(p.numel() for p in self.net.parameters()))

    def layout(self): return dict(read_at=list(READ_AT), write_at=list(WRITE_AT), ns=NS, dz=DZ, dr=DR, dp=DP, hz=HZ, hpl=HPL, ntxt=self.net.ntxt, cp=self.net.cp)

    def state_dict(self, keep_vars=False):
        net = {k: (v if keep_vars else v.detach().cpu().clone()) for k, v in self.net.state_dict(keep_vars=keep_vars).items()}
        return dict(arm=self.name, version=VERSION, names=list(self.names), lora=self.AF.lora_state(self.names, self.lora), znet=net, codec=self.codec.spec(),
                    layout=self.layout(), text_null=dict(module=TN_REL, sha256=TN_SHA), v1_base=dict(code='srcfield/handoff/mix21_joint/arm_joint.py', sha256=V1_SHA))

    def load_state_dict(self, d):
        if d.get('arm') != self.name or d.get('version') != VERSION or list(d.get('names') or []) != self.names: raise Refused('state is for %r %r' % (d.get('arm'), d.get('version')))
        if d.get('layout') != self.layout() or d.get('codec') != self.codec.spec() or d.get('text_null') != dict(module=TN_REL, sha256=TN_SHA): raise Refused('Z net layout / codec / text module differ from the state')
        self.AF.put_lora(self.names, self.lora, d['lora']); self.net.load_state_dict(d['znet'])

    def sampler_spec(self):
        return dict(arm=self.name, version=VERSION, code=SELF, sequence='the fm H3 sequence (no extra rows); writes at %s from the Z that entered the step; reads %s' % (list(WRITE_AT), list(READ_AT)),
                    z='%s: Z_{i+1} = %s' % (self.name, 'U(Z_i, reads_i, P_{i+1}, sigma_{i+1})' if self.carry else 'U(Z0, -, P_{i+1}, sigma_{i+1})'),
                    sampler='ZSampler 30-step sync (tau_i = sigma_i), video eps / audio = rig.draw(gen), plan eps own generator u32(%r, key)' % AJ.PLAN_NOISE_TAG,
                    window='single window; Z0 from the window prefix rows + real-time rollout at clip_fps (eval %g); no cross-window Z' % EVAL_FPS,
                    conditions='prefix rows + the rig prompt rows (C1 text); no future', lora=dict(self.AF.LORA))

    # ---------------- sample side
    def _check(self, x, draw):
        import mix21_data as MD
        miss = [k for k in DRAW_KEYS if k not in draw]
        if miss: raise Refused('draw lacks %s' % miss)
        cv = MD.cond_view(x)
        if int(draw['rank']) != self.rank or draw['id'] != cv['id']: raise Refused('draw is not this rank / sample')
        p = torch.as_tensor(cv['prm']); p = p[0] if p.dim() == 3 else p; rp = self.rig.prm[0]
        if tuple(rp.shape) != tuple(p.shape) or not torch.equal(rp, p.to(rp.device, rp.dtype)): raise Refused('the rig text is not this sample\'s prompt')
        drop = draw.get('txt_drop')
        if not isinstance(drop, bool) or not isinstance(cv.get('txt_drop'), bool) or cv['txt_drop'] != drop: raise Refused('C1: txt_drop must be the same explicit bool in draw and sample')
        return cv

    def prepare(self, x, draw, target=None):
        """the plan side and conditions of (x, draw); target (p*, w*) overrides the codec target (checks only)"""
        cv = self._check(x, draw); sig = float(draw['sig'])
        tau, br = tau_draw(draw['aux_seed'], sig); eps_p = AJ.train_plan_noise(draw['aux_seed'], self.dev, self.codec.Cp)
        if tau < sig: raise Refused('tau < sigma')
        p0, w0 = target if target is not None else self.codec.target_for(x, cv['prefix_rows'], self.dev)
        p0, w0 = torch.as_tensor(p0).float().to(self.dev), torch.as_tensor(w0).float().to(self.dev); p_tau = ((1.0 - tau) * p0 + tau * eps_p).detach()
        if tau == 1.0 and not torch.equal(p_tau, eps_p): raise Refused('tau = 1 plan input is not the noise')
        sig2 = next_sigma(sig); tau2 = sig2 if br == 'sync' else 1.0                                       # sync: the plan steps with the video (inference rule)
        try: c = TN.cond_c1(cv['prefix_rows'], self.rig.prm, draw['txt_drop'])
        except TN.Refused as e: raise Refused('C1: %s' % e)
        g = torch.Generator(device=self.dev); g.manual_seed(int(draw['fm_seed']))
        b = self.CFT.fm_batch(self.rig, torch.as_tensor(cv['prefix_rows']), AJ.future_rows_of(x, 'fm_target'), g, sig, torch)
        g2 = torch.Generator(device=self.dev); g2.manual_seed(int(draw['fm_seed'])); eps_c, na = self.rig.draw(g2)
        if not torch.equal(eps_c, b['eps']): raise Refused('the re-drawn FM noise differs (audio noise of step 2)')
        sa2 = self.rig.audio_sigma(sig2)
        return dict(cv=cv, b=b, sig=sig, sig2=sig2, tau=tau, tau2=tau2, branch=br, eps_p=eps_p, p0=p0, w0=w0, p_tau=p_tau, cond=(c['ctx'], c['txt']),
                    aud2=sa2 * na, sa2=sa2, clip_fps=float(cv['clip_fps']), key=(int(draw['step']), int(draw['rank']), draw['id']))

    def unroll(self, pd, grad, wstats=False, carry=None, Z0=None, mode2='z', z2=None):
        """the 2-step unroll of prepare()'s sample. carry None -> this arm's rule; z2(Zin1, reads1, P2, Z0) -> Z_in2 overrides it (interventions)"""
        net, b, fu = self.net, pd['b'], slice(NC * P, None); carry = self.carry if carry is None else carry
        with torch.set_grad_enabled(grad):
            Z0 = net.encode(pd['cv']['prefix_rows'], pd['clip_fps']) if Z0 is None else Z0
            Zin1 = net.update(Z0, None, pd['p_tau'], pd['sig'])
            o1, vp1, reads1, st1 = z_forward(self.R3, b['video'], b['aud'], pd['sig'], b['sa'], pd['p_tau'], pd['tau'], net, pd['cond'], Zin1, grad, 'z', True, wstats)
            X2 = b['video'].clone(); X2[fu] = (b['video'][fu].float() + (pd['sig'] - pd['sig2']) * o1[fu]).to(X2.dtype)
            P2 = pd['p_tau'] + (pd['tau'] - pd['tau2']) * vp1
            if z2 is not None: Zin2 = z2(Zin1, reads1, P2, Z0)
            elif carry: Zin2 = net.update(Zin1, reads1, P2, pd['sig2'])
            else: Zin2 = net.update(Z0, None, P2, pd['sig2'])
            o2, vp2, _, st2 = z_forward(self.R3, X2, pd['aud2'], pd['sig2'], pd['sa2'], P2, pd['tau2'], net, pd['cond'], Zin2, grad, mode2, False, wstats)
        return dict(Z0=Z0, Zin1=Zin1, Zin2=Zin2, o1=o1, vp1=vp1, o2=o2, vp2=vp2, X2=X2, P2=P2, reads1=reads1, st1=st1, st2=st2)

    def step2(self, pd, u, Zin2, mode='z'):
        """step 2 alone with X', P' FIXED (from u) and another Z_in2 (same weights; interventions); no grad"""
        with torch.no_grad():
            o2, vp2, _, st = z_forward(self.R3, u['X2'], pd['aud2'], pd['sig2'], pd['sa2'], u['P2'], pd['tau2'], self.net, pd['cond'], Zin2, False, mode, False, True)
        return o2, vp2, st

    def losses(self, pd, u):
        b, fu = pd['b'], slice(NC * P, None)
        FM1 = (u['o1'][fu] - (b['x0'] - b['eps'])[fu]).float().square().mean()
        FM2 = (u['o2'][fu] - ((b['x0'][fu].float() - u['X2'][fu].detach().float()) / pd['sig2'])).square().mean()
        PL1 = self.codec.distance(u['vp1'], pd['p0'] - pd['eps_p'], pd['w0'])
        PL2 = self.codec.distance(u['vp2'], (pd['p0'] - u['P2'].detach()) / pd['tau2'], pd['w0'])
        PF = self.codec.distance(self.net.decode_pf(u['Z0']), pd['p0'], pd['w0'])
        AC, lv, lc = anti_collapse([u['Z0'], u['Zin1'], u['Zin2']])
        loss = 0.5 * (FM1 + FM2) + LAMBDA_PLAN * 0.5 * (PL1 + PL2) + LAMBDA_PF * PF + AC
        return loss, dict(fm1=float(FM1.detach()), fm2=float(FM2.detach()), plan1=float(PL1.detach()), plan2=float(PL2.detach()), pf=float(PF.detach()), ac_var=lv, ac_cov=lc)

    def step_loss(self, x, draw, fm_out=None, aux=None, taps=None):
        """ADD1 call shape only (the unroll runs two forwards inside); the ADD2 split call is refused"""
        if fm_out is not None or aux is not None: raise Refused('the Z arms run their 2-step unroll inside step_loss(x, draw)')
        step = int(draw.get('step', -1)) if isinstance(draw, dict) else -1
        diag = self.train_diag(x, draw) if step % DIAG_EVERY == 0 else None
        pd = self.prepare(x, draw); u = self.unroll(pd, True, wstats=(step % WSTATS_EVERY == 0))
        loss, parts = self.losses(pd, u)
        logs = dict(parts, tau=pd['tau'], sig=pd['sig'], sig2=pd['sig2'], tau2=pd['tau2'], tau_is_one=float(pd['tau'] == 1.0), w_mean=float(pd['w0'].mean()),
                    txt_drop=float(bool(draw['txt_drop'])), write_norm1=float(sum(u['st1']['write_norm'])), write_norm2=float(sum(u['st2']['write_norm'])),
                    z_dnorm=float((u['Zin2'] - u['Zin1']).detach().norm()), clip_fps=pd['clip_fps'])
        if u['st2']['wstats']: logs['wstats2'] = u['st2']['wstats']
        if diag is not None: logs['diag'] = diag
        return dict(loss=loss, fm=parts['fm1'], extra={k: v for k, v in parts.items() if k != 'fm1'}, logs=logs, taps_used=(), pred=u['o1'][NC * P:].detach(), pred2=u['o2'][NC * P:].detach())

    # ---------------- diagnostics (no update)
    @staticmethod
    def rel(a, b, fu=slice(NC * P, None)):
        a, b = a[fu].detach().float(), b[fu].detach().float(); d = (a - b); nb = float(b.norm())
        r = (d.abs() / (b.abs() + 1e-6)).flatten(); r = r[torch.randperm(r.numel(), generator=torch.Generator().manual_seed(0))[:200000]] if r.numel() > 200000 else r
        return dict(rel=float(d.norm()) / nb if nb > 0 else None, med_elem=float(r.median()), frac_changed=float((d != 0).float().mean()), maxabs=float(d.abs().max()))

    def interventions(self, pd, u, other=None):
        """SAME weights, X' / P' fixed: reset / read-back off / write off / matched swap (other = (Zin1', reads1') of another history at the same
        sigma); deltas of step-2 video / plan outputs vs the arm's own step 2"""
        net = self.net; out = {}
        with torch.no_grad():
            alt = dict(reset=net.update(u['Z0'], None, u['P2'], pd['sig2']), readback_off=net.update(u['Zin1'], None, u['P2'], pd['sig2']))
            if other is not None: alt['swap'] = net.update(other[0], other[1], u['P2'], pd['sig2']) if self.carry else net.update(other[2], None, u['P2'], pd['sig2'])
            for k, Z in alt.items():
                o2, vp2, st = self.step2(pd, u, Z); out[k] = dict(video=self.rel(o2, u['o2']), plan=self.rel(vp2.reshape(-1, 1), u['vp2'].reshape(-1, 1), slice(None)), dz_rel=float((Z - u['Zin2']).norm() / u['Zin2'].norm()))
            o2, vp2, st = self.step2(pd, u, u['Zin2'], 'nowrite'); out['write_off'] = dict(video=self.rel(o2, u['o2']), plan=self.rel(vp2.reshape(-1, 1), u['vp2'].reshape(-1, 1), slice(None)))
        return out

    def train_diag(self, x, draw):
        """in training, every DIAG_EVERY steps, this rank's sample at the current weights: interventions (swap = the same sample with another
        noise history at the same sigma), Z rank / change, write residuals. No update, own generators, RNG checked; never raises"""
        t0 = time.time(); out = dict(step=int(draw.get('step', -1)))
        cuda = self.dev.type == 'cuda'; r_cpu = torch.get_rng_state(); r_gpu = torch.cuda.get_rng_state_all() if cuda else None
        try:
            pd = self.prepare(x, draw)
            with torch.no_grad():
                u = self.unroll(pd, False, wstats=True)
                d2 = dict(draw, fm_seed=int(u32(TAG, 'diag_swap', int(draw['fm_seed']))) % (2 ** 62)); pdo = self.prepare(x, d2)
                uo = self.unroll(pdo, False)
                out['interventions'] = self.interventions(pd, u, other=(uo['Zin1'], uo['reads1'], uo['Z0']))
            out.update(eff_rank=dict(Z0=eff_rank(u['Z0']), Zin1=eff_rank(u['Zin1']), Zin2=eff_rank(u['Zin2'])), z_step_rel=float((u['Zin2'] - u['Zin1']).norm() / u['Zin1'].norm()),
                       wstats1=u['st1']['wstats'], wstats2=u['st2']['wstats'])
        except Exception as e:
            out['error'] = ('%s: %s' % (type(e).__name__, e))[:300]
        finally:
            same = torch.equal(torch.get_rng_state(), r_cpu) and (not cuda or all(torch.equal(a, b_) for a, b_ in zip(torch.cuda.get_rng_state_all(), r_gpu)))
            if not same:
                torch.set_rng_state(r_cpu)
                if cuda: torch.cuda.set_rng_state_all(r_gpu)
            out['rng_unchanged'] = float(same)
        out['sec'] = round(time.time() - t0, 3); return out


def make_arm(E, name):
    """factory for session 13's own shim (never the release REGISTRY)"""
    return Arm(E, name)


# ------------------------------------------------------------------ sampler (single window)
class ZSampler:
    """30-step sync sampler: video eps / audio = rig.draw(gen) (bidit_run.Sampler order, paired with every arm), plan eps own generator
    u32(PLAN_NOISE_TAG, key); Z0 from THIS window's prefix rows; zcarry carries Z, zrebuild rebuilds it before every step.
    z_mode 'arm' | 'reset_each_step' (zcarry weights with the zrebuild rule; diagnostic) | 'frozen0' (Z_in of step 0 for every step; diagnostic)"""
    def __init__(self, arm_like, prefix_rows, gen, key, clip_fps=EVAL_FPS, steps=30, z_mode='arm'):
        import h3rig as H3
        rig = arm_like.rig
        if tuple(prefix_rows.shape) != (NC * P, 96): raise Refused('prefix rows shape %s' % (tuple(prefix_rows.shape),))
        self.a, self.steps, self.key, self.fps, self.z_mode = arm_like, int(steps), str(key), float(clip_fps), z_mode
        self.eps, self.na = rig.draw(gen); self.x0c = prefix_rows; self.held = H3.CTX_T * prefix_rows + (1.0 - H3.CTX_T) * self.eps[:NC * P]
        self.eps_p = AJ.plan_noise(key, self.eps.device, arm_like.net.cp); self.trace = []

    def run(self, cond):
        a = self.a; net = a.net; rig = a.rig; x = self.eps.clone(); p = self.eps_p.clone(); sg = AJ.sigma_grid(self.steps); n = 0
        with torch.no_grad():
            Z0 = net.encode(self.x0c, self.fps); Z = net.update(Z0, None, p, sg[0]); Zfirst = Z
            for i in range(self.steps):
                s, s2 = sg[i], sg[i + 1]; sa = rig.audio_sigma(s); x[:NC * P] = self.held
                o, vp, reads, st = z_forward(a.R3, x, sa * self.na, s, sa, p, s, net, cond, Z, False, 'z', a.carry and self.z_mode == 'arm', False); n += 1
                x[NC * P:] = x[NC * P:] + (s - s2) * o[NC * P:]; p = p + (s - s2) * vp
                if i + 1 < self.steps:
                    if self.z_mode == 'frozen0': Zn = Zfirst
                    elif a.carry and self.z_mode == 'arm': Zn = net.update(Z, reads, p, s2)
                    else: Zn = net.update(Z0, None, p, s2)
                    self.trace.append(dict(i=i, sig=s, z_step_rel=float((Zn - Z).norm() / Z.norm()), eff_rank=eff_rank(Zn), p_norm=float(p.norm()), write_norm=float(sum(st['write_norm']))))
                    Z = Zn
        if not (bool(torch.isfinite(x).all()) and bool(torch.isfinite(p).all())): raise Refused('non-finite sample')
        x[:NC * P] = self.x0c; self.forwards = n; return x, p


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
        import arm_z_selftest as ST; sys.exit(ST.main())
    print(__doc__); sys.exit(2)
