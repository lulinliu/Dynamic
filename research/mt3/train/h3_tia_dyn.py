"""h3_tia.py (h3-motion-adaptive, mt3 'dyn') -- internal dynamics evolution + motion-aligned feature transport for MiniMax-H3 V2V.

Drop-in for the rtc h3train TIA interface used by cdiag/kcut/h3_train_k.py and the h3eval runner:
    TIA(cfg, model); prepare(sample) before a training forward; finish() -> loss after it; prepare_infer(lay, ctx_rows, GH, GW) for eval;
    state() / load(sd) for the tia-<step>.pt checkpoints. Deployed as h3train/h3_tia.py inside the mt3 job bundles only.

Design (docs/design.md, "v1 revisions"):
  state     at the input of the first transport block b = tr_blocks[0] (default 19), the hidden states of the last two CONTEXT latents
            (clean at train and test time) are read DETACHED and projected to a low-dimensional per-token state S (ds).
  velocity  v0 = displacement prev -> ref context latent from a soft local match (radius r0 tokens) between the two context latents.
  rollout   over the K = F - nc future latents along physical time (dt from the rotary time axis, normalised by the context step):
              msg  = local attention over the (2r+1)^2 grid neighbours with relative position / velocity in keys and values (interaction)
              S   += U([S, msg, v, dt]);  v += dV(S) * dt;  D_k = v * dt  (displacement into latent nc - 1 + k, token units, (y, x))
              S, v advected semi-Lagrangian to the next latent grid. Heads per step: contact logit, moving logit, transport gate.
  readout   source of future token g at latent k in the reference (last context) latent: semi-Lagrangian back-tracking x <- x - D_j(x),
            j = k .. 1. No correction from the noisy future (v1: motrans v2 showed heads cannot read motion from noisy future latents).
  transport at the input of every block in tr_blocks, each future row gets A_b(sum_4 w4 * LN-free h[rows4]) * sigmoid(gate): bilinear
            sample of the reference latent at its source (zero-initialised A_b -> the plain model at init). This is the only path into H3.
  losses    labels (nvwisa_20261031 labels/<pool>/{labels,ctxlabels}/<stem>.npz): v (T, P, 2) forward displacement t -> t + 1 in token
            units, axis order (dx, dy); m moving mask; nvalid; c_tok contact tokens. Motion losses train the dynamics module only (inputs
            detached); GT motion never enters the forward pass (no teacher forcing):
              L_v  smooth-L1(D_k, v) on valid tokens, moving tokens x w_move
              L_dv |(D_{k+1} - D_k) - (v_{k+1} - v_k)|, weighted up near contacts / large label changes
              L_c  BCE(contact logit, c_tok) on NVIDIA clips (pos_weight);  L_m BCE(moving logit, m);  L_v0 smooth-L1(v0, ctx label)
  The flow loss reaches the dynamics through the bilinear transport weights unless fm_to_dyn = 0.

Injection (cfg inj):
  plain     (default, the first runs) e = A_b(sum_4 w4 * gate * h[rows4]). NOTE: A_b starts with a LayerNorm, so the per-token gate cancels
            (LN is scale invariant): the gate has no effect and no gradient in this mode. Kept bit-identical for the running jobs.
  scaled    e = g_b * rms(h[future rows]) * gate * A_b(...) / rms(A_b(...)): g_b (= inj_g_mult * g_raw_b, g_raw init 0) is exactly the
            injected RMS as a fraction of the target hidden RMS, so the start is still the plain model; A_b gets the default (non-zero)
            init so g_b has a gradient from step 1; the gate multiplies the output and is effective. H3's hidden RMS grows 300 -> 3400
            from block 19 to 49 while a plain adapter outputs ~0.1 (measured 2026-11-21): scaled injection follows the residual stream.

Time steps (cfg dt_mode):
  rope      (default, the first runs) dt from the rotary time of each latent = the FIRST frame of its frame group (0, 1, 5, 9, 13, 17, ..)
  content   dt of the step k -> k+1 = rotary dt of the step k+1 -> k+2: the labels (and the latent content) follow the LAST frame of each
            group (0, 4, 8, 12, 16, 17, 21, ..): the 1-frame step is at the 17-frame chunk boundary (viz/v0_probe_results.md).
Initial velocity (cfg v0_mode):
  two       (default) soft match c5 -> c4 within r0, v0 = grid - a0 @ grid
  chain_gru the same match chained back c4 -> c3 -> c2 (each match centred on the previous landing point, query = the tracked token's
            features there); a small GRU over the tracked positions and their (content) times adds a correction to the two-frame v0
            (zero-initialised output: starts as 'two'). The probe: no acceleration fit; learned v0 is best under matching noise.

GNS-style options (Sanchez-Gonzalez et al. 2020):
  v0_mode chain_hist  the chained match c5 -> c4 -> c3 -> c2 gives a velocity history (3 segments, content time, per context step) that
            enters the initial state S0 with v0 (= the last segment, two-frame); the acceleration is decoded from the state each step
            (v += dV(S) dt), so the step-0 dV of a history-aware S0 is the acceleration estimate. No explicit polynomial fit.
  mp_rounds M         M rounds of local message passing per time step (round 0 = the original modules, rounds 1.. unshared): information
            travels M * r tokens per step instead of r.
  v_noise0, v_noise   training only: Gaussian noise (token / context step) on v0 + history and on v at the start of every step; the
            dV of that step learns to correct it (stability of the 37-step Physics-IQ rollout). Never at eval.

v2 labels (cfg lab_v2 = 1; viz/label_v2.py, 2026-11-23): the binary valid becomes a confidence c1 in [0, 1] (tracking alive x texture x
  the change is a displacement), static tokens are supervised too (v = 0, weight static_w x conf, moving w_move x conf), and the
  2- / 4-step cumulative displacement of the rolled-out field (points advected forward through D_k .. D_k+n-1) is matched to the
  2- / 4-step label (mh_w weights): over a longer horizon slow motion has a reliable direction, and a bounce stays a bounce because
  the 1-step term keeps the path.
Multi-source motion kernel (cfg kernel_k = K, needs lab_v2): around the back-tracked source of each future token, K sources
  src + delta_i with weights w_i read out from the dynamics state on the future token's grid (nn kd, kw; init: source 0 at the
  back-tracked point with most of the weight, the others on a 0.5-token ring). The transport averages the K bilinear samples.
  Target: the future token's 16 points tracked back to the reference frame (label src / sconf), weighted Chamfer:
  every reliable point near some source + every weighted source near some point (lam_k). K = 1 with delta = 0 is the old transport.
Innovation (cfg innov = 1, needs kernel_k): one more softmax slot w_null that is not transported: the injected residual is scaled
  by (1 - w_null) AFTER the adapter (in plain mode the adapter's LayerNorm would cancel any rescaling before it), so the video model
  generates that share itself. Target: label innov (points lost on the way back or not matching the reference), BCE (lam_i).

Oracle eval (env RTC_TIA_ORACLE_LABELS = a labels root as cfg labels, e.g. viz/piq_labels.py output; never set in training):
  prepare_infer loads the labels of self.infer_stem (set by the eval worker per sample) and the GT displacement drives the transport for
  ANY dyn_mode (the dynamics still run; only the back-tracking source changes). This is the real upper bound of the injection path: the
  plain eval of an oracle arm has no labels and falls back to its own predicted displacement.
  Env RTC_TIA_ORACLE_DEGRADE = 'scale=S,cos=C,mode=coh|tok,seed=N' (eval control: how accurate must the motion be?): the transport is
  driven by the GT motion with a set error (degrade_motion: every vector rotated so its cosine to the GT is exactly C, then scaled by S,
  i.e. the eval diagnostics' cos = C and ratio = S; coh = one rotation sign per sample, tok = a random sign per token and step).
  The diagnostics and the RoPE warp keep the GT.
Measured initial state (env RTC_TIA_CTX_V0 = 1, eval only, 2026-11-23): v0 (and the chain_hist history) come from the eval labels'
  context rows -- motion measured by pixel tracking on the conditioning frames, no future frame -- instead of the learned soft match.
Prediction gain (env RTC_TIA_PRED_GAIN = g, eval only, 2026-11-23): the module's OWN predicted displacement x g drives the
  transport (the degraded-GT evals showed magnitude, not direction, is what the transport needs; predictions shrink to 0.1-0.4).
  The diagnostics score the raw prediction; oracle evals replace it with the labels anyway.

Robust injection (cfg dyn_mode = 'mix', mix = 'gt:p,deg:p,pred:p', conf_gate = 1; 2026-11-23): injection only helps when the motion
  is close to the truth (GT 75.7) and wrong motion pulls the score below fm. Training draws per sample which motion drives the
  transport: the GT labels, the GT degraded with a random scale (deg_s) / cosine (deg_c) / coherence (deg_tok = share of per-token
  signs), or the module's own prediction (as dyn). A confidence head (net.cg) reads the dynamics state on the future token's grid and
  the cumulative back-tracked offset under the driving motion and under the own prediction; its sigmoid c multiplies the injected
  residual AFTER the adapter. Target: exp(-(e / (g_sig + g_rel |off_GT|))^2), e = |off_drive - off_GT| (token units), BCE (lam_g) on
  label-valid tokens and, with weight g_static, on static ones. At eval the own prediction drives (off_drive = off_own): c is the
  predicted reliability of the module's own motion, so an unreliable prediction injects little (the video model generates alone).
  conf_gate also works without mix (then only the own prediction drives).
Future reading (cfg fut_read = 1, fut_r; 2026-11-23): the rollout reads the FORMING future. At step k the reference appearance E
  (enc of the reference latent, advected with the state) is matched to the noisy future latent nc + k at block b0 (enc_f, detached)
  within a (2 fut_r + 1)^2 window around the predicted landing; the match gives an observed displacement v_obs, and a blend
  beta = sigmoid(fb([S, v_obs - D_k, D_k, max weight, entropy, |v_obs - D_k|])) (init 0.12) corrects D_k <- D_k + beta (v_obs - D_k);
  the velocity continues from the corrected step (v = D_k / dt). At high noise the future carries no motion and the match is flat,
  so beta should fall back to the prediction; at low noise it reads what the video model is generating (denoising step by step).

Mask gate (cfg mask_gate = 1, needs lab_v2, 2026-11-24): the predicted field is D x sigmoid(M), M the motion-mask head (BCE on the
  labelled moving AND static tokens of the v2 labels) -- localise first, then displace; the motion losses, the transport, the eval
  diagnostics (mk_mov / mk_sta) and the dump all see the gated field. v1 labels have nvalid > 0 on moving tokens only, so nothing
  there tells the module that a static token must not move (dyn-5000: 87 % of the predicted motion mass on static tokens = chance).
GT moving mask (env RTC_TIA_ORACLE_MASK = 1, eval only, 2026-11-24): the module's OWN predicted displacement drives the transport,
  but only on the tokens the eval labels mark as moving at that step (D_k x valid_k; the diagnostics' labels, RTC_TIA_DIAG_LABELS):
  false motion on static tokens is removed, the magnitude and direction on the movers stay the prediction's. With RTC_TIA_PRED_GAIN
  the gain applies first. Answers how much of the gap to the degraded-GT evals is WHERE the predicted motion lies.
Prediction dump (env RTC_TIA_DUMP_D = a directory, eval only, 2026-11-23): per sample, the predicted displacement D (K, P, 2)
  (+ the confidence gate cg, the future-reading blend fb) of the first and of the last armed forward -> <dir>/<stem>_{first,last}.npz
  (float16): the per-token errors (false motion on static tokens, the moving support, the onset) that the diagnostics' means hide.

No injection (cfg inj_off = 1): the dynamics run and learn from the motion losses, nothing is added to the video model (stage 2 of
  the staged plan: can the module predict motion at all, measured against labels, independent of the injection path).
Eval diagnostics (env RTC_TIA_DIAG_LABELS = labels root, RTC_TIA_DIAG_OUT = jsonl path, '{pid}' replaced): every armed eval forward
  appends {stem, i (denoising step), all / k5: n, epe, ratio, cos on GT-moving tokens, static_mag} for the predicted displacement; the
  labels never drive the transport in this mode (that is RTC_TIA_ORACLE_LABELS).

RoPE warping (cfg rope_warp = 'gt', rope_from, rope_bands; eval env RTC_TIA_ORACLE_SHUFFLE = 1 for the mismatched-motion control):
  the h / w rotary coordinates of every future video token are moved to its source position in the reference latent, back-tracked
  along the GT motion (training labels / Physics-IQ labels at eval): Lagrangian coordinates, so a moving object looks static to
  attention (the correspondence H3 already uses for still objects). Queries and keys share the warped coordinates. Applied in blocks
  rope_from..50 through a pre-hook that swaps the block's rotary argument; 'low' = only the low-frequency half of the h / w bands.
  This changes attention CORRESPONDENCE only; it carries no feature (that is the transport, inj).

Label source (cfg lab_src):
  all       (default) motion losses on every clip with labels.
  nv        motion losses on NVIDIA clips (stem nv_) only; on WISA clips the dynamics still run and inject (trained by the flow loss).
            viz/label_noise_results.md: WISA motion changes direction every 4 frames even inside large moving regions, and with the
            same loss a label-only predictor shrinks the motion to 0.39 on NVIDIA + WISA but 0.58 on NVIDIA (0.76 on fast tokens).

Interaction (cfg inter, cfl):
  box       (default) attention over the (2r+1)^2 grid neighbours (r = cfg r).
  box_ccd   continuous-collision style: the box (use r = 1 for 3x3) plus, within radius ccd_r (default 4), the ccd_k (default 8)
            neighbours whose motion RELATIVE to this token comes closest to it during the step (closest approach of the segment
            rel_pos + s * rel_vel * dt, s in [0, 1]), with that distance as a prior (-d^2) and in keys / values. Symmetric: a resting
            token sees what will sweep over it (a domino about to be hit), a moving one what it will sweep into.
  cfl > 0   CFL sub-steps: each latent step is split into n = ceil(max|v| dt / cfl) (<= cfl_max) sub-steps, each with interaction,
            update and advection; the step's displacement D_k follows the parcels (pos += D_sub(pos)), heads after sub-step 1.

Ablation modes (cfg dyn_mode; default 'full' is the code path of the first mt3-dyn run, unchanged):
  full      as above.
  static    capacity control (E2-ctrl): same transport adapters and gate, zero displacement: every future token reads its own position
            in the reference latent. No rollout, no motion losses.
  inertial  no evolution (v1 E1): v stays the context velocity v0 (advected, never updated), no interaction; same losses.
  noint     rollout without the local interaction message (each token evolves alone); same losses.
  oracle    transport back-tracks along the GT displacement labels (upper bound of the transport path; training only: eval needs
            labels). The dynamics still train on the motion losses but do not drive the transport.
"""
import math, os, json, zlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

_IDX = {}


def parse_degrade(s):
    """'scale=0.35,cos=0.4,mode=coh,seed=0' -> dict (keys default scale 1, cos 1, mode coh, seed 0); '' -> None"""
    if not s: return None
    d = dict(scale=1.0, cos=1.0, mode='coh', seed=0)
    for kv in s.split(','):
        k, v = (x.strip() for x in kv.split('=')); assert k in d, ('RTC_TIA_ORACLE_DEGRADE key', k)
        d[k] = v if k == 'mode' else (int(v) if k == 'seed' else float(v))
    assert d['mode'] in ('coh', 'tok') and d['scale'] >= 0 and -1 <= d['cos'] <= 1, d
    return d


def degrade_motion(v, spec, stem):
    """GT displacement v (..., 2) with a set error: every vector rotated by +- arccos(cos) (its cosine to the GT is exactly cos) and
    scaled by scale (|v'| = scale |v|). mode coh: one random sign per sample (wrong but coherent motion); tok: a random sign per vector
    (incoherent). Deterministic in (stem, seed)."""
    th = math.acos(max(-1.0, min(1.0, float(spec['cos']))))
    g = torch.Generator().manual_seed((zlib.crc32(str(stem).encode()) + 1000003 * int(spec['seed'])) & 0x7fffffff)
    shape = (1,) * (v.dim() - 1) if spec['mode'] == 'coh' else tuple(v.shape[:-1])
    sg = (torch.randint(0, 2, shape, generator=g).float() * 2 - 1).to(v.device)
    c, s = math.cos(th), math.sin(th) * sg; a, b = v[..., 0], v[..., 1]
    return torch.stack([c * a - s * b, s * a + c * b], -1) * float(spec['scale'])


def label_index(root):
    """{stem: {'labels': path, 'ctxlabels': path}} over root/<pool>/{labels,ctxlabels}/<stem>.npz (cached per process)"""
    if root in _IDX: return _IDX[root]
    idx = {}
    if root and os.path.isdir(root):
        for dp, _, fn in os.walk(root):
            kind = os.path.basename(dp)
            if kind not in ('labels', 'ctxlabels'): continue
            for f in fn:
                if f.endswith('.npz'): idx.setdefault(f[:-4], {})[kind] = os.path.join(dp, f)
    _IDX[root] = idx
    return idx


def _mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


def _bilinear(field, pts, GH, GW):
    """field (GH*GW, C) on the token grid, pts (N, 2) (y, x) token coordinates -> (N, C); clamped at the border"""
    y = pts[:, 0].clamp(0, GH - 1); x = pts[:, 1].clamp(0, GW - 1)
    y0 = y.floor().clamp(max=max(GH - 2, 0)); x0 = x.floor().clamp(max=max(GW - 2, 0))
    wy = (y - y0).unsqueeze(1); wx = (x - x0).unsqueeze(1); y0 = y0.long(); x0 = x0.long()
    y1 = (y0 + 1).clamp(max=GH - 1); x1 = (x0 + 1).clamp(max=GW - 1)
    g = lambda yy, xx: field[yy * GW + xx]
    return g(y0, x0) * (1 - wy) * (1 - wx) + g(y0, x1) * (1 - wy) * wx + g(y1, x0) * wy * (1 - wx) + g(y1, x1) * wy * wx


class DynNet(nn.Module):
    def __init__(self, D, ds, ntr, scaled=False, v0gru=False, hist=False, mp_rounds=1, ccd=False, kernel_k=0, innov=False,
                 conf_gate=False, fut_read=False):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, ds))
        self.q0, self.k0 = nn.Linear(ds, ds), nn.Linear(ds, ds)
        self.init = _mlp(ds + 2, ds)
        self.aq, self.ak, self.av = nn.Linear(ds, ds), nn.Linear(ds, ds), nn.Linear(ds, ds)
        self.rk, self.rv = nn.Linear(4, 1), nn.Linear(4, ds)          # relative (dy, dx, dvy, dvx) -> logit bias / value
        self.upd = _mlp(2 * ds + 3, ds)
        self.dv = nn.Linear(ds, 2)
        self.ch, self.mh, self.gh = nn.Linear(ds, 1), nn.Linear(ds, 1), nn.Linear(ds, 1)
        self.tr = nn.ModuleList(nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, D)) for _ in range(ntr))
        if v0gru:
            self.v0g = nn.GRU(3, 32, batch_first=True); self.v0o = nn.Linear(32, 2)
            nn.init.zeros_(self.v0o.weight); nn.init.zeros_(self.v0o.bias)                  # correction 0 at init: v0 = two-frame v0
        if scaled: self.g_raw = nn.Parameter(torch.zeros(ntr))                      # injected fraction g = mult * g_raw, 0 at init
        else:
            for a in self.tr: nn.init.zeros_(a[3].weight); nn.init.zeros_(a[3].bias)   # zero residual at init: the plain model
        nn.init.normal_(self.dv.weight, std=1e-3); nn.init.zeros_(self.dv.bias)    # start near constant velocity
        nn.init.zeros_(self.gh.weight); nn.init.zeros_(self.gh.bias)              # gate 0.5 everywhere at init
        self.register_buffer('gate', torch.zeros(()), persistent=False)          # rtc eval logs net.gate: mean transport gate
        if hist: self.init_h = _mlp(ds + 2 + 6, ds)                                  # S0 from [enc, v0, 3 history velocities]
        if mp_rounds > 1:                                                             # unshared message-passing rounds 1 .. M-1
            self.mp = nn.ModuleList(nn.ModuleDict(dict(aq=nn.Linear(ds, ds), ak=nn.Linear(ds, ds), av=nn.Linear(ds, ds), rk=nn.Linear(4, 1),
                                                         rv=nn.Linear(4, ds), upd=_mlp(2 * ds + 3, ds))) for _ in range(mp_rounds - 1))
        if ccd:                                                                       # swept-contact attention (closest approach)
            self.cq, self.ck, self.cv = nn.Linear(ds, ds), nn.Linear(ds, ds), nn.Linear(ds, ds)
            self.crk, self.crv = nn.Linear(6, 1), nn.Linear(6, ds)
        if kernel_k:   # multi-source kernel: K offsets around the back-tracked source + K (+ 1 innovation) weight logits
            self.kd = nn.Linear(ds, 2 * kernel_k); self.kw = nn.Linear(ds, kernel_k + int(innov))
            nn.init.normal_(self.kd.weight, std=1e-3); nn.init.zeros_(self.kw.weight)
            ring = [(0.0, 0.0)] + [(0.5 * math.cos(2 * math.pi * i / max(kernel_k - 1, 1)), 0.5 * math.sin(2 * math.pi * i / max(kernel_k - 1, 1))) for i in range(kernel_k - 1)]
            kb = torch.zeros(kernel_k + int(innov)); kb[0] = 2.0
            if innov: kb[-1] = -2.0
            with torch.no_grad(): self.kd.bias.copy_(torch.tensor(ring).flatten()); self.kw.bias.copy_(kb)
        if conf_gate:  # confidence of the driving motion: [S_future, off_drive, off_own, difference, 2 norms, k / 40] -> logit (init c = 0.88)
            self.cg = _mlp(ds + 9, 1, h=128); nn.init.zeros_(self.cg[2].weight); nn.init.constant_(self.cg[2].bias, 2.0)
        if fut_read:   # match the advected reference appearance to the forming future latent around the predicted landing
            self.encf = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, ds)); self.fq, self.fk = nn.Linear(ds, ds), nn.Linear(ds, ds)
            self.frk = nn.Linear(2, 1); self.fb = _mlp(ds + 7, 1, h=128)
            nn.init.zeros_(self.fb[2].weight); nn.init.constant_(self.fb[2].bias, -2.0)   # blend 0.12 at init: mostly the prediction


class TIA:
    def __init__(self, c, model):
        self.c = dict(c); assert c.get('v3', 'dyn') == 'dyn', c
        self.tr_blocks = [int(b) for b in c.get('tr_blocks', [19, 29, 39, 49])]
        self.b0, self.b1, self.nm = self.tr_blocks[0], self.tr_blocks[-1], 0          # printed by the trainer
        self.head_lr = float(c.get('head_lr', 2e-4)); self.ds = int(c.get('ds', 128))
        self.r = int(c.get('r', 2)); self.r0 = float(c.get('r0', 4.0))
        self.lam_v, self.lam_dv = float(c.get('lam_v', 1.0)), float(c.get('lam_dv', 1.0))
        self.lam_c, self.lam_m, self.lam_v0 = float(c.get('lam_c', 0.2)), float(c.get('lam_m', 0.2)), float(c.get('lam_v0', 0.5))
        self.w_move, self.w_dv, self.dv_thr = float(c.get('w_move', 4.0)), float(c.get('w_dv', 4.0)), float(c.get('dv_thr', 0.3))
        self.pos_w = float(c.get('pos_weight', 20.0)); self.fm_to_dyn = bool(int(c.get('fm_to_dyn', 1)))
        self.mode = str(c.get('dyn_mode', 'full')); assert self.mode in ('full', 'static', 'inertial', 'noint', 'oracle', 'mix'), self.mode
        self.inj_mode = str(c.get('inj', 'plain')); assert self.inj_mode in ('plain', 'scaled'), self.inj_mode; self.g_mult = float(c.get('inj_g_mult', 10.0))
        self.dt_mode = str(c.get('dt_mode', 'rope')); assert self.dt_mode in ('rope', 'content'), self.dt_mode
        self.v0_mode = str(c.get('v0_mode', 'two')); assert self.v0_mode in ('two', 'chain_gru', 'chain_hist'), self.v0_mode; self.v0_chain = int(c.get('v0_chain', 2))
        self.mp_rounds = int(c.get('mp_rounds', 1)); assert self.mp_rounds >= 1
        self.v_noise0, self.v_noise = float(c.get('v_noise0', 0.0)), float(c.get('v_noise', 0.0)); self.train_mode = False
        self.inter = str(c.get('inter', 'box')); assert self.inter in ('box', 'box_ccd'), self.inter
        self.ccd_r, self.ccd_k = int(c.get('ccd_r', 4)), int(c.get('ccd_k', 8)); self.cfl, self.cfl_max = float(c.get('cfl', 0.0)), int(c.get('cfl_max', 4))
        self.dv_norm = bool(int(c.get('dv_norm', 0)))   # L_dv on velocities D / dt (1) or on displacement differences (0, the first runs)
        self.d_clamp = bool(int(c.get('d_clamp', 0)))   # nan_to_num + clamp the per-step displacement to the grid size (1)
        self.labels_root = c.get('labels') or os.environ.get('MT3_LABELS', '')
        self.lab_src = str(c.get('lab_src', 'all')); assert self.lab_src in ('all', 'nv'), self.lab_src   # 'nv': motion losses on NVIDIA clips only
        self.oracle_labels = os.environ.get('RTC_TIA_ORACLE_LABELS', '')   # eval only: GT motion labels drive the transport (any dyn_mode)
        self.infer_stem = None; self.oracle_used = 0
        self.diag_labels = os.environ.get('RTC_TIA_DIAG_LABELS', '')       # eval only: GT labels to score the predicted displacement (no effect on generation)
        self.diag_out = os.environ.get('RTC_TIA_DIAG_OUT', '').replace('{pid}', str(os.getpid())); self.diag_i = 0
        self.dump_d = os.environ.get('RTC_TIA_DUMP_D', ''); self._dump_n = 0   # eval only: the predicted field per sample
        self.dump_all = bool(int(os.environ.get('RTC_TIA_DUMP_ALL', '0') or 0))   # eval only, with RTC_TIA_DUMP_D: every forward (<stem>_fNN.npz), not just the first / last
        self.inj_ckpt = bool(int(c.get('inj_ckpt', 0)))   # 1: recompute the injected residual in backward (memory: oblk31 OOMs without it)
        self.inj_off = bool(int(c.get('inj_off', 0)))   # 1: no injection at all (stage 2: the dynamics learn from the motion losses only)
        self.lab_v2 = bool(int(c.get('lab_v2', 0)))     # v2 labels (viz/label_v2.py): confidence weights, multi-horizon, kernel / innovation targets
        self.mh = [float(x) for x in c.get('mh_w', [0.5, 0.5])]; self.static_w = float(c.get('static_w', 1.0))
        self.mask_gate = bool(int(c.get('mask_gate', 0)))   # 1: localise first -- the displacement is D x P(moving) of the mask head (2026-11-24)
        assert not self.mask_gate or self.lab_v2, 'the mask gate needs v2 labels (v1 labels supervise moving tokens only, so the mask head never sees a static token)'
        self.sep_norm = bool(int(c.get('sep_norm', 0)))   # 1: three regions -- reliable moving / reliable static (target 0) / unreliable (ignored), moving and static normalised apart
        self.lam_mov, self.lam_sta = float(c.get('lam_mov', 1.0)), float(c.get('lam_sta', 1.0))
        assert not self.sep_norm or self.lab_v2, 'sep_norm needs v2 labels (confidence on static tokens)'
        self.kernel_k, self.innov = int(c.get('kernel_k', 0)), bool(int(c.get('innov', 0)))
        self.lam_k, self.lam_i = float(c.get('lam_k', 0.5)), float(c.get('lam_i', 0.2))
        assert not self.kernel_k or (self.lab_v2 and self.cfl == 0), 'the kernel needs v2 labels and no CFL sub-steps'
        assert not self.innov or self.kernel_k, 'innovation is the extra slot of the kernel'
        # robust injection: which motion drives the transport in training (dyn_mode 'mix') + the confidence gate on the injection
        self.mix = {}
        if self.mode == 'mix':
            for kv in str(c.get('mix', '')).split(','):
                b, p = (x.strip() for x in kv.split(':')); assert b in ('gt', 'deg', 'pred'), ('mix branch', b); self.mix[b] = float(p)
            tot = sum(self.mix.values()); assert tot > 0, c.get('mix'); self.mix = {b: p / tot for b, p in self.mix.items()}
        self.deg_s = [float(x) for x in c.get('deg_s', [0.2, 1.2])]; self.deg_c = [float(x) for x in c.get('deg_c', [-0.3, 1.0])]
        self.deg_tok = float(c.get('deg_tok', 0.3)); self.branch = 'pred'
        self._rng = np.random.default_rng((int(c.get('mix_seed', 0)) * 1000003 + os.getpid()) & 0x7fffffff)
        self.conf_gate = bool(int(c.get('conf_gate', 0))); self.lam_g = float(c.get('lam_g', 0.5))
        self.g_sig, self.g_rel, self.g_static = float(c.get('g_sig', 0.5)), float(c.get('g_rel', 0.25)), float(c.get('g_static', 0.2))
        self.fut_read = bool(int(c.get('fut_read', 0))); self.fut_r = int(c.get('fut_r', 3))
        assert not (self.conf_gate or self.fut_read) or (self.cfl == 0 and self.mode not in ('static',)), 'conf_gate / fut_read need the plain rollout'
        D = model.transformer_blocks[0].attn.to_q.in_features if hasattr(model.transformer_blocks[0].attn, 'to_q') else 5376
        dev = next(model.parameters()).device
        net = DynNet(D, self.ds, len(self.tr_blocks), scaled=self.inj_mode == 'scaled', v0gru=self.v0_mode == 'chain_gru',
                     hist=self.v0_mode == 'chain_hist', mp_rounds=self.mp_rounds, ccd=self.inter == 'box_ccd',
                     kernel_k=self.kernel_k, innov=self.innov, conf_gate=self.conf_gate, fut_read=self.fut_read).to(dev, torch.float32)
        for p in net.parameters(): p.requires_grad_(True)
        model.add_module('rtc_tia', net); self.net = net; self.model = model
        self.res_blocks = {id(model.transformer_blocks[b - 1]): k for k, b in enumerate(self.tr_blocks)}
        self._inwrap = 0
        orig = getattr(model, '_gradient_checkpointing_func', None)
        if orig is not None:
            def wrapped(block, *a, **kw):
                if id(block) in self.res_blocks and self.armed:
                    k = self.res_blocks[id(block)]
                    if k == 0: self.compute(a[0])          # outside the checkpointed function: its graph is kept as is
                    st = self.inj
                    if st is None: return orig(block, *a, **kw)
                    def fn(*a_, **kw_):
                        self._inwrap += 1
                        try: return block(self._res_apply(k, a_[0], st), *a_[1:], **kw_)
                        finally: self._inwrap -= 1
                    return orig(fn, *a, **kw)
                return orig(block, *a, **kw)
            model._gradient_checkpointing_func = wrapped

        def mk(k):
            def pre_add(mod, args):   # non-checkpointed blocks (eval, or the trainer's no-checkpoint tail)
                if not self.armed or self._inwrap: return None
                if k == 0: self.compute(args[0])
                if self.inj is None: return None
                return (self._res_apply(k, args[0], self.inj),) + tuple(args[1:])
            return pre_add
        for k, b in enumerate(self.tr_blocks): model.transformer_blocks[b - 1].register_forward_pre_hook(mk(k))
        # RoPE warping (motion-aware attention correspondence, design doc 'Motion-Aware RoPE'): the h / w rotary coordinates of every
        # future video token are moved to its source position in the reference latent (back-tracked along the motion), i.e. Lagrangian
        # coordinates, in blocks rope_from..50 (1-based); 'low' bands = only the low-frequency half of the h / w channels
        self.rope_warp = str(c.get('rope_warp', 'off')); assert self.rope_warp in ('off', 'gt'), self.rope_warp
        self.rope_from = int(c.get('rope_from', 19)); self.rope_bands = str(c.get('rope_bands', 'all')); assert self.rope_bands in ('all', 'low'), self.rope_bands
        self.rope_shuffle = bool(int(os.environ.get('RTC_TIA_ORACLE_SHUFFLE', '0') or 0))   # eval control: labels of ANOTHER scenario
        self.oracle_degrade = parse_degrade(os.environ.get('RTC_TIA_ORACLE_DEGRADE', ''))  # eval control: GT motion with a set error
        self.pred_gain = float(os.environ.get('RTC_TIA_PRED_GAIN', '1') or 1)   # eval control: own prediction x gain drives the transport
        self.ctx_v0 = bool(int(os.environ.get('RTC_TIA_CTX_V0', '0') or 0)); self.ctx_v = None   # eval control: measured context motion as v0
        self.oracle_mask = bool(int(os.environ.get('RTC_TIA_ORACLE_MASK', '0') or 0))   # eval control: own prediction on the GT moving tokens only
        if self.oracle_mask: print('TIA_ORACLE_MASK on', flush=True)
        if self.pred_gain != 1.0: print('TIA_PRED_GAIN', self.pred_gain, flush=True)
        self.warp = None; self._rot_key = None; self._rot_val = None; self._warp_S = -1
        self._nfwd = 0; self._wgate = True; self._wcalls = 0; self._wskip = 0
        if self.rope_warp != 'off':
            def rope_hook(mod, args):
                if self.warp is None or len(args) < 4 or args[3] is None: return None
                if not self.train_mode and not self.armed: return None
                if (self.train_mode and not self._wgate) or args[3][0].shape[0] != self._warp_S:   # another pass / another layout
                    self._wskip += 1; return None
                self._wcalls += 1
                return tuple(args[:3]) + (self._warped_rot(args[3]),) + tuple(args[4:])
            for b in range(max(1, self.rope_from), len(model.transformer_blocks) + 1): model.transformer_blocks[b - 1].register_forward_pre_hook(rope_hook)
            # training: the warp belongs to the FIRST top-level forward after prepare() (the student pass) and to its checkpoint
            # recompute in the backward (blocks only, no top-level call). Every other top-level forward runs unwarped: the next
            # step's guidance-loss pass (empty-text layout, run before prepare()) and the prior-preservation pass (after finish()).
            def top_pre(mod, args):
                if self.train_mode and self.warp is not None: self._nfwd += 1; self._wgate = self._nfwd == 1
            def top_post(mod, args, out):
                if self.train_mode: self._wgate = True
            model.register_forward_pre_hook(top_pre); model.register_forward_hook(top_post)
        self.armed = False; self.inj = None; self.out = None; self.lab = None; self.lay = None; self.ncalls = 0; self.stats = {}

    # ---------------------------------------------------------------------------------------------------------------------------------
    def _layout(self, pos, vs, P, Fn, nc, GH, GW):
        dev = pos.device; t = pos[vs + torch.arange(Fn, device=dev) * P, 0].float()          # rotary time of each latent
        dt = (t[1:] - t[:-1]).clamp(min=1e-3)                                               # step into latent n = dt[n - 1]
        if self.dt_mode == 'content':   # content time = last frame of a latent's group: dt_k = rotary dt_{k+1} (period 5 for the last step)
            dc = torch.empty_like(dt); dc[:-1] = dt[1:]; dc[-1] = dt[-5] if dt.numel() >= 5 else dt.max(); dt = dc
        ref = dt[nc - 2]
        dtn = (dt[nc - 1:] / ref).float()                                                   # K future steps, context step = 1
        dtc = (dt[:nc - 1] / ref).float()                                                   # context steps (chain_gru times)
        gy, gx = torch.meshgrid(torch.arange(GH, device=dev), torch.arange(GW, device=dev), indexing='ij')
        grid = torch.stack([gy.flatten(), gx.flatten()], 1).float()                         # (P, 2) (y, x)
        r = self.r; offs = torch.tensor([(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)], device=dev)
        nb = grid.long()[:, None, :] + offs[None]                                           # (P, Kn, 2)
        ok = (nb[..., 0] >= 0) & (nb[..., 0] < GH) & (nb[..., 1] >= 0) & (nb[..., 1] < GW)
        nbi = (nb[..., 0].clamp(0, GH - 1) * GW + nb[..., 1].clamp(0, GW - 1))
        self.lay = dict(vs=vs, P=P, Fn=Fn, nc=nc, GH=GH, GW=GW, dtn=dtn, dtc=dtc, grid=grid, nbi=nbi, nbok=ok, offs=offs.float(),
                        pos=pos, rstep=(float(pos[vs + GW, 1] - pos[vs, 1]) if GH > 1 else 0.0, float(pos[vs + 1, 2] - pos[vs, 2]) if GW > 1 else 0.0))
        if self.fut_read:   # candidate landings around the predicted one in the forming future latent
            R = self.fut_r; self.lay['foffs'] = torch.tensor([(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)], device=dev).float()
        if self.inter == 'box_ccd':   # the wider window of the swept-contact candidates (self excluded)
            R = self.ccd_r; o2 = torch.tensor([(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if (dy, dx) != (0, 0)], device=dev)
            nb2 = grid.long()[:, None, :] + o2[None]
            ok2 = (nb2[..., 0] >= 0) & (nb2[..., 0] < GH) & (nb2[..., 1] >= 0) & (nb2[..., 1] < GW)
            self.lay.update(nbi2=(nb2[..., 0].clamp(0, GH - 1) * GW + nb2[..., 1].clamp(0, GW - 1)), nbok2=ok2, offs2=o2.float())

    def prepare(self, s, arm=True):
        """training: before the student forward of sample s (rtc trainer Sample)"""
        self.inj = None; self.out = None; self.lab = None; self.train_mode = True; self.warp = None; self._rot_key = None
        nc = int(getattr(s, 'nctx', 0) or 0)
        self.armed = bool(arm and s.mode == 'v2v' and nc >= 2)
        if not self.armed: return
        it = s.item; GH, GW = int(it['height']) // 32, int(it['width']) // 32; P = int(s.P); Fn = int(s.F)
        assert GH * GW == P, (GH, GW, P)
        self._layout(s.layout['position_ids'].float(), int(s.layout['video_indices'][s.ncond]), P, Fn, nc, GH, GW)
        ent = label_index(self.labels_root).get(str(it.get('stem', '')))
        if self.lab_src == 'nv' and not str(it.get('stem', '')).startswith('nv_'): ent = None   # WISA: dynamics run + inject, no motion loss
        if ent and 'labels' in ent:
            dev = s.clean_v.device; z = np.load(ent['labels']); K = Fn - nc
            v = torch.from_numpy(np.ascontiguousarray(z['v'][..., ::-1])).float()             # (T, P, 2) -> (y, x)
            if v.shape[0] >= nc - 1 + K and v.shape[1] == P:
                sl = slice(nc - 1, nc - 1 + K)
                lab = dict(v=v[sl].to(dev),
                           m=torch.from_numpy(z['m'][sl]).to(dev).float() if 'm' in z.files else torch.zeros(K, P, device=dev),
                           valid=(torch.from_numpy(z['nvalid'][sl].astype(np.float32)) > 0).float().to(dev) if 'nvalid' in z.files else torch.ones(K, P, device=dev))
                if self.lab_v2: self._lab_v2(z, lab, nc, K, P, GH, GW, dev)
                if 'c_tok' in z.files and str(it.get('stem', '')).startswith('nv_'): lab['c'] = torch.from_numpy(z['c_tok'][sl]).float().to(dev)
                if 'ctxlabels' in ent:
                    zc = np.load(ent['ctxlabels'])
                    if zc['v'].shape[0] >= nc - 1 and zc['v'].shape[1] == P:
                        lab['v0'] = torch.from_numpy(np.ascontiguousarray(zc['v'][nc - 2][..., ::-1])).float().to(dev)
                self.lab = lab
            else: self.stats = dict(skip='label_shape', T=int(v.shape[0]), P=int(v.shape[1]))
        self.branch = 'pred'
        if self.mode == 'mix' and self.lab is not None:   # which motion drives the transport for this sample (no labels: own prediction)
            u, acc = float(self._rng.random()), 0.0
            for b, p in self.mix.items():
                acc += p; self.branch = b
                if u < acc: break
            if self.branch == 'deg':   # GT with a random error (degrade_motion: exact cosine / ratio to the GT)
                spec = dict(scale=float(self._rng.uniform(*self.deg_s)), cos=float(self._rng.uniform(*self.deg_c)),
                            mode='tok' if self._rng.random() < self.deg_tok else 'coh', seed=int(self._rng.integers(1 << 30)))
                self.lab['vd'] = degrade_motion(self.lab['v'], spec, str(it.get('stem', '')))
        self._set_warp()

    def _lab_v2(self, z, lab, nc, K, P, GH, GW, dev):
        """v2 labels: confidence (replaces the binary valid), 2- / 4-step cumulative displacements, kernel source points, innovation"""
        t0 = nc - 1
        def rows(a):   # label rows t0 .. t0 + K - 1, zero past the end of the clip
            o = np.zeros((K,) + a.shape[1:], np.float32); n = max(0, min(K, a.shape[0] - t0)); o[:n] = a[t0:t0 + n]; return torch.from_numpy(o).to(dev)
        lab['conf'] = rows(z['c1'].astype(np.float32)); lab['valid'] = (lab['conf'] > 0).float()
        for n, key in ((2, 'v2h'), (4, 'v4h')):
            lab['vh%d' % n] = rows(np.ascontiguousarray(z[key][..., ::-1]).astype(np.float32)); lab['ch%d' % n] = rows(z['c%d' % n].astype(np.float32))
        if self.kernel_k and 'src' in z.files and t0 == int(z['kref']):
            s0 = nc - int(z['kf0']); src = z['src'].astype(np.float32)[..., ::-1]   # (Kf, P, 16, 2) (y, x) from the token centre
            n = max(0, min(K, src.shape[0] - s0)); gy, gx = np.meshgrid(np.arange(GH), np.arange(GW), indexing='ij')
            g = np.stack([gy.ravel(), gx.ravel()], 1).astype(np.float32)
            q = np.zeros((K, P) + src.shape[2:], np.float32); qc = np.zeros((K, P, src.shape[2]), np.float32); iv = np.zeros((K, P), np.float32); ok = np.zeros(K, np.float32)
            q[:n] = src[s0:s0 + n] + g[None, :, None]; qc[:n] = z['sconf'][s0:s0 + n]; iv[:n] = z['innov'][s0:s0 + n]; ok[:n] = 1
            lab.update(kq=torch.from_numpy(q).to(dev), kqc=torch.from_numpy(qc).to(dev), innov=torch.from_numpy(iv).to(dev), kok=torch.from_numpy(ok).to(dev))

    def prepare_infer(self, lay, ctx_rows, GH, GW):
        """eval (h3eval_ctx sampler): layout only; the dynamics run inside every armed forward (no labels)"""
        P = int(lay['P']); Fn = int(lay['F']); nc = ctx_rows.shape[0] // P
        self.inj = None; self.out = None; self.lab = None; self.armed = nc >= 2; self.train_mode = False; self.ctx_v = None; self.branch = 'pred'
        if self.armed: self._layout(lay['position_ids'].float(), int(lay['vs']), P, Fn, nc, GH, GW)
        self.diag_i = 0; self._dump_n = 0; src_lab = self.oracle_labels or self.diag_labels; self.warp = None; self._rot_key = None
        stem = self.infer_stem
        if stem and src_lab and self.rope_shuffle:   # control: the labels of a sample 30 views (10 scenarios) further on
            ks = sorted(label_index(src_lab)); stem = ks[(ks.index(stem) + 30) % len(ks)] if stem in ks else stem
        ent = label_index(src_lab).get(str(stem)) if (self.armed and src_lab and self.infer_stem) else None
        if self.armed and (self.oracle_labels or self.oracle_mask) and self.infer_stem:
            assert ent and 'labels' in ent, ('no oracle / mask labels for', self.infer_stem, self.oracle_labels or self.diag_labels)
        if ent and 'labels' in ent:   # oracle eval: the sample's GT motion (viz/piq_labels.py) drives the transport; diag: only scores the prediction
            K = Fn - nc
            z = np.load(ent['labels']); v = torch.from_numpy(np.ascontiguousarray(z['v'][..., ::-1])).float()
            assert v.shape[0] >= nc - 1 + K and v.shape[1] == P, ('oracle label shape', tuple(v.shape), nc, K, P)
            sl = slice(nc - 1, nc - 1 + K); dev = ctx_rows.device
            if self.ctx_v0: self.ctx_v = v[:nc - 1].clone().to(dev)   # context transitions 0 .. nc-2 (conditioning frames only)
            self.lab = dict(v=v[sl].to(dev), valid=(torch.from_numpy(z['nvalid'][sl].astype(np.float32)) > 0).float().to(dev))
            if self.oracle_labels: self.oracle_used += 1; print('TIA_ORACLE %s%s moving %d / %d' % (self.infer_stem, (' <- ' + stem) if stem != self.infer_stem else '', int(self.lab['valid'].sum()), K * P), flush=True)
            if self.oracle_labels and self.oracle_degrade:   # transport only (the diagnostics and the warp keep the GT)
                self.lab['vd'] = degrade_motion(self.lab['v'], self.oracle_degrade, self.infer_stem)
                print('TIA_ORACLE_DEGRADE %s %s' % (self.infer_stem, self.oracle_degrade), flush=True)
            if self.oracle_labels: self._set_warp()   # diag labels only score the prediction: never warp

    # ---------------------------------------------------------------------------------------------------------------------------------
    def compute(self, h):
        """h (B, S, D): input of the first transport block -> self.inj (transport state) and self.out (predictions for the losses)"""
        L = self.lay; P, nc, vs, GH, GW = L['P'], L['nc'], L['vs'], L['GH'], L['GW']; K = L['Fn'] - nc; net = self.net
        if K <= 0: self.inj = None; return
        with torch.autocast(device_type=h.device.type, enabled=False):
            hr = h[0, vs + (nc - 1) * P: vs + nc * P].detach().float(); hp = h[0, vs + (nc - 2) * P: vs + (nc - 1) * P].detach().float()
            er, ep = net.enc(hr), net.enc(hp); grid = L['grid']
            if self.mode == 'static':                                                       # zero displacement, same adapters / gate
                S = net.init(torch.cat([er, torch.zeros_like(grid)], 1))
                self._inject(h, grid.repeat(K, 1), torch.sigmoid(net.gh(S).squeeze(-1)).repeat(K), K)
                self.out = None
                return
            # initial velocity: soft match ref token -> previous context latent within radius r0
            lg = net.q0(er) @ net.k0(ep).t() / math.sqrt(self.ds)
            far = torch.cdist(grid, grid) > self.r0
            a0 = torch.softmax(lg.masked_fill(far, float('-inf')), -1)
            v0 = grid - a0 @ grid                                                           # (P, 2) prev -> ref, token units
            if self.v0_mode in ('chain_gru', 'chain_hist'):   # chain the match further back (c4 -> c3 -> c2)
                pts, cur, fprev = [grid, a0 @ grid], a0 @ grid, ep
                for j in range(2, 2 + self.v0_chain):
                    idx = nc - 1 - j
                    if idx < 0: break
                    ej = net.enc(h[0, vs + idx * P: vs + (idx + 1) * P].detach().float())
                    lgj = net.q0(_bilinear(fprev, cur, GH, GW)) @ net.k0(ej).t() / math.sqrt(self.ds)
                    aj = torch.softmax(lgj.masked_fill(torch.cdist(cur, grid) > self.r0, float('-inf')), -1)
                    cur = aj @ grid; pts.append(cur); fprev = ej
            if self.v0_mode == 'chain_gru':   # GRU correction over the tracked trajectory
                dtc = L['dtc']; tb = [torch.zeros((), device=grid.device)]
                for i in range(1, len(pts)): tb.append(tb[-1] - dtc[nc - 1 - i])
                seq = torch.stack([torch.cat([pts[i] - grid, tb[i].expand(P, 1)], 1) for i in range(len(pts) - 1, -1, -1)], 1)   # oldest .. c5
                _, hg = net.v0g(seq); v0 = v0 + net.v0o(hg[-1])
            hist = None
            if self.v0_mode == 'chain_hist':  # velocity history per context step (content time), newest first, zero-padded to 3 segments
                dtc = L['dtc']; vh = [(pts[i] - pts[i + 1]) / dtc[nc - 2 - i] for i in range(len(pts) - 1)]
                vh = (vh + [torch.zeros_like(grid)] * 3)[:3]; hist = torch.cat(vh, 1)
            if self.ctx_v0 and not self.train_mode and self.ctx_v is not None:   # eval control: start from the measured context motion
                cv = self.ctx_v.to(grid.device).float(); v0 = cv[nc - 2]
                if hist is not None:
                    dtc = L['dtc']; vh = [cv[nc - 2 - i] / dtc[nc - 2 - i] for i in range(min(3, nc - 1))]
                    vh = (vh + [torch.zeros_like(grid)] * 3)[:3]; hist = torch.cat(vh, 1)
            if self.train_mode and self.v_noise0 > 0:
                v0 = v0 + self.v_noise0 * torch.randn_like(v0)
                if hist is not None: hist = hist + self.v_noise0 * torch.randn_like(hist)
            S = net.init_h(torch.cat([er, v0, hist], 1)) if hist is not None else net.init(torch.cat([er, v0], 1)); v = v0
            nbi, ok, offs = L['nbi'], L['nbok'], L['offs']
            Ds, Cs, Ms, Gs, Ss, Fb = [], [], [], [], [], []; E = er   # E: reference appearance advected with the state (fut_read)
            for k in range(K):
                dtn = L['dtn'][k]
                if self.train_mode and self.v_noise > 0 and k > 0: v = v + self.v_noise * torch.randn_like(v)
                if self.cfl > 0:   # CFL sub-steps: |v| dt / n <= cfl token per sub-step
                    with torch.no_grad(): n = int(min(self.cfl_max, max(1, math.ceil(float(v.norm(dim=-1).max() * dtn) / self.cfl))))
                    dts = dtn / n; pos = grid
                    for sub in range(n):
                        S = self._interact(S, v, dts, L)
                        if self.mode != 'inertial': v = v + net.dv(S) * dts
                        d = v * dts
                        if self.d_clamp: d = torch.nan_to_num(d, 0.0, 0.0, 0.0).clamp(-float(max(GH, GW)), float(max(GH, GW)))
                        if sub == 0: hC, hM, hG = net.ch(S).squeeze(-1), net.mh(S).squeeze(-1), net.gh(S).squeeze(-1)   # on the step's source grid
                        pos = pos + _bilinear(d, pos, GH, GW)
                        S = _bilinear(S, grid - d, GH, GW); v = _bilinear(v, grid - d, GH, GW)
                    Ds.append(pos - grid); Cs.append(hC); Ms.append(hM); Gs.append(hG)
                    continue
                S = self._interact(S, v, dtn, L)
                if self.mode != 'inertial': v = v + net.dv(S) * dtn
                Dk = v * dtn
                if self.d_clamp: Dk = torch.nan_to_num(Dk, 0.0, 0.0, 0.0).clamp(-float(max(GH, GW)), float(max(GH, GW)))
                if self.fut_read: Dk, v = self._fut_correct(h, k, S, E, Dk, dtn, L, Fb)   # read the forming future latent nc + k
                Ds.append(Dk); Cs.append(net.ch(S).squeeze(-1)); Ms.append(net.mh(S).squeeze(-1)); Gs.append(net.gh(S).squeeze(-1))
                src = grid - Dk                                                              # advect to the next latent grid
                S = _bilinear(S, src, GH, GW); v = _bilinear(v, src, GH, GW); Ss.append(S)   # S on the future latent's grid
                if self.fut_read: E = _bilinear(E, src, GH, GW)
            Dst = torch.stack(Ds)                                                           # (K, P, 2) on the source grid of each step
            Draw = Dst                                                                      # before the mask gate (dumped for the raw / gated split)
            if self.mask_gate: Dst = Dst * torch.sigmoid(torch.stack(Ms).float()).to(Dst.dtype)[..., None]   # localise first: zero where the mask head says static
            Dtr = Dst
            if not self.train_mode and self.pred_gain != 1.0: Dtr = Dst * self.pred_gain   # eval control (the oracle override below wins)
            if self.oracle_mask and not self.train_mode and self.lab is not None: Dtr = Dtr * self.lab['valid'][..., None]   # eval control: GT moving tokens only
            if self.mode == 'mix' and self.train_mode and self.lab is not None and self.branch != 'pred':   # mixed training: (degraded) GT drives
                Dtr = (self.lab['vd'] if self.branch == 'deg' else self.lab['v']) * self.lab['valid'][..., None]
            if (self.oracle_labels or (self.mode == 'oracle' and self.train_mode)) and self.lab is not None:   # eval: diag labels only score     # GT displacement drives the transport
                Dtr = self.lab.get('vd', self.lab['v']) * self.lab['valid'][..., None]
            # back-tracking: source of every future token in the reference latent
            src = self._backtrack(Dtr, K, grid, GH, GW).reshape(K * P, 2)
            if not self.fm_to_dyn: src = src.detach()
            gate = torch.sigmoid(torch.stack(Gs)).reshape(K * P); kout = {}; keep = None; cg = None
            if self.kernel_k:   # multi-source kernel around the back-tracked source, read out on the future token's grid
                Sf = torch.stack(Ss).reshape(K * P, -1); kk = self.kernel_k
                wa = torch.softmax(net.kw(Sf), -1); ksrc = src[:, None, :] + net.kd(Sf).view(K * P, kk, 2)
                kw = wa[:, :kk] / wa[:, :kk].sum(-1, keepdim=True).clamp(min=1e-6)
                keep = (1.0 - wa[:, -1]) if self.innov else None
                kout = dict(ksrc=ksrc.view(K, P, kk, 2), kw=kw.view(K, P, kk))
                if self.innov: kout['kinn'] = wa[:, -1].view(K, P)
            if self.conf_gate:   # confidence of the driving motion -> multiplies the injected residual (after the adapter)
                g2 = grid.repeat(K, 1)
                with torch.no_grad():
                    offM = src.detach() - g2
                    offD = offM if Dtr is Dst else self._backtrack(Dst.detach(), K, grid, GH, GW).reshape(K * P, 2) - g2
                kf = (torch.arange(K, device=grid.device).float() / 40.0).repeat_interleave(P)[:, None]
                Sf_ = torch.stack(Ss).reshape(K * P, -1).detach()
                cgl = net.cg(torch.cat([Sf_, offM, offD, offM - offD, offM.norm(dim=-1, keepdim=True), offD.norm(dim=-1, keepdim=True), kf], 1)).squeeze(-1)
                cg = torch.sigmoid(cgl); keep = cg if keep is None else keep * cg
                if self.train_mode and self.lab is not None:
                    with torch.no_grad():
                        offG = offM if (self.mode == 'mix' and self.branch == 'gt') else \
                            self._backtrack(self.lab['v'] * self.lab['valid'][..., None], K, grid, GH, GW).reshape(K * P, 2) - g2
                    kout.update(cgl=cgl.view(K, P), offM=offM.view(K, P, 2), offG=offG.view(K, P, 2))
            if self.kernel_k: self._inject(h, ksrc, gate, K, kw=kw, keep=keep)
            else: self._inject(h, src, gate, K, keep=keep)
            if self.diag_out and not self.train_mode and self.lab is not None:
                self._diag(Dst, dict(cg=cg.detach().view(K, P) if cg is not None else None, fb=torch.stack(Fb).detach() if Fb else None,
                                     mk=torch.sigmoid(torch.stack(Ms).detach().float()) if self.mask_gate else None))
            if self.dump_d and not self.train_mode and self.infer_stem: self._dump(Dst, cg, Fb, M=torch.stack(Ms), v0=v0, Draw=Draw if self.mask_gate else None)
            if Fb: kout['fbeta'] = torch.stack(Fb)
            self.out = dict(D=Dst, C=torch.stack(Cs), M=torch.stack(Ms), v0=v0, off=(src - grid.repeat(K, 1)).reshape(K, P, 2), **kout)

    def _dump(self, Dst, cg, Fb, M=None, v0=None, Draw=None):
        """eval only (env RTC_TIA_DUMP_D): the predicted field of this forward -> <stem>_first.npz (first forward) and <stem>_last.npz.
        Also (2026-11-24, MOTION-DISC): M the mask logits (K, P), v0 the observed context motion read by the soft match (P, 2) (y, x), token
        units per context step = prev -> ref, the readout of motion that has ALREADY happened), Draw the displacement before the mask gate."""
        os.makedirs(self.dump_d, exist_ok=True); K, P = Dst.shape[:2]
        z = dict(D=Dst.detach().float().cpu().numpy().astype(np.float16), n=np.int32(self._dump_n))
        if M is not None: z['M'] = M.detach().float().view(K, P).cpu().numpy().astype(np.float16)
        if v0 is not None: z['v0'] = v0.detach().float().view(P, 2).cpu().numpy().astype(np.float32)
        if Draw is not None: z['Draw'] = Draw.detach().float().cpu().numpy().astype(np.float16)
        if cg is not None: z['cg'] = cg.detach().float().view(K, P).cpu().numpy().astype(np.float16)
        if Fb: z['fb'] = torch.stack(Fb).detach().float().cpu().numpy().astype(np.float16)
        for tag in (('first',) if self._dump_n == 0 else ()) + ('last',):
            np.savez(os.path.join(self.dump_d, '%s_%s.npz' % (self.infer_stem, tag)), **z)
        if self.dump_all: np.savez(os.path.join(self.dump_d, '%s_f%02d.npz' % (self.infer_stem, self._dump_n)), D=z['D'])   # 30 forwards = 30 denoising steps (no separate CFG pass)
        self._dump_n += 1

    def _backtrack(self, Dtr, K, grid, GH, GW):
        """source of every future token in the reference latent: x <- x - D_j(x), j = k .. 0 -> (K, P, 2)"""
        srcs = []
        for k in range(K):
            x = grid
            for j in range(k, -1, -1): x = x - _bilinear(Dtr[j], x, GH, GW)
            srcs.append(x)
        return torch.stack(srcs)

    def _fut_correct(self, h, k, S, E, Dk, dtn, L, fst):
        """fut_read: match the advected reference appearance E to the forming (noisy) future latent nc + k within the window around the
        predicted landing grid + D_k; the blend beta pulls D_k toward the observed displacement. Returns the corrected D_k and v."""
        net = self.net; P, nc, vs, GH, GW, grid, fo = L['P'], L['nc'], L['vs'], L['GH'], L['GW'], L['grid'], L['foffs']
        Hf = net.encf(h[0, vs + (nc + k) * P: vs + (nc + k + 1) * P].detach().float())
        land = grid + Dk.detach(); nb = land.round()[:, None, :] + fo[None]               # (P, W, 2) candidate landings (y, x)
        ok = (nb[..., 0] >= 0) & (nb[..., 0] <= GH - 1) & (nb[..., 1] >= 0) & (nb[..., 1] <= GW - 1)
        ok = ok | ~ok.any(1, keepdim=True)                                                # a window fully off the grid: clamped candidates
        idx = nb[..., 0].clamp(0, GH - 1).long() * GW + nb[..., 1].clamp(0, GW - 1).long()
        lg = (net.fq(E)[:, None] * net.fk(Hf)[idx]).sum(-1) / math.sqrt(self.ds) + net.frk(nb - land[:, None]).squeeze(-1)
        a = torch.softmax(lg.masked_fill(~ok, float('-inf')), -1)
        vobs = (a[..., None] * nb.clamp(min=0).minimum(torch.tensor([GH - 1, GW - 1], device=nb.device, dtype=nb.dtype))).sum(1) - grid
        amax = a.max(-1, keepdim=True).values; ent = -(a * a.clamp(min=1e-9).log()).sum(-1, keepdim=True) / math.log(a.shape[1])
        dd = vobs - Dk
        beta = torch.sigmoid(net.fb(torch.cat([S, dd, Dk, amax, ent, dd.norm(dim=-1, keepdim=True)], 1)))
        fst.append(beta.squeeze(-1)); Dn = Dk + beta * dd
        return Dn, Dn / dtn

    def _interact(self, S, v, dtn, L):
        """mp_rounds of local message passing (round 0: the original modules; with inter=box_ccd round 0 adds the swept-contact message)"""
        net = self.net; P = S.shape[0]; nbi, ok, offs = L['nbi'], L['nbok'], L['offs']
        for m in range(self.mp_rounds):
            md = None if m == 0 else net.mp[m - 1]
            aq, ak, av, rk, rv, upd = (net.aq, net.ak, net.av, net.rk, net.rv, net.upd) if md is None else (md['aq'], md['ak'], md['av'], md['rk'], md['rv'], md['upd'])
            if self.mode in ('noint', 'inertial'): msg = torch.zeros_like(S)
            else:
                nS, nv = S[nbi], v[nbi]                                             # (P, Kn, ds), (P, Kn, 2)
                rel = torch.cat([offs[None].expand(P, -1, -1), nv - v[:, None]], -1)    # (P, Kn, 4)
                lgt = (aq(S)[:, None] * ak(nS)).sum(-1) / math.sqrt(self.ds) + rk(rel).squeeze(-1)
                att = torch.softmax(lgt.masked_fill(~ok, float('-inf')), -1)
                msg = (att[..., None] * (av(nS) + rv(rel))).sum(1)
                if m == 0 and self.inter == 'box_ccd': msg = msg + self._ccd(S, v, dtn, L)
            S = S + upd(torch.cat([S, msg, v, dtn.expand(P, 1)], 1))
        return S

    def _ccd(self, S, v, dtn, L):
        """swept-contact message: the k neighbours (radius ccd_r) whose relative motion comes closest during this step"""
        net = self.net; nbi2, ok2, o2 = L['nbi2'], L['nbok2'], L['offs2']; P = S.shape[0]
        rp = o2[None].expand(P, -1, -1)                                              # neighbour - me (tokens)
        rvel = v[nbi2] - v[:, None]                                                  # relative velocity (per context step)
        rd = rvel * dtn                                                              # relative displacement in this step
        sstar = (-(rp * rd).sum(-1) / (rd * rd).sum(-1).clamp(min=1e-6)).clamp(0, 1)
        dmin = (rp + sstar[..., None] * rd).norm(dim=-1).masked_fill(~ok2, 1e4)     # closest approach
        kk = min(self.ccd_k, dmin.shape[1]); neg, ik = torch.topk(-dmin, kk, dim=1); dk = -neg
        g2 = lambda t: t.gather(1, ik[..., None].expand(-1, -1, t.shape[-1]))
        feat = torch.cat([g2(rp), g2(rvel), dk[..., None], sstar.gather(1, ik)[..., None]], -1)   # (P, k, 6)
        nS = S[nbi2.gather(1, ik)]
        lgt = (net.cq(S)[:, None] * net.ck(nS)).sum(-1) / math.sqrt(self.ds) + net.crk(feat).squeeze(-1) - dk.clamp(max=100.0) ** 2
        att = torch.softmax(lgt, -1)
        return (att[..., None] * (net.cv(nS) + net.crv(feat))).sum(1)

    def _inject(self, h, src, gate, K, kw=None, keep=None):
        """src (K P, 2) source (y, x) in the reference latent, gate (K P,) -> self.inj = (future rows, 4 source rows, bilinear weights);
        kernel: src (K P, N, 2) with weights kw (K P, N) -> 4 N rows per token; keep (K P,): the transported share (1 - innovation)"""
        multi = src.dim() == 3; Ns = src.shape[1] if multi else 1; src = src.reshape(-1, 2)
        L = self.lay; P, nc, vs, GH, GW = L['P'], L['nc'], L['vs'], L['GH'], L['GW']
        with torch.autocast(device_type=h.device.type, enabled=False):
            sy, sx = src[:, 0].clamp(0, GH - 1), src[:, 1].clamp(0, GW - 1)
            y0, x0 = sy.floor().clamp(max=max(GH - 2, 0)), sx.floor().clamp(max=max(GW - 2, 0)); wy, wx = sy - y0, sx - x0
            y0, x0 = y0.long(), x0.long(); y1, x1 = (y0 + 1).clamp(max=GH - 1), (x0 + 1).clamp(max=GW - 1)
            base = vs + (nc - 1) * P
            rows4 = torch.stack([base + y0 * GW + x0, base + y0 * GW + x1, base + y1 * GW + x0, base + y1 * GW + x1], 1)
            w4 = torch.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx], 1)
            if multi: rows4, w4 = rows4.view(-1, 4 * Ns), (w4.view(-1, Ns, 4) * kw[..., None]).view(-1, 4 * Ns)
            w4 = w4 * gate[:, None]
            rq = vs + nc * P + torch.arange(K * P, device=h.device)
            self.inj = (rq, rows4, w4.float(), gate.float()) + ((keep.float(),) if keep is not None else ())
            with torch.no_grad(): self.net.gate.fill_(float(gate.mean()))

    def _set_warp(self):
        """rope_warp 'gt': Lagrangian rotary coordinates of the future rows from the label motion (no gradient)"""
        self.warp = None; self._rot_key = None; self._nfwd = 0; self._wgate = True
        if self.rope_warp != 'gt' or self.lab is None or self.lay is None or not self.armed: return
        L = self.lay; P, nc, vs, GH, GW = L['P'], L['nc'], L['vs'], L['GH'], L['GW']; K = L['Fn'] - nc; grid = L['grid']
        with torch.no_grad():
            Dtr = (self.lab['v'] * self.lab['valid'][..., None]).float().to(grid.device); srcs = []
            for k in range(K):
                x = grid
                for j in range(k, -1, -1): x = x - _bilinear(Dtr[j], x, GH, GW)
                srcs.append(x)
            d = (torch.stack(srcs) - grid[None]).reshape(K * P, 2)                        # source - own position, tokens (y, x)
            rows = vs + nc * P + torch.arange(K * P, device=grid.device)
            pos = L['pos'][rows].float().clone(); sy, sx = L['rstep']
            pos[:, 1] += d[:, 0] * sy; pos[:, 2] += d[:, 1] * sx
        self.warp = (rows, pos); self._warp_S = int(L['pos'].shape[0])

    def _warped_rot(self, rot):
        """rot = (cos, sin) (S, R) of the packed sequence -> the same with the future rows recomputed at their warped coordinates (cached per forward)"""
        cos, sin = rot
        if self._rot_key is not None and self._rot_key is cos: return self._rot_val
        rows, pos = self.warp; rows = rows.to(cos.device)
        c2, s2 = self.model.rope(pos.to(cos.device))
        c2, s2 = c2.to(cos.dtype), s2.to(sin.dtype)
        if self.rope_bands == 'low':   # warp only the low-frequency half of the h / w bands; t and high bands stay Eulerian
            F = int(self.model.rope.rope_freq_dim); m = torch.zeros(cos.shape[-1], dtype=torch.bool, device=cos.device)
            for off in (0, 3 * F):
                m[off + F + F // 2: off + 2 * F] = True; m[off + 2 * F + F // 2: off + 3 * F] = True
            c2 = torch.where(m, c2, cos[rows]); s2 = torch.where(m, s2, sin[rows])
        cos2, sin2 = cos.clone(), sin.clone(); cos2[rows] = c2; sin2[rows] = s2
        self._rot_key = cos; self._rot_val = (cos2, sin2)
        return self._rot_val

    def _diag(self, Dst, extra=None):
        """eval only (env RTC_TIA_DIAG_OUT): this denoising step's predicted displacement vs the sample's GT labels -> one JSON line;
        extra {name: (K, P) or None}: mean on GT-moving tokens (<name>_mov) and on the others (<name>_sta), e.g. the confidence gate"""
        with torch.no_grad():
            Dp, Dl, V = Dst.float(), self.lab['v'].float(), self.lab['valid'].float()       # (K, P, 2) (y, x), (K, P)
            K = Dp.shape[0]; has = (V.sum(1) > 0).float(); npn, nln = Dp.norm(dim=-1), Dl.norm(dim=-1); ks = torch.arange(K, device=Dp.device)
            def st(sel):
                w = V * sel[:, None]; n = float(w.sum())
                if n == 0: return None
                cm = w * (nln > 0.1).float(); cs = ((Dp * Dl).sum(-1) / (npn * nln + 1e-6) * cm).sum() / cm.sum().clamp(min=1)
                return dict(n=int(n), epe=round(float(((Dp - Dl).norm(dim=-1) * w).sum() / n), 4),
                            ratio=round(float((npn * w).sum() / (nln * w).sum().clamp(min=1e-6)), 4), cos=round(float(cs), 4))
            sw = (1 - V) * has[:, None]
            rec = dict(stem=self.infer_stem, i=self.diag_i, all=st(torch.ones(K, device=Dp.device)), k5=st((ks < 5).float()),
                       static_mag=round(float((npn * sw).sum() / sw.sum().clamp(min=1)), 4))
            for nm, x in (extra or {}).items():
                if x is None: continue
                x = x.float(); rec[nm + '_mov'] = round(float((x * V).sum() / V.sum().clamp(min=1)), 4)
                rec[nm + '_sta'] = round(float((x * (1 - V)).sum() / (1 - V).sum().clamp(min=1)), 4)
        self.diag_i += 1
        with open(self.diag_out, 'a') as f: f.write(json.dumps(rec) + '\n')

    def _res_apply(self, k, h, st):
        if self.inj_off: return h   # stage 2: dynamics only, the video model is untouched
        if self.inj_ckpt and torch.is_grad_enabled():
            import torch.utils.checkpoint as _ck
            return _ck.checkpoint(self._res_apply_core, k, h, st, use_reentrant=False)
        return self._res_apply_core(k, h, st)

    def _res_apply_core(self, k, h, st):
        """h (B, S, D) + the gated transport residual of block k on the future rows (out of place: differentiable)"""
        with torch.autocast(device_type=h.device.type, enabled=False):
            rq, rows4, w4, gate = st[:4]; keep = st[4] if len(st) > 4 else None
            e = self.net.tr[k]((h[:, rows4].float() * w4[None, :, :, None]).sum(2))       # (B, K P, D)
            if self.inj_mode == 'scaled':
                s = h[:, rq].float().pow(2).mean(-1, keepdim=True).sqrt().detach()         # target hidden RMS per token
                e = (self.g_mult * self.net.g_raw[k]) * s * gate[None, :, None] * e / (e.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
            if keep is not None: e = e * keep[None, :, None]   # innovation: after the adapter (its LayerNorm cancels earlier scaling)
        return h.index_add(1, rq, e.to(h.dtype))

    # ---------------------------------------------------------------------------------------------------------------------------------
    def finish(self):
        r = self._finish()
        if self.rope_warp != 'off': self.stats['rope'] = [self._wcalls, self._wskip]   # warped / skipped block calls (cumulative)
        return r

    def _finish(self):
        z0 = sum(p.sum() for p in self.net.parameters()) * 0.0     # keeps every parameter in the graph (DDP)
        out, lab = self.out, self.lab
        if self.armed: self.ncalls += 1
        self.armed = False; self.inj = None; self.out = None; self.lab = None
        if self.inj_mode == 'scaled' and (out is None or lab is None):   # static (no motion outputs): still log the injected fraction
            self.stats = dict(inj_g=[round(self.g_mult * float(x), 4) for x in self.net.g_raw.detach()], gate=round(float(self.net.gate), 3))
        if out is None or lab is None: return z0
        with torch.autocast(device_type=out['D'].device.type, enabled=False):
            D, vl, val, mv = out['D'].float(), lab['v'], lab['valid'], lab['m']
            w = val * (1.0 + (self.w_move - 1.0) * mv)
            if 'conf' in lab: w = lab['conf'] * (self.static_w + (self.w_move - self.static_w) * mv)   # v2: confidence, static tokens too
            sep = None
            if self.sep_norm:   # reliable moving -> the GT displacement, reliable static -> 0, conf 0 ignored; each region normalised on its own (the background cannot outvote the objects)
                wm, ws = lab['conf'] * mv, lab['conf'] * (1.0 - mv)
                em = F.smooth_l1_loss(D, vl, reduction='none', beta=0.25).sum(-1); es = F.smooth_l1_loss(D, torch.zeros_like(D), reduction='none', beta=0.25).sum(-1)
                lvm, lvs = (em * wm).sum() / wm.sum().clamp(min=1.0), (es * ws).sum() / ws.sum().clamp(min=1.0)
                l_v = self.lam_mov * lvm + self.lam_sta * lvs; sep = (float(lvm.detach()), float(lvs.detach()))
            else: l_v = (F.smooth_l1_loss(D, vl, reduction='none', beta=0.25).sum(-1) * w).sum() / w.sum().clamp(min=1.0)
            terms = dict(l_v=l_v)
            if D.shape[0] > 1:
                if self.dv_norm:   # velocity change, not displacement change: uneven latent steps (1 vs 4 frames) are not events
                    dtk = self.lay['dtn'][:D.shape[0]].view(-1, 1, 1).to(D.dtype); Vp, Vl = D / dtk, vl / dtk
                    dD, dl = Vp[1:] - Vp[:-1], Vl[1:] - Vl[:-1]
                else: dD, dl = D[1:] - D[:-1], vl[1:] - vl[:-1]
                ev = (dl.norm(dim=-1) > self.dv_thr).float()
                if 'c' in lab: ev = torch.maximum(ev, torch.maximum(lab['c'][1:], lab['c'][:-1]))
                wd = val[1:] * val[:-1] * (1.0 + (self.w_dv - 1.0) * ev)
                terms['l_dv'] = ((dD - dl).abs().sum(-1) * wd).sum() / wd.sum().clamp(min=1.0)
            bce = F.binary_cross_entropy_with_logits(out['M'].float(), mv, reduction='none')
            terms['l_m'] = (0.5 * ((bce * wm).sum() / wm.sum().clamp(min=1.0) + (bce * ws).sum() / ws.sum().clamp(min=1.0)) if self.sep_norm
                            else (bce * val).sum() / val.sum().clamp(min=1.0))   # sep_norm: m = 1 on reliable moving, 0 on reliable static, the two halves balanced
            if 'c' in lab:
                pw = torch.tensor(self.pos_w, device=D.device)
                terms['l_c'] = (F.binary_cross_entropy_with_logits(out['C'].float(), lab['c'], pos_weight=pw, reduction='none') * val).sum() / val.sum().clamp(min=1.0)
            if 'v0' in lab: terms['l_v0'] = F.smooth_l1_loss(out['v0'].float(), lab['v0'], beta=0.25)
            if 'vh2' in lab:   # multi-horizon: points advected forward through the predicted fields vs the 2- / 4-step labels
                grid, GH, GW = self.lay['grid'], self.lay['GH'], self.lay['GW']
                for n, wn in zip((2, 4), self.mh):
                    if wn <= 0 or D.shape[0] < n: continue
                    cum = []
                    for k in range(D.shape[0] - n + 1):
                        x = grid
                        for j in range(k, k + n): x = x + _bilinear(D[j], x, GH, GW)
                        cum.append(x - grid)
                    cum = torch.stack(cum); kn = cum.shape[0]
                    wc = lab['ch%d' % n][:kn] * (self.static_w + (self.w_move - self.static_w) * mv[:kn])
                    terms['l_h%d' % n] = (F.smooth_l1_loss(cum, lab['vh%d' % n][:kn], reduction='none', beta=0.25).sum(-1) * wc).sum() / wc.sum().clamp(min=1.0)
            if 'ksrc' in out and 'kq' in lab:   # kernel: weighted Chamfer between the K sources and the back-tracked points
                s, kw, q, qc = out['ksrc'].float(), out['kw'].float(), lab['kq'], lab['kqc']
                dd = (s[:, :, :, None, :] - q[:, :, None, :, :]).norm(dim=-1)                  # (K, P, Kk, 16) token units
                rho = torch.where(dd < 1.0, 0.5 * dd * dd, dd - 0.5) + 1e4 * (1.0 - qc[:, :, None, :])   # Huber; unreliable points never match
                cov = (rho.min(2).values.clamp(max=1e3) * qc).sum(-1) / qc.sum(-1).clamp(min=1.0)
                prec = (kw * rho.min(3).values.clamp(max=1e3)).sum(-1)
                tw = (qc.mean(-1) >= 0.25).float() * lab['kok'][:, None] * (self.static_w + (self.w_move - self.static_w) * mv)
                terms['l_k'] = ((cov + prec) * tw).sum() / tw.sum().clamp(min=1.0)
                if 'kinn' in out and 'innov' in lab:
                    ti, wi = lab['innov'], lab['kok'][:, None].expand_as(lab['innov'])
                    terms['l_i'] = (F.binary_cross_entropy(out['kinn'].float().clamp(1e-4, 1 - 1e-4), ti, reduction='none') * wi).sum() / wi.sum().clamp(min=1.0)
            if 'cgl' in out:   # confidence gate: target from the cumulative back-tracking error of the driving motion vs the labels
                err = (out['offM'] - out['offG']).norm(dim=-1); tol = self.g_sig + self.g_rel * out['offG'].norm(dim=-1)
                tgt = torch.exp(-(err / tol) ** 2); wg = val + self.g_static * (1.0 - mv) * (1.0 - val)
                terms['l_g'] = (F.binary_cross_entropy_with_logits(out['cgl'].float(), tgt, reduction='none') * wg).sum() / wg.sum().clamp(min=1.0)
            lam = dict(l_v=self.lam_v, l_dv=self.lam_dv, l_c=self.lam_c, l_m=self.lam_m, l_v0=self.lam_v0, l_k=self.lam_k, l_i=self.lam_i,
                       l_h2=self.mh[0], l_h4=self.mh[1] if len(self.mh) > 1 else 0.0, l_g=self.lam_g)
            loss = z0 + sum(lam[k] * v for k, v in terms.items())
            mvs = mv.sum().clamp(min=1.0)
            self.stats = {k: round(float(v.detach()), 4) for k, v in terms.items()} | dict(
                d_pred=round(float((D.detach().norm(dim=-1) * mv).sum() / mvs), 3), d_lab=round(float((vl.norm(dim=-1) * mv).sum() / mvs), 3),
                gate=round(float(self.net.gate), 3), res_w=round(float(self.net.tr[-1][3].weight.detach().abs().mean()), 6), n_move=int(mv.sum()))
            if self.inj_mode == 'scaled': self.stats['inj_g'] = [round(self.g_mult * float(x), 4) for x in self.net.g_raw.detach()]
            if 'kw' in out:   # kernel: how concentrated the weights are, how far the extra sources sit, the innovation share
                self.stats['k_wmax'] = round(float(out['kw'].detach().max(-1).values.mean()), 3)
                self.stats['k_spread'] = round(float((out['ksrc'].detach() - out['ksrc'].detach()[:, :, :1]).norm(dim=-1).mean()), 3)
                if 'kinn' in out: self.stats['k_inn'] = round(float(out['kinn'].detach().mean()), 3)
            if 'cgl' in out:   # mean confidence / target on moving tokens; branch 0 gt, 1 deg, 2 pred
                cm = torch.sigmoid(out['cgl'].detach().float())
                self.stats.update(cg_mov=round(float((cm * mv).sum() / mvs), 3), cg_tgt=round(float((tgt.detach() * mv).sum() / mvs), 3),
                                  cg_sta=round(float((cm * (1 - mv)).sum() / (1 - mv).sum().clamp(min=1.0)), 3), br={'gt': 0, 'deg': 1, 'pred': 2}[self.branch])
            if sep is not None: self.stats.update(l_vmov=round(sep[0], 4), l_vsta=round(sep[1], 4))
            if self.mask_gate:   # mask head: P(moving) on moving tokens vs labelled static tokens (the gate of the displacement)
                mk = torch.sigmoid(out['M'].detach().float()); sv = val * (1 - mv)
                self.stats.update(mk_mov=round(float((mk * mv).sum() / mvs), 3), mk_sta=round(float((mk * sv).sum() / sv.sum().clamp(min=1.0)), 3))
            if 'fbeta' in out:   # future reading: blend toward the observed displacement on moving / static tokens
                fb = out['fbeta'].detach().float()
                self.stats.update(fb_mov=round(float((fb * mv).sum() / mvs), 3), fb_sta=round(float((fb * (1 - mv)).sum() / (1 - mv).sum().clamp(min=1.0)), 3))
        return loss

    def load(self, sd):
        r = self.net.load_state_dict({k: v for k, v in sd.items() if k != '_cfg'}, strict=True)
        return self

    def state(self): return {k: v.detach().cpu() for k, v in self.net.state_dict().items()} | dict(_cfg=self.c)
