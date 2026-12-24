#!/usr/bin/env python3
"""mix21_pa/pa_plan.py -- session 9 (2026-12-21): the SHARED plan space of the mix21 plan arms (pa0 / paback, session 9; joint, session 10)
and the pa plan modules. v3 (INTERFACE_ADD2): the plan is PHI of pa_energy.py, a fixed local temporal-change representation of the REAL
training RGB, chosen by check C3 (job 1742535, rules fixed before the result: the RAFT reader failed R1, PHI passed E1-E3 in both domains).
History: v1 latent reader failed C1 (job 1742467 -> 1741467, pa_plan_v1.py, a62922c3...); v2 pixel flow reader failed C2 on NV (pa_read v).

Plan p: (27, 252, CP = 6) float32 = future latent k (video latent NC + k; frames b = tf(NC + k), a = b - 4) x token of the 12 x 21 grid
(= video token i, 32 x 32 px) x CHANNELS (dY, dCb, dCr, lkx, lky, eT) / PHI_SCALES:
  dY, dCb, dCr  token mean of the SIGNED change b - a of luma / chroma at 1/4 resolution            (brightness / colour change)
  lkx, lky      symmetric coarse-to-fine Lucas-Kanade on LCN images, token units per 4 frames         (direction of the change)
  eT            token mean of (Y_b - Y_a)^2 at 1/4 resolution                                        (change energy)
Real training plan (loss side only): plan_target(x) -> (p*, w*) from the target cache runs/mix21/pa/targets/<id>.npz, which stores the RAW
PHI of the real clip frames (target_raw_from_frames), the clip sha256 (checked against the ledger, or a registered snapshot for no-update
checks) and the sha256 of pa_energy.py and pa_read.py (a stale entry is refused). w* = pa_energy.omega: the real target's change energy,
normalised to mean 1 and capped (no static-background shortcut; never computed from a prediction).
Distance: plan_distance(a, b, w) = sum_k,i w sum_c (a_c - b_c)^2 / (CP sum_k,i w) (plan units; = pa_energy.energy_distance on raw PHI).
Conditioning (prefix only): plan_inputs(prefix_rows, prm) -> dict(ctx (252, 480), txt (5120,)).
Modules: PlanNet (plan head: velocity of the plan, the video's convention u = p0 - eps), plan_sample (rollout on the H3 shift-12 grid),
PlanWrite (zero-initialised in-place add of the plan to the future video rows at the INPUT of chosen blocks, forward pre-hooks, AddExact).
Noise: plan_eps(dev, seed) -> (27, 252, CP) N(0, 1) from its own torch.Generator(dev).manual_seed(seed).
Modes: selftest (CPU, synthetic; last line PA_PLAN_SELFTEST_OK <n> checks)."""
import os, sys, json, math, hashlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import pa_read as PR
import pa_energy as EN

VERSION = 'pa_plan_v3'
SELF = 'srcfield/handoff/mix21_pa/pa_plan.py'
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
NC, NL, P, GH, GW = 5, 32, 252, 12, 21
NFU = NL - NC
CHANNELS = EN.CHANNELS                    # ('dY', 'dCb', 'dCr', 'lkx', 'lky', 'eT')
CP = len(CHANNELS)
VSHIFT = 12.0
CTX_T = 0.999
# Plan scales: RMS of the real PHI over the pilot_v1 training clips, measured by check C3 (job 1742535, c3.json phi_scales), 4 significant digits.
PHI_SCALES = (0.02518, 0.004364, 0.005943, 0.2379, 0.1747, 0.01320)
PINNED = True
TARGET_DIR = DW + '/runs/mix21/pa/targets'
LEDGER = DW + '/runs/mix21/ledger/LEDGER_v1.jsonl'
OFF = [0, 4, 8, 12, 16]


def tf(l): return 17 * (l // 5) + OFF[l % 5]                          # last frame of latent l (h3rig.tf)


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


READER_SHA = {k: _sha_file(os.path.join(HERE, k + '.py')) for k in ('pa_energy', 'pa_read')}


def sig_of_u(u, shift=VSHIFT): return shift * u / (1.0 + (shift - 1.0) * u)


def sigma_grid(steps):
    """= h3rig.sigma_grid: steps + 1 sigmas from 1 to 0 on the shift-12 grid (checked against h3rig in the GPU dry run)"""
    b = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32); s = torch.unique_consecutive(VSHIFT * b / (1 + (VSHIFT - 1) * b))
    assert len(s) == steps + 1 and float(s[0]) == 1.0 and float(s[-1]) == 0.0, s; return [float(x) for x in s]


def gen(dev, seed):
    g = torch.Generator(device=dev); g.manual_seed(int(seed)); return g


def plan_eps(dev, seed):
    """plan noise (27, 252, CP) ~ N(0, 1) from its OWN generator (never the video generator)"""
    return torch.randn(NFU, P, CP, device=dev, generator=gen(dev, seed))


# ------------------------------------------------------------------ plan definition v3 (PHI of pa_energy on the real training RGB)
def plan_from_phi(phi_raw, scales=None):
    """raw PHI (K, 252, 6) (pa_energy.phi / phi_pairs, or the cache) -> p (K, 252, CP) in plan units"""
    sc = torch.as_tensor(PHI_SCALES if scales is None else scales, dtype=phi_raw.dtype, device=phi_raw.device); return phi_raw / sc


@torch.no_grad()
def target_raw_from_frames(frames):
    """REAL training RGB (107, 3, 384, 672) float in [0, 1] -> raw dict(phi (27, 252, 6)) float32 CPU: exactly what the cache stores"""
    return dict(phi=EN.phi(frames).float().cpu())


def plan_target_from_frames(frames):
    """pure function for tests and the cache builder: (p* (27, 252, CP), w* (27, 252)) of real frames"""
    r = target_raw_from_frames(frames); return plan_from_phi(r['phi']), EN.omega(r['phi'])


_LEDGER = {}
_SNAPS = {}


def register_snapshot(path, sha256):
    """no-update checks on snapshot ids outside the ledger (e.g. pilot_v1): their clip sha256 come from that pinned snapshot file"""
    raw = open(path, 'rb').read()
    if hashlib.sha256(raw).hexdigest() != sha256: raise ValueError('snapshot sha256 differs')
    for r in json.loads(raw)['items']: _SNAPS[str(r['id'])] = str(r['clip_sha256'])


def ledger_clip_sha(i):
    if not _LEDGER:
        with open(LEDGER) as f:
            for l in f:
                if l.strip(): r = json.loads(l); _LEDGER[str(r['id'])] = str(r['clip_sha256'])
    return _LEDGER.get(str(i), _SNAPS.get(str(i)))


def target_path(i): return os.path.join(TARGET_DIR, '%s.npz' % i)


def save_target(i, raw, clip_sha256, path=None):
    """cache writer (the target-build job only): new file, never overwritten"""
    p = path or target_path(i); tmp = p + '.tmp.npz'
    if os.path.exists(p): raise FileExistsError(p)
    np.savez(tmp, id=np.array(str(i)), clip_sha256=np.array(str(clip_sha256)), pa_energy_sha256=np.array(READER_SHA['pa_energy']),
             pa_read_sha256=np.array(READER_SHA['pa_read']), plan_version=np.array(VERSION), phi=raw['phi'].numpy())
    os.replace(tmp, p); return p


def plan_target(x):
    """loss side: (p* (27, 252, CP), w* (27, 252)) float32 CPU of sample x (by x['id']) from the target cache; refuses a missing entry, a clip
    sha that differs from the ledger (or a registered snapshot), or an entry written by another pa_energy / pa_read (stale)"""
    i = str(x['id']); f = target_path(i)
    if not os.path.exists(f): raise FileNotFoundError('no plan target for %s (%s)' % (i, f))
    z = np.load(f, allow_pickle=False)
    if str(z['id']) != i: raise ValueError('target file %s holds id %s' % (f, z['id']))
    want = ledger_clip_sha(i)
    if want is None or str(z['clip_sha256']) != want: raise ValueError('target %s: clip sha differs from the ledger / snapshot (or id unknown)' % i)
    if str(z['pa_energy_sha256']) != READER_SHA['pa_energy'] or str(z['pa_read_sha256']) != READER_SHA['pa_read']: raise ValueError('target %s is stale (other pa_energy / pa_read)' % i)
    phi = torch.from_numpy(np.asarray(z['phi'], np.float32)); assert phi.shape == (NFU, P, CP), phi.shape
    return plan_from_phi(phi), EN.omega(phi)


def fake_target(i):
    """documented fake with the cache layout (tests of other sessions without the cache): deterministic in the id"""
    g = gen('cpu', u32('mix21/pa_v3', 'fake', str(i))); sc = torch.tensor(PHI_SCALES)
    phi = torch.randn(NFU, P, CP, generator=g) * sc; phi[..., 5] = phi[..., 5].abs()
    return plan_from_phi(phi), EN.omega(phi)


def plan_distance(a, b, w):
    """D(a, b; w) = sum_k,i w sum_c (a_c - b_c)^2 / (CP sum_k,i w), plan units; w = the real target's change-energy weight"""
    assert a.shape == b.shape == (NFU, P, CP) and w.shape == (NFU, P), (a.shape, b.shape, w.shape)
    w = w.detach(); return (w[..., None] * (a - b).square()).sum() / (CP * w.sum())


# ------------------------------------------------------------------ conditioning (prefix only)
def plan_inputs(prefix_rows, prm):
    """prefix_rows (1260, 96) = the 5 context latents; prm (N, 5120) prompt rows as set by the trainer / sampler -> cond dict.
    Nothing else is read: no frame, no DIS state, no H3 feature, no future row."""
    assert prefix_rows.shape == (NC * P, 96), prefix_rows.shape
    prm = prm[0] if prm.dim() == 3 else prm
    assert prm.dim() == 2 and prm.shape[-1] == 5120, prm.shape
    ctx = prefix_rows.float().view(NC, P, 96).permute(1, 0, 2).reshape(P, NC * 96)
    return dict(ctx=ctx, txt=prm.float().mean(0))


# ------------------------------------------------------------------ PlanNet (the plan head)
def _semb(s, dim=256):
    half = dim // 2; fr = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    a = float(s) * 1000.0 * fr; return torch.cat([torch.cos(a), torch.sin(a)])


class _Attn(nn.Module):
    def __init__(s, d, heads):
        super().__init__(); s.h = heads; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)

    def forward(s, x):                                       # x (B, n, d): attention within each of the B groups
        B, n, d = x.shape; q, k, v = s.qkv(x).view(B, n, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v); return s.o(y.transpose(1, 2).reshape(B, n, d))


class _Block(nn.Module):
    """adaLN-zero block: spatial attention (252 tokens of each k), temporal attention (27 k of each token), MLP"""
    def __init__(s, d, heads):
        super().__init__(); s.ln = nn.ModuleList([nn.LayerNorm(d, elementwise_affine=False) for _ in range(3)])
        s.sp, s.tm = _Attn(d, heads), _Attn(d, heads); s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        s.mod = nn.Linear(d, 9 * d)

    def forward(s, x, c):                                    # x (27, 252, d), c (d,)
        m = s.mod(c).chunk(9)
        def ln(i, z): return s.ln[i](z) * (1 + m[3 * i + 1]) + m[3 * i]
        x = x + m[2] * s.sp(ln(0, x))
        x = x + m[5] * s.tm(ln(1, x).transpose(0, 1)).transpose(0, 1)
        return x + m[8] * s.mlp(ln(2, x))


class PlanNet(nn.Module):
    """plan velocity u(p_s, s, cond) (27, 252, 3); u = p0 - eps convention; deterministic init from INIT_KEY"""
    INIT_KEY = ('mix21/pa_v1', 'init', 'plan')

    def __init__(s, d=384, heads=6, depth=6):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(u32(*s.INIT_KEY))
            s.inp = nn.Linear(CP, d); s.ctx = nn.Linear(NC * 96, d); s.txt = nn.Linear(5120, d)
            s.kemb = nn.Parameter(0.02 * torch.randn(NFU, 1, d)); s.remb = nn.Parameter(0.02 * torch.randn(1, GH, 1, d)); s.cemb = nn.Parameter(0.02 * torch.randn(1, 1, GW, d))
            s.semb = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
            s.blocks = nn.ModuleList([_Block(d, heads) for _ in range(depth)])
            s.lno = nn.LayerNorm(d, elementwise_affine=False); s.out = nn.Linear(d, CP)
            for b in s.blocks: nn.init.zeros_(b.mod.weight); nn.init.zeros_(b.mod.bias)
            nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
        s.d = d

    def forward(s, p_s, sig, cond):
        assert p_s.shape == (NFU, P, CP), p_s.shape
        dev = p_s.device; c = s.semb(_semb(sig).to(dev)) + s.txt(cond['txt'].to(dev))
        pos = (s.remb + s.cemb).reshape(1, P, s.d)
        x = s.inp(p_s) + s.ctx(cond['ctx'].to(dev))[None] + s.kemb + pos
        for b in s.blocks: x = b(x, c)
        return s.out(s.lno(x))


def plan_sample(net, cond, eps, steps=30, grad=False, ckpt=True):
    """plan rollout on the shift-12 grid from eps (27, 252, 3): p <- p + (s - s') u. grad=False: no graph (the video condition, inference);
    grad=True: the graph is kept, each plan step under a non-reentrant checkpoint (memory of one step at a time)"""
    sig = sigma_grid(steps); p = eps
    with torch.set_grad_enabled(grad):
        for i in range(steps):
            s, s2 = sig[i], sig[i + 1]
            if grad and ckpt: u = checkpoint(net, p, s, cond, use_reentrant=False)
            else: u = net(p, s, cond)
            p = p + (s - s2) * u
    return p


def plan_fm_loss(net, p_star, w_star, cond, s, eps):
    """plan flow matching: p_s = (1 - s) p* + s eps, target u = p* - eps, loss D(u_pred, u; w*)"""
    p_s = (1.0 - s) * p_star + s * eps; u = net(p_s, s, cond)
    return plan_distance(u, p_star - eps, w_star)


# ------------------------------------------------------------------ PlanWrite (plan -> video, zero-init, forward pre-hooks)
class AddExact(torch.autograd.Function):
    """forward: where(d != 0, h + d, h) (bitwise h where d == 0, also for -0.0); backward: the gradient of a plain add (g, g).
    torch.where alone would send NO gradient to d where d == 0, so a zero-initialised write could never open (session 10, 2026-12-20)."""
    @staticmethod
    def forward(ctx, h, d): return torch.where(d != 0, h + d, h)

    @staticmethod
    def backward(ctx, g): return g, g


class PlanWrite(nn.Module):
    """per injection block b (1-based; the INPUT of transformer_blocks[b - 1]): delta_b = Linear_b(features(p)) (zero-init) added ONLY to
    the future video rows [vs + NC*P, vs + NL*P) of that input, out of place, as AddExact (forward where(delta != 0, h + delta, h):
    bitwise identity at delta == 0; backward of a plain add, so the zero-initialised layers do get a gradient). The plan of the current forward is set with set_plan(p) (graph kept if p has one) and cleared with clear()."""
    INIT_KEY = ('mix21/pa_v1', 'init', 'write')

    def __init__(s, HD, blocks=(8, 16, 24, 32), c1=128, c2=256):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(u32(*s.INIT_KEY))
            s.c1 = nn.Conv2d(CP, c1, 3, padding=1); s.c2 = nn.Conv2d(c1, c2, 3, padding=1)
            s.outs = nn.ModuleList([nn.Linear(c2, HD) for _ in blocks])
            for o in s.outs: nn.init.zeros_(o.weight); nn.init.zeros_(o.bias)
        s.blocks = tuple(int(b) for b in blocks); s.HD = HD; s._delta = None; s._vs = None; s._handles = []; s.calls = 0

    def features(s, p):
        x = p.reshape(NFU, GH, GW, CP).permute(0, 3, 1, 2)
        x = F.silu(s.c2(F.silu(s.c1(x))))
        return x.permute(0, 2, 3, 1).reshape(NFU * P, -1)

    def set_plan(s, p):
        f = s.features(p); s._delta = {b: o(f) for b, o in zip(s.blocks, s.outs)}

    def clear(s): s._delta = None

    def install(s, blocks_list, vs_fn):
        """blocks_list = transformer.transformer_blocks; vs_fn() -> the video row offset of the CURRENT layout at call time"""
        assert not s._handles, 'already installed'; s._vs = vs_fn
        for b in s.blocks: s._handles.append(blocks_list[b - 1].register_forward_pre_hook(s._hook(b)))

    def uninstall(s):
        for h in s._handles: h.remove()
        s._handles = []

    def _hook(s, b):
        def pre(mod, args):
            if s._delta is None: return None
            h = args[0]; vs = int(s._vs()); a, e = vs + NC * P, vs + NL * P
            assert h.dim() == 3 and h.shape[0] == 1 and h.shape[1] >= e, (h.shape, vs)
            d = s._delta[b].to(h.dtype)[None]; seg = h[:, a:e]
            new = AddExact.apply(seg, d.expand_as(seg)); s.calls += 1
            return (torch.cat([h[:, :a], new, h[:, e:]], 1),) + tuple(args[1:])
        return pre


def selftest():
    import tempfile
    n = [0]; fails = []
    def case(name, ok, info=''):
        n[0] += 1; print('%-4s %-62s %s' % ('ok' if ok else 'FAIL', name, info), flush=True)
        if not ok: fails.append(name)
    assert __debug__ and sys.flags.optimize == 0 and not os.environ.get('PYTHONOPTIMIZE'), 'assertions must be live'
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))); case('threads read back', torch.get_num_threads() == int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
    dev = torch.device('cpu')
    g = sigma_grid(30); case('sigma grid: 31 values 1 -> 0, decreasing', len(g) == 31 and g[0] == 1.0 and g[-1] == 0.0 and all(a > b for a, b in zip(g, g[1:])))
    case('plan_eps: (27, 252, CP) from its own generator, deterministic', plan_eps(dev, 5).shape == (NFU, P, CP) and torch.equal(plan_eps(dev, 5), plan_eps(dev, 5)) and not torch.equal(plan_eps(dev, 5), plan_eps(dev, 6)))
    # --- plan from PHI: channel order and scales
    raw0 = torch.randn(NFU, P, CP, generator=gen(dev, 1))
    case('plan_from_phi: CHANNELS of pa_energy, divided by PHI_SCALES', CHANNELS == ('dY', 'dCb', 'dCr', 'lkx', 'lky', 'eT') and torch.allclose(plan_from_phi(raw0) * torch.tensor(PHI_SCALES), raw0, atol=1e-6))
    # --- the target of a moving clip (multi-scale texture, +3, -2 px / frame): direction channels match, energy > 0, no graph
    M = 600; gg = gen(dev, 7); hh, ww = PR.H + 2 * M, PR.W + 2 * M; t = torch.zeros(1, 3, hh, ww)
    for c_ in (2, 8, 32, 128): t = t + F.interpolate(torch.randn(1, 3, hh // c_ + 2, ww // c_ + 2, generator=gg), size=(hh, ww), mode='bilinear', align_corners=False)
    tex = (0.5 + 0.0625 * t).clamp(0, 1); fr = torch.zeros(PR.NF, 3, PR.H, PR.W)
    for k_ in range(PR.NF): fr[k_] = tex[0, :, M + 2 * k_:M + 2 * k_ + PR.H, M - 3 * k_:M - 3 * k_ + PR.W]
    pt, wt = plan_target_from_frames(fr)
    inner = torch.zeros(GH, GW, dtype=torch.bool); inner[2:-2, 2:-2] = True; inner = inner.reshape(-1)
    want = torch.tensor([3.0, -2.0]) * 4 / 32.0; sc = torch.tensor(PHI_SCALES)
    case('plan_target_from_frames: shapes, no graph, finite', pt.shape == (NFU, P, CP) and wt.shape == (NFU, P) and not pt.requires_grad and bool(torch.isfinite(pt).all()))
    el = float((pt[:, inner, 3:5] * sc[3:5] - want).abs().mean()); emin = float((pt[:, inner, 5] * sc[5]).min())
    case('plan_target_from_frames: lk follows the translation, energy > 0 (inner tokens)', el < 0.05 and emin > 0, 'mean |lk err| %.4f min eT %.2e w mean %.3f' % (el, emin, float(wt.mean())))
    # --- the cache: round trip, refusals (temporary folder; the real cache is never touched here)
    global TARGET_DIR
    old_dir = TARGET_DIR; tmpd = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None); TARGET_DIR = tmpd
    try:
        raw = target_raw_from_frames(fr); _LEDGER.clear(); _LEDGER.update({'m21_test_a': 'a' * 64, 'm21_test_b': 'b' * 64})
        save_target('m21_test_a', raw, 'a' * 64); p2, w2 = plan_target(dict(id='m21_test_a'))
        case('cache round trip == plan_target_from_frames', torch.equal(p2, pt) and torch.equal(w2, wt))
        try: save_target('m21_test_a', raw, 'a' * 64); ok = False
        except FileExistsError: ok = True
        case('cache: an existing entry is never overwritten', ok)
        bad = []
        for name, fn in (('missing', lambda: plan_target(dict(id='m21_test_c'))),
                         ('clip sha differs from the ledger', lambda: (save_target('m21_test_b', raw, 'c' * 64), plan_target(dict(id='m21_test_b')))),
                         ('stale reader', lambda: (_stale(raw), plan_target(dict(id='m21_test_d'))))):
            try: fn(); bad.append(name)
            except (FileNotFoundError, ValueError): pass
        case('cache: missing / ledger-mismatch / stale entries refused', not bad, 'not refused: %s' % bad)
    finally:
        TARGET_DIR = old_dir; _LEDGER.clear()
    fa, fw = fake_target('m21_x'); fb, _ = fake_target('m21_x'); fc, _ = fake_target('m21_y')
    case('fake_target: cache layout, deterministic in the id', fa.shape == (NFU, P, CP) and fw.shape == (NFU, P) and torch.equal(fa, fb) and not torch.equal(fa, fc))
    a = torch.randn(NFU, P, CP, generator=gen(dev, 4)); b = torch.randn(NFU, P, CP, generator=gen(dev, 5)); w = torch.rand(NFU, P, generator=gen(dev, 6))
    want_d = float((w[..., None] * (a - b) ** 2).sum() / (CP * w.sum()))
    pr0, ps0 = raw['phi'] * 0.7, raw['phi']
    eq = abs(float(plan_distance(plan_from_phi(pr0), plan_from_phi(ps0), EN.omega(ps0))) - float(EN.energy_distance(pr0, ps0, torch.tensor(PHI_SCALES)))) < 1e-6
    case('plan_distance = formula; D(a, a) = 0; = pa_energy.energy_distance on raw PHI', abs(float(plan_distance(a, b, w)) - want_d) < 1e-6 and float(plan_distance(a, a, w)) == 0.0 and eq)
    rows = torch.randn(NL * P, 96, generator=gen(dev, 1)); pre = rows[:NC * P]
    # --- conditioning: only prefix rows / prompt
    prm = torch.randn(17, 5120, generator=gen(dev, 7)).to(torch.bfloat16); c = plan_inputs(pre, prm)
    case('plan_inputs: ctx (252, 480) = the token\'s 5 context rows', c['ctx'].shape == (P, 480) and torch.equal(c['ctx'][37, 96:192], pre[1 * P + 37].float()) and c['txt'].shape == (5120,))
    try: plan_inputs(rows, prm); ok = False
    except AssertionError: ok = True
    case('plan_inputs refuses rows that are not exactly the 1260 prefix rows', ok)
    # --- PlanNet / rollout
    net = PlanNet(); net2 = PlanNet()
    case('PlanNet: deterministic init (two builds identical)', all(torch.equal(p1, p2) for p1, p2 in zip(net.parameters(), net2.parameters())))
    st0 = torch.get_rng_state(); PlanNet(); case('PlanNet init: global CPU RNG state unchanged', torch.equal(st0, torch.get_rng_state()))
    npar = sum(p.numel() for p in net.parameters()); case('PlanNet parameter count', 1e7 < npar < 4e7, '%d' % npar)
    eps = plan_eps(dev, 11); u0 = net(eps, 0.7, c); case('PlanNet at init: output exactly zero (adaLN-zero + zero out)', float(u0.abs().max()) == 0.0)
    # move the zero layers to non-degenerate seeded values for the remaining checks
    with torch.no_grad():
        gg = gen(dev, 12)
        for b in net.blocks: b.mod.weight.copy_(0.02 * torch.randn(b.mod.weight.shape, generator=gg))
        net.out.weight.copy_(0.05 * torch.randn(net.out.weight.shape, generator=gg))
    u1 = net(eps, 0.7, c); case('PlanNet (non-zero weights): finite, non-zero', bool(torch.isfinite(u1).all()) and float(u1.abs().max()) > 0)
    l = plan_fm_loss(net, pt, wt, c, 0.6, eps); gl = torch.autograd.grad(l, list(net.parameters()), allow_unused=True)
    case('plan FM loss: finite, gradient on PlanNet', bool(torch.isfinite(l)) and sum(float(x.abs().sum()) for x in gl if x is not None) > 0)
    p_ng = plan_sample(net, c, eps, steps=6, grad=False); case('plan_sample grad=False: no graph', not p_ng.requires_grad)
    p_g = plan_sample(net, c, eps, steps=6, grad=True, ckpt=True); p_g2 = plan_sample(net, c, eps, steps=6, grad=True, ckpt=False)
    case('plan_sample: checkpointed = plain = no-grad values', torch.allclose(p_g, p_g2, atol=1e-6) and torch.allclose(p_g.detach(), p_ng, atol=1e-6))
    gp = torch.randn(NFU, P, CP, generator=gen(dev, 13))
    g1 = torch.autograd.grad(p_g, list(net.parameters()), grad_outputs=gp, allow_unused=True); g2 = torch.autograd.grad(p_g2, list(net.parameters()), grad_outputs=gp, allow_unused=True)
    md = max(float((a - b).abs().max()) for a, b in zip(g1, g2) if a is not None)
    case('plan rollout VJP: checkpointed = plain', md < 1e-5, '%.2e' % md)
    # --- PlanWrite on a toy block stack
    HD = 64; toy = nn.ModuleList([nn.Linear(HD, HD) for _ in range(40)]); vs = 11; S = vs + NL * P + 9
    pw = PlanWrite(HD, blocks=(8, 16, 24, 32)); pw.install(toy, lambda: vs)
    def run(h):
        for blk in toy: h = blk(h)
        return h
    h0 = torch.randn(1, S, HD, generator=gen(dev, 14))
    pw.clear(); y_ref = run(h0.clone())
    pw.set_plan(pt); y0 = run(h0.clone()); case('PlanWrite zero-init: output bitwise equal to no plan', torch.equal(y0, y_ref))
    sz = torch.tensor([[-0.0, 0.0, -0.0, 1.5, -2.0]]); dz = torch.zeros_like(sz); ae = AddExact.apply(sz, dz); pl = sz + dz
    case('AddExact at d = 0 keeps -0.0 (a plain add would not)', torch.equal(torch.signbit(ae), torch.signbit(sz)) and not torch.equal(torch.signbit(pl), torch.signbit(sz)),
         'signbits kept %s, plain add %s' % (torch.signbit(ae).tolist(), torch.signbit(pl).tolist()))
    pw.set_plan(pt); hg = h0.clone().requires_grad_(True); yg = run(hg); gw = torch.autograd.grad(yg.square().sum(), [o.weight for o in pw.outs] + [pw.c1.weight])
    case('PlanWrite zero-init: the zero output layers get a non-zero gradient (AddExact)', all(float(x.abs().sum()) > 0 for x in gw[:-1]),
         ' '.join('%.2e' % float(x.abs().sum()) for x in gw[:-1]))
    case('PlanWrite zero-init: inner conv gets exactly zero gradient (gate of zero layers)', float(gw[-1].abs().sum()) == 0.0)
    a_ = torch.randn(2, 5, dtype=torch.float64, requires_grad=True); d_ = torch.zeros(2, 5, dtype=torch.float64, requires_grad=True)
    ga, gd_ = torch.autograd.grad(AddExact.apply(a_, d_).sum(), [a_, d_])
    case('AddExact backward = plain add (ones to both inputs)', torch.equal(ga, torch.ones_like(ga)) and torch.equal(gd_, torch.ones_like(gd_)))
    pw.uninstall(); y_un = run(h0.clone()); case('PlanWrite uninstalled: bitwise equal', torch.equal(y_un, y_ref)); pw.install(toy, lambda: vs)
    with torch.no_grad():
        for o in pw.outs: o.weight.copy_(0.05 * torch.randn(o.weight.shape, generator=gg))
    seen = {}
    hk = toy[7].register_forward_pre_hook(lambda mod, args: seen.__setitem__('in8', args[0].detach().clone()))   # registered AFTER PlanWrite's -> sees the written input
    pw.set_plan(pt); h_in = h0.clone(); y1 = run(h_in); hk.remove()
    d8 = seen['in8'] - run_upto(toy, h0.clone(), 7)
    case('PlanWrite: input not modified in place', torch.equal(h_in, h0))
    case('PlanWrite: writes only future video rows', float(d8[:, :vs + NC * P].abs().max()) == 0.0 and float(d8[:, vs + NL * P:].abs().max()) == 0.0 and float(d8[:, vs + NC * P:vs + NL * P].abs().max()) > 0)
    pv = pt.clone().requires_grad_(True); pw.set_plan(pv); y2 = run(h0.clone()); (gpv,) = torch.autograd.grad(y2.square().sum(), pv)
    case('PlanWrite: gradient reaches the plan', float(gpv.abs().sum()) > 0)
    pw.clear(); pw.uninstall()
    print('PA_PLAN_SELFTEST_%s %d checks%s' % ('OK' if not fails else 'FAIL', n[0], '' if not fails else ' failed: %s' % fails), flush=True)
    return 0 if not fails else 1




def _stale(raw):
    """test helper: an entry that claims another pa_read"""
    p = target_path('m21_test_d'); tmp = p + '.tmp.npz'; _LEDGER['m21_test_d'] = 'd' * 64
    np.savez(tmp, id=np.array('m21_test_d'), clip_sha256=np.array('d' * 64), pa_energy_sha256=np.array('0' * 64), pa_read_sha256=np.array(READER_SHA['pa_read']),
             plan_version=np.array(VERSION), phi=raw['phi'].numpy()); os.replace(tmp, p)


def run_upto(blocks, h, n):
    """the hidden state at the INPUT of blocks[n] with no hook effects (test helper): runs blocks[0..n-1] with hooks disabled"""
    with torch.no_grad():
        for blk in list(blocks)[:n]: h = F.linear(h, blk.weight, blk.bias)
    return h


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest': sys.exit(selftest())
    print(__doc__)
