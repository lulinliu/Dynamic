#!/usr/bin/env python3
"""selftest_clean_arms_cpu.py (clean_arms_v3) -- session 5: v3 = v2 (30 cases) with the MEASUREMENT of reach.1, reach.3 and rounds.1 changed (job
1541659 failed there; diagnostics 1541718 and 1541733; the lead's approval and conditions, srcfield/handoff/ERRATUM_clean_arms_diag2_reading.md)
+ 2 appended carry cases = 32 cases. Claims and expected sets unchanged, derived from the design rule (allowed / derived). Wording (the lead):
one round matches the derivation; four rounds show no change outside the derived set; effective transmission to the far rows is NOT
established (the no-memory float64 diagnostic reached 36 of 46 rows: a failure kept permanently). Why the measurement changed: one S -> S hop
scales a perturbation by ~1e-4 with the 1260 memory keys; the read-out casts the taps to float32 (pst_core.py:260), so float32 h differences
beyond one hop are suspected to be rounding-affected and float64 runs are not error-free either. v3 asserts gradient reachability and the
float64 last-block difference (one round), the composition of the measured one-round operator with the measured per-row carry (four rounds:
potential paths only), and float32 containment (one-hop rows held, nothing outside); the v2 float32 sets are printed as a record
(REACH_F32_RECORD / ROUNDS_F32_RECORD), not asserted. Appended: carry.1 checks every round boundary of the actual 4-round trajectory against
train_p.PS.rollout's rule; carry.2 cuts one round's history in the test only and shows the check names it. Production code and precision
unchanged. Every other case is v2's byte for byte.
(v2 header follows) selftest_clean_arms_cpu.py (clean_arms_v2) -- session 5: v2 = the 22 cases of clean_arms_v1 unchanged (every case function byte for byte) + 8 appended
(30 cases), for session 1's review and the lead's notes:
  tri      the three R states: R = None / the same rows with add = 0 / full content (non-degenerate U_R: all differ; the real zero U_R equals add = 0
           bit for bit and differs from None; a moved carrier changes the add = 0 output; detached content keeps the values, loses the gradient)
  gate     the production gate needs every designed LoRA_S B matrix; a cut block (lora.get(1) -> {}) fails it and is named
  fmonly   the gradient of only step_losses' L_fm reaches LoRA_S, the read-out and U_R (head only for E)
  path     a scalar of R.add only: expected vs measured zero / non-zero per group for V / N / E in modes B and A and for the old train_pm detach
           (no LoRA_S); round 0 gets no gradient, the last round keeps V's cross-k path
  startup  the real start with real AdamW updates: gate false before update 1, true after it; LoRA_S moves in update 2
  config2  unknown keys refused; step_losses / fm_grad_probe check the configuration at their entry
(v1 header follows) selftest_clean_arms_cpu.py -- session 5: CPU self-test of clean_arms_v1/arms_core.py on the tiny random H3 of selftest_cpu.py (the real diffusers
classes, hidden 64, 4 heads x 16, 3 blocks, the REAL packed layout and empty prompt), the real pst_core.mirror memory and geometry, the real
train_p.PS.rollout, pst_render.rrows and RenderH3.forward. No H3 weights, no clip data, no GPU. The expected row sets come from the design rules of
ADD1 written in this file, not from arms_core's mask code. 22 cases; no case() call sits in a loop or a try. Needs SLURM_CPUS_PER_TASK (compute nodes
only; exit 5 otherwise) and gates the torch thread count.
  mask      the rule for every (row, key) pair: N = k' in {0, k}; V = N or (1 <= k' < k, k - k' < 3); memory always visible; window edges; E uses V's mask
  swap      ArmSPath under the leak mask == SPathKV with the original pst_core.s_mask('bidir'), bit for bit; pst_core.s_mask restored after a call
            and after a failing call; the ret_kv path uses the arm mask too; the arm mask differs from the original markov mask in effect
  reach     one S row (body 0, k = 5) perturbed in round 0 with fixed-seed non-degenerate weights: N changes exactly the k = 5 rows of every body;
            V exactly k = 5..11 over 3 blocks (beyond one window), exactly 5..7 with one block; no k < 5; the leak control changes k < 5; at the
            real zero initialisation the h path still propagates (5..11)
  rounds    4 refinement rounds (h and ph carried per row): N still changes only k = 5 in h, o and ph (no bypass through h, ph or the initial
            value); V changes every k >= 5 and no k < 5
  sens      both arms react to an anchor (k = 0), to the same-k row of another body and to the memory
  rows      write mode A: V / N / E rows have the same geometry from the shared ph_ref and different content; the own ph does not move them; no
            gradient reaches ph_ref; mode B follows the own ph; carriers are B0; ph_ref / carrier / mode checks refuse bad inputs
  grad      FM through the real RenderH3 with non-degenerate U_R: every LoRA_S B matrix gets a non-zero finite gradient with the content attached and
            none with it detached (V, N, E); E's content is the 12 explicit numbers
  init      the real zero-initialised U_R (and head): step 0 has no FM path to LoRA_S (gate false, U_R gets a gradient); V opens after one SGD step on
            U_R; E after one step on U_R and one on the head (each step from the probe's own FM gradient)
  step      step_losses: one rollout; obj_loss gets exactly dp / vel / left / ddep of every row with the graph; finite object and FM losses; skv None
            in every render call; the FM formula; one backward reaches LoRA_S and U_R, not H3; obj_loss None or returning None -> no object term;
            the posterior mode is refused
  capacity  V / N / E from build_state are identical in every tensor; U_R in 256 vs 12 (difference (257 - 13) x HD reported); copy_static restores
            identity after a calibration of N
  config    p_post != 0, old weights, teacher, full-clip inputs, state K/V into the render, dh != 256, win < 2, unknown arm / write mode refused
  static    arms_core imports and module attributes are whitelisted, it opens no file and names no target / teacher / ownership function; detach /
            no_grad only where the design puts them (geometry, the gate's control, initialisation); each checker flags a planted positive
Prints H_CARMS_ASSERTIONS; exit 0 = 'H_CARMS_SELFTEST_OK 22 cases'. Measures neither the real FM loss nor GPU memory."""
import os, sys, ast, json, types, time, copy, resource, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import arms_core as CA
import selftest_cpu as ST
PC, PR, TP = CA.PC, CA.PR, CA.TP
from pst_core import NK, NC, NL, P, GH, GW
N = {}; FAILS = []; B, HD = 2, 64


def case(group, lab, ok, det=''):
    N[group] = N.get(group, 0) + 1; print('CASE %s.%d %s  %s%s' % (group, N[group], 'ok  ' if ok else 'FAIL', lab, '' if ok else ' :: ' + str(det)[:600]), flush=True)
    if not ok: FAILS.append('%s.%d: %s' % (group, N[group], lab))


def threads():
    n = os.environ.get('SLURM_CPUS_PER_TASK', '')
    if not n.isdigit() or int(n) < 1: print('H_CARMS_ENV no SLURM_CPUS_PER_TASK (%r): compute nodes only' % n, flush=True); sys.exit(5)
    torch.set_num_threads(int(n)); got = torch.get_num_threads(); print('THREADS SLURM_CPUS_PER_TASK=%s torch=%d' % (n, got), flush=True)
    if got != int(n): print('H_CARMS_ENV torch threads %d != %s' % (got, n), flush=True); sys.exit(5)


class Rec:
    """the real RenderH3 with every call's skv recorded"""
    def __init__(s, r): s.r = r; s.skv = []; s.last = None
    def __call__(s, *a): out = s.r(*a); s.skv.append(a[5]); s.last = (a, out); return out


def world():
    T, lay, prm, nar = ST.tiny(); g = torch.Generator().manual_seed(11)
    x0 = torch.randn(NL * P, 96, generator=g); eps = torch.randn(NL * P, 96, generator=g); na = torch.randn(nar, 32, generator=g)
    mm = PC.mirror(T, lay, x0[:NC * P], eps, na, prm, 's1', 3); geo = PC.geometry(lay, lay['vs'])
    q = torch.tensor([[5.3, 4.2], [12.6, 7.1]]); kin = torch.randn(B, PC.NKIN, generator=g)
    rig = types.SimpleNamespace(T=T, dev=torch.device('cpu'), lay=lay, vs=lay['vs'], vi=lay['video_indices'], ai=lay['audio_indices'], S=int(lay['position_ids'].shape[0]), prm=prm, HD=HD)
    sig, sa = 0.9, 0.95; sr = torch.full((NL * P, 1), sig); sr[:NC * P] = 1.0 - PC.CTX_T; video = (1.0 - sr) * x0 + sr * eps            # h3rig.Rig.noised
    return dict(T=T, mm=mm, geo=geo, q=q, kin=kin, base=CA.base_b0(mm, q), x0=x0, eps=eps, video=video, aud=sa * na, sig=sig, sa=sa, render=Rec(PR.RenderH3(rig)))


class Pert(CA.ArmSPath):
    """adds delta to ONE S row's input in the first s_pass call (round 0)"""
    pert = None; calls = 0

    def s_input(self, base, kin, hprev, perm):
        z = super().s_input(base, kin, hprev, perm)
        if self.pert is not None and self.calls == 0:
            b, k, d = self.pert; z = z.clone(); z[0, b * NK + k] = z[0, b * NK + k] + d.to(z.dtype)
        self.calls += 1; return z


def make_sp(W, arm, kind=None, read=(2, 3), nondeg=True):
    torch.manual_seed(0); sp = Pert(W['T'], arm, mask_kind=kind, read=read, r=4, alpha=4.0, dh=256, win=3, seed=0)
    if nondeg:
        g = torch.Generator().manual_seed(7)
        with torch.no_grad(): sp.tk.copy_(torch.randn(sp.tk.shape, generator=g) * 0.5); sp.head.weight.copy_(torch.randn(sp.head.weight.shape, generator=g) * 0.05)
    return sp


def run(sp, W, pert=None, rounds=1, mem=None):
    sp.pert, sp.calls = pert, 0
    with torch.no_grad(): return CA.rollout(sp, W['geo'], mem or W['mm'], W['base'], W['kin'], W['q'], rounds)


def changed(a, b, key='h'):
    d = (a[key] - b[key]).abs().reshape(B, NK, -1).amax(-1) > 0
    return sorted((int(i), int(k)) for i, k in zip(*torch.nonzero(d, as_tuple=True)))


def rows_k(lo, hi): return sorted((b, k) for b in range(B) for k in range(lo, min(hi, NK - 1) + 1))


def delta(seed): return torch.randn(HD, generator=torch.Generator().manual_seed(seed)) * 2.0


def probe(W, sp, inj, mode='B', ph_ref=None):
    return CA.fm_grad_probe(sp, inj, W['render'], W['geo'], W['mm'], W['base'], W['kin'], W['q'], torch.arange(B), 2, W['video'], W['aud'], W['sig'], W['sa'], W['x0'], W['eps'], mode, ph_ref)


def sgd(p, g, lr):
    with torch.no_grad(): p.sub_(lr * g)


def k_ge1(): return (torch.arange(NK) >= 1).float()[None, :, None]


def ph_of(W):
    """a shared reference geometry: row k = 0 exactly q, then a straight path per body (in the picture)"""
    return (W['q'][:, None] + torch.arange(NK).float()[None, :, None] / 9.0 * torch.tensor([[0.5, 0.2], [-0.4, 0.3]])[:, None]).contiguous()


def why(f):
    try: f(); return None
    except ValueError as e: return str(e)


# ---------------------------------------------------------------- groups
def g_mask():
    nm = 3; mN, mV, mL = CA.arm_mask(B, nm, 'base'), CA.arm_mask(B, nm, 'past'), CA.arm_mask(B, nm, 'leak')
    at = lambda m, b, k, b2, k2: bool(m[b * NK + k, nm + b2 * NK + k2])
    pairs = [(b, k, b2, k2) for b in range(B) for k in range(NK) for b2 in range(B) for k2 in range(NK)]
    okN = all(at(mN, *p) == (p[3] in (0, p[1])) for p in pairs); okV = all(at(mV, *p) == (p[3] in (0, p[1]) or (1 <= p[3] < p[1] and p[1] - p[3] < 3)) for p in pairs)
    case('mask', 'every (row, key) pair: N == (k\' in {0, k}), V == N or (1 <= k\' < k and k - k\' < 3), of every body; shape (B NK, nm + B NK); the memory columns are True for every row in N, V and leak',
         okN and okV and tuple(mN.shape) == (B * NK, nm + B * NK) and bool(mN[:, :nm].all()) and bool(mV[:, :nm].all()) and bool(mL[:, :nm].all()), (okN, okV, tuple(mN.shape)))
    case('mask', 'edges: V row k = 10 sees 9 and 8 (any body) but not 7 or 11; V row k = 1 sees only k\' in {0, 1}; anchors (k = 0) see only k\' = 0 in N and V; N row 10 does not see 9; leak sees all; E uses V\'s mask',
         at(mV, 0, 10, 1, 9) and at(mV, 0, 10, 0, 8) and not at(mV, 0, 10, 0, 7) and not at(mV, 0, 10, 1, 11) and [k2 for k2 in range(NK) if at(mV, 0, 1, 0, k2)] == [0, 1]
         and [k2 for k2 in range(NK) if at(mV, 1, 0, 0, k2)] == [0] and [k2 for k2 in range(NK) if at(mN, 1, 0, 0, k2)] == [0] and not at(mN, 0, 10, 0, 9) and bool(mL.all())
         and CA.MASK_OF == {'V': 'past', 'N': 'base', 'E': 'past'}, CA.MASK_OF)


def g_swap(W):
    orig = PC.s_mask; spL = make_sp(W, 'V', 'leak'); torch.manual_seed(0)
    ref = PR.SPathKV(W['T'], read=(2, 3), r=4, alpha=4.0, dh=256, win=3, causal='bidir', seed=0); ref.load_state_dict(spL.state_dict(), strict=True)
    a = run(spL, W); b = run(ref, W); err = None
    try: spL.s_pass(W['mm'], W['base'], torch.zeros(B, 3), torch.arange(B), None, W['q'][:, None].expand(B, NK, 2), W['geo'])
    except Exception as e: err = type(e).__name__
    case('swap', 'ArmSPath is an SPathKV; under the leak mask its rollout equals SPathKV with the ORIGINAL pst_core.s_mask(bidir) bit for bit (h, o); pst_core.s_mask is the original after a call and after a failing call (bad kin width)',
         isinstance(spL, PR.SPathKV) and torch.equal(a['h'], b['h']) and torch.equal(a['o'], b['o']) and PC.s_mask is orig and err is not None, (err, PC.s_mask is orig))
    spN = make_sp(W, 'N'); torch.manual_seed(0); mk = PR.SPathKV(W['T'], read=(2, 3), r=4, alpha=4.0, dh=256, win=3, causal='markov', seed=0); mk.load_state_dict(spN.state_dict(), strict=True)
    ph = W['q'][:, None].expand(B, NK, 2).contiguous(); args = (W['mm'], W['base'], W['kin'], torch.arange(B), None, ph, W['geo'])
    with torch.no_grad(): h1, o1 = spN.s_pass(*args); h2, o2, skv = spN.s_pass(*args, ret_kv=True); h3, o3 = mk.s_pass(*args)
    case('swap', 'the ret_kv path of SPathKV also runs under the arm mask (N: h, o equal to the plain path, 3 blocks of state K/V); the original markov mask gives different h, so the swap is in effect',
         torch.equal(h1, h2) and torch.equal(o1, o2) and len(skv) == 3 and not torch.equal(h1, h3) and PC.s_mask is orig, (len(skv), float((h1 - h3).abs().max())))


# ---------------------------------------------------------------- v3: structural reach measurement (diagnostic 1541718)
def allowed(kind, kq, kk):
    """the design rule of ADD1 written here (not the mask code): N sees k' in {0, k}; V also k - 2 <= k' < k with k' >= 1"""
    return kk in (0, kq) or (kind == 'past' and 1 <= kk < kq and kq - kk < 3)


def derived(kind, nblk, rounds, src=(0, 5)):
    """rows whose h can change when input row src changes: per block S <- S U {(b, k): some (b', k') in S with allowed(k, k')} (every body; the
    residual keeps S); h reads the taps after the last block (the set grows monotonically); a round's changed rows are the next round's sources"""
    S = {src}
    for _ in range(rounds):
        for _l in range(nblk): S = S | {(b, k) for b in range(B) for k in range(NK) if any(allowed(kind, k, k2) for _, k2 in S)}
    return sorted(S)


def jac(W, sp):
    """the exact structure of one round: J[r, s] = d(h[r] . w)/d(input row s) != 0 (float32 gradient, one backward per output row)"""
    leaf = {}; orig = sp.s_input
    def si(base, kin, hprev, perm):
        z = orig(base, kin, hprev, perm)
        if torch.is_grad_enabled(): z = z.detach().requires_grad_(True); leaf['z'] = z
        return z
    sp.s_input = si
    try:
        st = CA.rollout(sp, W['geo'], W['mm'], W['base'], W['kin'], W['q'], 1, grad_last=True); w = torch.randn(st['h'].shape[-1], generator=torch.Generator().manual_seed(41))
        J = torch.zeros(B * NK, B * NK, dtype=torch.bool); hh = st['h'].reshape(B * NK, -1)
        for r in range(B * NK):
            g, = torch.autograd.grad((hh[r] * w).sum(), leaf['z'], retain_graph=True); J[r] = g[0].abs().amax(-1) > 0
    finally: del sp.s_input
    return J


def reach_from(J, src, rounds=1):
    S = {src[0] * NK + src[1]}
    for _ in range(rounds): S = S | {r for r in range(B * NK) if any(bool(J[r, s]) for s in S)}
    return sorted((r // NK, r % NK) for r in S)


def carry_ok(W, sp):
    """the per-row carry between rounds: input row r depends only on hprev row r, and its rotary position only on ph row r (gradients)"""
    hp = torch.randn(B, NK, sp.dh, generator=torch.Generator().manual_seed(43)).requires_grad_(True); z = sp.s_input(W['base'], W['kin'], hp, torch.arange(B))
    ph = (W['q'][:, None].expand(B, NK, 2) + 0.1).clone().requires_grad_(True); pos = PC.s_positions(ph, W['geo']); ok = True
    for r in range(B * NK):
        g, = torch.autograd.grad(z[0, r].sum(), hp, retain_graph=True); gp, = torch.autograd.grad(pos[r, 1:].sum(), ph, retain_graph=True)
        own = lambda t: sorted((int(b), int(k)) for b, k in zip(*torch.nonzero(t.abs().reshape(B, NK, -1).amax(-1) > 0, as_tuple=True)))
        ok = ok and own(g) == [(r // NK, r % NK)] and own(gp) == [(r // NK, r % NK)]
    return ok


def f64_tap_diff(W, sp32, arm, read, d):
    """the difference set of the LAST block's output (before the float32 read-out cast) with the tiny H3 and the state pathway in float64 (LoRA rank
    0: B is 0 at the start, the same function); torch's default dtype is float64 meanwhile (s_input builds its zero hprev at the default dtype)"""
    torch.set_default_dtype(torch.float64)
    try:
        T64 = copy.deepcopy(W['T']).double(); torch.manual_seed(0); sp = Pert(T64, arm, read=read, r=0, alpha=4.0, dh=256, win=3, seed=0)
        miss, extra = sp.load_state_dict({k: v for k, v in sp32.state_dict().items() if not k.startswith('lora.')}, strict=False)
        if extra or any(not k.startswith('lora.') for k in miss): raise RuntimeError('f64 copy: %s %s' % (miss, extra))
        sp.double(); W64 = dict(W, mm=dict(W['mm'], kv=[(k_.double(), v_.double()) for k_, v_ in W['mm']['kv']], h0=W['mm']['h0'].double()), base=W['base'].double(), kin=W['kin'].double(), q=W['q'].double())
        out = []
        for pert in ((0, 5, d.double()), None):
            keep = {}; orig = sp.run_blocks
            def rb(*a, **k):
                t = orig(*a, **k); keep['t'] = t[-1]; return t
            sp.run_blocks = rb; sp.pert, sp.calls = pert, 0
            try:
                with torch.no_grad(): CA.rollout(sp, W64['geo'], W64['mm'], W64['base'], W64['kin'], W64['q'], 1)
            finally: del sp.run_blocks
            out.append(keep['t'])
    finally: torch.set_default_dtype(torch.float32)
    dd = (out[0] - out[1]).abs().reshape(B, NK, -1).amax(-1) > 0
    return sorted((int(b), int(k)) for b, k in zip(*torch.nonzero(dd, as_tuple=True)))


def g_reach(W):
    d = delta(3); sN, sV, sL, sV1 = make_sp(W, 'N'), make_sp(W, 'V'), make_sp(W, 'V', 'leak'), make_sp(W, 'V', read=(1,))
    cN = changed(run(sN, W, (0, 5, d)), run(sN, W)); cV = changed(run(sV, W, (0, 5, d)), run(sV, W)); dV, dN = derived('past', 3, 1), derived('base', 3, 1)
    gV, gN = reach_from(jac(W, make_sp(W, 'V')), (0, 5)), reach_from(jac(W, make_sp(W, 'N')), (0, 5)); tV, tN = f64_tap_diff(W, make_sp(W, 'V'), 'V', (2, 3), d), f64_tap_diff(W, make_sp(W, 'N'), 'N', (2, 3), d)
    print('REACH_F32_RECORD reach.1 (the v2 measurement, kept as a record, not asserted; job 1541659 failed on it): V float32 h difference %s | derived %s' % (cV, dV), flush=True)
    case('reach', 'one round, row (body 0, k = 5) perturbed: N reaches exactly the k = 5 rows of both bodies (no serial path along k); V reaches exactly k = 5..11 of both bodies (3 blocks x window 3, derived from the design rule), no k < 5. One round matches the derivation (v3, diag 1541718 / 1541733): gradient reachability and the float64 difference of the last block\'s output (before the float32 read-out cast) both equal the derived sets; float32 differences equal N\'s set and, for V, hold the one-hop rows and stay inside the set; the far rows of float32 are a record only',
         dV == rows_k(5, 11) and dN == rows_k(5, 5) and gV == dV and gN == dN and tV == dV and tN == dN and cN == dN and set(rows_k(5, 7)) <= set(cV) <= set(dV), dict(cN=cN, cV=cV, gV=gV, gN=gN, tV=tV, tN=tN))
    cV1 = changed(run(sV1, W, (0, 5, d)), run(sV1, W)); cL = changed(run(sL, W, (0, 5, d)), run(sL, W))
    case('reach', 'one block (read = (1,)): V changes exactly k = 5..7 (the window edge k - k\' < 3); the leak control (all S rows visible) changes rows with k < 5, so the probe can see a leak',
         cV1 == rows_k(5, 7) and any(x[1] < 5 for x in cL), (cV1, len(cL)))
    zN, zV = make_sp(W, 'N', nondeg=False), make_sp(W, 'V', nondeg=False)
    cz = changed(run(zV, W, (0, 5, d)), run(zV, W)); czN = changed(run(zN, W, (0, 5, d)), run(zN, W))
    gz, gzN = reach_from(jac(W, make_sp(W, 'V', nondeg=False)), (0, 5)), reach_from(jac(W, make_sp(W, 'N', nondeg=False)), (0, 5))
    tz, tzN = f64_tap_diff(W, make_sp(W, 'V', nondeg=False), 'V', (2, 3), d), f64_tap_diff(W, make_sp(W, 'N', nondeg=False), 'N', (2, 3), d)
    print('REACH_F32_RECORD reach.3 (the v2 measurement, record only): V float32 h difference %s | derived %s' % (cz, dV), flush=True)
    case('reach', 'the real initialisation (tk 0, head 0, LoRA B 0): the h path still propagates -- V exactly k = 5..11, N exactly k = 5 (derived), measured as in reach.1 (gradient reachability and the float64 last-block difference equal the derived sets; float32: N exact, V one-hop rows held and nothing outside); only the ph path needs a non-zero head',
         gz == dV and gzN == dN and tz == dV and tzN == dN and czN == dN and set(rows_k(5, 7)) <= set(cz) <= set(dV), dict(cz=cz, czN=czN, gz=gz, gzN=gzN, tz=tz, tzN=tzN))


def g_rounds(W):
    d = delta(3); sN, sV = make_sp(W, 'N'), make_sp(W, 'V'); aN, bN = run(sN, W, (0, 5, d), rounds=4), run(sN, W, rounds=4); aV, bV = run(sV, W, (0, 5, d), rounds=4), run(sV, W, rounds=4)
    moved = float((bN['ph'][:, 1:] - W['q'][:, None]).abs().max()); dV4, dN4 = derived('past', 3, 4), derived('base', 3, 4)
    JV, JN = jac(W, make_sp(W, 'V')), jac(W, make_sp(W, 'N')); cok = carry_ok(W, make_sp(W, 'V')); fV = changed(aV, bV, 'h')
    print('ROUNDS_F32_RECORD rounds.1 (the v2 measurement, record only; job 1541659 failed on it; the no-memory float64 diagnostic reached 36 of 46, a failure kept permanently): V float32 h difference %d rows %s | derived %d' % (len(fV), fV, len(dV4)), flush=True)
    case('rounds', '4 refinement rounds (h and ph carried per row, non-zero head so ph moves): N changes exactly the k = 5 rows in h, o and the decoded ph (float32 exact differences: no bypass through h, ph or the initial value); four rounds show no change outside the derived set (V\'s float32 differences stay inside it, k < 5 untouched); the measured one-round operator (gradient reachability from all 56 input rows) composed 4 times with the measured per-row carry covers the derived set (every k >= 5) for V and stays at k = 5 for N -- POTENTIAL paths only: effective transmission to the far rows is not established',
         moved > 0 and changed(aN, bN, 'h') == rows_k(5, 5) and changed(aN, bN, 'o') == rows_k(5, 5) and changed(aN, bN, 'ph') == rows_k(5, 5) and dV4 == rows_k(5, NK - 1) and dN4 == rows_k(5, 5)
         and reach_from(JV, (0, 5), 4) == dV4 and reach_from(JN, (0, 5), 4) == dN4 and cok and set(rows_k(5, 7)) <= set(fV) <= set(dV4),
         dict(moved=moved, N_ph=changed(aN, bN, 'ph'), fV=fV, JV4=reach_from(JV, (0, 5), 4), carry=cok))


def g_sens(W):
    d = delta(4); out = {}; mem2 = dict(W['mm'], kv=[(k_ + 0.5, v_) for k_, v_ in W['mm']['kv']])
    for arm in ('N', 'V'):
        sp = make_sp(W, arm); b0 = run(sp, W)
        out[arm] = (len(changed(run(sp, W, (0, 0, d)), b0)), (1, 5) in changed(run(sp, W, (0, 5, d)), b0), len(changed(run(sp, W, mem=mem2), b0)))
    case('sens', 'N and V react to an anchor (body 0, k = 0 perturbed: all %d rows change), to the same-k row of another body ((1, 5) changes when (0, 5) is perturbed) and to the memory (all rows change)' % (B * NK),
         out['N'] == (B * NK, True, B * NK) and out['V'] == (B * NK, True, B * NK), out)


def g_rows(W):
    q, geo = W['q'], W['geo']; sps = {a: make_sp(W, a) for a in ('V', 'N', 'E')}; st = {a: CA.rollout(sps[a], geo, W['mm'], W['base'], W['kin'], q, 2, grad_last=True) for a in sps}
    inj = {a: CA.Injector(a, HD, init='normal', std=0.05, seed=5) for a in ('V', 'N', 'E')}; ph_ref = ph_of(W).requires_grad_(True)
    RA = {a: CA.make_rows(inj[a], st[a], q, geo, 'A', ph_ref) for a in st}; RB = CA.make_rows(inj['V'], st['V'], q, geo, 'B')
    gm = lambda R: (R['src'].tolist(), R['pos'].tolist(), R['bi'].tolist(), R['ki'].tolist())
    st2 = dict(st['V'], ph=st['V']['ph'] + 0.7 * k_ge1()); RA2 = CA.make_rows(inj['V'], st2, q, geo, 'A', ph_ref); RB2 = CA.make_rows(inj['V'], st2, q, geo, 'B')
    (RA['V']['add'].sum() + RA['E']['add'].sum()).backward(); nzA = {a: sum(int(p.grad is not None and bool((p.grad != 0).any())) for p in sps[a].lora.B) for a in sps}
    ref = PR.rrows(PR.body_tokens(np.full(P, -1), q, torch.arange(B)), st['V']['ph'].detach(), q, geo)
    ctr = [(NC - 1) * P + int(q[b, 1]) * GW + int(q[b, 0]) for b in range(B)]; carrier = torch.tensor([int(q[b, 1]) * GW + int(q[b, 0]) for b in range(B)])
    RC = CA.make_rows(inj['N'], st['N'], q, geo, 'A', ph_ref.detach(), carrier=carrier)
    case('rows', 'mode A: V, N and E rows have identical geometry (src, pos, bi, ki) from the shared ph_ref and different content; moving the own ph leaves A unchanged and moves B; no gradient reaches ph_ref, while the content of the A rows carries one to every LoRA_S B matrix of V and E (N, outside that backward, none); B equals rrows on the own ph; every carrier is the B0 centre token (and the loader\'s carrier_b0 is accepted); E injects 12 numbers per row, V 256',
         len(RA['V']['src']) > 0 and gm(RA['V']) == gm(RA['N']) == gm(RA['E']) and not torch.equal(RA['V']['add'], RA['N']['add']) and RA['V']['add'].shape == RA['E']['add'].shape
         and gm(RA2) == gm(RA['V']) and gm(RB2) != gm(RB) and ph_ref.grad is None and torch.equal(RB['pos'], ref['pos']) and torch.equal(RB['src'], ref['src'])
         and sorted(set(RA['V']['src'].tolist()) | set(RB['src'].tolist())) == sorted(ctr) and gm(RC) == gm(RA['N']) and RA['E']['inj_rows'].shape[1] == 12 and RA['V']['inj_rows'].shape[1] == 256
         and nzA == {'V': 12, 'N': 0, 'E': 12}, (len(RA['V']['src']), ph_ref.grad is None, sorted(set(RB['src'].tolist())), ctr, nzA))
    pr = ph_of(W); nan9 = torch.where(torch.arange(NK)[None, :, None] == 9, torch.tensor(float('nan')), pr)
    w = [why(lambda: CA.make_rows(inj['V'], st['V'], q, geo, 'A', pr[:, :10])), why(lambda: CA.make_rows(inj['V'], st['V'], q, geo, 'A', pr.flip(0))),
         why(lambda: CA.make_rows(inj['V'], st['V'], q, geo, 'A', nan9)), why(lambda: CA.make_rows(inj['V'], st['V'], q, geo, 'A', pr.double())),
         why(lambda: CA.make_rows(inj['V'], st['V'], q, geo, 'A')), why(lambda: CA.make_rows(inj['V'], st['V'], q, geo, 'B', carrier=carrier.flip(0))),
         why(lambda: CA.make_rows(inj['V'], st['V'], q, geo, 'C'))]
    case('rows', 'refused, each named: ph_ref of the wrong shape, with the bodies in another order (k = 0 differs from q), not finite, float64; mode A without ph_ref; a carrier that is not B0; an unknown write mode',
         all(x is not None for x in w) and 'must be float32' in w[0] and 'k = 0' in w[1] and 'finite' in w[2] and 'must be float32' in w[3] and 'needs' in w[4] and 'B0' in w[5] and 'write mode' in w[6], w)


def g_grad(W):
    res = {}
    for arm in ('V', 'N', 'E'):
        r = probe(W, make_sp(W, arm), CA.Injector(arm, HD, init='normal', std=0.05, seed=5)); res[arm] = (r['gate_ok'], r['attached']['lora_s'], r['detached']['lora_s'], r['attached']['U_R']['n_nonzero'], r['detached']['U_R']['n_nonzero'])
    full = lambda a: res[a][0] and res[a][1]['n_nonzero'] == res[a][1]['n'] == 12 and res[a][1]['finite'] and res[a][2]['n_nonzero'] == 0 and res[a][2]['finite'] and res[a][3] == 1 and res[a][4] == 1
    case('grad', 'V: the FM loss through the real RenderH3 gives all 12 LoRA_S B matrices a non-zero finite gradient with the R-row content attached and none with it detached; U_R gets a gradient in both (gate_ok)', full('V'), res['V'])
    case('grad', 'N: the same FM -> LoRA_S path and gate as V (the arms differ only in the mask)', full('N'), res['N'])
    case('grad', 'E: the same gate through the 12 explicit numbers (explicit_prior <- decode <- head <- h <- LoRA_S)', full('E'), res['E'])


def g_init(W):
    sp = make_sp(W, 'V', nondeg=False); inj = CA.Injector('V', HD); r0 = probe(W, sp, inj); sgd(inj.U.weight, r0['grads']['U_R.weight'], 1.0); r1 = probe(W, sp, inj)
    case('init', 'V at the real zero U_R: step 0 has no FM path to LoRA_S (gate false, 0 of 12, U_R gets a gradient); after one SGD step on U_R from that gradient every LoRA_S B matrix gets one (gate true)',
         not r0['gate_ok'] and r0['attached']['lora_s']['n_nonzero'] == 0 and r0['attached']['U_R']['n_nonzero'] == 1 and r1['gate_ok'] and r1['attached']['lora_s']['n_nonzero'] == 12,
         (r0['attached'], r1['attached']['lora_s']))
    sp = make_sp(W, 'E', nondeg=False); inj = CA.Injector('E', HD); e0 = probe(W, sp, inj); sgd(inj.U.weight, e0['grads']['U_R.weight'], 1.0); e1 = probe(W, sp, inj)
    hg = e1['grads']['head.weight']; sgd(sp.head.weight, hg if hg is not None else torch.zeros_like(sp.head.weight), 1.0); e2 = probe(W, sp, inj)
    case('init', 'E at the real zero U_R and head: step 0 gate false (U_R gets a gradient, the head none); after one step on U_R still false but the head gets an FM gradient; after one step on the head the gate is true',
         not e0['gate_ok'] and e0['attached']['U_R']['n_nonzero'] == 1 and e0['attached']['head']['n_nonzero'] == 0 and not e1['gate_ok'] and e1['attached']['head']['n_nonzero'] == 1
         and e2['gate_ok'] and e2['attached']['lora_s']['n_nonzero'] == 12, (e0['attached']['head'], e1['attached']['head'], e2['attached']['lora_s']))


def g_step(W):
    sp = make_sp(W, 'V'); inj = CA.Injector('V', HD, init='normal', std=0.05, seed=5); rec = W['render']; rec.skv = []; seen = []
    g = torch.Generator().manual_seed(21); tg = dict(D=torch.randn(1, 90, 2, generator=g), val=torch.ones(1, 90, dtype=torch.bool), dep=torch.rand(1, 91, generator=g) + 1.0, still=torch.tensor([True]))
    def obj(pr):
        seen.append({k: (tuple(v.shape), bool(v.requires_grad)) for k, v in pr.items()}); ix = torch.tensor([1])
        return PC.clip_loss(pr['dp'][ix], pr['vel'][ix], pr['left'][ix], pr['ddep'][ix], tg, TP.W)[0], dict(n_obj=1)
    out = CA.step_losses(sp, inj, rec, W['geo'], W['mm'], W['base'], W['kin'], W['q'], torch.arange(B), 2, W['video'], W['aud'], W['sig'], W['sa'], W['x0'], W['eps'], obj, 'prior', 'B')
    pv = rec.last[1]; e_hand = (pv.view(NL, P, -1)[NC:] - (W['x0'] - W['eps']).view(NL, P, -1)[NC:]).square().mean(-1).reshape(-1).mean()
    (out['L_state'] + out['L_fm']).backward(); nzB = sum(int(p.grad is not None and bool((p.grad != 0).any())) for p in sp.lora.B)
    want = {'dp': ((B, NK, 4, 2), True), 'vel': ((B, NK, 2), True), 'left': ((B, NK), True), 'ddep': ((B, NK), True)}
    case('step', 'step_losses: one rollout; obj_loss receives exactly dp / vel / left / ddep of every row with the graph; finite object and FM losses; the render got skv None in its only call; L_fm equals the mean of (pv - (x0 - eps))^2 over the 27 future latents; one backward reaches every LoRA_S B matrix and U_R, and no H3 parameter',
         seen == [want] and bool(torch.isfinite(out['L_state'])) and bool(torch.isfinite(out['L_fm'])) and rec.skv == [None] and abs(float(out['L_fm']) - float(e_hand)) <= 1e-6 * max(1.0, abs(float(e_hand)))
         and nzB == 12 and inj.U.weight.grad is not None and bool((inj.U.weight.grad != 0).any()) and all(p.grad is None for p in W['T'].parameters()), (seen, rec.skv, nzB))
    sp2 = make_sp(W, 'N'); none_obj = lambda pr: (None, dict(n_obj=0))
    o1 = CA.step_losses(sp2, inj, rec, W['geo'], W['mm'], W['base'], W['kin'], W['q'], torch.arange(B), 1, W['video'], W['aud'], W['sig'], W['sa'], W['x0'], W['eps'], none_obj, 'none')
    o2 = CA.step_losses(sp2, inj, rec, W['geo'], W['mm'], W['base'], W['kin'], W['q'], torch.arange(B), 1, W['video'], W['aud'], W['sig'], W['sa'], W['x0'], W['eps'])
    wp = why(lambda: CA.step_losses(sp2, inj, rec, W['geo'], W['mm'], W['base'], W['kin'], W['q'], torch.arange(B), 1, W['video'], W['aud'], W['sig'], W['sa'], W['x0'], W['eps'], mode='post'))
    case('step', 'an obj_loss returning None (no matched body) or no obj_loss -> no object term (L_state None) and the FM loss is still finite; mode none renders without rows (nR 0, R None); the posterior mode is refused; preds_of keys are dp / vel / left / ddep',
         o1['L_state'] is None and o1['R'] is None and o1['nR'] == 0 and bool(torch.isfinite(o1['L_fm'])) and o2['L_state'] is None and o2['state_info']['n_obj'] == 0 and o2['nR'] > 0
         and wp is not None and 'p_post' in wp and tuple(CA.preds_of(o2['st'])) == ('dp', 'vel', 'left', 'ddep'), (o1['nR'], o2['state_info'], wp))


def g_capacity(W):
    T = W['T']; mk = lambda a: CA.build_state(T, dict(arm=a, read=(2, 3), rank_s=4, alpha_s=4.0)); sV, sN, sE = mk('V'), mk('N'), mk('E')
    eq = lambda a, b: a.state_dict().keys() == b.state_dict().keys() and all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    pV, pN, pE = CA.param_report(sV, CA.Injector('V', HD)), CA.param_report(sN, CA.Injector('N', HD)), CA.param_report(sE, CA.Injector('E', HD))
    same0 = eq(sV, sN) and eq(sV, sE)
    with torch.no_grad(): sN.ch_mu.normal_(); sN.ch_sd.uniform_(0.5, 2.0); sN.calibrated.fill_(1.0); sN.kin_mu.normal_(); sN.emb_rms.fill_(0.37)
    differ = not eq(sV, sN); CA.copy_static(sN, sV); CA.copy_static(sN, sE)
    case('capacity', 'V, N and E from build_state (same seed) are identical in every parameter and buffer; U_R takes 256 (V, N) vs 12 (E) inputs, the parameter difference is (257 - 13) x HD = %d at HD %d; after a calibration of N, copy_static makes V and E identical to N again' % ((257 - 13) * HD, HD),
         same0 and pV == pN and pE['state_pathway'] == pV['state_pathway'] and pV['injector'] - pE['injector'] == (257 - 13) * HD and pV['injector_in'] == 256 and pE['injector_in'] == 12
         and (sV.mask_kind, sN.mask_kind, sE.mask_kind) == ('past', 'base', 'past') and differ and eq(sV, sN) and eq(sE, sN), (pV, pE, differ))


def g_config():
    c = lambda **k: why(lambda: CA.check_config(dict(dict(arm='V'), **k)))
    w = [c(p_post=0.7), c(init_render='runs/lpd-carry/carry-lora-30/ckpt.pt'), c(init_state='g1.pt'), c(teacher=True), c(full_clip_inputs=True), c(state_kv_into_render=True),
         c(dh=128), c(win=1), c(arm='p3x'), c(write_mode='C')]
    keys = ['p_post', 'old weights', 'old weights', 'teacher', 'full-clip', 'state K/V', 'dh', 'win', 'arm', 'write_mode']
    case('config', 'check_config refuses (each named) p_post != 0, an old renderer or state weight, a teacher, full-clip inputs, state K/V into the render, dh != 256, win < 2, an unknown arm, a bad write mode; the defaults pass for V / N / E with p_post 0',
         all(x is not None and kk in x for x, kk in zip(w, keys)) and all(CA.check_config(dict(arm=a))['p_post'] == 0.0 for a in CA.ARMS), w)


ALLOWED_IMPORTS = {'os', 'sys', 'types', 'contextlib', 'numpy', 'torch', 'pst_core', 'pst_render', 'train_p'}
ALLOWED_ATTR = {'TP': {'PS', 'W'}, 'PR': {'SPathKV', 'body_tokens', 'rrows', 'explicit_prior', 'NR'}}
FORBIDDEN = {'explicit_true', 'EPhys', 'own16_of', 'targets', 'kin_raw', 'mirror_noise', 'PD', 'select_bodies'}
DETACH_OK = {'make_rows', 'detach_content', 'check_ph_ref'}; NOGRAD_OK = {'copy_static', '__init__'}


def scan(src):
    t = ast.parse(src)
    imps = {a.name.split('.')[0] for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} | {n.module.split('.')[0] for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module}
    attrs = {(n.value.id, n.attr) for n in ast.walk(t) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    names = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} | {a for _, a in attrs}
    bad_attr = sorted('%s.%s' % (m, a) for m, a in attrs if m in ALLOWED_ATTR and a not in ALLOWED_ATTR[m])
    opens = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'open' for n in ast.walk(t))
    fns = [n for n in ast.walk(t) if isinstance(n, ast.FunctionDef)]
    det = sorted({f.name for f in fns for n in ast.walk(f) if isinstance(n, ast.Attribute) and n.attr == 'detach'} - DETACH_OK)
    ng = sorted({f.name for f in fns for n in ast.walk(f) if (isinstance(n, ast.Attribute) and n.attr in ('no_grad', 'inference_mode')) or (isinstance(n, ast.Name) and n.id == 'no_grad')} - NOGRAD_OK)
    return dict(imports=sorted(imps - ALLOWED_IMPORTS), attrs=bad_attr, forbidden=sorted(names & FORBIDDEN), opens=opens, detach=det, no_grad=ng)


def g_static():
    src = open(os.path.join(HERE, 'arms_core.py')).read(); s0 = scan(src)
    clean = s0 == dict(imports=[], attrs=[], forbidden=[], opens=False, detach=[], no_grad=[])
    planted = src + '\nimport pst_data as PD\ndef _x(tg): return PR.explicit_true(tg), PD.targets, TP.Trainer, open("x")\n'; s1 = scan(planted)
    case('static', 'arms_core: imports within the whitelist, train_p used only for PS / W, pst_render only for SPathKV / body_tokens / rrows / explicit_prior / NR, no open(), no target / teacher / ownership / body-selection name; a planted import pst_data, PR.explicit_true, TP.Trainer and open() are each flagged',
         clean and s1['imports'] == ['pst_data'] and 'PR.explicit_true' in s1['attrs'] and 'TP.Trainer' in s1['attrs'] and {'PD', 'targets', 'explicit_true'} <= set(s1['forbidden']) and s1['opens'], (s0, s1))
    o2, o3 = "else st['h']", 'st = rollout(sp, geo, m, base, kin, q, rounds, perm, grad_last=True); pr = preds_of(st)'
    p2 = src.replace(o2, "else st['h'].detach()"); p3 = src.replace(o3, 'with torch.no_grad(): ' + o3)
    case('static', 'detach only in make_rows (ph_ref, q for the carrier tokens), detach_content (the gate control) and check_ph_ref; no_grad only in copy_static and the injector initialisation; a planted .detach() in Injector.content and a planted no_grad around step_losses\' rollout are flagged',
         clean and src.count(o2) == 1 and src.count(o3) == 1 and scan(p2)['detach'] == ['content'] and scan(p3)['no_grad'] == ['step_losses'], (src.count(o2), src.count(o3), scan(p2)['detach'], scan(p3)['no_grad']))


# ---------------------------------------------------------------- v2 groups (appended; the 22 cases above are v1's, unchanged)
def render3(W, R):
    with torch.no_grad(): return W['render'].r(W['video'], W['aud'], W['sig'], W['sa'], R, None, False)


def g_tri(W):
    q, geo = W['q'], W['geo']; sp = make_sp(W, 'V'); inj = CA.Injector('V', HD, init='normal', std=0.05, seed=5)
    with torch.no_grad(): st = CA.rollout(sp, geo, W['mm'], W['base'], W['kin'], q, 2)
    Rf = CA.make_rows(inj, st, q, geo, 'B'); Rz = CA.make_rows(inj, st, q, geo, 'B', content='zero'); pn, pz, pf = render3(W, None), render3(W, Rz), render3(W, Rf)
    same = all(torch.equal(Rz[k], Rf[k]) for k in ('src', 'pos', 'bi', 'ki'))
    case('tri', 'three R states, non-degenerate U_R, the same noise: add = 0 (content=zero) keeps nR > 0 rows with the same carriers, positions and order and an exactly zero add, and its render output differs from R = None; the full content differs from add = 0; an unknown content state is refused',
         len(Rz['src']) > 0 and same and bool((Rz['add'] == 0).all()) and (Rz['content'], Rf['content']) == ('zero', 'full') and not torch.equal(pz, pn) and not torch.equal(pf, pz)
         and why(lambda: CA.make_rows(inj, st, q, geo, 'B', content='half')) is not None, (len(Rz['src']), same, float((pz - pn).abs().max()), float((pf - pz).abs().max())))
    inj0 = CA.Injector('V', HD); R0 = CA.make_rows(inj0, st, q, geo, 'B'); p0 = render3(W, R0)
    q2 = q.clone(); q2[0, 0] += 1.0; Rz2 = CA.make_rows(inj, st, q2, geo, 'B', content='zero'); pz2 = render3(W, Rz2)
    stg = CA.rollout(sp, geo, W['mm'], W['base'], W['kin'], q, 2, grad_last=True); Rg = CA.make_rows(inj, stg, q, geo, 'B'); Rd = CA.make_rows(inj, CA.detach_content(stg), q, geo, 'B')
    gg = torch.autograd.grad(Rg['add'].sum(), list(sp.lora.B), allow_unused=True, retain_graph=True); gd = torch.autograd.grad(Rd['add'].sum(), [inj.U.weight] + list(sp.lora.B), allow_unused=True)
    case('tri', 'the real zero U_R (bias included) gives add exactly 0, so its render output equals the add = 0 state bit for bit and differs from R = None; moving one carrier by one token (positions unchanged up to float rounding) changes the add = 0 output; detached content keeps the add values bit for bit but carries no gradient to LoRA_S (attached: all 12)',
         bool((R0['add'] == 0).all()) and torch.equal(p0, pz) and not torch.equal(p0, pn) and Rz2['pos'].shape == Rz['pos'].shape and torch.allclose(Rz2['pos'], Rz['pos'], rtol=0, atol=1e-5) and not torch.equal(Rz2['src'], Rz['src']) and not torch.equal(pz2, pz)
         and torch.equal(Rd['add'], Rg['add']) and sum(int(g is not None and bool((g != 0).any())) for g in gg) == 12 and all(g is None for g in gd[1:]) and gd[0] is not None,
         (torch.equal(p0, pz), torch.equal(pz2, pz), [g is None for g in gd[1:]][:3]))


def g_gate(W):
    inj = CA.Injector('V', HD, init='normal', std=0.05, seed=5); r = probe(W, make_sp(W, 'V'), inj)
    sp2 = make_sp(W, 'V'); real_get = sp2.lora.get; sp2.lora.get = lambda l: {} if l == 1 else real_get(l); r2 = probe(W, sp2, inj)
    case('gate', 'the production gate needs EVERY designed LoRA_S B matrix: the normal run passes with 12 expected, none missing, read-out and U_R non-zero and the detached read-out zero; with block 1\'s adapter cut (lora.get(1) -> {}) 8 of 12 still get gradients but the gate is false and names exactly 1.q, 1.k, 1.v, 1.o',
         r['gate_ok'] and r['expected_lora_s'] == 12 and r['missing_lora_s'] == [] and r['attached']['readout']['n_nonzero'] == r['attached']['readout']['n'] and r['detached']['readout']['n_nonzero'] == 0
         and not r2['gate_ok'] and r2['missing_lora_s'] == ['1.q', '1.k', '1.v', '1.o'] and r2['attached']['lora_s']['n_nonzero'] == 8, (r['missing_lora_s'], r2['missing_lora_s'], r2['attached']['lora_s']))


def g_fmonly(W):
    g = torch.Generator().manual_seed(21); tg = dict(D=torch.randn(1, 90, 2, generator=g), val=torch.ones(1, 90, dtype=torch.bool), dep=torch.rand(1, 91, generator=g) + 1.0, still=torch.tensor([True]))
    obj = lambda pr: (PC.clip_loss(pr['dp'][[1]], pr['vel'][[1]], pr['left'][[1]], pr['ddep'][[1]], tg, TP.W)[0], dict(n_obj=1)); res = {}
    for arm in ('V', 'E'):
        sp = make_sp(W, arm); inj = CA.Injector(arm, HD, init='normal', std=0.05, seed=5); ro = CA.readout_params(sp)
        out = CA.step_losses(sp, inj, W['render'], W['geo'], W['mm'], W['base'], W['kin'], W['q'], torch.arange(B), 2, W['video'], W['aud'], W['sig'], W['sa'], W['x0'], W['eps'], obj, 'prior', 'B', cfg=dict(arm=arm, win=3))
        ps = list(sp.lora.B) + ro + [inj.U.weight, sp.head.weight]; gs = torch.autograd.grad(out['L_fm'], ps, allow_unused=True); nz = [g is not None and bool((g != 0).any()) for g in gs]
        res[arm] = (sum(nz[:12]), sum(nz[12:12 + len(ro)]) == len(ro), nz[-2], nz[-1], out['L_state'] is not None, out['st']['grad_policy']['rounds'], all(g is None or bool(torch.isfinite(g).all()) for g in gs))
    case('fmonly', 'the gradient of ONLY the L_fm that step_losses returns (the object loss is bound and computed, not differentiated): V and E give all 12 LoRA_S B matrices, every read-out tensor and U_R a non-zero finite gradient; the head only for E (V\'s row positions are detached); the rollout records its rounds',
         res['V'] == (12, True, True, False, True, 2, True) and res['E'] == (12, True, True, True, True, 2, True), res)


def _groups(sp, inj):
    return dict(lora_s=list(sp.lora.B), readout=CA.readout_params(sp), head=list(sp.hn.parameters()) + list(sp.head.parameters()), U_R=list(inj.parameters()),
                s_in=[sp.typ, sp.tk, sp.cid] + list(sp.hln.parameters()) + list(sp.U.parameters()) + list(sp.Wa.parameters()))


def _measure(scalar, G):
    names = list(G); flat = [p for n in names for p in G[n]]; gs = torch.autograd.grad(scalar, flat, allow_unused=True); out = {}; i = 0
    for n in names:
        part = gs[i:i + len(G[n])]; i += len(G[n]); nz = sum(int(g is not None and bool((g != 0).any())) for g in part); out[n] = 'all' if nz == len(part) else ('none' if nz == 0 else '%d/%d' % (nz, len(part)))
    return out


def g_path(W):
    q, geo = W['q'], W['geo']; Wt = torch.randn(HD, generator=torch.Generator().manual_seed(31)); scal = lambda R: (R['add'] * Wt).sum(); meas = {}
    EXP = {a: dict(lora_s='all', readout='all', head='all' if a == 'E' else 'none', U_R='all', s_in='all') for a in ('V', 'N', 'E')}
    EXP['V_old_detach'] = dict(lora_s='none', readout='all', head='none', U_R='all', s_in='none')
    for arm in ('V', 'N', 'E'):
        for mode in ('B', 'A'):
            sp = make_sp(W, arm); inj = CA.Injector(arm, HD, init='normal', std=0.05, seed=5); st = CA.rollout(sp, geo, W['mm'], W['base'], W['kin'], q, 2, grad_last=True)
            meas['%s/%s' % (arm, mode)] = _measure(scal(CA.make_rows(inj, st, q, geo, mode, ph_of(W) if mode == 'A' else None)), _groups(sp, inj))
    sp = make_sp(W, 'V'); inj = CA.Injector('V', HD, init='normal', std=0.05, seed=5)
    with torch.no_grad():                                                                  # train_pm.PM.state_all: rounds - 1 rounds, then the taps of the last round DETACHED
        r1 = CA.rollout(sp, geo, W['mm'], W['base'], W['kin'], q, 1); taps = [t.detach() for t in sp.s_pass(W['mm'], W['base'], W['kin'], torch.arange(B), r1['h'], r1['ph'], geo, grad=False, ret_taps=True)]
    h, o = sp.readout(taps); st_old = dict(h=h.view(B, NK, -1), dec=PC.decode(o.view(B, NK, -1), r1['ph'], q)); st_old['ph'] = st_old['dec'][4]          # PM.h_render: the read-out with gradient
    meas['V_old_detach/B'] = _measure(scal(CA.make_rows(inj, st_old, q, geo, 'B')), _groups(sp, inj))
    for k, v in sorted(meas.items()): print('PATH %-15s measured %s | expected %s' % (k, json.dumps(v, sort_keys=True), json.dumps(EXP[k.split('/')[0]], sort_keys=True)), flush=True)
    case('path', 'a non-degenerate scalar of R.add only (no object loss), every arm in modes B and A: LoRA_S of the last round, every read-out tensor, U_R and the S-input parameters all non-zero, the head only for E (positions detached in A and B alike); the old train_pm detach (taps detached, read-out recomputed) gives the read-out and U_R but NO LoRA_S and no S input: measured == expected for all 7 rows',
         all(meas[k] == EXP[k.split('/')[0]] for k in meas) and len(meas) == 7, meas)
    class Leaf(CA.ArmSPath):
        def s_input(self, base, kin, hprev, perm):
            z = super().s_input(base, kin, hprev, perm).detach().requires_grad_(True); self.keep.append((torch.is_grad_enabled(), z)); return z
    res = {}
    for arm in ('V', 'N'):
        torch.manual_seed(0); sp = Leaf(W['T'], arm, read=(2, 3), r=4, alpha=4.0, dh=256, win=3, seed=0); sp.keep = []; inj = CA.Injector(arm, HD, init='normal', std=0.05, seed=5)
        st = CA.rollout(sp, geo, W['mm'], W['base'], W['kin'], q, 2, grad_last=True); R = CA.make_rows(inj, st, q, geo, 'B'); sel = R['ki'] == 9
        (R['add'][sel] * Wt).sum().backward(); (g0, z0), (g1, z1) = sp.keep
        row = lambda k: bool((z1.grad[0, k] != 0).any()) if z1.grad is not None else False
        res[arm] = (g0, z0.grad is None, g1, row(9), row(NK + 9), row(8), row(NK + 8), row(7), row(3), row(2), row(10))
    case('path', 'the round cut and the same-round cross-k path, with a scalar on the R rows of k = 9 only: round 0 runs without gradient (its input gets none); in the last round rows (b, 9) of both bodies get gradient in V and N; rows 8, 7 and back to 3 (the 3-block reach of the window, 9 - 2 x 3) get gradient in V only (never cut within the round); row 2 (beyond that reach) and row 10 (the future) get none in either arm',
         res['V'] == (False, True, True, True, True, True, True, True, True, False, False) and res['N'] == (False, True, True, True, True, False, False, False, False, False, False), res)


def g_startup(W):
    g = torch.Generator().manual_seed(21); tg = dict(D=torch.randn(1, 90, 2, generator=g), val=torch.ones(1, 90, dtype=torch.bool), dep=torch.rand(1, 91, generator=g) + 1.0, still=torch.tensor([True]))
    obj = lambda pr: (PC.clip_loss(pr['dp'][[1]], pr['vel'][[1]], pr['left'][[1]], pr['ddep'][[1]], tg, TP.W)[0], dict(n_obj=1)); res = {}
    for arm in ('V', 'N', 'E'):
        sp = make_sp(W, arm, nondeg=False); inj = CA.Injector(arm, HD); lo = list(sp.lora.parameters()); ido = set(id(p) for p in lo)
        opt = torch.optim.AdamW([dict(params=lo, lr=5e-5, weight_decay=0.0), dict(params=[p for p in sp.parameters() if id(p) not in ido] + list(inj.parameters()), lr=1e-4, weight_decay=0.01)])
        B0 = [b.detach().clone() for b in sp.lora.B]; gates, moved = [], []
        for _ in range(2):
            gates.append(probe(W, sp, inj)['gate_ok']); opt.zero_grad(set_to_none=True)
            out = CA.step_losses(sp, inj, W['render'], W['geo'], W['mm'], W['base'], W['kin'], W['q'], torch.arange(B), 2, W['video'], W['aud'], W['sig'], W['sa'], W['x0'], W['eps'], obj, 'prior', 'B')
            (out['L_fm'] + out['L_state']).backward(); torch.nn.utils.clip_grad_norm_([p for grp in opt.param_groups for p in grp['params']], 1.0); opt.step()
            moved.append(any(not torch.equal(b, b0) for b, b0 in zip(sp.lora.B, B0)))
        res[arm] = (gates, moved)
    case('startup', 'the real start (U_R 0, head 0, LoRA B 0, tk 0) with real AdamW updates on the object + FM loss, no hand-set weight: the FM -> LoRA_S gate is false before the first update and true after it (V, N, E: U_R and, for E, the head moved in update 1); LoRA_S itself is unchanged by update 1 (its gradient is 0 by construction) and changes in update 2',
         all(res[a] == ([False, True], [False, True]) for a in ('V', 'N', 'E')), res)


def g_config2(W):
    sp = make_sp(W, 'V'); injE = CA.Injector('E', HD); inj = CA.Injector('V', HD)
    a = (W['geo'], W['mm'], W['base'], W['kin'], W['q'], torch.arange(B), 1, W['video'], W['aud'], W['sig'], W['sa'], W['x0'], W['eps'])
    w = [why(lambda: CA.check_config(dict(arm='V', p_posterior=0.5))), why(lambda: CA.step_losses(sp, inj, W['render'], *a, cfg=dict(arm='N'))),
         why(lambda: CA.step_losses(sp, inj, W['render'], *a, write_mode='C')), why(lambda: CA.fm_grad_probe(sp, injE, W['render'], *a))]
    case('config2', 'check_config refuses an unknown key (p_posterior); step_losses refuses an explicit cfg that differs from the objects and checks the write mode at its entry; fm_grad_probe refuses an E injector on a V state (all before any forward)',
         all(x is not None for x in w) and 'unknown config keys' in w[0] and 'differs from the objects' in w[1] and 'write_mode' in w[2] and 'injector content' in w[3] and W['render'].skv.count(None) == len(W['render'].skv), w)


# ---------------------------------------------------------------- v3 groups (appended): the round-to-round carry on the actual trajectory
def carry_log(W, sp, rounds=4, cut=None):
    """run the real rollout and record what every s_pass call RECEIVED (hprev, ph) and RETURNED (h, o). cut (TEST ONLY): (round, 'hprev' | 'ph')
    replaces that input of that round before the call -- a broken history, to show that carry_breaks catches it"""
    log = []; orig = sp.s_pass
    def sp_pass(*a, **k):
        a = list(a); r = len(log)
        if cut is not None and cut[0] == r:
            if cut[1] == 'hprev': a[4] = torch.zeros_like(a[4])
            else: a[5] = log[r - 1]['ph']
        out = orig(*a, **k); log.append(dict(hprev=None if a[4] is None else a[4].detach().clone(), ph=a[5].detach().clone(), h=out[0].detach().clone(), o=out[1].detach().clone())); return out
    sp.s_pass = sp_pass
    try:
        with torch.no_grad(): st = CA.rollout(sp, W['geo'], W['mm'], W['base'], W['kin'], W['q'], rounds)
    finally: del sp.s_pass
    return log, st


def carry_breaks(log, st, q):
    """the specification of train_p.PS.rollout: round 0 gets hprev None and ph = q for every k; round r >= 1 gets hprev = h of round r - 1 and
    ph = decode(o of round r - 1, ph of round r - 1, q)[4]; the rollout returns the last round's h and its input ph -> [(round, field)] that differ"""
    bad = []; B_ = q.shape[0]
    if log[0]['hprev'] is not None: bad.append((0, 'hprev'))
    if not torch.equal(log[0]['ph'], q[:, None].expand(B_, NK, 2)): bad.append((0, 'ph'))
    for r in range(1, len(log)):
        if log[r]['hprev'] is None or not torch.equal(log[r]['hprev'], log[r - 1]['h']): bad.append((r, 'hprev'))
        if not torch.equal(log[r]['ph'], PC.decode(log[r - 1]['o'], log[r - 1]['ph'], q)[4]): bad.append((r, 'ph'))
    if not (torch.equal(st['h'], log[-1]['h']) and torch.equal(st['ph_in'], log[-1]['ph'])): bad.append((len(log) - 1, 'returned'))
    return bad


def g_carry(W):
    res = {}
    for arm in ('V', 'N'):
        log, st = carry_log(W, make_sp(W, arm)); res[arm] = (len(log), carry_breaks(log, st, W['q']), float((log[1]['ph'] - log[0]['ph']).abs().max()), float((log[1]['hprev'] - 0).abs().max()))
    case('carry', 'the actual 4-round trajectory (V and N, non-zero head so ph moves): 4 s_pass calls; round 0 receives hprev None and ph = q; every later round receives exactly (bit for bit) the previous round\'s h and ph = decode(previous o, previous ph, q); the rollout returns the last round\'s h and input ph -- no break at any round boundary',
         all(res[a][0] == 4 and res[a][1] == [] and res[a][2] > 0 and res[a][3] > 0 for a in ('V', 'N')), res)
    lh, sh = carry_log(W, make_sp(W, 'V'), cut=(2, 'hprev')); lp, spp = carry_log(W, make_sp(W, 'V'), cut=(2, 'ph'))
    bh, bp = carry_breaks(lh, sh, W['q']), carry_breaks(lp, spp, W['q'])
    case('carry', 'negative control (test only): cutting the history of round 2 is caught by the same check -- hprev replaced by zeros: exactly (2, hprev); ph replaced by round 1\'s: (2, ph) and (3, ph), because round 3\'s ph is decoded from the uncut round-2 value the rollout kept, which round 2 never received (production code unchanged)',
         bh == [(2, 'hprev')] and bp == [(2, 'ph'), (3, 'ph')], (bh, bp))


def main():
    t0 = time.time(); threads(); W = world()
    for f, args in ((g_mask, ()), (g_swap, (W,)), (g_reach, (W,)), (g_rounds, (W,)), (g_sens, (W,)), (g_rows, (W,)), (g_grad, (W,)), (g_init, (W,)), (g_step, (W,)),
                    (g_capacity, (W,)), (g_config, ()), (g_static, ()), (g_tri, (W,)), (g_gate, (W,)), (g_fmonly, (W,)), (g_path, (W,)), (g_startup, (W,)), (g_config2, (W,)), (g_carry, (W,))):
        try: f(*args)
        except Exception as e: FAILS.append('%s crashed: %r' % (f.__name__, e)); traceback.print_exc()
    print('H_CARMS_ASSERTIONS %s' % json.dumps(N), flush=True)
    print('H_CARMS_COST seconds=%.1f maxrss_GiB=%.2f threads=%d' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, torch.get_num_threads()), flush=True)
    if FAILS or sum(N.values()) != 32: print('H_CARMS_SELFTEST_FAIL %d cases run, %d failures: %s' % (sum(N.values()), len(FAILS), FAILS), flush=True); sys.exit(1)
    print('H_CARMS_SELFTEST_OK 32 cases', flush=True); sys.exit(0)


if __name__ == '__main__': main()
