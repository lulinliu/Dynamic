#!/usr/bin/env python3
"""phase2_clow20/clow_core_r2.py -- session 2 (2026-12-20; r2 of clow_core.py: self-test fix only): the pure parts of the C_low control for session 1's Phase 2 fork films (phase2_locked20).
No model, no data, no GPU; imported by clow_film.py / clow_score.py; tested by selftest() (CPU, synthetic). Session 1's files are imported, never changed.

Why: arm B of p2_film (random u in ker B, _|_ r, theta per row matched by p2_core.match_theta so that |W_R (h_B - h)| = |W_R (h_C - h)|) saturates at
theta = pi/2 on almost every row: the written change of B reaches only 52-78 % of C's. C_low goes the other way: per row it keeps C's OWN direction
u_C and shrinks C's angle inside [0, theta_C] until the written change equals what B actually wrote.
  per row (float64 from the float32 rows that were really written):
    a_C = |W (h_C - h)|, a_B = |W (h_B - h)|  (p2_core.written_delta; a_B = B's REAL written norm, the target)
    category DEG   C left the row unchanged (degenerate, or a_C == 0)          -> C_low row = C row (= h)
             KEEP  B matched under the ORIGINAL rule (match_theta not 'unmatched' and |a_B - a_C| / a_C < 1e-4)  -> C_low row = C row
             TINY  a_B <= 1e-6 a_C (a negligible target)                       -> shrunk like SHRINK, listed apart
             SHRINK a_B < a_C                                                  -> theta_L in [0, theta_C] by bisection of
                     g(theta) = |W ((cos theta - 1) r + sin theta |r| u_C)| = a_B  (r, u_C exactly as p2_core.rotate computes them for C)
                     h_L = p2_core.rotate(h, d_C, Qd, theta=theta_L)            (the SAME path as C and Z)
             FLOAT a_B >= a_C but not KEEP (B flagged unmatched / outside 1e-4 only by rounding; cannot grow inside [0, theta_C]) -> C row, listed apart
    realised rel_L = |a_L - a_B| / a_B; a row is calibrated when rel_L < 1e-4 (the original matching criterion, not relaxed; DEG rows need a_L == a_B == 0).
Modes: selftest (last line CLOWCORE_SELFTEST_OK <n> checks)."""
import math, os, sys
import torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); P2 = DW + '/srcfield/handoff/phase2_locked20'
if P2 not in sys.path: sys.path.insert(0, P2)
import p2_core as K

VERSION = 'phase2_clow20_core_r2'                                                                  # r2: self-test synthetic W fixed (r1 failed its self-test in 1717003-5; nothing ran); functions unchanged
MATCH_REL = 1e-4            # = p2_film checks B_matched (match_rel_max < 1e-4): the original criterion
TINY_REL = 1e-6
ITERS = 80
CAT = dict(DEG=0, KEEP=1, SHRINK=2, TINY=3, FLOAT=4)
CAT_NAME = {v: k for k, v in CAT.items()}


def kernel_parts(h, d, Qd):
    """exactly p2_core.rotate's float64 intermediates: r (in ker B, from Qd as rotate uses it), |r|, u (unit, ker B, _|_ r), theta_default, degenerate"""
    hd = h.double(); Q = Qd.to(hd.device, torch.float64); a = (hd @ Q) @ Q.T; r = hd - a
    dd = d.double(); dk = dd - (dd @ Q) @ Q.T; nr = r.norm(dim=-1, keepdim=True); rh = r / nr.clamp_min(1e-300)
    dp = dk - (dk * rh).sum(-1, keepdim=True) * rh; nd = dp.norm(dim=-1, keepdim=True)
    deg = (nr[:, 0] <= K.TOL_R * hd.norm(dim=-1)) | (nd[:, 0] <= K.TOL_D * nr[:, 0]) | ~torch.isfinite(nd[:, 0]) | ~torch.isfinite(nr[:, 0])
    return r, nr, dp / nd.clamp_min(1e-300), torch.atan2(nd[:, 0], nr[:, 0]), deg


def g_of(theta, Wr, Wu):
    """written norm along (r, u) at angle theta: |(cos th - 1) W r + sin th W (|r| u)|"""
    return ((torch.cos(theta)[:, None] - 1) * Wr + torch.sin(theta)[:, None] * Wu).norm(dim=-1)


def theta_upto(r, nr, u, W, target, th_hi, iters=ITERS):
    """per row theta in [0, th_hi] (th_hi a tensor) with g(theta) = target, bisection keeping g(lo) < target <= g(hi). Rows with g(th_hi) < target get
    th_hi and are flagged 'short'. -> theta (M,) float64, short (M,) bool, achieved g (M,)"""
    Wd = W.double().to(r.device); Wr = r @ Wd.T; Wu = (u * nr) @ Wd.T; t = target.double().to(r.device); hi = th_hi.double().to(r.device).clone()
    lo = torch.zeros_like(hi); short = g_of(hi, Wr, Wu) < t
    for _ in range(iters):
        mid = 0.5 * (lo + hi); big = g_of(mid, Wr, Wu) >= t; hi = torch.where(big, mid, hi); lo = torch.where(big, lo, mid)
    th = torch.where(short, th_hi.double().to(r.device), 0.5 * (lo + hi)); th = torch.where(t <= 0, torch.zeros_like(th), th)
    return th, short & (t > 0), g_of(th, Wr, Wu)


def monotone_rows(r, nr, u, W, th_hi, n=65):
    """per row: is g non-decreasing on a grid of n points in [0, th_hi] (a diagnostic of the bisection root's uniqueness)"""
    Wd = W.double().to(r.device); Wr = r @ Wd.T; Wu = (u * nr) @ Wd.T; fr = torch.linspace(0, 1, n, dtype=torch.float64, device=r.device)
    G = torch.stack([g_of(th_hi.double() * f, Wr, Wu) for f in fr], 1); return ((G[:, 1:] - G[:, :-1]) >= -1e-12 * G[:, -1:].clamp_min(1e-300)).all(1)


def clow_rows(h, dC, Qd, W, hC, hB, b_unmatched):
    """C_low rows from h (M, n) float32, C's proposal dC, the lock basis Qd (as p2_film passes it), W = U_R weight, the REAL C and B rows and the
    original match_theta 'unmatched' flags of B. -> h_L (float32), dict of per-row float64 / bool / int tensors"""
    r, nr, uC, thC_def, degC = kernel_parts(h, dC, Qd)
    hC_chk, iC = K.rotate(h, dC, Qd)
    if not torch.equal(hC_chk, hC): raise RuntimeError('C rows do not reproduce from (h, dC, Qd)')
    thC = iC['theta']; aC = K.written_delta(W, hC, h); aB = K.written_delta(W, hB, h); un = b_unmatched.to(aC.device)
    relB = (aB - aC).abs() / aC.clamp_min(1e-300)
    deg = degC | iC['degenerate'] | (aC <= 0)
    keep = ~deg & ~un & (relB < MATCH_REL)
    tiny = ~deg & ~keep & (aB <= TINY_REL * aC)
    shrink = ~deg & ~keep & ~tiny & (aB < aC)
    flt = ~deg & ~keep & ~tiny & ~shrink
    cat = torch.full_like(aC, CAT['DEG'], dtype=torch.long); cat[keep] = CAT['KEEP']; cat[shrink] = CAT['SHRINK']; cat[tiny] = CAT['TINY']; cat[flt] = CAT['FLOAT']
    sh = shrink | tiny
    th_s, short, ach = theta_upto(r, nr, uC, W, aB, thC)
    thL = torch.where(sh, th_s, thC)
    hL_rot, iL = K.rotate(h, dC, Qd, theta=thL)
    hL = torch.where(sh[:, None], hL_rot, hC)                                                       # KEEP / FLOAT / DEG rows are C's rows, bit for bit
    aL = K.written_delta(W, hL, h)
    relL = torch.where(aB > 0, (aL - aB).abs() / aB.clamp_min(1e-300), torch.where(aL > 0, torch.full_like(aL, float('inf')), torch.zeros_like(aL)))
    calib = relL < MATCH_REL
    mono = monotone_rows(r, nr, uC, W, thC)
    return hL, dict(cat=cat, aC=aC, aB=aB, aL=aL, relB=relB, relL=relL, calibrated=calib, thetaC=thC, thetaL=thL, short=short & sh, b_unmatched=un,
                    monotone=mono, bisect_target_rel=torch.where(sh & (aB > 0), (ach - aB).abs() / aB.clamp_min(1e-300), torch.zeros_like(aB)))


def summarise(info):
    """per pair counts (all rows, by category) and the calibration verdict (every row calibrated)"""
    cat = info['cat']; out = {('n_' + CAT_NAME[v]): int((cat == v).sum()) for v in CAT.values()}
    out.update(n_rows=int(len(cat)), n_calibrated=int(info['calibrated'].sum()), n_not_calibrated=int((~info['calibrated']).sum()),
               not_calibrated_by_cat={CAT_NAME[v]: int(((cat == v) & ~info['calibrated']).sum()) for v in CAT.values()},
               relL_max=float(info['relL'][torch.isfinite(info['relL'])].max()) if bool(torch.isfinite(info['relL']).any()) else None,
               relL_max_shrink=float(info['relL'][cat == CAT['SHRINK']].max()) if bool((cat == CAT['SHRINK']).any()) else None,
               short=int(info['short'].sum()), non_monotone=int((~info['monotone']).sum()), b_unmatched=int(info['b_unmatched'].sum()),
               theta_C_mean=float(info['thetaC'].mean()), theta_L_mean=float(info['thetaL'].mean()),
               aB_over_aC_sum=float(info['aB'].sum() / info['aC'].sum()) if float(info['aC'].sum()) > 0 else None,
               aL_over_aB_sum=float(info['aL'].sum() / info['aB'].sum()) if float(info['aB'].sum()) > 0 else None,
               write_norm_pre_C=float(info['aC'].square().sum().sqrt()), write_norm_pre_B=float(info['aB'].square().sum().sqrt()), write_norm_pre_L=float(info['aL'].square().sum().sqrt()))
    out['calibrated'] = out['n_not_calibrated'] == 0; return out


# ---------------------------------------------------------------- synthetic self-test (CPU)
def selftest(verbose=True):
    ok = []

    def case(name, good, info=''):
        ok.append((name, bool(good)))
        if verbose: print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    try:
        g = torch.Generator().manual_seed(20261220); n, M = 256, 48
        hn = torch.nn.LayerNorm(n); head = torch.nn.Linear(n, 12)
        with torch.no_grad():
            hn.weight.copy_(1 + 0.3 * torch.randn(n, generator=g)); hn.bias.copy_(0.2 * torch.randn(n, generator=g)); head.weight.copy_(torch.randn(12, n, generator=g) / 16)
        Bm = K.lock_matrix(head.weight, hn.weight); Q64, rk, _ = K.row_basis(Bm); Qd = Q64.float()
        U0, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64)); s = torch.ones(n, dtype=torch.float64) * 0.02; s[:6] = 3.0
        W = (U0[:, :64].T * s[:64, None]).float()                                                       # anisotropic 64 x n "U_R": rows s_i U0[:, i]^T, strong right directions U0[:, :6]
        # (r1 multiplied by U0.T once more, which moved the strong directions away from C's proposals: B never saturated -> self-test failed, 1717003-5)
        h = (torch.randn(M, n, generator=g) * 3 + 0.5).float()
        _, rr = K.split(h.double(), Qd.double()); topk = (U0[:, :6] @ torch.randn(6, M, generator=g, dtype=torch.float64)).T
        dC = (0.6 * topk / topk.norm(dim=-1, keepdim=True) * rr.norm(dim=-1, keepdim=True)).float()        # C proposals along W's strong directions
        dC[0] = 0.0; dC[1] = 1e-9 * dC[1]                                                               # row 0 degenerate (d = 0); row 1 below TOL_D
        hC, iC = K.rotate(h, dC, Qd)
        dB = K.random_dirs(M, n, torch.Generator().manual_seed(3)); _, iB0 = K.rotate(h, dB, Qd); tgt = K.written_delta(W, hC, h)
        thB, un, _ = K.match_theta(h, iB0['u'], Q64, W, tgt); hB, _ = K.rotate(h, dB, Qd, theta=thB)
        mx = lambda t: float(t.max()) if t.numel() else float('nan')                                     # r2: empty selections print nan instead of crashing
        case('synthetic_B_mostly_saturates', int(un.sum()) >= M // 2 and mx((thB[un] - math.pi / 2).abs()) < 1e-12, 'unmatched %d / %d' % (int(un.sum()), M))
        hL, info = clow_rows(h, dC, Qd, W, hC, hB, un); S = summarise(info)
        cat = info['cat']
        case('deg_rows_0_1', int(cat[0]) == CAT['DEG'] and int(cat[1]) == CAT['DEG'] and torch.equal(hL[:2], h[:2]), str(cat[:2].tolist()))
        sh = cat == CAT['SHRINK']
        case('shrink_rows_hit_B_target_1e-4', bool(sh.any()) and mx(info['relL'][sh]) < MATCH_REL, 'n %d max rel %.2g' % (int(sh.sum()), mx(info['relL'][sh])))
        case('shrink_theta_inside_0_thetaC', bool((info['thetaL'][sh] >= 0).all()) and bool((info['thetaL'][sh] <= info['thetaC'][sh] + 1e-15).all()) and not bool(info['short'].any()))
        keep = cat == CAT['KEEP']
        case('keep_rows_are_C_bitwise', torch.equal(hL[keep], hC[keep]) and torch.equal(hL[cat == CAT['DEG']], hC[cat == CAT['DEG']]), 'keep %d' % int(keep.sum()))
        a, r0 = K.split(h.double(), Q64); hL64 = hL.double()
        case('lock_kept_B_hL_equals_B_h', float((hL64 @ Bm.T - h.double() @ Bm.T).abs().max()) < 1e-4 * float((h.double() @ Bm.T).abs().max()),
             '%.2g' % float((hL64 @ Bm.T - h.double() @ Bm.T).abs().max()))
        case('norm_kept', float(((hL64.norm(dim=-1) - h.double().norm(dim=-1)).abs() / h.double().norm(dim=-1)).max()) < 1e-6)
        with torch.no_grad(): o0 = head(hn(h)); oL = head(hn(hL))
        case('readout_drift_small_f32', K.drift(oL, o0)['max_abs'] < 1e-4, '%.2g' % K.drift(oL, o0)['max_abs'])
        r, nr, uC, _, _ = kernel_parts(h, dC, Qd); dl = hL64 - h.double(); comp = dl - ((dl * r).sum(-1, keepdim=True) / nr.square()) * r; cosu = (comp * uC).sum(-1) / comp.norm(dim=-1).clamp_min(1e-300)
        case('shrunk_change_lies_in_span_r_uC', bool(sh.any()) and mx((1 - cosu[sh]).abs()) < 1e-5, 'max |1 - cos| %.3g' % mx((1 - cosu[sh]).abs()))
        th_ref, un_ref, _ = K.match_theta(h, uC, Qd.double(), W, info['aB'], th_max=math.pi / 2); th_me, sh_me, _ = theta_upto(r, nr, uC, W, info['aB'], torch.full((M,), math.pi / 2, dtype=torch.float64))
        m = ~info['cat'].eq(CAT['DEG'])
        case('theta_upto_equals_match_theta_at_pi_2', float((th_ref[m] - th_me[m]).abs().max()) < 1e-12 and torch.equal(un_ref[m], sh_me[m]), '%.2g' % float((th_ref[m] - th_me[m]).abs().max()))
        hB2 = hB.clone(); hB2[5] = hC[5]; un2 = un.clone(); un2[5] = False                               # row 5: B matched exactly -> KEEP
        _, i2 = clow_rows(h, dC, Qd, W, hC, hB2, un2); case('matched_row_is_KEEP', int(i2['cat'][5]) == CAT['KEEP'])
        hB3 = hB.clone(); hB3[6] = h[6] + 1e-7 * (hC[6] - h[6]); un3 = un.clone(); un3[6] = True        # row 6: a negligible B write -> TINY
        _, i3 = clow_rows(h, dC, Qd, W, hC, hB3, un3); case('negligible_target_is_TINY', int(i3['cat'][6]) == CAT['TINY'], str(int(i3['cat'][6])))
        un4 = un.clone(); un4[5] = True; hL4, i4 = clow_rows(h, dC, Qd, W, hC, hB2, un4)               # row 5: B reached C but flagged unmatched -> FLOAT, keeps C
        case('reached_but_flagged_is_FLOAT_and_C', int(i4['cat'][5]) == CAT['FLOAT'] and torch.equal(hL4[5], hC[5]))
        case('summary_counts_add_up', sum(S['n_' + k] for k in CAT) == M and S['n_calibrated'] + S['n_not_calibrated'] == M, str(S))
        bad = h.clone(); bad[2] += 1.0
        try: clow_rows(bad, dC, Qd, W, hC, hB, un); case('refuses_C_rows_not_from_h', False)
        except RuntimeError: case('refuses_C_rows_not_from_h', True)
        case('monotone_diagnostic_runs', int(info['monotone'].sum()) >= 0 and S['non_monotone'] >= 0, 'non-monotone rows %d' % S['non_monotone'])
    except Exception as e:
        import traceback; traceback.print_exc(); case('crashed', False, '%s: %s' % (type(e).__name__, e))
    bad =[n_ for n_, g_ in ok if not g_]
    print('CLOWCORE_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True)
    return not bad


if __name__ == '__main__':
    sys.exit(0 if selftest() else 3)
