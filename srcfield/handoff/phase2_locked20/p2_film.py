#!/usr/bin/env python3
"""phase2_locked20/p2_film.py -- session 1 (2026-12-20): Phase 2 five-arm fork films on M141 V step 200 (1542948), with the TRAINED correctors of
p2_train.py (correctors.pt, sha256 pinned on the command line). Inference only; no model update; train / dev runs only (never test / ho1).

Per (run, seed i): the film-v2 state (FILM_TAG permutation, mirror noise, prefix rows, geometry A rows, carriers B0); sample noise
TS.u32('dw20p12', 'sample', run, str(i)) (session 5's Phase-1 convention). ONE pure-noise self-sampled trajectory with the native rows up to the fork
(mid = step 15 of 30); the native forward of the fork step gives the model's own x0_hat (detached) -> read-back e at every written row's ph_ref
position (never the true future). From the SAME snapshot state, the SAME sample noise / held context / state, every arm runs steps 15..29:
  A  native rows (continuation bit-identical to h3rig.Rig.sample: checked on the first (run, seed))
  Z  control: the SAME path as C (rotate -> U_R -> rows) with theta = 0, i.e. no intended change; separates the path's own float effect from C
     (reported apart from the repeat floor = the native fork forward computed twice on the same input)
  B  random restricted: seeded random u in ker [1; W_head diag(gamma)], _|_ r, theta per row matched so |W_R (h_B - h)| = |W_R (h_C - h)| (balanced to C)
  C  restricted correct read-back: p2_core.rotate(h, K_C(h, e, sigma))
  D  the same K_C, the same moment, the read-back of ANOTHER body (e deranged among rows of the same k)
  E  free correct read-back: h + K_E(h, e, sigma) (no lock)
Each arm -> decoded mp4 (+ frames sha256) and its final future latents (.latents.npz; no lossless frames: shared scratch 98 % full); read-out drift on the real head per arm (B / C / D locked, E free), written / bf16 carrier change.
Evaluation AFTER all arms of the run are generated (audited 'fm' role, evaluation only; the generation never sees it): the true future latents of
the run. Per body (written rows at ph_ref positions, bilinear): latent error of each arm vs the truth and of the static baseline (last context latent
held); right = error below the static baseline; fix = A wrong -> arm right, break = A right -> arm wrong. Also object-region response vs A, background
error (tokens > 2 token units from every written position of that latent: false motion proxy) and a vanish score (cosine to the body's prefix
appearance, truth minus arm). All of these are PROXIES on latents, not judged film outcomes.
Modes: selftest (CPU synthetic; last line P2FILM_SELFTEST_OK <n> checks) | run (GPU)."""
import os, sys, json, time, gc, csv, hashlib, argparse, traceback
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; HERE = DW + '/srcfield/handoff/phase2_locked20'
for p in (DW + '/srcfield/lpd', S5, S5 + '/clean_train_short_v1', S5 + '/clean_film_v2', DW + '/srcfield/handoff/backloss_check_v1', HERE):
    if p not in sys.path: sys.path.insert(0, p)
import p2_core as K
import backloss_check as BC
import p2_train as PT
VERSION = 'phase2_locked20_film_v1'
SELF = 'srcfield/handoff/phase2_locked20/p2_film.py'
TAG = PT.TAG; SEED_TAG = 'dw20p12'
OUT_ROOT = DW + '/runs/lpd-s5/phase2_locked20/'
NC, NL, P, NK, GH, GW = 5, 32, 252, 28, 12, 21
NFU = NL - NC
STEPS, FORK = PT.STEPS, PT.FORK
ARMS = ('A', 'Z', 'B', 'C', 'D', 'E')
BG_DIST = 2.0
EXTRA = dict(PT.EXTRA, __main__=SELF, p2_train='srcfield/handoff/phase2_locked20/p2_train.py')


def sha256_file(p): return PT.sha256_file(p)


def frames_sha(fr): return hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest()


# ---------------------------------------------------------------- pure evaluation parts (selftest)
def bg_mask(ki, x, y, dist=BG_DIST):
    """(NFU, GH, GW) bool: tokens farther than dist (Chebyshev, token units, token centre c + .5) from every written row position of that latent"""
    m = torch.ones(NFU, GH, GW, dtype=torch.bool); cx = torch.arange(GW).float() + 0.5; cy = torch.arange(GH).float() + 0.5
    for k, xx, yy in zip(ki.cpu().tolist(), x.cpu().float().tolist(), y.cpu().float().tolist()):
        near = ((cx[None, :] - xx).abs() <= dist) & ((cy[:, None] - yy).abs() <= dist); m[k - 1] &= ~near
    return m


def body_eval(G, T, S, A, app, bi, ki, x, y):
    """future rows G (arm), T (truth), S (static baseline), A (arm A), each (NFU P, C); app (nb, C) prefix appearance per body -> per-body dict lists"""
    g, t, s, a = (BC.bilinear_read(Z, ki, x, y).double() for Z in (G, T, S, A))
    eg = (g - t).square().mean(-1); es = (s - t).square().mean(-1); resp = (g - a).square().mean(-1) / a.square().mean(-1).clamp_min(1e-12)
    cos = lambda u, v: (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-12)
    ap = app.double()[bi]; van = cos(t, ap) - cos(g, ap); out = {}
    for b in sorted(set(bi.tolist())):
        m = bi == b; out[b] = dict(n_rows=int(m.sum()), err=float(eg[m].mean()), err_static=float(es[m].mean()), resp=float(resp[m].mean()), vanish=float(van[m].mean()))
        out[b]['right'] = out[b]['err'] < out[b]['err_static']
    return out


def bg_eval(G, T, A, mask):
    g, t, a = (Z.reshape(NFU, GH, GW, -1).double() for Z in (G, T, A)); m = mask
    if not bool(m.any()): return dict(bg_err=None, bg_change_vs_A=None, n_bg=0)
    return dict(bg_err=float((g - t).square().mean(-1)[m].mean()), bg_change_vs_A=float((g - a).square().mean(-1)[m].mean() / a.square().mean(-1)[m].mean().clamp_min(1e-12)), n_bg=int(m.sum()))


def fix_break(rows):
    """rows: dicts with right_A, right (per body) -> counts"""
    fx = sum(1 for r in rows if not r['right_A'] and r['right']); br = sum(1 for r in rows if r['right_A'] and not r['right'])
    return dict(fix=fx, brk=br, net=fx - br, A_wrong=sum(1 for r in rows if not r['right_A']), A_right=sum(1 for r in rows if r['right_A']), n=len(rows))


def selftest():
    ok = [('p2_train_selftest', PT.selftest())]

    def case(name, g_, info=''):
        ok.append((name, bool(g_))); print('%s %s %s' % ('ok' if g_ else 'FAIL', name, info), flush=True)
    g = torch.Generator().manual_seed(3)
    ki = torch.tensor([1, 1, 5]); x = torch.tensor([3.5, 10.5, 20.0]); y = torch.tensor([2.5, 6.5, 11.0]); m = bg_mask(ki, x, y)
    case('bg_mask_excludes_near_tokens', not bool(m[0, 2, 3]) and not bool(m[0, 4, 1]) and bool(m[0, 2, 6]) and bool(m[1, 2, 3]) and not bool(m[4, 11, 20]) and bool(m[4, 0, 0]))
    T = torch.randn(NFU * P, 8, generator=g); S = torch.randn(NFU * P, 8, generator=g); bi = torch.tensor([0, 0, 1])
    app = torch.randn(2, 8, generator=g)
    ev = body_eval(T.clone(), T, S, T.clone(), app, bi, ki, x, y)
    case('perfect_arm_is_right_zero_err', all(v['right'] and v['err'] == 0 and abs(v['vanish']) < 1e-12 and v['resp'] == 0 for v in ev.values()))
    ev2 = body_eval(S.clone(), T, S, T.clone(), app, bi, ki, x, y)
    case('static_copy_is_not_right', all(not v['right'] for v in ev2.values()))
    rows = [dict(right_A=False, right=True), dict(right_A=True, right=False), dict(right_A=True, right=True), dict(right_A=False, right=True)]
    case('fix_break_counts', fix_break(rows) == dict(fix=2, brk=1, net=1, A_wrong=2, A_right=2, n=4))
    bg = bg_eval(T, T, T, m); case('bg_eval_zero_on_truth', bg['bg_err'] == 0 and bg['bg_change_vs_A'] == 0 and bg['n_bg'] > 0)
    bad = [n for n, g_ in ok if not g_]
    print('P2FILM_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- GPU
def setup_film():
    import film as FM
    TS = FM.TS; PT.EXTRA.clear(); PT.EXTRA.update(EXTRA)                                           # the audit allow-list of this entry point
    return PT.setup()


def arm_rows(model, Ks, S_, e, sigma, Qd, Q64, W, Bm, run, i):
    """-> {arm: (h_arm float32, info)}"""
    h = S_['h']; out = {'A': (h, {})}
    with torch.no_grad():
        dC = Ks['C'](h, e, sigma); hC, iC = K.rotate(h, dC, Qd); out['C'] = (hC, dict(theta_mean=float(iC['theta'].mean()), degenerate=int(iC['degenerate'].sum())))
        hZ, iZ = K.rotate(h, dC, Qd, theta=torch.zeros(len(h), dtype=torch.float64, device=h.device))      # Z: the SAME path as C with theta = 0
        out['Z'] = (hZ, dict(theta_mean=0.0, h_bitwise_equal=bool(torch.equal(hZ, h)), h_max_abs_diff=float((hZ.double() - h.double()).abs().max())))
        midx, stay = BC.derange_within(S_['R']['ki'], PT.u32(TAG, 'mismatch', run, str(i))); dD = Ks['C'](h, e[midx], sigma); hD, iD = K.rotate(h, dD, Qd)
        out['D'] = (hD, dict(theta_mean=float(iD['theta'].mean()), degenerate=int(iD['degenerate'].sum()), rows_left_in_place=int(stay)))
        hE = h + Ks['E'](h, e, sigma); out['E'] = (hE, {})
        g = torch.Generator().manual_seed(PT.u32(TAG, 'armB', run, str(i))); dB = K.random_dirs(len(h), h.shape[1], g, h.device); _, iB0 = K.rotate(h, dB, Qd)
        tgt = K.written_delta(W, hC, h); thB, un, ach = K.match_theta(h, iB0['u'], Q64, W, tgt); hB, iB = K.rotate(h, dB, Qd, theta=thB)
        out['B'] = (hB, dict(theta_mean=float(thB.mean()), unmatched=int(un.sum()), match_rel_max=float(((K.written_delta(W, hB, h) - tgt).abs() / tgt.clamp_min(1e-30)).max()),
                             degenerate=int(iB['degenerate'].sum())))
    return out


def run_films(runs, seeds, out, corr_path, corr_sha, write_video):
    FM, TS, rd, data, model, allp, iso, meta = setup_film(); dig0 = model.digests(); sp = model.sp; t0 = time.time()
    Ks = {}
    if corr_path == 'INIT':                                                                        # PLUMBING ONLY: the training's initial (untrained) correctors
        if not os.path.basename(out.rstrip('/')).startswith('plumb_'): raise RuntimeError('INIT correctors only into a plumb_* folder')
        for k in ('C', 'E'): Ks[k] = K.Corrector(alpha=0.05, seed=PT.u32(TAG, 'init', k), use_e=PT.KINDS[k]['use_e']).to(model.dev).eval()
    else:
        if sha256_file(corr_path) != corr_sha: raise RuntimeError('correctors.pt is not the pinned file')
        ck = torch.load(corr_path, map_location='cpu')
        for k in ('C', 'E'):
            m = K.Corrector(use_e=PT.KINDS[k]['use_e']); m.load_state_dict(ck['state'][k]); Ks[k] = m.to(model.dev).eval()
    for m in Ks.values():
        for p in m.parameters(): p.requires_grad_(False)
    labels = {r: iso(r) for r in runs}
    Bm = K.lock_matrix(sp.head.weight, sp.hn.weight); Q64, rk, _ = K.row_basis(Bm); Q64 = Q64.to(model.dev); Qd = Q64.float(); W = model.inj.U.weight.detach()
    Rf = lambda video, audio, sv, sa, Rr: model.R(video, audio, sv, sa, Rr, None, False)
    os.makedirs(os.path.join(out, 'clips'), exist_ok=True); os.makedirs(os.path.join(out, 'pairs'), exist_ok=True)
    body_rows, pair_recs, checked_A = [], [], False
    print('P2F_START runs %s seeds %s lock rank %d correctors %s' % (runs, seeds, rk, corr_sha[:16]), flush=True); data.take()
    for run in runs:
        for i in seeds:
            tp = time.time(); name0 = '%s__s%d' % (run, i)
            if os.path.lexists(os.path.join(out, 'pairs', name0 + '.json')): raise FileExistsError(name0)
            with torch.no_grad():
                S_ = PT.state_rows(FM, TS, model, data, run); R = S_['R']; h = S_['h']; bi, ki = R['bi'], R['ki']
                x0c = TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(model.dev)
                gen = torch.Generator(device=model.dev); gen.manual_seed(TS.u32(SEED_TAG, 'sample', run, str(i))); S = PT.Sampler(model.rig, x0c, gen)
                x = S.run(Rf, S.start(), 0, FORK, R); xs = x.clone(); pvA = S.forward(Rf, x, FORK, R); sig = S.sig[FORK]
                pvA2 = S.forward(Rf, xs.clone(), FORK, R)                                          # repeat floor: the same input, unchanged rows, forward again
                rep = dict(bitwise_equal=bool(torch.equal(pvA2, pvA)), rel=float((pvA2[NC * P:] - pvA[NC * P:]).double().norm() / pvA[NC * P:].double().norm())); pvA2 = None
                xh = BC.x0_hat(x[NC * P:], pvA[NC * P:], sig).detach(); e = BC.bilinear_read(xh, ki, S_['x'], S_['y']).float()
                rows = arm_rows(model, Ks, S_, e, sig, Qd, Q64, W, Bm, run, i); o0 = sp.head(sp.hn(h)); finals, recs = {}, {}
                for arm in ARMS:
                    ha, info = rows[arm]; Ra = R if arm == 'A' else BC.with_add(R, model.inj.U(ha.float())); xa = xs.clone()
                    pv1 = pvA if arm == 'A' else S.forward(Rf, xa, FORK, Ra)                          # the fork step's forward (S.run's own order)
                    nxt = float((pv1[NC * P:] - pvA[NC * P:]).double().norm() / pvA[NC * P:].double().norm()); S.update(xa, FORK, pv1); pv1 = None
                    xa = S.run(Rf, xa, FORK + 1, STEPS, Ra)
                    if not bool(torch.isfinite(xa).all()): raise ValueError('non-finite sample %s %s' % (name0, arm))
                    xa[:NC * P] = x0c; finals[arm] = xa
                    recs[arm] = dict(info, next_step_rel=nxt, dh_rel=float((ha.double() - h.double()).norm() / h.double().norm()), readout=K.drift(sp.head(sp.hn(ha.float())), o0),
                                     write_rel=float((Ra['add'] - R['add']).double().norm() / R['add'].double().norm()), carrier_bf16=BC.cdelta(BC.carrier(model, xs, Ra), BC.carrier(model, xs, R)))
                if not checked_A:
                    gen2 = torch.Generator(device=model.dev); gen2.manual_seed(TS.u32(SEED_TAG, 'sample', run, str(i)))
                    def fwd(video, audio, sv, sa, grad=False): return model.R(video, audio, sv, sa, R, None, False), None
                    model.rig.forward = fwd
                    try: xref = model.rig.sample(x0c, gen2, STEPS)
                    finally: del model.rig.forward
                    recs['A']['equals_rig_sample'] = bool(torch.equal(finals['A'], xref)); checked_A = True; xref = None
            frames = {}
            for arm in ARMS:
                if write_video:
                    fr = FM.as_uint8(model.rig.decode(finals[arm])); nm = '%s__%s' % (name0, arm); frames[arm] = fr
                    lp = os.path.join(out, 'clips', nm + '.latents.npz'); np.savez_compressed(lp, future=finals[arm][NC * P:].cpu().numpy())    # shared scratch 98 % full: latents, not frames
                    recs[arm]['files'] = dict(mp4=nm + '.mp4', mp4_sha256=FM.write_mp4(os.path.join(out, 'clips', nm + '.mp4'), fr), frames_sha256=frames_sha(fr), latents_npz=nm + '.latents.npz',
                                              latents_npz_sha256=sha256_file(lp))
            if write_video:
                for arm in ARMS[1:]:
                    d = np.abs(frames[arm].astype(np.int16) - frames['A'].astype(np.int16)).reshape(len(frames['A']), -1).mean(1); recs[arm]['rgb_mae_vs_A_gen'] = float(d[17:].mean())
            frames = None
            with TS.Role(data, 'fm'):                                                              # evaluation only: after every arm of this (run, seed) exists
                T = data.future_rows(run).float().to(model.dev)
            Sst = x0c[(NC - 1) * P:NC * P].repeat(NFU, 1); app = BC.bilinear_read(x0c[(NC - 1) * P:NC * P].repeat(NFU, 1), torch.ones(S_['B'], dtype=torch.long, device=model.dev),
                                                                                  S_['e']['q'][:, 0].float() + 0.0, S_['e']['q'][:, 1].float())
            mask = bg_mask(ki, S_['x'], S_['y']).to(model.dev); evA = body_eval(finals['A'][NC * P:], T, Sst, finals['A'][NC * P:], app, bi, ki, S_['x'], S_['y'])
            for arm in ARMS:
                ev = body_eval(finals[arm][NC * P:], T, Sst, finals['A'][NC * P:], app, bi, ki, S_['x'], S_['y']); recs[arm]['bg'] = bg_eval(finals[arm][NC * P:], T, finals['A'][NC * P:], mask)
                recs[arm]['bodies'] = {str(b): v for b, v in ev.items()}
                for b, v in ev.items():
                    body_rows.append(dict(run=run, label=labels[run], seed=i, arm=arm, body=b, n_rows=v['n_rows'], err=v['err'], err_static=v['err_static'], err_A=evA[b]['err'],
                                          right=v['right'], right_A=evA[b]['right'], resp_vs_A=v['resp'], vanish=v['vanish'], bg_err=recs[arm]['bg']['bg_err'], bg_change_vs_A=recs[arm]['bg']['bg_change_vs_A']))
            T = None
            pr = dict(version=VERSION, run=run, label=labels[run], seed=i, seed_value=TS.u32(SEED_TAG, 'sample', run, str(i)), fork_step=FORK, fork_sigma=sig, n_rows=int(len(bi)), B=S_['B'],
                      e_std=float(e.std()), repeat_floor=rep, arms=recs, sec=round(time.time() - tp, 1))
            with open(os.path.join(out, 'pairs', name0 + '.json'), 'w') as f: json.dump(pr, f, indent=1, sort_keys=True)
            pair_recs.append(pr); finals = None; gc.collect(); torch.cuda.empty_cache()
            print('P2F_PAIR %s s%d (%.0fs) repeat %s | %s' % (run, i, pr['sec'], rep['bitwise_equal'], ' '.join('%s ro %.2g w %.3g nx %.3g rgb %s' % (a, recs[a]['readout']['max_abs'], recs[a]['write_rel'], recs[a]['next_step_rel'],
                  '%.2f' % recs[a]['rgb_mae_vs_A_gen'] if 'rgb_mae_vs_A_gen' in recs[a] else '-') for a in ARMS)), flush=True)
    summ = {}
    for arm in ARMS[1:]:
        rr = [r for r in body_rows if r['arm'] == arm]; fb = fix_break(rr); per_run = {}
        for r in rr: per_run.setdefault(r['run'], []).append(r['err'] - r['err_A'])
        pm = {k: float(np.mean(v)) for k, v in per_run.items()}
        summ[arm] = dict(fb, mean_derr=float(np.mean([r['err'] - r['err_A'] for r in rr])) if rr else None, runs_better=sum(1 for v in pm.values() if v < 0), runs_worse=sum(1 for v in pm.values() if v > 0),
                         per_run_mean_derr=pm, mean_resp=float(np.mean([r['resp_vs_A'] for r in rr])) if rr else None, mean_vanish_minus_A=None)
    ra = data.take(); state_future = [m for m in ra['calls'].get('state', {}) if m in ('future_rows', 'object_loss')]
    checks = dict(repeat_floor_zero=all(p['repeat_floor']['bitwise_equal'] for p in pair_recs), model_unchanged=model.digests() == dig0, no_future_in_state_role=not state_future, A_equals_rig_sample=all(p['arms']['A'].get('equals_rig_sample', True) for p in pair_recs),
                  locked_Z_B_C_D=all(p['arms'][a]['readout']['max_abs'] < 1e-3 for p in pair_recs for a in ('Z', 'B', 'C', 'D')), B_matched=all(p['arms']['B']['match_rel_max'] < 1e-4 for p in pair_recs if p['arms']['C']['write_rel'] > 0))
    rec = dict(version=VERSION, label=('PLUMBING ONLY (untrained init correctors; no effect claimed)' if corr_path == 'INIT' else 'Phase 2 fork films (proxy metrics on latents; see docstring)'), runs=runs, seeds=seeds, fork_step=FORK, summary=summ, checks=checks, ok=all(checks.values()),
               correctors=dict(path=corr_path, sha256=corr_sha), read_audit=ra, ckpt=dict(path=meta['ckpt'], sha256=meta['ckpt_sha']), imports=meta['imports'],
               self_sha256=sha256_file(os.path.join(DW, SELF)), sec=round(time.time() - t0, 1), peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'))
    jid = os.environ.get('SLURM_JOB_ID', 'local'); PT.write_csv(os.path.join(out, 'bodies_%s.csv' % jid), body_rows)
    p = os.path.join(out, 'film_%s.json' % jid)
    with open(p, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    print('P2F_DONE %s pairs=%d checks %s summary %s sha256=%s' % ('OK' if rec['ok'] else 'CHECK_FAILED', len(pair_recs), json.dumps(checks, sort_keys=True),
          json.dumps({a: {k: summ[a][k] for k in ('fix', 'brk', 'net', 'runs_better', 'runs_worse')} for a in summ}), sha256_file(p)), flush=True)
    return rec['ok']


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'run')); ap.add_argument('--out'); ap.add_argument('--runs', nargs='*'); ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2])
    ap.add_argument('--correctors'); ap.add_argument('--correctors-sha'); ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)): print('P2F_REFUSED out must be under %s' % OUT_ROOT); return 7
        if not a.runs or not a.correctors or not a.correctors_sha or (len(a.correctors_sha) != 64 and a.correctors != 'INIT'): print('P2F_REFUSED need --runs, --correctors, --correctors-sha (64 hex)'); return 7
        os.makedirs(a.out, exist_ok=True); return 0 if run_films(a.runs, a.seeds, a.out, a.correctors, a.correctors_sha, not a.no_video) else 8
    except Exception as e:
        traceback.print_exc(); print('P2F_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
