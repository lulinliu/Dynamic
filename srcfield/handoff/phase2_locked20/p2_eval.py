#!/usr/bin/env python3
"""phase2_locked20/p2_eval.py -- session 1 (2026-12-20): the fixed, independent RGB readout of PREREG_p2_eval.md applied to the Phase 2 films
(films_v1, arms A Z B C D E). New file; p2_train / p2_film are not changed. GPU only for the VAE decode of the truth and the NCC convolutions.
Everything reported is an RGB readout PROXY ('the key body moved by the time it should have'), not a judged contact outcome.
Modes: selftest (CPU synthetic; last line P2EVAL_SELFTEST_OK <n> checks) | run."""
import os, sys, json, csv, glob, hashlib, argparse, traceback, time
import numpy as np, torch
import torch.nn.functional as F_

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = DW + '/srcfield/handoff/phase2_locked20'
if HERE not in sys.path: sys.path.insert(0, HERE)
VERSION = 'phase2_locked20_eval_v1'
SELF = 'srcfield/handoff/phase2_locked20/p2_eval.py'
RUNLIST = DW + '/srcfield/handoff/session5_state/phase1_preview20/RUNLIST_v1.csv'; RUNLIST_SHA = '42c8de39c0145e71c96173f36717d8ddf067a9e597d82d128ee5e1964df75518'
S5_NATIVE = DW + '/runs/lpd-s5/phase1_preview20/genV_quick_*/V/%s/s%d/final.frames.npz'
ARMS = ('A', 'Z', 'B', 'C', 'D', 'E')
PX, TPL, WIN, NCC_MIN, MOVE_PX, CONSEC = 32, 32, 4 * 32, 0.5, 8.0, 3
F_PRE, F_LO, F_HI = 16, 17, 84
CUT_ABS, CUT_REL = 25.0, 8.0
GATE = 12
BOOT, BOOT_SEED = 10000, 20261220
PAIRS_VS = (('C', 'A'), ('C', 'Z'), ('C', 'B'), ('C', 'D'), ('E', 'C'))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def gray(fr): return fr[..., 0].astype(np.float32) * 0.299 + fr[..., 1].astype(np.float32) * 0.587 + fr[..., 2].astype(np.float32) * 0.114


def cuts(fr):
    """frames f (1..N-1) where mean |gray(f) - gray(f-1)| > max(CUT_ABS, CUT_REL * median) -> (list, diffs)"""
    g = gray(fr); d = np.abs(np.diff(g, axis=0)).reshape(len(g) - 1, -1).mean(1); thr = max(CUT_ABS, CUT_REL * float(np.median(d)))
    return [int(i) + 1 for i in np.nonzero(d > thr)[0]], d


def track(fr, qx, qy, dev='cpu'):
    """template = TPL x TPL gray patch at q (token units) in frame F_PRE; per frame zero-mean NCC peak inside +-WIN px of q ->
    (disp px (N,), peak ncc (N,)); frames <= F_PRE give 0 / 1"""
    g = torch.from_numpy(gray(fr)).to(dev); N, H, W = g.shape; cx, cy = float(qx) * PX, float(qy) * PX; h2 = TPL // 2
    x0 = int(round(min(max(cx - h2, 0), W - TPL))); y0 = int(round(min(max(cy - h2, 0), H - TPL)))
    T = g[F_PRE, y0:y0 + TPL, x0:x0 + TPL]; T0 = (T - T.mean()); tn = float(T0.norm()); n = TPL * TPL
    disp = np.zeros(N); ncc = np.ones(N)
    if tn < 1e-6: return disp, np.zeros(N), (x0, y0)                                              # flat template: nothing to track
    I = g[F_LO:].unsqueeze(1); num = F_.conv2d(I, T0[None, None]); ones = torch.ones(1, 1, TPL, TPL, device=dev)
    s1 = F_.conv2d(I, ones); s2 = F_.conv2d(I * I, ones); den = torch.sqrt((s2 - s1 * s1 / n).clamp_min(1e-6)) * tn; R = (num / den)[:, 0]     # (M, H-TPL+1, W-TPL+1)
    yy, xx = torch.meshgrid(torch.arange(R.shape[1], device=dev), torch.arange(R.shape[2], device=dev), indexing='ij')
    win = ((xx - x0).abs() <= WIN) & ((yy - y0).abs() <= WIN); R = torch.where(win[None], R, torch.full_like(R, -2.0))
    flat = R.reshape(len(R), -1); pk, ix = flat.max(1); py, px_ = ix // R.shape[2], ix % R.shape[2]
    disp[F_LO:] = torch.sqrt((px_ - x0).float() ** 2 + (py - y0).float() ** 2).cpu().numpy(); ncc[F_LO:] = pk.cpu().numpy(); return disp, ncc, (x0, y0)


def s5_global(fr):
    """session 5's whole-frame rule as they described it (rgb_check_r2.global_stats, sha 8662f738...; re-implemented here, side by side only):
    window 17..84; g(f) = mean |frame f - frame f-1| over pixels x RGB, cut if > 25; frac(f) = share of pixels whose max-channel |frame f - frame 16| > 30,
    view change if max frac > 0.5; global = cut or view"""
    x = fr.astype(np.int16); g = np.abs(x[F_LO:F_HI + 1] - x[F_LO - 1:F_HI]).reshape(F_HI - F_LO + 1, -1).mean(1)
    fr_ = (np.abs(x[F_LO:F_HI + 1] - x[F_PRE][None]).max(-1) > 30).reshape(F_HI - F_LO + 1, -1).mean(1)
    return dict(s5_cut=bool((g > 25).any()), s5_view=bool(fr_.max() > 0.5), s5_global=bool((g > 25).any() or fr_.max() > 0.5), s5_gmax=float(g.max()), s5_fracmax=float(fr_.max()))


def readout(fr, qx, qy, dev='cpu'):
    c, _ = cuts(fr); disp, ncc, _ = track(fr, qx, qy, dev); sl = slice(F_LO, F_HI + 1); ok = ncc[sl] >= NCC_MIN; big = (disp[sl] >= MOVE_PX) & ok
    run_, best = 0, 0
    for b in big: run_ = run_ + 1 if b else 0; best = max(best, run_)
    return dict(s5_global(fr), moved=bool(best >= CONSEC), max_consec=int(best), max_disp_valid=float(disp[sl][ok].max()) if ok.any() else None, visible=bool(ncc[F_LO] >= NCC_MIN),
                id_lost=bool((~ok).mean() >= 0.5), frac_low_ncc=float((~ok).mean()), cuts=c, cut_in_window=any(F_LO <= x <= F_HI for x in c), ncc_f17=float(ncc[F_LO]))


def boot_ci(v, seed=BOOT_SEED, n=BOOT):
    v = np.asarray(v, float)
    if len(v) == 0: return None
    r = np.random.default_rng(seed); m = v[r.integers(0, len(v), (n, len(v)))].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def contrasts(items, role_of, pair_of):
    """items: dict (run, seed, arm) -> dict(valid, correct) -> fix / break per comparison, per-run Δ, per-pair Δ with bootstrap CI"""
    out = {}
    for X in ARMS[1:]:
        f = b = n = 0
        for (r, s, a), it in items.items():
            if a != X: continue
            ref = items.get((r, s, 'A'))
            if not (it['valid'] and ref and ref['valid']): continue
            n += 1; f += (not ref['correct']) and it['correct']; b += ref['correct'] and (not it['correct'])
        out['%s_vs_A_item' % X] = dict(fix=int(f), brk=int(b), net=int(f - b), n_items=n)
    runs = sorted({r for r, _, _ in items})
    rate = {}
    for r in runs:
        for a in ARMS:
            v = [it['correct'] for (rr, s, aa), it in items.items() if rr == r and aa == a and it['valid']]
            rate[(r, a)] = float(np.mean(v)) if v else None
    for X, Y in PAIRS_VS:
        f = b = n = 0
        for (r, s, a), it in items.items():
            if a != X: continue
            ref = items.get((r, s, Y))
            if not (it['valid'] and ref and ref['valid']): continue
            n += 1; f += (not ref['correct']) and it['correct']; b += ref['correct'] and (not it['correct'])
        dr = {r: rate[(r, X)] - rate[(r, Y)] for r in runs if rate[(r, X)] is not None and rate[(r, Y)] is not None}
        pv = {}
        for r, d in dr.items(): pv.setdefault(pair_of[r], []).append(d)
        pm = {p: float(np.mean(v)) for p, v in pv.items() if len(v) == 2}
        out['%s_vs_%s' % (X, Y)] = dict(item_fix=int(f), item_brk=int(b), item_net=int(f - b), n_items=n, per_run_delta=dr, per_pair_delta=pm, n_pairs=len(pm),
                                        mean_pair_delta=float(np.mean(list(pm.values()))) if pm else None, ci95_pair=boot_ci(list(pm.values())),
                                        pairs_pos=sum(1 for v in pm.values() if v > 0), pairs_neg=sum(1 for v in pm.values() if v < 0))
    out['rates'] = {'%s|%s' % k: v for k, v in rate.items()}
    return out


def selftest():
    ok = []

    def case(name, g_, info=''):
        ok.append((name, bool(g_))); print('%s %s %s' % ('ok' if g_ else 'FAIL', name, info), flush=True)
    rng = np.random.default_rng(0); N, H, W = 107, 384, 672
    bg = rng.integers(40, 90, (H, W, 3)).astype(np.uint8)
    def clip(path_fn, cut_at=None):
        fr = np.repeat(bg[None], N, 0).copy()
        for f in range(N):
            x, y = path_fn(f)
            if x is None: continue
            fr[f, y - 16:y + 16, x - 16:x + 16] = 0; fr[f, y - 8:y + 8, x - 8:x + 8] = 255; fr[f, y - 16:y - 8, x - 16:x] = 160
        if cut_at is not None: fr[cut_at:] = 255 - fr[cut_at:]
        return fr
    qx, qy = 10.0, 6.0; X0, Y0 = int(qx * PX), int(qy * PX)
    still = readout(clip(lambda f: (X0, Y0)), qx, qy)
    case('static_body_not_moved', not still['moved'] and still['visible'] and not still['id_lost'] and not still['cuts'], json.dumps(still))
    mv = readout(clip(lambda f: (X0 + max(0, f - 30) * 2 if f < 70 else X0 + 80, Y0)), qx, qy)
    case('moving_body_moved', mv['moved'] and mv['max_disp_valid'] >= 40, json.dumps(mv))
    jit = readout(clip(lambda f: (X0 + (3 if f % 2 else 0), Y0)), qx, qy)
    case('jitter_3px_not_moved', not jit['moved'], json.dumps(jit))
    gone = readout(clip(lambda f: (X0, Y0) if f < 20 else (None, None)), qx, qy)
    case('vanished_body_id_lost', gone['id_lost'], json.dumps(gone))
    ct = readout(clip(lambda f: (X0, Y0), cut_at=24), qx, qy)
    case('cut_detected_at_24', 24 in ct['cuts'] and ct['cut_in_window'] and ct['s5_global'] and not still['s5_global'], str(ct['cuts']))
    items = {}; pair_of = {}; role = {}
    for p in range(3):
        for k, rl in enumerate(('collision', 'near_miss')):
            r = 'r%d%d' % (p, k); pair_of[r] = 'P%d' % p; role[r] = rl
            for s in range(3):
                for a in ARMS:
                    items[(r, s, a)] = dict(valid=True, correct=(a in ('C', 'E')) or (rl == 'near_miss'))
    c = contrasts(items, role, pair_of)
    case('contrasts_C_vs_A', c['C_vs_A_item']['fix'] == 9 and c['C_vs_A_item']['brk'] == 0 and abs(c['C_vs_A']['mean_pair_delta'] - 0.5) < 1e-12 and c['C_vs_A']['n_pairs'] == 3, json.dumps(c['C_vs_A_item']))
    case('contrasts_E_vs_C_zero', c['E_vs_C']['item_net'] == 0 and c['E_vs_C']['mean_pair_delta'] == 0)
    items[('r00', 0, 'A')]['valid'] = False; c2 = contrasts(items, role, pair_of)
    case('invalid_reference_excluded', c2['C_vs_A_item']['n_items'] == c['C_vs_A_item']['n_items'] - 1)
    case('boot_ci_deterministic', boot_ci([0.1, 0.2, 0.3]) == boot_ci([0.1, 0.2, 0.3]))
    bad = [n for n, g_ in ok if not g_]
    print('P2EVAL_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def read_mp4(path):
    import av
    c = av.open(path)
    try: return np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)])
    finally: c.close()


def run(films, out):
    import p2_train as PT
    t0 = time.time()
    if sha256_file(RUNLIST) != RUNLIST_SHA: raise RuntimeError('RUNLIST_v1.csv is not the pinned file')
    rl = [r for r in csv.DictReader(open(RUNLIST)) if r['role'] in ('collision', 'near_miss')]
    role = {r['run']: r['role'] for r in rl}; pair_of = {r['run']: r['pair'] for r in rl}; q = {r['run']: (float(r['key_qx']), float(r['key_qy'])) for r in rl}
    pairs = sorted(glob.glob(os.path.join(films, 'pairs', '*.json'))); recs = [json.load(open(p)) for p in pairs]
    recs = [r for r in recs if r['run'] in role]
    PT.EXTRA.clear(); PT.EXTRA.update({'__main__': SELF, 'p2_train': PT.SELF, 'film': 'srcfield/handoff/session5_state/clean_film_v2/film.py', 'p2_core': 'srcfield/handoff/phase2_locked20/p2_core.py',
                                       'backloss_check': 'srcfield/handoff/backloss_check_v1/backloss_check.py'})
    FM, TS, rd, data, model, allp, iso, meta = PT.setup(); dev = model.dev
    truth = {}; mism = []
    for run in sorted({r['run'] for r in recs}):
        iso(run)
        with TS.Role(data, 'fm'):
            x = torch.cat([TS.CFT.assert_state_input(data.prefix_rows(run), torch).float(), data.future_rows(run).float()], 0).to(dev)
        fr = FM.as_uint8(model.rig.decode(x)); truth[run] = readout(fr, *q[run], dev=dev)
        truth[run]['label_reproduced'] = truth[run]['moved'] == (role[run] == 'collision') and not truth[run]['cut_in_window'] and truth[run]['visible']
        print('P2E_TRUTH %s %s moved %s consec %d maxdisp %s visible %s cuts %s -> reproduced %s' % (run, role[run], truth[run]['moved'], truth[run]['max_consec'], truth[run]['max_disp_valid'],
              truth[run]['visible'], truth[run]['cuts'], truth[run]['label_reproduced']), flush=True); fr = x = None
    n_rep = sum(1 for v in truth.values() if v['label_reproduced']); gate = n_rep >= GATE
    items = {}; rows = []; s5 = []
    for r in recs:
        run, s = r['run'], r['seed']
        for a in ARMS:
            f = r['arms'][a]['files']; p = os.path.join(films, 'clips', f['mp4'])
            if sha256_file(p) != f['mp4_sha256']: mism.append(f['mp4']); continue
            fr = read_mp4(p); ro = readout(fr, *q[run], dev=dev)
            valid = (not ro['cut_in_window']) and ro['visible'] and truth[run]['label_reproduced']; correct = ro['moved'] == (role[run] == 'collision')
            items[(run, s, a)] = dict(valid=valid, correct=correct)
            reason = 'ok' if valid else ('truth_not_reproduced' if not truth[run]['label_reproduced'] else ('shot_cut' if ro['cut_in_window'] else 'not_visible'))
            rows.append(dict(run=run, pair=pair_of[run], role=role[run], seed=s, arm=a, moved=ro['moved'], correct=correct, valid=valid, invalid_reason=reason, max_consec=ro['max_consec'],
                             max_disp_px=ro['max_disp_valid'], id_lost=ro['id_lost'], id_lost_vs_truth=ro['id_lost'] and not truth[run]['id_lost'], frac_low_ncc=round(ro['frac_low_ncc'], 4),
                             cuts=' '.join(map(str, ro['cuts'])), cut_in_window=ro['cut_in_window'], ncc_f17=round(ro['ncc_f17'], 4), s5_cut=ro['s5_cut'], s5_view=ro['s5_view'],
                             s5_global=ro['s5_global'], s5_gmax=round(ro['s5_gmax'], 3), s5_fracmax=round(ro['s5_fracmax'], 4)))
            if a == 'A' and s == 0:
                cand = sorted(glob.glob(S5_NATIVE % (run, 0)))
                if cand:
                    z = np.load(cand[-1])['frames']; s5.append(dict(run=run, s5_file=os.path.relpath(cand[-1], DW), frames_sha_equal=hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest() == f['frames_sha256']))
            fr = None
    C = contrasts(items, role, pair_of)
    cov = {a: dict(n=sum(1 for x in rows if x['arm'] == a), valid=sum(1 for x in rows if x['arm'] == a and x['valid']),
                   by_reason={k: sum(1 for x in rows if x['arm'] == a and x['invalid_reason'] == k) for k in ('truth_not_reproduced', 'shot_cut', 'not_visible')},
                   id_lost=sum(1 for x in rows if x['arm'] == a and x['id_lost']), id_lost_vs_truth=sum(1 for x in rows if x['arm'] == a and x['id_lost_vs_truth']),
                   any_cut=sum(1 for x in rows if x['arm'] == a and x['cuts']), s5_global=sum(1 for x in rows if x['arm'] == a and x['s5_global'])) for a in ARMS}
    rec = dict(version=VERSION, prereg='PREREG_p2_eval.md', proxy='RGB readout proxy (key body moved by offset 68), not a judged contact outcome; 14 runs are M141-seen (exploration)',
               truth=truth, truth_reproduced=n_rep, truth_runs=len(truth), reliability_gate=dict(need=GATE, passed=gate),
               net_correction=C if gate else 'NOT DETERMINABLE: the readout reproduces the label on %d / %d decoded truths (< %d); no latent / pixel substitute' % (n_rep, len(truth), GATE),
               contrasts_descriptive_even_if_gate_failed=C, coverage=cov, mp4_sha_mismatch=mism, s5_native_check=s5, n_pairs_json=len(recs),
               self_sha256=sha256_file(os.path.join(DW, SELF)), runlist_sha256=RUNLIST_SHA, sec=round(time.time() - t0, 1), job=os.environ.get('SLURM_JOB_ID'))
    jid = os.environ.get('SLURM_JOB_ID', 'local'); os.makedirs(out, exist_ok=True)
    PT.write_csv(os.path.join(out, 'eval_items_%s.csv' % jid), rows)
    p = os.path.join(out, 'eval_%s.json' % jid)
    with open(p, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    ok = not mism and len(recs) > 0
    print('P2E_DONE %s pairs=%d truth_reproduced=%d/%d gate=%s sha256=%s' % ('OK' if ok else 'CHECK_FAILED', len(recs), n_rep, len(truth), gate, sha256_file(p)), flush=True); return ok


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'run')); ap.add_argument('--films'); ap.add_argument('--out')
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try: return 0 if run(a.films, a.out) else 8
    except Exception as e:
        traceback.print_exc(); print('P2E_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
