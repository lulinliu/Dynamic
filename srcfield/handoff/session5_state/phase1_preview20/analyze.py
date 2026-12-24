#!/usr/bin/env python3
"""phase1_preview20/analyze.py -- session 5 (2026-12-20): Phase 1 read-out. CPU only (numpy, torch CPU for the reused bilinear read; av for the
draft mp4s). Reads the generation folders (preview_gen.py), the RGB check (rgb_check.py) and -- as EVALUATION labels only -- the geometry labels.

Unit = (run, seed, body, capture). Bodies = all matched prefix bodies of the run with q in frame (margin 0.5) and >= 1 written row; others are
listed as missing (never dropped from the tables).
Labels (all per unit; proxies and the final film kept apart):
  truth_moved     cls > 0 (simulator, > 0.25 token by offset 68)                                     [truth]
  plan_departs    max_{k <= k68} |ph_ref(k) - q| > 0.25 token (the plan = geometry-A positions)        [plan]
  plan_wrong      plan_departs != truth_moved                                                         [(a) launch / departure error of the plan]
  film_departed   RGB check on the FINAL film (validated detector: radius, tau from rgb_check.json)    [final film]
  exec_fail       film_departed != truth_moved; missed = truth moved and film not; false = truth still and film moved  [(b)]
  draft_S         the same RGB statistic on the decoded draft at the capture                          [proxy]
Feature blocks (equal capacity: every probe = plan block + one 8-d block):
  plan            PCA8(mean h of the body's written rows) + kin_raw (10: prefix history / 2, q / (21, 12)) + ph_ref displacement at k = 9, 27 (4)
                  + sigma of the capture (1)                                                         (seed-independent)
  +null           8 seeded Gaussian dims (the capacity control of the plan-only probe)
  +e_correct      PCA8(read-back summary): e = bilinear read of x0_hat at the body's own write positions (backloss_check.bilinear_read), mean
                  over the body's rows and over its rows k >= 14 (192 -> 8)
  +e_wrong_obj    the same summary of ANOTHER body of the same run / seed / capture (seeded derangement of the bodies)
  +e_other_noise  the same body / capture, read back from ANOTHER seed's trajectory (seed (i + 1) mod n)
PCAs and standardisation are fitted on the training units of each fold only.
Probes: L2 logistic regression (IRLS) for binary targets; ridge for the residual target. Outer folds = leave one PAIR out (both runs of a pair
held out together); the penalty from {0.1, 1, 10, 100} by an inner leave-one-pair-out on the training pairs (log loss). Comparison on the pooled
held-out predictions, paired by unit; uncertainty = 2000 bootstrap resamples of the PAIRS (percentile 95%). Within-body concordance for the
execution targets: among bodies whose outcome differs across seeds, the share of (departed, not departed) seed pairs ranked correctly.
Residual target (a): r = true displacement at offset 68 (D) - ph_ref displacement at the latent of offset 68; R^2 of the held-out prediction.
Outputs (new folder): units.csv (one row per unit, sanitised: run names, body ids, numbers; no paths), missing.csv, summary.json.
Modes: selftest | run --gen <folders...> --rgb <rgb folder> --out <new folder>."""
import os, sys, json, csv, hashlib, argparse, traceback, itertools
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; PD_ = S5 + '/phase1_preview20'
VERSION = 'phase1_preview20/analyze_v1'
LAMS = (0.1, 1.0, 10.0, 100.0)
NPC, NBOOT, MARGIN, KSPLIT = 8, 2000, 0.5, 14
CAPS = ('s1_06', 's1_15', 'early', 's1_24', 'mid', 'late')
FSETS = ('plan+null', 'plan+e_correct', 'plan+e_wrong_obj', 'plan+e_other_noise')
OUT_ROOT = DW + '/runs/lpd-s5/phase1_preview20/'


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- statistics
def auc(s, y):
    s, y = np.asarray(s, np.float64), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg): return None
    a = np.concatenate([pos, neg]); u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True); start = np.cumsum(cnt) - cnt   # average ranks (ties)
    rk = (start + (cnt + 1) / 2.0)[inv]
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def logit_fit(X, y, lam, iters=50):
    """L2 logistic regression by IRLS (intercept unpenalised) -> w (d + 1,)"""
    Xa = np.concatenate([np.ones((len(X), 1)), X], 1); w = np.zeros(Xa.shape[1]); Lm = lam * np.eye(Xa.shape[1]); Lm[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xa @ w, -30, 30))); g = Xa.T @ (p - y) + Lm @ w; Hm = (Xa * (p * (1 - p))[:, None]).T @ Xa + Lm + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(Hm, g); w -= step
        if np.abs(step).max() < 1e-9: break
    return w


def logit_pred(w, X): return 1 / (1 + np.exp(-np.clip(np.concatenate([np.ones((len(X), 1)), X], 1) @ w, -30, 30)))


def ridge_fit(X, Y, lam):
    Xa = np.concatenate([np.ones((len(X), 1)), X], 1); Lm = lam * np.eye(Xa.shape[1]); Lm[0, 0] = 0; return np.linalg.solve(Xa.T @ Xa + Lm, Xa.T @ Y)


def ridge_pred(W, X): return np.concatenate([np.ones((len(X), 1)), X], 1) @ W


def logloss(p, y): p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


class Std:
    def __init__(self, X): self.m = X.mean(0); self.s = X.std(0); self.s[self.s < 1e-8] = 1.0
    def __call__(self, X): return (X - self.m) / self.s


class PCA:
    def __init__(self, X, k):
        self.m = X.mean(0); U, S, Vt = np.linalg.svd(X - self.m, full_matrices=False); self.V = Vt[:k].T
        if self.V.shape[1] < k: self.V = np.concatenate([self.V, np.zeros((X.shape[1], k - self.V.shape[1]))], 1)
    def __call__(self, X): return (X - self.m) @ self.V


def derange(n, seed):
    """a permutation of range(n) with no fixed point (n >= 2): cyclic shift of a seeded shuffle"""
    rng = np.random.default_rng(seed); o = rng.permutation(n); out = np.empty(n, np.int64); out[o] = np.roll(o, 1); return out


def within_concordance(score, y, body_key):
    """among bodies with both outcomes across units: share of (positive, negative) unit pairs with score_pos > score_neg (ties 1/2)"""
    tot, good, nb = 0, 0.0, 0
    for k in set(body_key):
        idx = [i for i, b in enumerate(body_key) if b == k]; P_ = [score[i] for i in idx if y[i]]; N_ = [score[i] for i in idx if not y[i]]
        if not P_ or not N_: continue
        nb += 1
        for a, b in itertools.product(P_, N_): tot += 1; good += 1.0 if a > b else 0.5 if a == b else 0.0
    return dict(bodies=nb, pairs=tot, concordance=(good / tot) if tot else None)


def probe_cv(blocks, plan, y, groups, kind='logit', seed=0):
    """blocks: {fset: (N, 8)} extra blocks; plan (N, dp); y (N,) or (N, 2); groups (N,) pair ids -> {fset: held-out predictions (N,) / (N, 2)}, lambdas"""
    G = sorted(set(groups)); out = {}; lam_rec = {}
    for fs, E in blocks.items():
        pred = np.full(y.shape, np.nan); lam_rec[fs] = []
        for g in G:
            tr, te = np.array([x != g for x in groups]), np.array([x == g for x in groups])
            if kind == 'logit' and len(set(y[tr].tolist())) < 2: pred[te] = y[tr].mean(); lam_rec[fs].append(None); continue
            best = None; inner = sorted(set(np.asarray(groups)[tr]))
            for lam in LAMS:
                ll = []
                for h in inner:
                    tr2 = tr & np.array([x != h for x in groups]); te2 = np.array([x == h for x in groups])
                    if kind == 'logit' and len(set(y[tr2].tolist())) < 2: continue
                    X2 = np.concatenate([plan, E], 1); sd = Std(X2[tr2])
                    if kind == 'logit': ll.append(logloss(logit_pred(logit_fit(sd(X2[tr2]), y[tr2], lam), sd(X2[te2])), y[te2]).mean())
                    else: ll.append(((ridge_pred(ridge_fit(sd(X2[tr2]), y[tr2], lam), sd(X2[te2])) - y[te2]) ** 2).sum(-1).mean())
                v = float(np.mean(ll)) if ll else np.inf
                if best is None or v < best[0]: best = (v, lam)
            X = np.concatenate([plan, E], 1); sd = Std(X[tr]); lam = best[1] if best and np.isfinite(best[0]) else 10.0; lam_rec[fs].append(lam)
            pred[te] = logit_pred(logit_fit(sd(X[tr]), y[tr], lam), sd(X[te])) if kind == 'logit' else ridge_pred(ridge_fit(sd(X[tr]), y[tr], lam), sd(X[te]))
        out[fs] = pred
    return out, lam_rec


def boot_pairs(groups, fn, nboot=NBOOT, seed=0):
    """percentile 95% interval of fn(index array) over bootstrap resamples of the groups"""
    G = sorted(set(groups)); idx = {g: np.array([i for i, x in enumerate(groups) if x == g]) for g in G}; rng = np.random.default_rng(seed); vals = []
    for _ in range(nboot):
        pick = np.concatenate([idx[g] for g in rng.choice(G, len(G), replace=True)]); v = fn(pick)
        if v is not None and np.isfinite(v): vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 20 else None


# ---------------------------------------------------------------- self-test
def selftest():
    ok = []

    def case(n, g, info=''):
        ok.append((n, bool(g))); print('CASE %s %s %s' % (n, 'ok' if g else 'FAIL', info), flush=True)
    rng = np.random.default_rng(1); X = rng.normal(size=(400, 3)); y = (X[:, 0] * 2 + rng.normal(size=400) * 0.5 > 0).astype(float)
    w = logit_fit(X, y, 0.01); case('logit_recovers_direction', w[1] > 1.5 and abs(w[2]) < 0.5 and abs(w[3]) < 0.5, str(np.round(w, 2)))
    case('auc_basic', auc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0 and auc([0.1, 0.9], [1, 0]) == 0.0 and auc([1, 1], [1, 0]) == 0.5)
    d = derange(7, 3); case('derange_no_fixed_point', sorted(d.tolist()) == list(range(7)) and not any(d[i] == i for i in range(7)), str(d))
    W = ridge_fit(X, X[:, :1] * 3 + 1, 1e-6); case('ridge_exact', abs(W[0, 0] - 1) < 1e-6 and abs(W[1, 0] - 3) < 1e-6)
    groups = ['g%d' % (i % 4) for i in range(400)]; plan = X[:, 1:2]
    pr, lr = probe_cv({'good': X[:, :1], 'bad': rng.normal(size=(400, 1))}, plan, y, groups)
    case('probe_cv_heldout_and_separates', auc(pr['good'], y) > 0.9 and auc(pr['bad'], y) < 0.65 and not np.isnan(pr['good']).any(), '%.3f %.3f' % (auc(pr['good'], y), auc(pr['bad'], y)))
    pc = PCA(np.concatenate([np.ones((10, 2)) * 5, np.zeros((10, 2))]), 1); case('pca_centres_on_fit_data', np.allclose(pc.m, [2.5, 2.5]))
    s = [0.9, 0.1, 0.8, 0.2, 0.5, 0.5]; yy = [1, 0, 1, 0, 1, 1]; bk = ['a', 'a', 'b', 'b', 'c', 'c']; wc = within_concordance(s, yy, bk)
    case('within_body_concordance', wc == dict(bodies=2, pairs=2, concordance=1.0), str(wc))
    ci = boot_pairs(['a'] * 5 + ['b'] * 5, lambda ix: float(np.mean(np.array([0] * 5 + [1] * 5)[ix])), 500)
    case('bootstrap_over_groups', ci is not None and ci[0] == 0.0 and ci[1] == 1.0, str(ci))
    bad = [n for n, g in ok if not g]
    print('P1ANA_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- run
def read_mp4(path):
    import av
    c = av.open(path)
    try: return np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)])
    finally: c.close()


def controls_summary(ctrl_dirs, samples):
    """revisable window: per run and condition, the final-film change (exact uint8 MAE, frames 17..106) against the native film of the same seed
    by switch step; the scale = the MAE between the native finals of seeds 0 and 1 of the same run (gen folders), when both exist"""
    out = {}
    for cd in ctrl_dirs or []:
        for arm in ('V', 'N'):
            ad = os.path.join(cd, arm)
            if not os.path.isdir(ad): continue
            for run in sorted(os.listdir(ad)):
                cj = os.path.join(ad, run, 'controls.json')
                if not os.path.isfile(cj): continue
                C = json.load(open(cj)); rows = {}
                for r in C['results']:
                    if r['cond'] == 'native': continue
                    rows.setdefault(r['cond'], []).append(dict(switch_step=r['switch_step'], gen_mae=r['gen_mae'], native_disc=r['mae_in_native_write_discs'], shifted_disc=r['mae_in_shifted_write_discs'], identical=r['identical_to_native']))
                scale = None; sd = samples.get((arm, run), {})
                if 0 in sd and 1 in sd:
                    f0 = np.load(os.path.join(sd[0], 'final.frames.npz'))['frames']; f1 = np.load(os.path.join(sd[1], 'final.frames.npz'))['frames']
                    scale = round(float(np.abs(f0[17:].astype(np.int16) - f1[17:].astype(np.int16)).mean()), 4)
                    nat = os.path.join(ad, run, 'native.frames.npz')
                    same = bool(np.array_equal(np.load(nat)['frames'], f0)) if os.path.isfile(nat) else None
                else: same = None
                out['%s|%s' % (arm, run)] = dict(conds=rows, seed0_vs_seed1_final_mae=scale, controls_native_equals_gen_seed0=same, privileged=C.get('privileged'))
    return out


def run(gens, rgb_dir, out, ctrl_dirs=None):
    import torch
    sys.path.insert(0, PD_); sys.path.insert(0, DW + '/srcfield/handoff/backloss_check_v1'); sys.path.insert(0, S5); sys.path.insert(0, DW + '/srcfield/lpd')
    import rgb_check as RC, backloss_check as BC, pst_core as PC
    sys.path.insert(0, DW + '/srcfield/handoff/session2_A/clean_geometry_v1'); import clean_geometry_loader as GL
    RJ = json.load(open(os.path.join(rgb_dir, 'rgb_check.json'))); cal = RJ['calibration']; jr = cal['r_index']; tau = cal['tau']; validated = RJ['validation_eval14']['validated']
    RL = json.load(open(os.path.join(PD_, 'RUNLIST_v1.json'))); pair_of = {}; role_of = {}; key_of = {}
    for p in RL['pairs']:
        for role in ('collision', 'near_miss'): pair_of[p[role]] = p['pair']; role_of[p[role]] = role
    for x in RL['runs']:
        if x['run'] in pair_of and x['key']: key_of[x['run']] = (x['key']['body'], (x['partner'] or {}).get('body'))
    idl, S_, npz = GL.lock(); z = np.load(npz, allow_pickle=False)
    k68 = int(PC.FR_ROW[67]); units = []; missing = []; films = {}
    samples = {}                                                                                  # (arm, run) -> {seed: dir}
    for gdir in gens:
        for arm in ('V', 'N'):
            ad = os.path.join(gdir, arm)
            if not os.path.isdir(ad): continue
            for run in sorted(os.listdir(ad)):
                for sd in sorted(os.listdir(os.path.join(ad, run))):
                    if sd.startswith('s') and os.path.isfile(os.path.join(ad, run, sd, 'sample.json')):
                        samples.setdefault((arm, run), {})[int(sd[1:])] = os.path.join(ad, run, sd); samples[(arm, run)]['rows'] = os.path.join(ad, run, 'rows.npz')
    caps_seen = None; recs = []
    for (arm, run), sdirs in sorted(samples.items()):
        lab = {f: np.asarray(z['%s|%s' % (run, f)]) for f in ('rows', 'q_t', 'cls', 'D', 'val', 'loss_pos', 'kin_raw')}
        R = np.load(sdirs['rows']); seeds = sorted(k for k in sdirs if k != 'rows')
        if not np.array_equal(R['body_ids'], lab['rows']) or not np.array_equal(lab['loss_pos'], np.arange(len(lab['rows']))): raise RuntimeError('%s: rows differ' % run)
        bi, ki, h, q, ph = R['bi'], R['ki'], R['h'], R['q'], R['ph_ref']; B = len(q); inf = RC.inframe(q)
        has = np.array([(bi == b).any() for b in range(B)]); bodies = [b for b in range(B) if inf[b] and has[b]]
        for b in range(B):
            if b not in bodies: missing.append(dict(arm=arm, run=run, body=b, body_id=int(lab['rows'][b]), cls=int(lab['cls'][b]), reason='q out of frame' if not inf[b] else 'no written row'))
        hmean = np.stack([h[bi == b].mean(0) for b in bodies]); kin = lab['kin_raw'][bodies]; disp = ph[bodies] - q[bodies][:, None]
        pos = np.concatenate([disp[:, 9], disp[:, 27]], 1); plan_dep = np.linalg.norm(disp[:, 1:k68 + 1], axis=-1).max(1) > 0.25
        truth = lab['cls'][bodies] > 0; D68 = lab['D'][bodies, 67]; resid = D68 - disp[:, k68]
        xt, yt, kt = torch.from_numpy(R['x']), torch.from_numpy(R['y']), torch.from_numpy(ki.astype(np.int64))
        E = {}; filmS = {}; draftS = {}; sig = {}
        for i in seeds:
            sj = json.load(open(os.path.join(sdirs[i], 'sample.json'))); cs = sj['capture_steps']; caps_seen = caps_seen or cs; XH = np.load(os.path.join(sdirs[i], 'x0hat.npz'))
            for c in CAPS:
                e = BC.bilinear_read(torch.from_numpy(XH['step%02d' % cs[c]]), kt, xt, yt).numpy().astype(np.float64)
                E[(i, c)] = np.stack([np.concatenate([e[bi == b].mean(0), e[(bi == b) & (ki >= KSPLIT)].mean(0) if ((bi == b) & (ki >= KSPLIT)).any() else e[bi == b].mean(0)]) for b in bodies])
            fr = np.load(os.path.join(sdirs[i], 'final.frames.npz'))['frames']; filmS[i] = RC.score(RC.departure(fr, q[bodies]))[:, jr]; fr = None
            for c in ('early', 'mid', 'late'):
                draftS[(i, c)] = RC.score(RC.departure(read_mp4(os.path.join(sdirs[i], 'draft_%s.mp4' % c)), q[bodies]))[:, jr]
        import h3rig as H3
        sg = H3.sigma_grid(30); perm = derange(len(bodies), u32('dw20p12', 'wrongobj', run)) if len(bodies) >= 2 else None
        for i in seeds:
            j2 = seeds[(seeds.index(i) + 1) % len(seeds)]
            for c in CAPS:
                for n, b in enumerate(bodies):
                    fdep = None if np.isnan(filmS[i][n]) else bool(filmS[i][n] > tau)
                    u = dict(arm=arm, run=run, pair=pair_of.get(run), role=role_of.get(run), seed=i, body=b, body_id=int(lab['rows'][b]), cls=int(lab['cls'][b]),
                             key=('key' if key_of.get(run, (None, None))[0] == b else 'partner' if key_of.get(run, (None, None))[1] == b else ''), capture=c, step=cs[c], sigma=round(sg[cs[c]], 4),
                             truth_moved=bool(truth[n]), plan_departs=bool(plan_dep[n]), plan_wrong=bool(plan_dep[n] != truth[n]), film_S=None if np.isnan(filmS[i][n]) else round(float(filmS[i][n]), 4),
                             film_departed=fdep, exec_fail=None if fdep is None else bool(fdep != truth[n]), missed=None if fdep is None else bool(truth[n] and not fdep),
                             false_motion=None if fdep is None else bool((not truth[n]) and fdep), draft_S=None if c not in ('early', 'mid', 'late') or np.isnan(draftS[(i, c)][n]) else round(float(draftS[(i, c)][n]), 4),
                             resid_x=round(float(resid[n, 0]), 4), resid_y=round(float(resid[n, 1]), 4))
                    recs.append((u, hmean[n], np.concatenate([kin[n], pos[n], [sg[cs[c]]]]), E[(i, c)][n], E[(i, c)][perm[n]] if perm is not None else E[(i, c)][n] * np.nan, E[(j2, c)][n] if j2 != i else E[(i, c)][n] * np.nan))
    z.close()
    units = [r[0] for r in recs]; summ = dict(version=VERSION, rgb=dict(radius=cal['radius'], tau=tau, validated=validated, validation=RJ['validation_eval14']), capture_steps=caps_seen, n_units=len(units), n_missing=len(missing))
    res = {}
    for arm in sorted({u['arm'] for u in units}):
        for c in CAPS:
            ix = [n for n, u in enumerate(units) if u['arm'] == arm and u['capture'] == c and u['pair'] is not None]
            if not ix: continue
            groups = [units[n]['pair'] for n in ix]; rng = np.random.default_rng(u32('dw20p12', 'null', arm, c))
            Hm = np.stack([recs[n][1] for n in ix]); Pl = np.stack([recs[n][2] for n in ix]); Ec = np.stack([recs[n][3] for n in ix]); Ew = np.stack([recs[n][4] for n in ix]); Eo = np.stack([recs[n][5] for n in ix])
            ok_rows = ~(np.isnan(Ew).any(1) | np.isnan(Eo).any(1)); out_c = {}
            for tname, kind in (('truth_moved', 'logit'), ('plan_wrong', 'logit'), ('film_departed', 'logit'), ('exec_fail', 'logit'), ('resid', 'ridge')):
                if tname == 'resid': yv = np.array([[units[n]['resid_x'], units[n]['resid_y']] for n in ix], np.float64); m = ok_rows.copy()
                else:
                    raw = [units[n][tname] for n in ix]; m = ok_rows & np.array([v is not None for v in raw]); yv = np.array([float(v) if v is not None else np.nan for v in raw])
                sel = np.nonzero(m)[0]
                if len(sel) < 20 or len({groups[k] for k in sel}) < 3: out_c[tname] = dict(n=int(len(sel)), note='too few units or pairs'); continue
                gs = [groups[k] for k in sel]; preds = {fs: np.full((len(sel),) + yv.shape[1:], np.nan) for fs in FSETS}; lams = {fs: [] for fs in FSETS}
                for g in sorted(set(gs)):
                    tr = np.array([x != g for x in gs]); te = ~tr
                    ph_ = PCA(Hm[sel][tr], NPC); pe = PCA(np.concatenate([Ec[sel][tr], Ew[sel][tr], Eo[sel][tr]]), NPC)
                    plan = np.concatenate([ph_(Hm[sel]), Pl[sel]], 1); nul = rng.normal(size=(len(sel), NPC))
                    blocks = {'plan+null': nul, 'plan+e_correct': pe(Ec[sel]), 'plan+e_wrong_obj': pe(Ew[sel]), 'plan+e_other_noise': pe(Eo[sel])}
                    for fs, E_ in blocks.items():                                       # outer fold g held out; the penalty from the training pairs only
                        lam_best = _pick_lambda(plan[tr], E_[tr], yv[sel][tr], [x for x in gs if x != g], kind)
                        X = np.concatenate([plan, E_], 1); sd = Std(X[tr])
                        if kind == 'logit' and len(set(yv[sel][tr].tolist())) < 2: preds[fs][te] = yv[sel][tr].mean()
                        elif kind == 'logit': preds[fs][te] = logit_pred(logit_fit(sd(X[tr]), yv[sel][tr], lam_best), sd(X[te]))
                        else: preds[fs][te] = ridge_pred(ridge_fit(sd(X[tr]), yv[sel][tr], lam_best), sd(X[te]))
                        lams[fs].append(lam_best)
                for fs in FSETS:
                    for n, k in enumerate(sel):
                        recs_u = units[ix[k]]; v = preds[fs][n]; recs_u.setdefault('probe', {})['%s|%s' % (tname, fs)] = None if np.any(np.isnan(v)) else (round(float(v), 4) if np.ndim(v) == 0 else [round(float(a), 4) for a in v])
                yy = yv[sel]; o = dict(n=int(len(sel)), pairs=sorted(set(gs)), lambdas={fs: lams[fs] for fs in FSETS})
                if kind == 'logit':
                    o['positives'] = int(yy.sum())
                    o['auc'] = {fs: auc(preds[fs], yy) for fs in FSETS}; o['logloss'] = {fs: float(logloss(preds[fs], yy).mean()) for fs in FSETS}
                    for fs in FSETS[1:]:
                        d = logloss(preds['plan+null'], yy) - logloss(preds[fs], yy); o.setdefault('dlogloss_vs_plan', {})[fs] = dict(mean=float(d.mean()), ci95=boot_pairs(gs, lambda p_, d=d: float(d[p_].mean())))
                        o.setdefault('dauc_vs_plan', {})[fs] = dict(value=None if o['auc'][fs] is None or o['auc']['plan+null'] is None else o['auc'][fs] - o['auc']['plan+null'],
                                                                   ci95=boot_pairs(gs, lambda p_, fs=fs: (lambda a, b: None if a is None or b is None else a - b)(auc(preds[fs][p_], yy[p_]), auc(preds['plan+null'][p_], yy[p_]))))
                    if tname in ('film_departed', 'exec_fail'):
                        bk = ['%s|%d' % (units[ix[k]]['run'], units[ix[k]]['body']) for k in sel]
                        o['within_body'] = {fs: within_concordance(list(preds[fs]), list(yy.astype(bool)), bk) for fs in FSETS}
                else:
                    sst = float(((yy - yy.mean(0)) ** 2).sum()); o['r2'] = {fs: 1 - float(((preds[fs] - yy) ** 2).sum()) / sst for fs in FSETS}
                    for fs in FSETS[1:]:
                        d = ((preds['plan+null'] - yy) ** 2).sum(-1) - ((preds[fs] - yy) ** 2).sum(-1); o.setdefault('dsq_vs_plan', {})[fs] = dict(mean=float(d.mean()), ci95=boot_pairs(gs, lambda p_, d=d: float(d[p_].mean())))
                out_c[tname] = o
            # direct proxies (no training): draft RGB score vs final film and vs truth
            if c in ('early', 'mid', 'late'):
                dS = [units[n]['draft_S'] for n in ix]; fd = [units[n]['film_departed'] for n in ix]; tm = [units[n]['truth_moved'] for n in ix]
                m1 = [k for k in range(len(ix)) if dS[k] is not None and fd[k] is not None]; m2 = [k for k in range(len(ix)) if dS[k] is not None]
                out_c['draft_rgb_proxy'] = dict(auc_vs_final_film=auc([dS[k] for k in m1], [fd[k] for k in m1]), ci95_film=boot_pairs([groups[k] for k in m1], lambda p_: auc(np.array([dS[k] for k in m1])[p_], np.array([fd[k] for k in m1])[p_])),
                                                auc_vs_truth=auc([dS[k] for k in m2], [tm[k] for k in m2]), ci95_truth=boot_pairs([groups[k] for k in m2], lambda p_: auc(np.array([dS[k] for k in m2])[p_], np.array([tm[k] for k in m2])[p_])),
                                                agreement_at_tau=float(np.mean([(dS[k] > tau) == fd[k] for k in m1])) if m1 else None, n=len(m1))
            res['%s|%s' % (arm, c)] = out_c
    # descriptive rates (one capture: the labels do not depend on it)
    rates = {}
    for arm in sorted({u['arm'] for u in units}):
        U = [u for u in units if u['arm'] == arm and u['capture'] == 'early']
        for grp, f in (('all', lambda u: True), ('key', lambda u: u['key'] == 'key'), ('collision_runs', lambda u: u['role'] == 'collision'), ('near_miss_runs', lambda u: u['role'] == 'near_miss')):
            V_ = [u for u in U if f(u)]; dv = [u for u in V_ if u['film_departed'] is not None]
            rates['%s|%s' % (arm, grp)] = dict(units=len(V_), determinable=len(dv), truth_moved=sum(u['truth_moved'] for u in V_), film_departed=sum(u['film_departed'] for u in dv),
                                              missed=sum(u['missed'] for u in dv), missed_of_truth_moved=sum(u['truth_moved'] for u in dv), false_motion=sum(u['false_motion'] for u in dv),
                                              false_of_truth_still=sum(not u['truth_moved'] for u in dv), plan_departs=sum(u['plan_departs'] for u in V_), plan_wrong=sum(u['plan_wrong'] for u in V_))
    summ['controls'] = controls_summary(ctrl_dirs, samples)
    summ.update(results=res, rates=rates, gens=[os.path.relpath(g, DW) for g in gens], rgb_dir=os.path.relpath(rgb_dir, DW), self_sha256=sha256_file(os.path.abspath(__file__)), job=os.environ.get('SLURM_JOB_ID'))
    os.makedirs(out)
    cols = ['arm', 'run', 'pair', 'role', 'seed', 'body', 'body_id', 'cls', 'key', 'capture', 'step', 'sigma', 'truth_moved', 'plan_departs', 'plan_wrong', 'film_S', 'film_departed', 'exec_fail', 'missed',
            'false_motion', 'draft_S', 'resid_x', 'resid_y']
    pcols = sorted({k for u in units for k in u.get('probe', {})})
    with open(os.path.join(out, 'units.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols + ['probe|' + k for k in pcols])
        for u in units: w.writerow([u.get(k) for k in cols] + [json.dumps(u.get('probe', {}).get(k)) for k in pcols])
    with open(os.path.join(out, 'missing.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['arm', 'run', 'body', 'body_id', 'cls', 'reason']); w.writeheader(); w.writerows(missing)
    with open(os.path.join(out, 'summary.json'), 'w') as f: json.dump(summ, f, indent=1, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    print('P1ANA_DONE OK units %d missing %d | rgb validated %s | %s' % (len(units), len(missing), validated, json.dumps(rates)), flush=True); return summ


def _pick_lambda(plan, E, y, groups, kind):
    """inner leave-one-pair-out over the training pairs: the penalty with the lowest held-out loss (logit: log loss; ridge: squared error)"""
    best = None
    for lam in LAMS:
        ll = []
        for h in sorted(set(groups)):
            tr2 = np.array([x != h for x in groups]); te2 = ~tr2
            if kind == 'logit' and len(set(y[tr2].tolist())) < 2: continue
            X = np.concatenate([plan, E], 1); sd = Std(X[tr2])
            if kind == 'logit': ll.append(logloss(logit_pred(logit_fit(sd(X[tr2]), y[tr2], lam), sd(X[te2])), y[te2]).mean())
            else: ll.append(((ridge_pred(ridge_fit(sd(X[tr2]), y[tr2], lam), sd(X[te2])) - y[te2]) ** 2).sum(-1).mean())
        v = float(np.mean(ll)) if ll else np.inf
        if best is None or v < best[0]: best = (v, lam)
    return best[1] if best and np.isfinite(best[0]) else 10.0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'run')); ap.add_argument('--gen', nargs='*'); ap.add_argument('--rgb'); ap.add_argument('--ctrl', nargs='*'); ap.add_argument('--out'); a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)) or os.path.lexists(a.out): print('P1ANA_REFUSED out must be a new folder under %s' % OUT_ROOT); return 7
        run(a.gen, a.rgb, a.out, a.ctrl); return 0
    except Exception as e:
        traceback.print_exc(); print('P1ANA_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
