#!/usr/bin/env python3
"""corr_eval.py -- does a structured correction of the DiT's OWN motion bring it closer to reality? (srcfield/corr, experiment 1).
CPU job only (srcfield/slurm/corr_eval.sbatch). Inputs: label_base.py outputs (OUT/labels/<suite>_<src>.npz) and, for NVIDIA, the
existing reference labels (labels_dis = the same DIS rule on the real clip, labels_simgt = simulator ground truth per token) and the exact
centre-of-mass tracks (runs/corr-base/com_tracks.npz, srcfield/corr/com_tracks.py). NVIDIA split: variant chosen on the clips with even
md5(stem), reported on the odd ones ('held-out') as well. PIQ / WISA control = the operator on the REAL field scored against that field itself
(how much it distorts real motion; PIQ take-2 is unusable, see label_base.py).

The correction (structured projection) uses ONLY the field it corrects; no reference enters it. Field = per latent transition k a motion
vector per token (tokens over the transition) and a moving mask; rows 0..3 = context (data only), rows >= 4 = generated (corrected).
  1 groups   per row, 8-connected components of the moving tokens; a component of >= 4 tokens whose vectors form two clearly separate
             clusters (2-means: separation > 0.1 + 0.5 x the larger mean speed, within-cluster SSE < 40 % of the total) is split in two.
  2 rigid    per group a 2D similarity motion v(x) = A (x - c) + t, A = [[a, -b], [b, a]] (robust IRLS fit, fit_sim; translation only
             below 3 tokens); only the group's inlier tokens are replaced. Variant 'S' = this step alone (no deformation inside a group).
  3 time     groups are linked row to row (the centroid moved by its own t must land within max(1, 0.6 sqrt(size)) tokens of the next
             row's group; greedy by distance) into tracks. Per track of >= 3 rows that reaches the generated rows, the per-frame velocity
             u_k = t_k / dt_k (dt = 4 frames, or 1 for the rows k % 5 == 4) is replaced by a piecewise fit chosen by dynamic programming:
             minimise sum_k dt_k^2 |u_k - fit_k|^2 (= squared displacement error) + lam x (number of segments), with 'cv' = constant
             velocity per segment (momentum kept between events) or 'ca' = velocity linear in time per segment (constant force between
             events). Segment boundaries = events, chosen by the data. A track that starts in the context keeps its context rows as data,
             so the observed motion anchors the first segment (momentum continuity across the context boundary).
  Variants: raw, S, S+cv(lam), S+ca(lam), lam in LAMS (token^2). The variant used for the headline numbers is chosen on the NVIDIA
  NON-held-out clips (token end-point error against the simulator) and then applied unchanged to the held-out NVIDIA clips, PIQ, WISA.
Control (is the gain only measurement smoothing?): the same operator applied to the field of the REAL video, measured the same way
  (NVIDIA: real-clip DIS field vs simulator; PIQ / WISA: the real field vs itself = distortion). A real gain must exceed this.
Metrics:
  token level   per generated row, on tokens moving in the field or the reference (and valid in the reference): end-point error per 4
                frames (EPE4, token), cos on tokens moving in both, speed ratio |field| / |ref| on tokens moving in both. Windows by row.
  object level  (NVIDIA) per rigid body visible at frame 16: start at its exact projected COM at frame 16, follow the GENERATED object
                through the raw field (the token under the point; else the nearest moving token within 1 token), and integrate the
                motion of that same token in the field being scored. ADE / FDE (token) against the exact COM track, split at the body's
                first ground-truth event (body_events: a jump of > 0.05 token / frame in the change of 4-frame velocities on the exact COM track,\n                true source times: collisions, onset from rest).
                Before the event = motion the context determines (errors there are 'inconsistency'); after = what happens at and after
                the event. Decision flags per body (raw generated path, net displacement over the clip): missed (GT > 1 token, generated
                < 0.3 of it), spurious (GT < 0.25, generated > 1), wrong direction (both large, cos < 0.5).
Output: OUT/report/corr_report.md and corr_report.json."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, time, argparse, collections, hashlib
from multiprocessing import Pool
import numpy as np, cv2
cv2.setNumThreads(1)
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); SUB = DW + '/data/nvsynth/mt3sub'; COM = DW + '/runs/corr-base/com_tracks.npz'
OFF = [0, 4, 8, 12, 16]; tf = lambda k: 17 * (k // 5) + OFF[k % 5]
K0 = 4; LAMS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0); JERK = 0.05
GRID = {'nv': (12, 21), 'wisa': (12, 21), 'piq': (16, 28)}
WIN = {'nv': ((4, 9), (9, 19), (19, 31)), 'wisa': ((4, 9), (9, 19), (19, 31)), 'piq': ((4, 9), (9, 19), (19, 41))}


def dt(k): return tf(k + 1) - tf(k)


# ------------------------------------------------------------------ structured projection
def two_means(X):
    mu = X.mean(0); c1 = X[np.argmax(((X - mu) ** 2).sum(1))]; c2 = X[np.argmax(((X - c1) ** 2).sum(1))]
    for _ in range(10):
        a = ((X - c1) ** 2).sum(1) <= ((X - c2) ** 2).sum(1)
        if a.all() or (~a).all(): return None
        c1, c2 = X[a].mean(0), X[~a].mean(0)
    sse_w = ((X[a] - c1) ** 2).sum() + ((X[~a] - c2) ** 2).sum(); sse_t = ((X - mu) ** 2).sum()
    if a.sum() < 2 or (~a).sum() < 2 or sse_t <= 0: return None
    if np.linalg.norm(c1 - c2) > 0.1 + 0.5 * max(np.linalg.norm(c1), np.linalg.norm(c2)) and sse_w < 0.4 * sse_t: return a
    return None


def groups_row(m, v, gh, gw):
    n, lab = cv2.connectedComponents(m.reshape(gh, gw).astype(np.uint8), connectivity=8); lab = lab.reshape(-1); out = []
    for i in range(1, n):
        idx = np.nonzero(lab == i)[0]
        a = two_means(v[idx]) if len(idx) >= 4 else None
        out += [idx[a], idx[~a]] if a is not None else [idx]
    return out


def fit_sim(C, V):
    """robust 2D similarity motion of a group: IRLS with Cauchy weights (scale = 1.48 MAD of the residuals, >= 0.05 token), so tokens that
    DIS marks as moving but that do not move with the group (dragged background, a second object) do not bend the fit.
    -> centre, A, t, inlier mask (residual < max(0.15, 0.3 |t|) token); only inliers are replaced by the fit."""
    c0 = C.mean(0); n = len(C)
    if n < 3:
        t = np.median(V, 0); return c0, np.zeros((2, 2)), t, np.linalg.norm(V - t, axis=1) < max(0.15, 0.3 * np.linalg.norm(t))
    X = C - c0; M = np.zeros((2 * n, 4)); y = V.reshape(-1)
    M[0::2, 0], M[0::2, 1], M[0::2, 2] = X[:, 0], -X[:, 1], 1.0
    M[1::2, 0], M[1::2, 1], M[1::2, 3] = X[:, 1], X[:, 0], 1.0
    w = np.ones(n)
    for _ in range(6):
        sw = np.sqrt(np.repeat(w, 2))[:, None]; p = np.linalg.lstsq(M * sw, y[:, None] * sw, rcond=None)[0][:, 0]
        r = np.linalg.norm((M @ p - y).reshape(n, 2), axis=1); sc = max(0.05, 1.4826 * float(np.median(r))); w = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)
    A = np.array([[p[0], -p[1]], [p[1], p[0]]]); t = p[2:4]
    return c0, A, t, r < max(0.15, 0.3 * float(np.linalg.norm(t)))


def seg_fit(u, tau, w, i, j, mode):
    """weighted fit of rows i..j-1 -> (cost, fitted (j - i, 2))"""
    U, T, W = u[i:j], tau[i:j], w[i:j]
    if mode == 'cv' or j - i == 1:
        mu = (W[:, None] * U).sum(0) / W.sum(); F = np.repeat(mu[None], j - i, 0)
    else:
        X = np.stack([np.ones_like(T), T - T.mean()], 1); sw = np.sqrt(W)[:, None]
        beta = np.linalg.lstsq(X * sw, U * sw, rcond=None)[0]; F = X @ beta
    return float((W[:, None] * (U - F) ** 2).sum()), F


def seg_table(u, tau, w, mode):
    n = len(u); return {(i, j): seg_fit(u, tau, w, i, j, mode) for j in range(1, n + 1) for i in range(j)}


def piecewise(tab, n, lam):
    """optimal segmentation for penalty lam from a precomputed seg_table -> (fitted (n, 2), number of segments)"""
    best = np.full(n + 1, np.inf); best[0] = 0.0; arg = np.zeros(n + 1, int)
    for j in range(1, n + 1):
        for i in range(j):
            c = best[i] + tab[(i, j)][0] + lam
            if c < best[j]: best[j] = c; arg[j] = i
    out = np.zeros((n, 2)); j = n; nseg = 0
    while j > 0:
        i = arg[j]; out[i:j] = tab[(i, j)][1]; j = i; nseg += 1
    return out, nseg


class Structure:
    """groups, rigid fits and tracks of one field (V (R, P, 2), M (R, P)); variants are cheap once this is built"""
    def __init__(self, V, M, gh, gw, rows=None):
        self.V, self.M, self.gh, self.gw = V, M, gh, gw; R = V.shape[0]; self.R = R if rows is None else rows
        gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing='ij'); self.C = np.stack([gx.reshape(-1) + 0.5, gy.reshape(-1) + 0.5], 1)
        self.G = []
        for k in range(self.R):
            gs = []
            for idx in groups_row(M[k], V[k], gh, gw):
                c0, A, t, inl = fit_sim(self.C[idx], V[k][idx]); gs.append(dict(idx=idx, c=c0, A=A, t=t, inl=idx[inl]))
            self.G.append(gs)
        self.tracks = []; prev = {}
        for k in range(self.R):
            cur = {}
            if k > 0 and self.G[k - 1] and self.G[k]:
                pred = np.array([g['c'] + g['t'] for g in self.G[k - 1]]); cen = np.array([g['c'] for g in self.G[k]])
                D = np.linalg.norm(pred[:, None] - cen[None], axis=-1); used_i, used_j = set(), set()
                for f in np.argsort(D, axis=None):
                    i, j = divmod(int(f), D.shape[1])
                    if i in used_i or j in used_j or i not in prev: continue
                    r = max(1.0, 0.6 * np.sqrt(max(len(self.G[k - 1][i]['idx']), len(self.G[k][j]['idx']))))
                    if D[i, j] > r: continue
                    used_i.add(i); used_j.add(j); cur[j] = prev[i]; self.tracks[prev[i]].append((k, j))
            for j in range(len(self.G[k])):
                if j not in cur: self.tracks.append([(k, j)]); cur[j] = len(self.tracks) - 1
            prev = cur

    def field(self, variant):
        """variant: 'raw' | 'S' | ('cv' | 'ca', lam) -> corrected V (only rows >= K0 change), info"""
        if variant == 'raw': return self.V, {}
        V = self.V.copy(); C = self.C; T = {}
        if variant != 'S':
            mode, lam = variant; nseg = []
            if not hasattr(self, '_tab'): self._tab = {}
            for ti, tr in enumerate(self.tracks):
                if len(tr) < 3 or tr[-1][0] < K0: continue
                ks = np.array([k for k, _ in tr]); d = np.array([dt(k) for k in ks], float)
                if (ti, mode) not in self._tab:
                    u = np.array([self.G[k][j]['t'] for k, j in tr]) / d[:, None]; tau = np.array([(tf(k) + tf(k + 1)) / 2.0 for k in ks])
                    self._tab[(ti, mode)] = seg_table(u, tau, d ** 2, mode)
                uh, ns = piecewise(self._tab[(ti, mode)], len(tr), lam); nseg.append(ns)
                for (k, j), x, dk in zip(tr, uh, d): T[(k, j)] = x * dk
        for k in range(K0, self.R):
            for j, g in enumerate(self.G[k]):
                V[k, g['inl']] = (C[g['inl']] - g['c']) @ g['A'].T + T.get((k, j), g['t'])
        return V, ({'seg_per_track': float(np.mean(nseg)) if variant != 'S' and nseg else None})


def variants(): return ['raw', 'S'] + [(m, l) for m in ('cv', 'ca') for l in LAMS]
def vname(v): return v if isinstance(v, str) else '%s%g' % v


# ------------------------------------------------------------------ metrics
def token_stats(V, M, Rv, Rm, valid, ok_rows, rows):
    """sums over generated rows: EPE4 on union, cos / speed ratio on both-moving; per window"""
    out = {}
    for (a, b) in rows:
        e = n = cs = nc = sr = 0.0
        for k in range(a, min(b, V.shape[0])):
            if not ok_rows[k]: continue
            s = 4.0 / dt(k); U = (M[k] | Rm[k]) & valid[k]; B = M[k] & Rm[k] & valid[k]
            e += float(np.linalg.norm(V[k][U] - Rv[k][U], axis=1).sum() * s); n += int(U.sum())
            if B.any():
                x, y = V[k][B], Rv[k][B]; nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1); ok = (nx > 0) & (ny > 0)
                cs += float(((x[ok] * y[ok]).sum(1) / (nx[ok] * ny[ok])).sum()); nc += int(ok.sum()); sr += float((nx[ok] / ny[ok]).sum())
        out['%d-%d' % (a, b - 1)] = (e, n, cs, nc, sr)
    return out


def _src_time(nf=107, n_src=150, fps=24.0, sfps=30.0):
    """time of each clip frame in 24-FPS frame units: the clips take the NEAREST 30-FPS source frame (gt_tracks.src_index), so consecutive
    clip frames are 1 or 2 source frames apart; derivatives of the COM track must use these times, not the clip index"""
    dur = n_src / sfps; t0 = max(0.0, (dur - (nf - 1) / fps - 1e-3) / 2); ts = np.arange(n_src) / sfps
    src = np.array([int(np.argmin(np.abs(ts - (t0 + k / fps)))) for k in range(nf)]); return src / sfps * fps
TAU_SRC = _src_time()


def body_events(P, ok, tau=TAU_SRC, w=4):
    """first event after frame 16 on the exact COM track, or None. Coarse jerk: window velocities over w clip frames on the true source
    times, v1 = [t - 2w, t - w], v2 = [t - w, t], v3 = [t, t + w]; event at frame t + 1 if |(v3 - v2) - (v2 - v1)| > JERK token / frame
    (a constant acceleration, e.g. projected gravity, gives 0; a collision or a start from rest gives the velocity jump). Third
    differences of single frames are not used: sub-pixel contact jitter of the simulator already exceeds any useful threshold there."""
    def vel(i, j): return (P[j] - P[i]) / (tau[j] - tau[i])
    for t in range(16, len(P) - w):
        if not (ok[t - 2 * w] and ok[t - w] and ok[t] and ok[t + w]): continue
        v1, v2, v3 = vel(t - 2 * w, t - w), vel(t - w, t), vel(t, t + w)
        if np.linalg.norm((v3 - v2) - (v2 - v1)) > JERK: return t + 1
    return None


def follow(V_raw, M_raw, Vs, x0, gh, gw, R):
    """the generated object's path through the raw field (token identity per row) and the integrated motion of each field in Vs"""
    toks = []; x = x0.copy()
    for k in range(K0, R):
        p = None; ix, iy = int(np.floor(x[0])), int(np.floor(x[1]))
        if 0 <= ix < gw and 0 <= iy < gh and M_raw[k, iy * gw + ix]: p = iy * gw + ix
        else:
            best = 1.0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    jx, jy = ix + dx, iy + dy
                    if 0 <= jx < gw and 0 <= jy < gh and M_raw[k, jy * gw + jx]:
                        d = np.hypot(jx + 0.5 - x[0], jy + 0.5 - x[1])
                        if d <= best: best, p = d, jy * gw + jx
        toks.append(p); x = x + (V_raw[k, p] if p is not None else 0.0)
    paths = []
    for V in Vs:
        x = x0.copy(); pts = [x.copy()]
        for k, p in zip(range(K0, R), toks):
            x = x + (V[k, p] if p is not None else 0.0); pts.append(x.copy())
        paths.append(np.array(pts))
    return paths   # each (R - K0 + 1, 2): positions at frames tf(K0) .. tf(R)


# ------------------------------------------------------------------ per clip
def clip_job(args):
    suite, stem, gen, refs, extra = args
    gh, gw = GRID[suite]; R = gen['v'].shape[0]; out = dict(stem=stem, tok={}, obj=[])
    Sg = Structure(gen['v'], gen['m'], gh, gw)
    ctrl_name, ctrl = extra.get('control', (None, None))
    Sc = Structure(ctrl['v'], ctrl['m'], gh, gw) if ctrl is not None else None
    fields = {}
    for var in variants():
        Vg, info = Sg.field(var); fields[vname(var)] = Vg
        for rname, r in refs.items():
            out['tok'][('gen', vname(var), rname)] = token_stats(Vg, gen['m'], r['v'], r['m'], r['valid'], r['ok'] & gen['ok'], WIN[suite])
        if Sc is not None:
            Vc, _ = Sc.field(var); fields['ctrl:' + vname(var)] = Vc
            for rname, r in refs.items():
                if rname == ctrl_name: continue   # the control's own reference is itself
                out['tok'][('ctrl', vname(var), rname)] = token_stats(Vc, ctrl['m'], r['v'], r['m'], r['valid'], r['ok'] & ctrl['ok'], WIN[suite])
    if 'floor' in extra:
        fl = extra['floor']
        for rname, r in refs.items(): out['tok'][('floor', 'raw', rname)] = token_stats(fl['v'], fl['m'], r['v'], r['m'], r['valid'], r['ok'] & fl['ok'], WIN[suite])
    if 'bodies' in extra:   # NVIDIA object level
        P, okb = extra['bodies']; names = [vname(v) for v in variants()]
        for b in range(len(P)):
            x0 = P[b, 16]
            if not (okb[b, 16] and 0 <= x0[0] <= gw and 0 <= x0[1] <= gh): continue
            fr = [tf(k) for k in range(K0, R + 1)]; okf = okb[b, fr].copy(); okf[0] = False   # frame 16 = the given start (error 0 for every path)
            gt = P[b, fr]; ev = body_events(P[b], okb[b]); v_ctx = (P[b, 16] - P[b, 12]) / 4.0   # (exact, for the triggered flag only)
            pg = follow(gen['v'], gen['m'], [fields[n] for n in names], x0, gh, gw, R)
            rec = dict(b=b, ev=ev, triggered=bool(np.linalg.norm(v_ctx) < 0.01), gt_disp=float(np.linalg.norm(gt[okf][-1] - gt[0])) if okf.any() else 0.0,
                       gt_vec=(gt[okf][-1] - gt[0]).tolist() if okf.any() else [0, 0], fr=fr, ok=okf.tolist())
            rec['err'] = {n: np.linalg.norm(p - gt, axis=1).tolist() for n, p in zip(names, pg)}
            rec['gen_vec'] = (pg[0][-1] - pg[0][0]).tolist()
            # baselines from the generated context row 3 (frames 12 -> 16) at the body: constant velocity, and no motion
            u = gen['v'][3].reshape(gh, gw, 2)[min(gh - 1, int(x0[1])), min(gw - 1, int(x0[0]))] / 4.0
            rec['err']['cv_ctx'] = np.linalg.norm(x0 + np.outer(np.array(fr) - 16, u) - gt, axis=1).tolist()
            rec['err']['zero'] = np.linalg.norm(x0 - gt, axis=1).tolist()
            if Sc is not None:
                pc = follow(ctrl['v'], ctrl['m'], [fields['ctrl:' + n] for n in names], x0, gh, gw, R)
                for n, p in zip(names, pc): rec['err']['ctrl:' + n] = np.linalg.norm(p - gt, axis=1).tolist()
            out['obj'].append(rec)
    return out


# ------------------------------------------------------------------ loading
def load_npz(f):
    z = np.load(f); return {k: z[k] for k in z.files}


def real_as_gen(limit):
    """--real-as-gen (code check + control numbers before any generation exists): the 'generated' NVIDIA field := the real clip's DIS field"""
    st = sorted(json.loads(l)['stem'] for l in open(SUB + '/captions/captions_h3_hf.jsonl') if json.loads(l)['setup_usable'])
    st = st[:limit] if limit else st; Z = [load_npz('%s/labels_dis/nvpool/labels/%s.npz' % (SUB, s)) for s in st]
    return dict(stems=np.array(st), v=np.stack([z['v'] for z in Z]), m=np.stack([z['m'] for z in Z]), ok=np.ones((len(st), Z[0]['v'].shape[0]), bool))


def suite_jobs(suite, gen_dir, limit, G=None):
    G = G if G is not None else load_npz('%s/labels/%s_gen.npz' % (gen_dir, suite)); stems = [str(s) for s in G['stems']]
    if limit: stems = stems[:limit]
    gi = {s: i for i, s in enumerate(str(x) for x in G['stems'])}; jobs = []; meta = {}
    if suite == 'nv':
        gt = load_npz(COM); gidx = {str(s): i for i, s in enumerate(gt['stems'])}
        held = {str(s): int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16) % 2 == 1 for s in gt['stems']}   # odd md5 = test, even = tuning
    if suite == 'piq':
        R1 = load_npz('%s/labels/piq_ref1.npz' % gen_dir); i1 = {str(s): i for i, s in enumerate(R1['stems'])}
        f2 = '%s/labels/piq_ref2.npz' % gen_dir; R2 = load_npz(f2) if os.path.exists(f2) else None; i2 = {str(s): i for i, s in enumerate(R2['stems'])} if R2 else {}
    if suite == 'wisa': RW = load_npz('%s/labels/wisa_ref.npz' % gen_dir); iw = {str(s): i for i, s in enumerate(RW['stems'])}
    have = {'piq': lambda s: s in i1, 'wisa': lambda s: s in iw}.get(suite, lambda s: True)
    miss = [s for s in stems if not have(s)]
    if miss: print('WARNING %s: %d items without reference labels, left out: %s' % (suite, len(miss), ' '.join(miss[:10])), flush=True)
    for st in [s for s in stems if have(s)]:
        i = gi[st]; gen = dict(v=G['v'][i], m=G['m'][i], ok=G['ok'][i]); R = gen['v'].shape[0]; extra = {}
        if suite == 'nv':
            d = load_npz('%s/labels_dis/nvpool/labels/%s.npz' % (SUB, st)); s = load_npz('%s/labels_simgt/nvpool/labels/%s.npz' % (SUB, st))
            dis = dict(v=d['v'], m=d['m'], valid=np.ones_like(d['m']), ok=np.ones(R, bool))
            refs = dict(sim=dict(v=s['v'], m=s['m'], valid=s['c1'] > 0, ok=np.ones(R, bool)), dis=dis)
            extra['control'] = ('dis', dis); j = gidx[st]; o0, o1 = gt['off'][j], gt['off'][j + 1]; extra['bodies'] = (gt['P'][o0:o1], gt['ok'][o0:o1])
            meta[st] = dict(heldout=held[st], scene=str(gt['scene'][j]))
        elif suite == 'piq':
            a = i1[st]; r1 = dict(v=R1['v'][a], m=R1['m'][a], valid=np.ones_like(R1['m'][a]), ok=R1['ok'][a])
            refs = dict(take1=r1); extra['control'] = ('self', r1); meta[st] = {}   # control = the operator on the real take-1 field, scored against itself (distortion)
            if st in i2:   # the other real take: how far two real recordings of the same setup differ (physical-variance floor)
                b = i2[st]; extra['floor'] = dict(v=R2['v'][b], m=R2['m'][b], valid=np.ones_like(R2['m'][b]), ok=R2['ok'][b])
        else:
            a = iw[st]; rw = dict(v=RW['v'][a], m=RW['m'][a], valid=np.ones_like(RW['m'][a]), ok=RW['ok'][a])
            refs = dict(real=rw); extra['control'] = ('self', rw); meta[st] = {}   # control: the operator on the real field vs itself (distortion)
        jobs.append((suite, st, gen, refs, extra))
    return jobs, meta


# ------------------------------------------------------------------ aggregation and report
def agg_tok(results, who, var, ref, stems=None):
    acc = collections.defaultdict(lambda: np.zeros(5))
    for r in results:
        if stems is not None and r['stem'] not in stems: continue
        t = r['tok'].get((who, var, ref))
        if t is None: continue
        for w, x in t.items(): acc[w] += np.array(x); acc['all'] += np.array(x)
    return {w: dict(epe4=x[0] / max(1, x[1]), n=int(x[1]), cos=x[2] / max(1, x[3]), speed_ratio=x[4] / max(1, x[3])) for w, x in acc.items()}


def agg_obj(results, stems, names):
    """ADE over bodies that move (GT net displacement > 0.5 token), split before / after the first GT event, + decision flags.
    CLIP-weighted: bodies are averaged inside each clip first (one rolling_ramp_objects clip has dozens of bodies)."""
    out = {n: collections.defaultdict(list) for n in names}; flags = collections.Counter(); nb = 0; evs = []
    for r in results:
        if r['stem'] not in stems: continue
        cl = {n: collections.defaultdict(list) for n in names}
        for o in r['obj']:
            if o['gt_disp'] < 0.25:   # bodies that stay put in reality: count spurious generated motion
                flags['static_bodies'] += 1; flags['spurious'] += int(np.linalg.norm(o['gen_vec']) > 1.0)
            if o['gt_disp'] <= 0.5: continue
            nb += 1; fr = np.array(o['fr']); ok = np.array(o['ok']); ev = o['ev']
            pre = ok & ((fr <= ev) if ev is not None else np.ones_like(ok)); post = ok & (fr > ev) if ev is not None else np.zeros_like(ok)
            for n in names:
                e = np.array(o['err'][n]); cl[n]['ade'].append(e[ok].mean() if ok.any() else np.nan); cl[n]['fde'].append(e[ok][-1] if ok.any() else np.nan)
                cl[n]['pre'].append(e[pre].mean() if pre.any() else np.nan); cl[n]['post'].append(e[post].mean() if post.any() else np.nan)
            g, q = np.array(o['gt_vec']), np.array(o['gen_vec']); dg, dq = np.linalg.norm(g), np.linalg.norm(q); dec = False
            if dg > 1 and dq < 0.3 * dg: flags['missed'] += 1; dec = True
            elif dg > 1 and dq >= 0.3 * dg and (g @ q) / (dg * dq) < 0.5: flags['wrong_dir'] += 1; dec = True
            if o['triggered']: flags['triggered'] += 1
            if ev is not None: flags['has_event'] += 1; evs.append(ev)
            e = np.array(o['err']['raw'])[ok].mean() if ok.any() else 0.0; flags['_err_all'] += e; flags['_err_dec'] += e if dec else 0.0
        for n in names:
            for k, v in cl[n].items():
                v = np.array(v, float)
                if np.isfinite(v).any(): out[n][k].append(float(np.nanmean(v)))
    res = {n: {k: float(np.mean(v)) if len(v) else None for k, v in d.items()} for n, d in out.items()}
    share = flags.pop('_err_dec', 0.0) / max(1e-9, flags.pop('_err_all', 0.0))
    q = np.percentile(evs, [25, 50, 75]).round(1).tolist() if evs else None
    return res, dict(flags, bodies=nb, decision_share_of_raw_ade=round(float(share), 3), first_event_frame_q25_50_75=q)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', default=DW + '/runs/corr-base'); ap.add_argument('--suites', default='nv,piq,wisa')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--real-as-gen', action='store_true', help='NVIDIA only, see real_as_gen()')
    a = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'CPU job only: submit srcfield/slurm/corr_eval.sbatch'
    od = a.gen + ('/report_realgen' if a.real_as_gen else '/report'); os.makedirs(od, exist_ok=True); nproc = int(os.environ.get('SLURM_CPUS_PER_TASK', '4')); t0 = time.time()
    RES, META = {}, {}
    for s in (['nv'] if a.real_as_gen else a.suites.split(',')):
        if not a.real_as_gen and not os.path.exists('%s/labels/%s_gen.npz' % (a.gen, s)): print('no labels for', s, flush=True); continue
        jobs, meta = suite_jobs(s, a.gen, a.limit, real_as_gen(a.limit) if a.real_as_gen else None); print(s, len(jobs), 'clips', flush=True)
        with Pool(nproc) as p: RES[s] = p.map(clip_job, jobs, chunksize=2)
        META[s] = meta; print(s, 'done %.0fs' % (time.time() - t0), flush=True)
    names = [vname(v) for v in variants()]; J = {}; L = []
    # choose the variant on the NVIDIA non-held-out clips (token EPE4 vs the simulator, all generated rows)
    sel = None
    if 'nv' in RES:
        tune = {st for st, m in META['nv'].items() if not m['heldout']}; test = {st for st, m in META['nv'].items() if m['heldout']}
        if not tune or not test: tune = test = set(META['nv']); print('WARNING: tuning and held-out sets overlap (smoke-size run)', flush=True)
        grid = {n: agg_tok(RES['nv'], 'gen', n, 'sim', tune)['all']['epe4'] for n in names}; sel = min(grid, key=grid.get); J['nv_tune_grid'] = grid
        L += ['# Structured correction of base-H3 motion: experiment 1', '', 'Variant chosen on %d NVIDIA non-held-out clips: **%s** (token EPE4 vs simulator; raw %.4f, S %.4f, chosen %.4f).' %
              (len(tune), sel, grid['raw'], grid['S'], grid[sel]), '', 'Grid (EPE4 vs simulator, tuning clips): ' + ', '.join('%s %.4f' % kv for kv in grid.items()), '']
    show = ['raw', 'S'] + ([sel] if sel and sel not in ('raw', 'S') else [])
    for s, res in RES.items():
        L += ['## %s (%d clips)' % (s, len(res)), '']
        sets = {'all': None}
        if s == 'nv': sets = {'held-out (odd md5)': test, 'tuning (even md5)': tune}
        refs = sorted({k[2] for r in res for k in r['tok']})
        for sn, ss in sets.items():
            for ref in refs:
                L += ['Token level, %s clips, reference = %s (EPE4 token per 4 frames; cos / speed ratio on tokens moving in both):' % (sn, ref), '',
                      '| field | variant | ' + ' | '.join('EPE4 %s' % w for w in [*('%d-%d' % (a_, b_ - 1) for a_, b_ in WIN[s]), 'all']) + ' | cos all | speed ratio all |',
                      '|' + ' --- |' * (len(WIN[s]) + 5)]
                for who in ('gen', 'ctrl', 'floor'):
                    for n in show:
                        t = agg_tok(res, who, n, ref, ss)
                        if not t: continue
                        J['%s|%s|%s|%s|%s' % (s, sn, who, n, ref)] = t
                        L.append('| %s | %s | %s | %.3f | %.3f |' % ({'gen': 'generated', 'ctrl': 'control (real)', 'floor': 'other real take (floor)'}[who], n,
                                 ' | '.join('%.4f' % t[w]['epe4'] for w in [*('%d-%d' % (a_, b_ - 1) for a_, b_ in WIN[s]), 'all']), t['all']['cos'], t['all']['speed_ratio']))
                t = J.get('%s|%s|gen|raw|%s' % (s, sn, ref))
                if t: L += ['Raw generated speed ratio by window (velocity decay check): ' + ', '.join('%s %.2f' % (w, x['speed_ratio']) for w, x in t.items()), '']
                L.append('')
        if s == 'nv':
            nm = names + ['cv_ctx', 'zero'] + ['ctrl:' + n for n in names]
            for sn, ss in sets.items():
                o, fl = agg_obj(res, ss, nm); J['nv_obj|' + sn] = dict(obj=o, flags=fl)
                L += ['(ADE / FDE are clip-weighted means; decision flags count bodies and use the same path measurement as the real-video control.)', '']
                L += ['Object level, %s clips: %d moving bodies; %s' % (sn, fl.get('bodies', 0), ', '.join('%s %s' % kv for kv in fl.items() if kv[0] != 'bodies')), '',
                      '| path | ADE | FDE | before first event | after first event |', '| --- | --- | --- | --- | --- |']
                for n in show + ['cv_ctx', 'zero'] + ['ctrl:' + x for x in show]:
                    x = o[n]
                    if x.get('ade') is None: continue
                    L.append('| %s | %.3f | %.3f | %.3f | %s |' % (n, x['ade'], x['fde'], x['pre'], '%.3f' % x['post'] if x['post'] is not None else '-'))
                L.append('')
    if 'nv' in RES:   # per scene, all NVIDIA clips, token EPE4 vs the simulator
        scenes = sorted({m['scene'] for m in META['nv'].values()})
        L += ['## nv per scene (all clips; token EPE4 vs simulator, all generated rows)', '', '| scene | clips | ' + ' | '.join('gen %s' % n for n in show) + ' | ' + ' | '.join('control %s' % n for n in show) + ' |', '|' + ' --- |' * (2 + 2 * len(show))]
        for sc in scenes:
            ss = {st for st, m in META['nv'].items() if m['scene'] == sc}; row = []
            for who in ('gen', 'ctrl'):
                for n in show:
                    t = agg_tok(RES['nv'], who, n, 'sim', ss); row.append('%.4f' % t['all']['epe4'] if t else '-'); J['nv_scene|%s|%s|%s' % (sc, who, n)] = t.get('all') if t else None
            L.append('| %s | %d | %s |' % (sc, len(ss), ' | '.join(row)))
        L.append('')
    J['selected'] = sel; J['lams'] = LAMS; J['jerk'] = JERK
    open(od + '/corr_report.md', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(od + '/corr_report.json', 'w'), indent=1, default=float)
    print('\n'.join(L)); print('EVAL_DONE %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
