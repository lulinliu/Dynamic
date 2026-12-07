#!/usr/bin/env python3
"""diagnose.py -- LPD milestone M3: why does the deterministic Evolve 'move too little'? Evaluation only, on existing E0 checkpoints
(runs/lpd-e0/<run>/ckpt.pt, the first E0 round: per-body weighting, seed 0). CPU job (srcfield/slurm/lpd_diag.sbatch), no GPU, no training.

Each run is rebuilt exactly as it was trained (model.py / train_dyn.py are imported, not copied): the run's split (train_dyn.splits), the run's
feature standardisation (train_dyn.Feat = statistics of that run's training clips), the run's best checkpoint. As a check, the test_id (and
test_ood) ade68 of dynamic bodies is recomputed with train_dyn.score and compared with the run's result.json ('repro' in the output).
Predictions: every future frame 1..88, read out at each body's COM of frame 16 (model.readout, the E0 readout), plus the dense field D at the
frames 4, 8, .., 88. Parts: train (a fixed subsample of --ntrain clips), val, test_id, test_ood.

Unless said otherwise a 'speed ratio' is |pred| / |gt| of the displacement since frame 16 at one future frame, over dynamic bodies (class
moving or triggered, train_dyn.load_gt) that are valid at that frame and have |gt| > 0.25 token.  med = median over bodies, mean = mean over
bodies, rom = mean |pred| / mean |gt|, med_c = median over clips of the per-clip median (a clip with 185 bodies counts once).
  T1  speed ratio at frames 20 / 44 / 68 per part, per class at 68, per scene at 68; cos of the displacement at 68.
  T2  distribution of the per-body ratio at 68: deciles and the fractions < 0.1, 0.1-0.5, 0.5-1.5, > 1.5.
  T3  error decomposition over frames 4..68: ade; ade_dir = error after rescaling every prediction to the GT magnitude (direction error only);
      ade_mag = | |pred| - |gt| | (magnitude error only: the prediction rotated onto the GT direction).
  T4  size / readout: ratio at 68 by footprint (tokens with tok == body; 0 = the body owns no token of the dense target), by the distance of
      the COM from the centre of its token, by the bilinear readout weight that falls on static tokens (tok == -1) and on the body's own tokens;
      for bodies with a footprint: the readout ratio next to the ratio of the dense field averaged over the body's own tokens, and of the
      token that contains the COM.
  T5  events: first event of the body after frame 16 on the exact COM track (the rule of corr_eval.body_events, re-implemented: 4-frame
      window velocities on the true source times, event at frame t + 1 if |(v3 - v2) - (v2 - v1)| > 0.05 token / frame; constant acceleration
      gives 0). Bodies with an event at future frame <= 68: ade before / after the event, ratio of the displacement at the last scored frame
      before the event, ratio and cos of the displacement INCREMENT from that frame to 68. Bodies without such an event: ratio at 68.
      With 0.05 nearly every dynamic body has an event (97 %), so the same table is also given for a 5 x stricter threshold, 0.25 ('t5_j25').
  T6  disagreement of the variants (v1 / v2 / v3 of the same source and split) as an uncertainty proxy: spread = rms distance of the three
      predictions at 68 from their mean; ratio by quartile of spread / |gt|; rank correlation of spread / |gt| with the ratio; ratio of the
      mean of the three predictions.
  T7  triggered bodies (at rest at frame 16, |gt| > 0.25 at 68): fraction predicted to move at all (|pred| > 0.25 at 68), onset = first frame
      with displacement > 0.25 token (pred minus gt, frames). Static bodies: fraction with |pred| > 0.25 at 68 (spurious motion).
Output: <out>/diag.json (everything) and <out>/diag.md (tables). Both are rewritten (atomically) after every run, so a job that is cut short
keeps the runs it finished. --merge a,b,c joins the diag.json of several jobs (lpd_diag.sbatch runs one job per split so that v1 / v2 / v3 of a
split, which T6 needs together, are in one job) into <out>. Nothing is clipped or truncated; a shape mismatch or a missing checkpoint stops the job."""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, train_dyn as TD

DW = TD.DW; EVF = TD.EVF; TEV = TD.TEV; GH, GW = TD.GH, TD.GW; REF = TD.REF; NOEV = 10 ** 6
RUNS = ('id-h3ctx-v2,id-h3ctx-v3,lo-bl-h3ctx-v2,lo-bl-h3ctx-v3,lo-wb-h3ctx-v2,lo-wb-h3ctx-v3,sp-h3ctx-v2,sp-h3ctx-v3,id-vae-v2,lo-bl-vae-v2,'
        'id-oracle-v3,lo-bl-oracle-v3,id-h3ctx-v1,lo-bl-h3ctx-v1,lo-wb-h3ctx-v1')
PARTS = ('train', 'val', 'test_id', 'test_ood')


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ---------------------------------------------------------------- ground truth extras
def src_times(n_src=150, sfps=30.0, fps=24.0, nf=107):
    """true time of every clip frame in clip-frame units (gt_tracks.src_index: clip frame k = the source frame nearest to t0 + k / fps)"""
    dur = n_src / sfps; t0 = max(0.0, (dur - (nf - 1) / fps - 1e-3) / 2); ts = np.arange(n_src) / sfps
    return np.array([int(np.argmin(np.abs(ts - (t0 + k / fps)))) for k in range(nf)], np.float64) / sfps * fps


def events(root, Q, jerk=0.05, w=4):
    """(n_clip, Q) int: clip frame of every body's first event after frame 16 (corr_eval.body_events' rule), NOEV if none"""
    z = np.load(root + '/gt.npz'); off = z['off']; n = len(off) - 1; tau = src_times(); ev = np.full((n, Q), NOEV, np.int64)
    P = z['P'].astype(np.float64); ok = z['ok'].astype(bool); assert P.shape[1] == len(tau) == 107, P.shape
    first = np.full(len(P), NOEV, np.int64)
    vel = lambda i, j: (P[:, j] - P[:, i]) / (tau[j] - tau[i])
    for t in range(16, P.shape[1] - w):
        good = ok[:, t - 2 * w] & ok[:, t - w] & ok[:, t] & ok[:, t + w]
        v1, v2, v3 = vel(t - 2 * w, t - w), vel(t - w, t), vel(t, t + w)
        hit = good & (np.linalg.norm((v3 - v2) - (v2 - v1), axis=-1) > jerk) & (first == NOEV); first[hit] = t + 1
    for i in range(n): ev[i, :off[i + 1] - off[i]] = first[off[i]:off[i + 1]]
    return ev


# ---------------------------------------------------------------- statistics
def rstat(pm, gm, clip=None):
    if len(pm) == 0: return dict(n=0)
    r = pm / gm; o = dict(n=int(len(r)), med=float(np.median(r)), mean=float(r.mean()), rom=float(pm.mean() / gm.mean()))
    if clip is not None:
        cs = np.unique(clip); o['med_c'] = float(np.median([np.median(r[clip == c]) for c in cs])); o['nclip'] = int(len(cs))
    return o


def cosv(a, b): return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)


def spearman(a, b):
    if len(a) < 3: return float('nan')
    ra = np.argsort(np.argsort(a)).astype(np.float64); rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def binned(key, edges, names, pm, gm, extra=None):
    """ratio statistics of the bodies whose key falls in [edges[i], edges[i + 1]); extra: dict name -> (pm', gm') scored on the same bodies"""
    out = {}
    for i, nm in enumerate(names):
        s = (key >= edges[i]) & (key < edges[i + 1]); out[nm] = rstat(pm[s], gm[s])
        for en, (p2, g2) in (extra or {}).items(): out[nm][en] = rstat(p2[s], g2[s]).get('med')
    return out


def analyse(pred, Dev, gt, ev, scenes, ev2=None):
    """pred (n, Q, 88, 2) at frames 1..88; Dev (n, 22, N, 2) dense field at EVF; gt: numpy arrays of the part's clips; ev (n, Q) event frames"""
    tgt, val, cls, q, tok, grp = gt['d'], gt['val'], gt['cls'], gt['q'], gt['tok'], gt['grp']; n, Q = cls.shape; N = GH * GW
    pm = np.linalg.norm(pred, axis=-1); gm = np.linalg.norm(tgt, axis=-1); dyn = cls > 0
    clip = np.broadcast_to(np.arange(n)[:, None], (n, Q)); scn = np.broadcast_to(grp[:, None], (n, Q))
    sel = lambda f, c=dyn: val[:, :, f - 1] & c & (gm[:, :, f - 1] > 0.25)
    out = dict(clips=int(n), bodies=dict(static=int((val[:, :, 0] & (cls == 0)).sum()), moving=int((val[:, :, 0] & (cls == 1)).sum()),
                                         triggered=int((val[:, :, 0] & (cls == 2)).sum())))
    # ---- T1
    t1 = {}
    for f in (20, 44, 68): s = sel(f); t1['f%d' % f] = rstat(pm[:, :, f - 1][s], gm[:, :, f - 1][s], clip[s])
    for nm, c in (('moving', cls == 1), ('triggered', cls == 2)): s = sel(68, c); t1[nm + '68'] = rstat(pm[:, :, 67][s], gm[:, :, 67][s], clip[s])
    s68 = sel(68); p68, g68 = pred[:, :, 67], tgt[:, :, 67]; pm68, gm68 = pm[:, :, 67], gm[:, :, 67]; cs = cosv(p68, g68)
    if s68.any(): t1.update(cos68_med=float(np.median(cs[s68])), cos68_mean=float(cs[s68].mean()), cos68_neg=float((cs[s68] < 0).mean()), moved68=float((pm68[s68] > 0.25).mean()))
    t1['scene'] = {}
    for u in np.unique(grp):
        s = s68 & (scn == u); r = rstat(pm68[s], gm68[s], clip[s])
        if r['n']: r.update(cos_med=float(np.median(cs[s])), gt_med=float(np.median(gm68[s])), clips=int((grp == u).sum()))
        t1['scene'][scenes[int(u)]] = r
    out['t1'] = t1
    # ---- T2
    t2 = {}
    for nm, c in (('dyn', dyn), ('moving', cls == 1), ('triggered', cls == 2)):
        s = sel(68, c)
        if not s.any(): t2[nm] = dict(n=0); continue
        r = pm68[s] / gm68[s]
        t2[nm] = dict(n=int(s.sum()), deciles=[float(x) for x in np.percentile(r, [10, 20, 30, 40, 50, 60, 70, 80, 90])], lt01=float((r < 0.1).mean()),
                      b01_05=float(((r >= 0.1) & (r < 0.5)).mean()), b05_15=float(((r >= 0.5) & (r < 1.5)).mean()), gt15=float((r >= 1.5).mean()),
                      cos_neg=float((cs[s] < 0).mean()))
    out['t2'] = t2
    # ---- T3
    fi = [f - 1 for f in EVF if f <= 68]; m = val[:, :, fi] & dyn[..., None]; P_, T_ = pred[:, :, fi], tgt[:, :, fi]; pmf, gmf = pm[:, :, fi], gm[:, :, fi]
    sc = np.where(pmf > 1e-6, gmf / np.maximum(pmf, 1e-6), 1.0)
    e = np.linalg.norm(P_ - T_, axis=-1); ed = np.linalg.norm(P_ * sc[..., None] - T_, axis=-1); em = np.abs(pmf - gmf)
    mm = lambda x, k: float(x[k].mean()) if k.any() else float('nan')
    out['t3'] = dict(n=int(m.sum()), ade=mm(e, m), ade_dir=mm(ed, m), ade_mag=mm(em, m), mag_bias=mm(pmf - gmf, m),
                     fde68=mm(e[:, :, -1], m[:, :, -1]), fde68_dir=mm(ed[:, :, -1], m[:, :, -1]), fde68_mag=mm(em[:, :, -1], m[:, :, -1]), gt_mag68=mm(gmf[:, :, -1], m[:, :, -1]))
    # ---- T4
    ar = np.arange(Q); oh = (tok[:, None, :] == ar[None, :, None]); fp = oh.sum(-1)                                   # (n, Q, N), (n, Q)
    k68 = EVF.index(68); D68 = Dev[:, k68]                                                                              # (n, N, 2)
    dense = np.einsum('nqt,ntc->nqc', oh.astype(np.float32), D68) / np.maximum(fp, 1)[..., None]
    ix = np.clip(np.floor(q[..., 0]), 0, GW - 1).astype(np.int64); iy = np.clip(np.floor(q[..., 1]), 0, GH - 1).astype(np.int64)
    near = np.take_along_axis(D68, np.broadcast_to((iy * GW + ix)[..., None], (n, Q, 2)), 1)
    offc = np.linalg.norm(q - (np.floor(q) + 0.5), axis=-1)
    fx, fy = q[..., 0] - 0.5, q[..., 1] - 0.5; x0, y0 = np.floor(fx), np.floor(fy); w_sta = np.zeros((n, Q)); w_own = np.zeros((n, Q)); w_unk = np.zeros((n, Q)); w_oth = np.zeros((n, Q))
    for dx in (0, 1):
        for dy in (0, 1):
            w = (1 - np.abs(fx - x0 - dx)) * (1 - np.abs(fy - y0 - dy))                                                # grid_sample, bilinear, border-clamped
            idx = (np.clip(y0 + dy, 0, GH - 1) * GW + np.clip(x0 + dx, 0, GW - 1)).astype(np.int64); tk = np.take_along_axis(tok, idx, 1)
            w_sta += w * (tk == -1); w_unk += w * (tk == -2); w_own += w * (tk == ar[None]); w_oth += w * ((tk >= 0) & (tk != ar[None]))
    assert np.allclose(w_sta + w_unk + w_own + w_oth, 1.0, atol=1e-4)
    s = s68; A = lambda x: x[s]; dm = np.linalg.norm(dense, axis=-1); nm_ = np.linalg.norm(near, axis=-1); has = A(fp) >= 1
    t4 = dict(footprint=binned(A(fp), [0, 1, 2, 4, 9, 10 ** 9], ['0', '1', '2-3', '4-8', '9+'], A(pm68), A(gm68), dict(dense=(A(dm), A(gm68)), near=(A(nm_), A(gm68)))),
              offcentre=binned(A(offc), [0, 0.2, 0.4, 9], ['<0.2', '0.2-0.4', '>=0.4'], A(pm68), A(gm68)),
              w_static=binned(A(w_sta), [-1, 0.05, 0.5, 9], ['<0.05', '0.05-0.5', '>=0.5'], A(pm68), A(gm68)),
              w_own=binned(A(w_own), [-1, 0.05, 0.5, 9], ['<0.05', '0.05-0.5', '>=0.5'], A(pm68), A(gm68)),
              w_unknown=binned(A(w_unk), [-1, 0.05, 0.5, 9], ['<0.05', '0.05-0.5', '>=0.5'], A(pm68), A(gm68)),
              with_footprint=dict(readout=rstat(A(pm68)[has], A(gm68)[has]), dense=rstat(A(dm)[has], A(gm68)[has]), near=rstat(A(nm_)[has], A(gm68)[has])),
              all=dict(readout=rstat(A(pm68), A(gm68)), near=rstat(A(nm_), A(gm68))),
              weights=dict(static=float(A(w_sta).mean()), own=float(A(w_own).mean()), unknown=float(A(w_unk).mean()), other=float(A(w_oth).mean()),
                           frac_no_footprint=float((A(fp) == 0).mean())) if s.any() else {})
    gs = A(gm68)
    if s.any(): t4['gt_mag'] = binned(gs, [0, 1, 3, 6, 10 ** 9], ['0.25-1', '1-3', '3-6', '>=6'], A(pm68), gs)
    out['t4'] = t4
    # ---- T5
    evf = np.array([f for f in EVF if f <= 68]); nn = lambda x: np.linalg.norm(x, axis=-1)
    for key, ev_ in (('t5', ev), ('t5_j25', ev2)):
        if ev_ is None: continue
        fe = np.where(ev_ >= NOEV, NOEV, ev_ - REF); hasev = (fe >= 1) & (fe <= 68)
        pre = evf[None, None, :] < fe[..., None]; mh = m & hasev[..., None]
        kpre = np.clip((np.minimum(fe, 10 ** 5) - 1) // 4, 0, 17)                                                          # number of scored frames before the event
        Pz = np.concatenate([np.zeros((n, Q, 1, 2), pred.dtype), P_], 2); Tz = np.concatenate([np.zeros((n, Q, 1, 2), tgt.dtype), T_], 2)
        vz = np.concatenate([np.ones((n, Q, 1), bool), val[:, :, fi]], 2); gi = np.broadcast_to(kpre[..., None, None], (n, Q, 1, 2))
        ppre = np.take_along_axis(Pz, gi, 2)[:, :, 0]; tpre = np.take_along_axis(Tz, gi, 2)[:, :, 0]; vpre = np.take_along_axis(vz, kpre[..., None], 2)[:, :, 0]
        s_pre = hasev & dyn & (kpre >= 1) & vpre & (np.linalg.norm(tpre, axis=-1) > 0.25)
        pin, tin = p68 - ppre, g68 - tpre; s_post = hasev & dyn & vpre & val[:, :, 67] & (np.linalg.norm(tin, axis=-1) > 0.25)
        s_no = s68 & ~hasev; ci = cosv(pin, tin)
        t5 = dict(n_event=int((hasev & dyn & val[:, :, 0]).sum()), n_noevent=int((~hasev & dyn & val[:, :, 0]).sum()),
                  ade_pre=mm(e, mh & pre), ade_post=mm(e, mh & ~pre), ade_noevent=mm(e, m & ~hasev[..., None]),
                  ade_dir_pre=mm(ed, mh & pre), ade_dir_post=mm(ed, mh & ~pre), ade_mag_pre=mm(em, mh & pre), ade_mag_post=mm(em, mh & ~pre),
                  ratio_pre=rstat(nn(ppre)[s_pre], nn(tpre)[s_pre]), ratio_post_incr=rstat(nn(pin)[s_post], nn(tin)[s_post]),
                  cos_post_incr_med=float(np.median(ci[s_post])) if s_post.any() else float('nan'), cos_post_incr_neg=float((ci[s_post] < 0).mean()) if s_post.any() else float('nan'),
                  ratio_noevent68=rstat(pm68[s_no], gm68[s_no]), cos_noevent68_med=float(np.median(cs[s_no])) if s_no.any() else float('nan'),
                  ratio_event68=rstat(pm68[s68 & hasev], gm68[s68 & hasev]))
        for nm, lo, hi in (('ev1-20', 1, 20), ('ev21-44', 21, 44), ('ev45-68', 45, 68)):
            k = s68 & (fe >= lo) & (fe <= hi); t5['ratio68_' + nm] = rstat(pm68[k], gm68[k])
        out[key] = t5
    # ---- T7
    tr = sel(68, cls == 2); big = lambda x: x > 0.25; nf = pm.shape[2]
    on = lambda x, v: np.where((big(x) & v).any(-1), (big(x) & v).argmax(-1) + 1, NOEV)
    og = on(gm, val); op = on(pm, np.ones_like(val)); both = tr & (og < NOEV) & (op < NOEV); st = val[:, :, 67] & (cls == 0)
    t7 = dict(n=int(tr.sum()), moved=float(big(pm68[tr]).mean()) if tr.any() else float('nan'), never_in_88=float((op[tr] >= NOEV).mean()) if tr.any() else float('nan'),
              onset_gt_med=float(np.median(og[both])) if both.any() else float('nan'), onset_diff_med=float(np.median((op - og)[both])) if both.any() else float('nan'),
              onset_diff_absmean=float(np.abs((op - og)[both]).mean()) if both.any() else float('nan'), onset_late=float(((op - og)[both] > 4).mean()) if both.any() else float('nan'),
              onset_early=float(((op - og)[both] < -4).mean()) if both.any() else float('nan'), ratio68=rstat(pm68[tr], gm68[tr]),
              static_n=int(st.sum()), static_spurious=float(big(pm68[st]).mean()) if st.any() else float('nan'), static_mag_med=float(np.median(pm68[st])) if st.any() else float('nan'),
              static_mag_mean=float(pm68[st].mean()) if st.any() else float('nan'))
    out['t7'] = t7; assert nf == TEV
    return out, dict(p68=p68.copy(), g68=g68.copy(), s68=s68.copy())


def t6(group):
    """group: variant -> dict(p68, g68, s68) of the same clips"""
    vs = sorted(group); P = np.stack([group[v]['p68'] for v in vs]); g = group[vs[0]]['g68']; s = group[vs[0]]['s68']
    for v in vs: assert np.array_equal(group[v]['s68'], s) and np.array_equal(group[v]['g68'], g), 'variants scored on different bodies'
    if not s.any(): return dict(n=0)
    mean = P.mean(0); spread = np.sqrt(((P - mean[None]) ** 2).sum(-1).mean(0)); gm = np.linalg.norm(g, axis=-1)[s]; rel = spread[s] / gm
    pmv = {v: np.linalg.norm(P[i], axis=-1)[s] for i, v in enumerate(vs)}; pmm = np.linalg.norm(mean, axis=-1)[s]
    o = dict(n=int(s.sum()), variants=vs, ratio={v: rstat(pmv[v], gm) for v in vs}, ratio_mean_pred=rstat(pmm, gm), spread_med=float(np.median(spread[s])), rel_spread_med=float(np.median(rel)),
             spearman_rel_spread_vs_ratio={v: spearman(rel, pmv[v] / gm) for v in vs}, spearman_abs_spread_vs_ratio={v: spearman(spread[s], pmv[v] / gm) for v in vs})
    qs = np.quantile(rel, [0.25, 0.5, 0.75]); edges = [-1, qs[0], qs[1], qs[2], np.inf]; o['quartile_edges_rel_spread'] = [float(x) for x in qs]; o['by_quartile'] = {}
    for i in range(4):
        k = (rel > edges[i]) & (rel <= edges[i + 1])
        o['by_quartile']['q%d' % (i + 1)] = dict(n=int(k.sum()), gt_med=float(np.median(gm[k])) if k.any() else float('nan'), mean_pred=rstat(pmm[k], gm[k]).get('med'),
                                                 **{v: rstat(pmv[v][k], gm[k]).get('med') for v in vs})
    return o


# ---------------------------------------------------------------- report
def f3(x): return '-' if x is None or (isinstance(x, float) and x != x) else ('%.3f' % x if isinstance(x, float) else str(x))


def table(head, rows): return '\n'.join(['| ' + ' | '.join(head) + ' |', '| ' + ' | '.join(['---'] * len(head)) + ' |'] + ['| ' + ' | '.join(f3(c) for c in r) + ' |' for r in rows]) + '\n'


def write(res, out):
    with open(out + '/diag.json.tmp', 'w') as fh: json.dump(res, fh, indent=1)
    os.replace(out + '/diag.json.tmp', out + '/diag.json')
    R = [k for k in res if not k.startswith('_')]; L = ['# LPD M3: why does the deterministic Evolve move too little? (diagnose.py, evaluation only)\n',
         'Checkpoints: runs/lpd-e0 (first E0 round, per-body weighting, seed 0). Units: tokens (32 px). ratio = |pred| / |gt| of the displacement since frame 16, '
         'dynamic bodies with |gt| > 0.25 token; med = median over bodies, med_c = median over clips of the per-clip median, rom = mean |pred| / mean |gt|. '
         'train = a fixed subsample of the training clips.\n']
    g = lambda d, *ks: (g(d.get(ks[0], {}), *ks[1:]) if len(ks) > 1 else d.get(ks[0])) if isinstance(d, dict) else None
    L.append('## Reproduction check (ade68 of dynamic bodies, recomputed here vs the run\'s result.json)\n')
    L.append(table(['run', 'part', 'here', 'result.json', 'diff'], [[r, p, v['here'], v['json'], v['here'] - v['json']] for r in R for p, v in res[r]['_repro'].items()]))
    L.append('## T1 speed ratio by run and part\n')
    rows = []
    for r in R:
        for p in PARTS:
            t = g(res[r], p, 't1')
            if t and g(t, 'f68', 'n'): rows.append([r, p, res[r][p]['clips'], g(t, 'f68', 'n'), g(t, 'f20', 'med'), g(t, 'f44', 'med'), g(t, 'f68', 'med'), g(t, 'f68', 'med_c'), g(t, 'f68', 'mean'), g(t, 'f68', 'rom'),
                                                    g(t, 'moving68', 'med'), g(t, 'triggered68', 'med'), t.get('cos68_med'), t.get('cos68_neg'), t.get('moved68')])
    L.append(table(['run', 'part', 'clips', 'bodies@68', 'med20', 'med44', 'med68', 'med_c68', 'mean68', 'rom68', 'moving68', 'trig68', 'cos68 med', 'cos68<0', 'moved68'], rows))
    L.append('## T1 per scene at frame 68 (med ratio / clip-median ratio / median cos / median |gt| / bodies)\n')
    rows = []
    for r in R:
        for p in PARTS:
            for s_, v in (g(res[r], p, 't1', 'scene') or {}).items():
                if v.get('n'): rows.append([r, p, s_, v['clips'], v['n'], v['med'], v.get('med_c'), v['rom'], v.get('cos_med'), v.get('gt_med')])
    L.append(table(['run', 'part', 'scene', 'clips', 'bodies', 'med', 'med_c', 'rom', 'cos med', '|gt| med'], rows))
    L.append('## T2 distribution of the per-body ratio at 68 (dynamic bodies)\n')
    rows = []
    for r in R:
        for p in PARTS:
            t = g(res[r], p, 't2', 'dyn')
            if t and t.get('n'): rows.append([r, p, t['n']] + [t['deciles'][i] for i in (0, 2, 4, 6, 8)] + [t['lt01'], t['b01_05'], t['b05_15'], t['gt15'], t['cos_neg']])
    L.append(table(['run', 'part', 'n', 'p10', 'p30', 'p50', 'p70', 'p90', '<0.1', '0.1-0.5', '0.5-1.5', '>=1.5', 'cos<0'], rows))
    L.append('## T3 error decomposition, frames 4..68 (ade_dir: magnitude set to GT; ade_mag: direction set to GT; mag_bias = mean(|pred| - |gt|))\n')
    rows = [[r, p] + [g(res[r], p, 't3', k) for k in ('n', 'ade', 'ade_dir', 'ade_mag', 'mag_bias', 'fde68', 'fde68_dir', 'fde68_mag', 'gt_mag68')] for r in R for p in PARTS if g(res[r], p, 't3', 'n')]
    L.append(table(['run', 'part', 'n', 'ade', 'ade_dir', 'ade_mag', 'mag_bias', 'fde68', 'fde68_dir', 'fde68_mag', '|gt|68 mean'], rows))
    L.append('## T4 size and readout at 68: median ratio (n) by bin\n')
    for key, names, title in (('footprint', ['0', '1', '2-3', '4-8', '9+'], 'footprint = tokens owned by the body in the dense target'), ('offcentre', ['<0.2', '0.2-0.4', '>=0.4'], 'distance of the COM from its token centre (tokens)'),
                              ('w_static', ['<0.05', '0.05-0.5', '>=0.5'], 'bilinear readout weight on static tokens'), ('w_own', ['<0.05', '0.05-0.5', '>=0.5'], 'bilinear readout weight on the body\'s own tokens'),
                              ('w_unknown', ['<0.05', '0.05-0.5', '>=0.5'], 'bilinear readout weight on unknown tokens'), ('gt_mag', ['0.25-1', '1-3', '3-6', '>=6'], '|gt| at 68 (tokens)')):
        rows = []
        for r in R:
            for p in PARTS:
                t = g(res[r], p, 't4', key)
                if t and sum(t[nm].get('n', 0) for nm in names): rows.append([r, p] + ['%s (%d)' % (f3(t[nm].get('med')), t[nm].get('n', 0)) for nm in names])
        L.append('by ' + title + '\n'); L.append(table(['run', 'part'] + names, rows))
    rows = []
    for r in R:
        for p in PARTS:
            t = g(res[r], p, 't4')
            if t and g(t, 'with_footprint', 'readout', 'n'):
                w = t.get('weights', {}); rows.append([r, p, g(t, 'with_footprint', 'readout', 'n'), g(t, 'with_footprint', 'readout', 'med'), g(t, 'with_footprint', 'dense', 'med'), g(t, 'with_footprint', 'near', 'med'),
                                                       g(t, 'all', 'readout', 'med'), g(t, 'all', 'near', 'med'), w.get('frac_no_footprint'), w.get('own'), w.get('static'), w.get('unknown'), w.get('other')])
    L.append('bodies with a footprint: COM readout vs the dense field on the body\'s own tokens vs the token containing the COM; mean readout weights\n')
    L.append(table(['run', 'part', 'n fp>=1', 'readout', 'dense own', 'COM token', 'all: readout', 'all: COM token', 'frac no footprint', 'w own', 'w static', 'w unknown', 'w other'], rows))
    for key, thr in (('t5', '0.05'), ('t5_j25', '0.25')):
        L.append('## T5 before / after the body\'s first event, event threshold %s token / frame (bodies with an event at future frame 1..68)\n' % thr)
        rows = []
        for r in R:
            for p in PARTS:
                t = g(res[r], p, key)
                if t and (t['n_event'] or t['n_noevent']):
                    rows.append([r, p, t['n_event'], t['n_noevent'], t['ade_pre'], t['ade_post'], t['ade_noevent'], g(t, 'ratio_pre', 'med'), g(t, 'ratio_post_incr', 'med'), g(t, 'ratio_post_incr', 'rom'), t['cos_post_incr_med'], t['cos_post_incr_neg'],
                                 g(t, 'ratio_noevent68', 'med'), t['cos_noevent68_med'], g(t, 'ratio_event68', 'med'), g(t, 'ratio68_ev1-20', 'med'), g(t, 'ratio68_ev21-44', 'med'), g(t, 'ratio68_ev45-68', 'med')])
        L.append(table(['run', 'part', 'n event', 'n no event', 'ade pre', 'ade post', 'ade no event', 'ratio pre', 'post incr med', 'post incr rom', 'post incr cos', 'post incr cos<0', 'no event: ratio68', 'no event: cos68',
                        'event: ratio68', 'ev 1-20', 'ev 21-44', 'ev 45-68'], rows))
    L.append('## T6 disagreement of v1 / v2 / v3 at 68 (rel spread = rms distance from the 3-mean / |gt|), median ratio by quartile of rel spread\n')
    rows = []
    for k, t in res.get('_t6', {}).items():
        if not t.get('n'): continue
        vs = t['variants']; rows.append([k, t['n'], '/'.join(vs), ' / '.join(f3(t['ratio'][v]['med']) for v in vs), t['ratio_mean_pred']['med'], t['spread_med'], t['rel_spread_med'],
                                         ' / '.join(f3(t['spearman_rel_spread_vs_ratio'][v]) for v in vs)] + [' / '.join(f3(t['by_quartile']['q%d' % i][v]) for v in vs) + ' ; mean ' + f3(t['by_quartile']['q%d' % i]['mean_pred']) for i in (1, 2, 3, 4)])
    L.append(table(['group : part', 'n', 'variants', 'ratio med', 'ratio of mean pred', 'spread med', 'rel spread med', 'spearman(rel spread, ratio)', 'q1 (agree)', 'q2', 'q3', 'q4 (disagree)'], rows))
    L.append('## T7 triggered bodies (at rest at frame 16) and static bodies\n')
    rows = []
    for r in R:
        for p in PARTS:
            t = g(res[r], p, 't7')
            if t and (t['n'] or t['static_n']): rows.append([r, p, t['n'], t['moved'], t['never_in_88'], g(t, 'ratio68', 'med'), t['onset_gt_med'], t['onset_diff_med'], t['onset_diff_absmean'], t['onset_late'], t['onset_early'],
                                                              t['static_n'], t['static_spurious'], t['static_mag_med'], t['static_mag_mean']])
    L.append(table(['run', 'part', 'n trig', 'moved@68', 'never moves', 'ratio68 med', 'gt onset med', 'onset diff med', '|onset diff| mean', 'late > 4', 'early > 4', 'n static', 'static spurious', 'static |pred| med', 'static |pred| mean'], rows))
    with open(out + '/diag.md.tmp', 'w') as fh: fh.write('\n'.join(L))
    os.replace(out + '/diag.md.tmp', out + '/diag.md')


# ---------------------------------------------------------------- main
@torch.no_grad()
def predict(net, xs, g, idx, bs):
    net.eval(); fi = [f - 1 for f in EVF]; preds, dens = [], []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]; D, _ = net([x[j] for x in xs], TEV); assert D.shape[1:] == (TEV, GH * GW, 2), D.shape
        preds.append(M.readout(D, g['q'][j])); dens.append(D[:, fi])
    return torch.cat(preds), torch.cat(dens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=RUNS); ap.add_argument('--e0', default=DW + '/runs/lpd-e0'); ap.add_argument('--out', default=DW + '/runs/lpd-m3')
    ap.add_argument('--ntrain', type=int, default=64); ap.add_argument('--bs', type=int, default=8); ap.add_argument('--bs-v1', type=int, default=4)
    ap.add_argument('--merge', default='', help='comma-separated directories whose diag.json are joined into --out (no evaluation)')
    a = ap.parse_args(); dev = torch.device('cpu'); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    if a.merge:
        res = {'_meta': None, '_t6': {}}
        for d in a.merge.split(','):
            r = json.load(open(d + '/diag.json')); m = r.pop('_meta'); t = r.pop('_t6', {})
            if res['_meta'] is None: res['_meta'] = m
            else: assert m['ntrain'] == res['_meta']['ntrain'], 'parts made with different --ntrain'; res['_meta']['runs'] = res['_meta']['runs'] + m['runs']
            assert not (set(r) & set(res)) and not (set(t) & set(res['_t6'])), 'the same run or group in two parts: ' + d
            res.update(r); res['_t6'].update(t)
        missing = [r for r in res['_meta']['runs'] if r not in res]; res['_meta']['missing'] = missing; t6_ = res.pop('_t6'); res['_t6'] = t6_
        write(res, a.out); log('MERGED %d runs into %s (not finished: %s)' % (len(res) - 2, a.out, missing or 'none')); return
    runs = [r.strip() for r in a.runs.split(',') if r.strip()]
    for r in runs: assert os.path.exists('%s/%s/ckpt.pt' % (a.e0, r)), 'missing checkpoint of ' + r
    cache = torch.load('%s/%s/ckpt.pt' % (a.e0, runs[0]), map_location='cpu', weights_only=True)['args']['cache']
    g, stems, scene, held = TD.load_gt(cache, dev); n = len(stems); Q = g['q'].shape[1]; scenes = sorted(set(scene)); ev = events(cache, Q); ev2 = events(cache, Q, jerk=0.25)
    gnp = {k: g[k].numpy() for k in ('d', 'val', 'cls', 'q', 'tok', 'grp')}; gnp['d'] = gnp['d'][:, :, :TEV]; gnp['val'] = gnp['val'][:, :, :TEV]
    dynb = (gnp['cls'] > 0) & gnp['val'][:, :, 0]
    log('gt: %d clips, Q %d, dynamic bodies %d, with an event at future frame 1..68: %d (threshold 0.05), %d (0.25), scenes %s' % (n, Q, int(dynb.sum()), int((dynb & (ev - REF >= 1) & (ev - REF <= 68)).sum()),
                                                                                                                 int((dynb & (ev2 - REF >= 1) & (ev2 - REF <= 68)).sum()), scenes))
    feats = {}
    def stream(name):
        if name not in feats:
            t0 = time.time(); x = np.load('%s/feat_%s.npy' % (cache, name)); assert len(x) == n, (name, x.shape, n); feats[name] = torch.from_numpy(x)
            log('loaded feat_%s %s %s in %.0f s' % (name, tuple(x.shape), x.dtype, time.time() - t0))
        return feats[name]
    res = {'_meta': dict(runs=runs, ntrain=a.ntrain, frames=[20, 44, 68], note='see the docstring of srcfield/lpd/diagnose.py')}; keep = {}
    for r in runs:
        t0 = time.time(); ck = torch.load('%s/%s/ckpt.pt' % (a.e0, r), map_location='cpu', weights_only=True); ca = ck['args']; rj = json.load(open('%s/%s/result.json' % (a.e0, r)))
        assert ca['cache'] == cache and ca['limit'] == 0, ca
        sp = TD.splits(ca['split'], stems, scene, held, g); assert {k: len(v) for k, v in sp.items()} == rj['sizes'], ('split differs from the run', {k: len(v) for k, v in sp.items()}, rj['sizes'])
        if ca['source'] == 'h3ctx': xs = [stream('h3ctx_l%02d%s' % (int(l), ca['tag'])) for l in ca['layers'].split(',')]; ln = True
        elif ca['source'] == 'vae': xs = [stream('vae')]; ln = False
        elif ca['source'] == 'oracle': xs, _, _, ln, _ = TD.load_feats(argparse.Namespace(**ca), g, dev)
        else: raise SystemExit('source %s is not handled here' % ca['source'])
        dims = [x.shape[-1] for x in xs]; assert dims == ck['dims'] and xs[0].shape[1] == ck['tc'], (dims, ck['dims'], xs[0].shape, ck['tc'])
        if ln: xs = [TD.Feat(x, sp['train']) for x in xs]
        net = M.LPD(dims, ck['tc'], ca['variant'], ca['dim'], 8, ln, False, ca['step']); net.load_state_dict(ck['state']); net.eval()
        tr = sp['train']; sub = tr[np.linspace(0, len(tr) - 1, min(a.ntrain, len(tr))).round().astype(int)]; parts = dict(train=sub, val=sp['val'], test_id=sp['test_id'], test_ood=sp['test_ood'])
        out = {'_args': {k: ca[k] for k in ('source', 'variant', 'layers', 'split', 'w', 'seed')}, '_best_step': rj['best_step'], '_repro': {}}
        for p, idx in parts.items():
            if len(idx) == 0: continue
            it = torch.as_tensor(idx); pred, Dev = predict(net, xs, g, it, a.bs_v1 if ca['variant'] == 'v1' else a.bs)
            if p in ('test_id', 'test_ood', 'val'):
                here = TD.score(pred[:, :, [f - 1 for f in EVF]], g, it)['dyn']['ade68']; ref = rj[p]['model']['dyn']['ade68']; out['_repro'][p] = dict(here=here, json=ref)
                assert abs(here - ref) < 0.05, 'run %s part %s: ade68 %.4f here, %.4f in result.json: the run is not reproduced' % (r, p, here, ref)
            out[p], k = analyse(pred.numpy(), Dev.numpy(), {key: v[idx] for key, v in gnp.items()}, ev[idx], scenes, ev2[idx])
            keep.setdefault((ca['split'], ca['source'], p), {})[ca['variant']] = k
            log('%s %s: %d clips, ratio68 med %s, repro %s' % (r, p, len(idx), f3(out[p]['t1']['f68'].get('med')), out['_repro'].get(p)))
        res[r] = out; res['_t6'] = {'%s %s : %s' % (s_, src, p): t6(v) for (s_, src, p), v in keep.items() if len(v) >= 2}
        write(res, a.out); log('RUN %s done in %.0f s' % (r, time.time() - t0))
    log('DIAG_DONE', a.out + '/diag.md')


if __name__ == '__main__':
    main()
