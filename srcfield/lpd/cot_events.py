#!/usr/bin/env python3
"""cot_events.py --name NAME [--limit n] -- can POINT TRACKS label interaction events? CoTracker3 (offline) on the REAL test clips of the 30 fps
simulator set, checked against the simulator truth (M27-12; user 2026-12-08: the event labels of real videos are to come from a tracker, the
simulator is only the ruler). Criterion written before the run (pivot page, section 8): precision AND recall of the event >= 0.8.

Per test clip (TD.splits('id') test_id, the clips of probe_h3.py / eval_gt.py), the 107 frames of the clip file:
  body tracks   for every body with a frame-16 mask (lpd/maskseq_test.npz, mask index 0 = clip frame 16): up to --npts query points inside the
                ERODED mask at frame 16 (the pixel nearest the centroid + random ones), tracked over all frames (backward tracking for the context
                frames 0..15). Body track = the MEDIAN displacement from frame 16 over the points that are visible at that frame (held when none
                is), at the scored frames 16 + EVF, in tokens (32 px). A body without >= 4 mask pixels has no track: forecast 0, 'not covered'.
  (a) trajectory  the body track against the truth with TD.score (ade68_c of dyn / moving / triggered: the number every state model reports; a
                zero track must read probe_h3's 'zero') + hit1 / hit05 aggregated body -> clip -> clips as probe_h3.hit_rows. This is the error
                of the LABEL SOURCE (surface points vs the true centre of mass; rolling bodies differ by construction).
  (b) event     among the bodies that are STILL in the context (cls 0 never moves / cls 2 triggered): 'moves' = some valid scored frame <= 68
                with > --thr token (default 0.5), the same rule on the truth and on the track. Precision / recall / F1; AUC of the peak
                displacement (ties get their average rank) against cls == 2 (probe_h3's hit_auc) and against the 0.5-token truth; onset error
                (frames) of the true positives; and the three numbers of probe_h3.waves() computed the same way (onset_err_fr with 'never' =
                the frame after the last, onset_pred_share, false_move_share) so the tracker sits in the same table as the read-out heads.
                Reported for all still bodies (not covered = 'does not move') and for the covered ones.
  (c) mask-free a regular grid of queries at frame 16 (--grid px, default 16: 42 x 24 points), nothing from the simulator in the detector:
                  cv   the track leaves the CONSTANT-VELOCITY extrapolation of its own context motion (velocity = displacement over the last
                       8 context frames / 8) by more than --thr token at some scored frame <= 68 where it is visible;
                  acc  its second difference over +-4 frames, |x(t+4) - 2 x(t) + x(t-4)| in tokens, exceeds
                       max(--acck x (median + 1.4826 MAD of that magnitude over the whole track), --accmin) at some t in [16, 16 + 68 - 4].
                Scored with the frame-16 body map: share of truly struck bodies (cls 2 with the 0.5-token event) that contain >= 1 event track
                (of all / of those a grid point falls on), their onset error, and where the event tracks lie: struck bodies, bodies that never
                move, the background, moving bodies (precision over the still content = struck / (struck + never-moving + background)).
CoTracker: code third_party/co-tracker/src (appended to sys.path, so it cannot shadow anything), weights models/facebook__cotracker3/
scaled_offline.pth loaded HERE with torch.load(weights_only=True) (the repo's own loader does not). API as read in cotracker/predictor.py:
video (1, T, 3, H, W) float 0..255, queries (1, N, 3) = (frame, x, y) in pixels, backward_tracking=True -> tracks (1, T, N, 2) px, visible
(1, T, N) bool; a 6 x 6 support grid is added per call by the predictor itself.
-> runs/lpd-cot/<NAME>/result.json + rows.npz (per body: truth, track, coverage; per grid point: body, both events). GPU, minutes."""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD, cache_lat as CL
from h3rig import NF, H, W, log
DW = H3.DW; EVF = TD.EVF; NFV = len(EVF); REF = TD.REF; TOK = 32.0; LE68 = np.array([f <= TD.TTR for f in EVF]); NLE = int(LE68.sum()); MINQ = 4
COT_SRC = DW + '/third_party/co-tracker/src'; COT_W = DW + '/models/facebook__cotracker3/scaled_offline.pth'


def auc_ties(score, pos):
    """rank AUC with tied scores sharing their average rank (probe_h3.auc orders ties by row: a constant score reads != 0.5 there)"""
    score = np.asarray(score, np.float64); pos = np.asarray(pos, bool); n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0: return None
    u, inv, cnt = np.unique(score, return_inverse=True, return_counts=True); hi = np.cumsum(cnt); r = (hi - (cnt - 1) / 2.0)[inv]
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def first_true(m, none):
    """(n, K) bool -> index of the first True per row, `none` where there is none"""
    return np.where(m.any(1), m.argmax(1), none)


def hit_c(err, w, clip, thr):
    """share of (body, valid frame) within thr tokens: per body -> per clip -> over clips (probe_h3.hit_rows)"""
    cnt = w.sum(1); has = cnt > 0
    if not has.any(): return None
    bh = ((err <= thr) & w).sum(1)[has] / cnt[has]; c = clip[has]; return float(np.mean([bh[c == u].mean() for u in np.unique(c)]))


def ev_cv(tr, vis, thr):
    """tr (T, G, 2) px, vis (T, G) -> event (G,), onset index into EVF (NFV = none), peak deviation (tokens, scored frames <= 68)"""
    T, G = vis.shape; v = np.zeros((G, 2)); got = np.zeros(G, bool)
    for k in (8, 6, 4, 10, 12):                                             # the last 8 context frames; another span when frame 16 - 8 is not visible
        m = ~got & vis[REF - k] & vis[REF]; v[m] = (tr[REF, m] - tr[REF - k, m]) / k; got |= m
    fs = np.array([REF + f for f in EVF]); dev = np.linalg.norm(tr[fs] - (tr[REF][None] + v[None] * (fs - REF)[:, None, None]), axis=-1).T / TOK      # (G, NFV)
    w = vis[fs].T & LE68[None]; m = (dev > thr) & w; return m.any(1), first_true(m, NFV), (dev * w).max(1), got


def ev_acc(tr, vis, k, amin, h=4):
    """abrupt change of speed: the +-h second difference against the track's own robust level. -> event (G,), onset frame offset from 16 (-1 none), peak / threshold"""
    T, G = vis.shape; a = np.linalg.norm(tr[2 * h:] - 2 * tr[h:-h] + tr[:-2 * h], axis=-1) / TOK; ok = vis[2 * h:] & vis[h:-h] & vis[:-2 * h]       # (T - 2h, G), centred at t = h .. T - 1 - h
    am = np.where(ok, a, np.nan); med = np.nanmedian(am, 0) if ok.any() else np.zeros(G); med = np.nan_to_num(med); mad = np.nan_to_num(np.nanmedian(np.abs(am - med[None]), 0))
    th = np.maximum(k * (med + 1.4826 * mad), amin); t = np.arange(h, T - h); win = (t >= REF) & (t <= REF + TD.TTR - h); m = (a > th[None]) & ok & win[:, None]
    on = np.where(m.any(0), t[m.argmax(0)] - REF, -1); return m.any(0), on, np.where(ok & win[:, None], a, 0).max(0) / th


def selftest():
    assert auc_ties([0, 0, 0, 0], [1, 0, 1, 0]) == 0.5 and auc_ties([0, 1, 2, 3], [0, 0, 1, 1]) == 1.0 and abs(auc_ties([0, 1, 1, 2], [0, 1, 0, 1]) - 0.875) < 1e-9
    T = NF; t = np.arange(T)[:, None, None].astype(np.float64); tr = np.zeros((T, 4, 2)); vis = np.ones((T, 4), bool)
    tr[:, 0] = [100, 100]                                                   # 0: never moves
    tr[:, 1] = np.concatenate([100 + 2.0 * t[:, 0], 50 + 0 * t[:, 0]], 1)   # 1: constant velocity
    tr[:, 2] = [200, 200]; tr[REF + 30:, 2, 0] += 3.0 * np.arange(T - REF - 30)      # 2: still, struck 30 frames after the context
    tr[:, 3] = np.concatenate([100 + 2.0 * t[:, 0], 50 + 0 * t[:, 0]], 1); tr[REF + 20:, 3, 1] += 2.5 * np.arange(T - REF - 20)   # 3: moving, deflected at +20
    e, on, pk, got = ev_cv(tr, vis, 0.5); assert e.tolist() == [False, False, True, True] and got.all(), (e, on, pk)
    assert EVF[int(on[2])] in (36, 40) and EVF[int(on[3])] in (28, 32), [EVF[int(i)] for i in on[2:]]      # 16 px away from the extrapolation: 6 frames at 3 px, 7 at 2.5 px
    e2, on2, r2 = ev_acc(tr, vis, 4.0, 0.15); assert e2.tolist() == [False, False, True, True] and 26 <= on2[2] <= 30 and 16 <= on2[3] <= 20, (e2, on2, r2)
    log('self-check: tie-aware AUC, constant-velocity and acceleration events on synthetic tracks OK')


def load_tracker(dev):
    assert os.path.isdir(COT_SRC + '/cotracker') and os.path.exists(COT_W), 'CoTracker3 is not at %s / %s' % (COT_SRC, COT_W)
    sys.path.append(COT_SRC)                                                # appended: only the package `cotracker` is taken from there
    from cotracker.predictor import CoTrackerPredictor
    p = CoTrackerPredictor(checkpoint=None, offline=True, window_len=60)    # hubconf.py: the offline CoTracker3 is built with window_len 60 and then given scaled_offline.pth
    sd = torch.load(COT_W, map_location='cpu', weights_only=True); sd = sd['model'] if 'model' in sd else sd; p.model.load_state_dict(sd); return p.to(dev).eval()


@torch.no_grad()
def track(pred, video, q, chunk):
    """q (N, 3) float (frame, x, y) px -> tracks (T, N, 2) px, visible (T, N) bool (numpy); the queries go through in chunks"""
    trs, vis = [], []
    for s in range(0, len(q), chunk):
        qq = torch.from_numpy(q[s:s + chunk]).float().to(video.device)[None]; tr, vi = pred(video, queries=qq, backward_tracking=True)
        assert tr.shape == (1, video.shape[1], qq.shape[1], 2) and vi.shape == tr.shape[:3], (tr.shape, vi.shape)
        trs.append(tr[0].float().cpu().numpy()); vis.append(vi[0].bool().cpu().numpy())
    tr, vi = np.concatenate(trs, 1), np.concatenate(vis, 1); assert np.abs(tr[REF] - q[:, 1:]).max() < 0.05, 'the track does not pass through its query point'
    return tr.astype(np.float64), vi


def body_queries(m, npts, rng):
    """m (H, W) bool mask of ONE body at frame 16 -> (n, 2) float (x, y) inside the eroded mask, the pixel nearest the centroid first"""
    import cv2
    if int(m.sum()) < MINQ: return np.zeros((0, 2))
    er = m
    for it in (2, 1):
        e = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=it).astype(bool)
        if int(e.sum()) >= MINQ: er = e; break
    ys, xs = np.nonzero(er); c = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)); rest = np.delete(np.arange(len(ys)), c)
    pick = [c] + (rest.tolist() if len(rest) <= npts - 1 else rng.choice(rest, npts - 1, replace=False).tolist()); return np.stack([xs[pick], ys[pick]], 1).astype(np.float64)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--out', default=DW + '/runs/lpd-cot'); ap.add_argument('--cache', default=H3.SUB + '/lpd')
    ap.add_argument('--limit', type=int, default=0, help='the first n test clips (smoke)'); ap.add_argument('--npts', type=int, default=16, help='query points per body'); ap.add_argument('--grid', type=int, default=16, help='(c): grid step in px')
    ap.add_argument('--thr', type=float, default=0.5, help='tokens: a body / track "moves"'); ap.add_argument('--acck', type=float, default=4.0); ap.add_argument('--accmin', type=float, default=0.15, help='tokens')
    ap.add_argument('--chunk', type=int, default=2000, help='queries per tracker call'); ap.add_argument('--zero', type=float, default=3.1602, help="probe_h3's 'zero' of this set (mt3sub30); 0 = do not check")
    a = ap.parse_args(); selftest(); dev = torch.device('cuda'); out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); cpu = torch.device('cpu')
    g, stems, scene, held = TD.load_gt(a.cache, cpu); sp = TD.splits('id', stems, scene, held, g); te = [int(i) for i in (sp['test_id'][:a.limit] if a.limit else sp['test_id'])]; assert te
    zm = np.load(a.cache + '/maskseq_test.npz'); mci = [int(c) for c in zm['ci']]; assert int(zm['frames'][0]) == REF and zm['mask'].shape[2:] == (H, W), 'maskseq_test.npz: frame 16 must be index 0'
    assert set(te) <= set(mci) and [str(s) for s in zm['stems']] == [stems[c] for c in mci], 'maskseq_test.npz does not match this set'; MASK = zm['mask']
    fi = torch.tensor([f - 1 for f in EVF]); Q = g['qm'].shape[1]; pred = load_tracker(dev); log('CoTracker3 offline loaded (%s), model resolution %s; %d test clips of %s' % (COT_W, tuple(pred.interp_shape), len(te), a.cache))
    Pd = np.zeros((len(te), Q, NFV, 2), np.float32); cov = np.zeros((len(te), Q), bool); nq = np.zeros((len(te), Q), np.int32); nvis = np.zeros((len(te), Q, NFV), np.int32)
    gx, gy = np.meshgrid(np.arange(a.grid // 2, W, a.grid), np.arange(a.grid // 2, H, a.grid)); GQ = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64); G = len(GQ); GR = []; t0 = time.time(); fs = np.array([REF + f for f in EVF])
    for k, ci in enumerate(te):
        M16 = MASK[mci.index(ci)][0].astype(np.int64); fr = CL.read_frames(stems[ci]); video = torch.from_numpy(fr).permute(0, 3, 1, 2)[None].float().to(dev); assert video.shape == (1, NF, 3, H, W)
        qm = g['qm'][ci].numpy(); rng = np.random.RandomState(1000003 * ci % (2 ** 31 - 1)); qs, own = [], []
        for b in np.nonzero(qm)[0]:
            p = body_queries(M16 == b + 1, a.npts, rng); nq[k, b] = len(p)
            if len(p): qs.append(p); own += [int(b)] * len(p)
        nb = len(own); q = np.concatenate(qs + [GQ]); q = np.concatenate([np.full((len(q), 1), float(REF)), q], 1); tr, vi = track(pred, video, q, a.chunk); del video; own = np.array(own, np.int64)
        for b in np.unique(own):
            s = own == b; d = tr[fs][:, :nb][:, s] - tr[REF, :nb][s][None]; v = vi[fs][:, :nb][:, s]; last = np.zeros(2)      # the first nb columns are the body queries, the grid follows
            for j in range(NFV):
                if v[j].any(): last = np.median(d[j][v[j]], 0)
                Pd[k, b, j] = last / TOK; nvis[k, b, j] = int(v[j].sum())
            cov[k, b] = True
        gt_, gv = tr[:, nb:], vi[:, nb:]; e1, o1, p1, got = ev_cv(gt_, gv, a.thr); e2, o2, r2 = ev_acc(gt_, gv, a.acck, a.accmin)
        gb = M16[GQ[:, 1].astype(np.int64), GQ[:, 0].astype(np.int64)] - 1; GR.append(dict(ci=np.full(G, ci), k=np.full(G, k), xy=GQ, body=gb, cv=e1, cv_on=o1, cv_peak=p1, ctx=got, acc=e2, acc_on=o2, acc_ratio=r2))
        if k % 10 == 0 or a.limit: log('clip %d / %d %s: %d bodies with a track of %d, %d + %d queries, grid events cv %d acc %d (%.0f s)' % (k + 1, len(te), stems[ci], len(np.unique(own)), int(qm.sum()), nb, G, int(e1.sum()), int(e2.sum()), time.time() - t0))
    it = torch.tensor(te); res = dict(name=a.name, args=vars(a), set=H3.SUB, clips=te, n_clips=len(te), sec=round(time.time() - t0))
    # ---------------------------------------------------------------- (a) the body track against the truth
    sc = TD.score(torch.from_numpy(Pd), g, it); z = TD.score(torch.zeros(len(te), Q, NFV, 2), g, it); pick = lambda s_: {c: dict(ade68_c=s_[c]['ade68_c'], n=s_[c]['n']) for c in ('dyn', 'moving', 'triggered')}
    if a.zero and not a.limit: assert abs(z['dyn']['ade68_c'] - a.zero) < 0.002, "a zero track reads %.4f, probe_h3's zero is %.4f: not the same test rows" % (z['dyn']['ade68_c'], a.zero)
    qmA = g['qm'][it].numpy(); clsA = g['cls'][it].numpy(); dA = np.stack([TD.held_d(g, ci)[:, fi].numpy() for ci in te]); valA = g['val'][it][:, :, fi].numpy()                 # (n, Q), (n, Q), (n, Q, NFV, 2), (n, Q, NFV)
    kk, bb = np.nonzero(qmA); cls = clsA[kk, bb]; tn = np.linalg.norm(dA[kk, bb], axis=-1); pn = np.linalg.norm(Pd[kk, bb], axis=-1); err = np.linalg.norm(Pd[kk, bb] - dA[kk, bb], axis=-1); w68 = valA[kk, bb] & LE68[None]; cv_ = cov[kk, bb]
    dyn = cls > 0; A = dict(track=pick(sc), zero=pick(z), static_mag68=sc['static']['mag68'], hit1=hit_c(err[dyn], w68[dyn], kk[dyn], 1.0), hit05=hit_c(err[dyn], w68[dyn], kk[dyn], 0.5), zero_hit1=hit_c(tn[dyn], w68[dyn], kk[dyn], 1.0), zero_hit05=hit_c(tn[dyn], w68[dyn], kk[dyn], 0.5),
                              covered={n_: float(cv_[m_].mean()) if m_.any() else None for n_, m_ in (('dyn', dyn), ('moving', cls == 1), ('triggered', cls == 2), ('static', cls == 0))}, n_bodies=int(len(kk)), n_dyn=int(dyn.sum()))
    for n_, m_ in (('moving', cls == 1), ('triggered', cls == 2)):          # the covered bodies only, pooled per body (not the clip aggregate)
        s = m_ & cv_ & (w68.sum(1) > 0); eb = (err * w68).sum(1) / np.maximum(w68.sum(1), 1); zb = (tn * w68).sum(1) / np.maximum(w68.sum(1), 1); A['covered_err_' + n_] = float(eb[s].mean()) if s.any() else None; A['covered_zero_' + n_] = float(zb[s].mean()) if s.any() else None
    res['trajectory'] = A; log('COT (a) body track vs truth, ade68_c: dyn %.3f (zero %.3f) moving %.3f triggered %.3f | hit1 %s hit05 %s (zero %s) | covered: %s' % (A['track']['dyn']['ade68_c'], A['zero']['dyn']['ade68_c'], A['track']['moving']['ade68_c'], A['track']['triggered']['ade68_c'], A['hit1'], A['hit05'], A['zero_hit1'], A['covered']))
    # ---------------------------------------------------------------- (b) the event among the bodies still in the context
    t_mv = (tn > a.thr) & w68; p_mv = (pn > a.thr) & w68; t_ev, p_ev = t_mv.any(1), p_mv.any(1); t_on = first_true(t_mv, NFV); p_on = first_true(p_mv, NLE); peak = (pn * w68).max(1); still = (cls == 0) | (cls == 2)
    def events(S):
        tp = int((p_ev & t_ev & S).sum()); npd = int((p_ev & S).sum()); ntr = int((t_ev & S).sum()); pr = tp / npd if npd else None; rc = tp / ntr if ntr else None; tg = S & (cls == 2) & t_ev; T = p_ev & t_ev & S
        return dict(n=int(S.sum()), n_triggered=int((S & (cls == 2)).sum()), n_true_event=ntr, n_pred_event=npd, tp=tp, precision=pr, recall=rc, f1=(2 * pr * rc / (pr + rc)) if pr and rc else None,
                    auc_cls2=auc_ties(peak[S], (cls == 2)[S]), auc_event=auc_ties(peak[S], t_ev[S]), onset_err_tp_mean=float(np.abs(p_on[T] - t_on[T]).mean() * 4.0) if T.any() else None, onset_err_tp_median=float(np.median(np.abs(p_on[T] - t_on[T])) * 4.0) if T.any() else None,
                    onset_err_fr=float(np.abs(p_on[tg] - t_on[tg]).mean() * 4.0) if tg.any() else None, onset_pred_share=float(p_ev[tg].mean()) if tg.any() else None, false_move_share=float(p_ev[S & (cls == 0)].mean()) if (S & (cls == 0)).any() else None)
    res['event'] = dict(all=events(still), covered=events(still & cv_), thr=a.thr)
    for n_ in ('all', 'covered'):
        e = res['event'][n_]; log('COT (b) event, %s still bodies (%d, %d truly move > %.2f token): precision %s recall %s F1 %s | AUC vs triggered %s | onset error of the hits %s frames | as probe_h3.waves: onset_err_fr %s, struck predicted to move %s, never-moving predicted to move %s' % (n_, e['n'], e['n_true_event'], a.thr, e['precision'], e['recall'], e['f1'], e['auc_cls2'], e['onset_err_tp_mean'], e['onset_err_fr'], e['onset_pred_share'], e['false_move_share']))
    # ---------------------------------------------------------------- (c) mask-free: grid tracks, events from the track alone
    GA = {k_: np.concatenate([r[k_] for r in GR]) for k_ in GR[0]}; gk, gb = GA['k'], GA['body']; onb = (gb >= 0) & (gb < Q); gcls = np.full(len(gb), -1); gqm = np.zeros(len(gb), bool); gcls[onb] = clsA[gk[onb], gb[onb]]; gqm[onb] = qmA[gk[onb], gb[onb]]
    tev = np.zeros((len(te), Q), bool); ton = np.full((len(te), Q), NFV); tev[kk, bb] = t_ev; ton[kk, bb] = t_on; gstr = onb & gqm & (gcls == 2); gstr[onb] &= tev[gk[onb], gb[onb]]                    # grid points on truly struck bodies
    where = dict(struck=gstr, triggered_below_thr=onb & gqm & (gcls == 2) & ~gstr, never_moving=onb & gqm & (gcls == 0), moving=onb & gqm & (gcls == 1), other_body=onb & ~gqm, background=~onb); C = {}
    for det, ev, on_fr in (('cv', GA['cv'], np.array(EVF + [0])[GA['cv_on']]), ('acc', GA['acc'], GA['acc_on'])):
        cnt = {n_: dict(tracks=int(m_.sum()), events=int((ev & m_).sum())) for n_, m_ in where.items()}; ns, nn, nbg = cnt['struck']['events'], cnt['never_moving']['events'], cnt['background']['events']
        sb = np.nonzero(tev & (clsA == 2) & qmA); nstr = len(sb[0]); has = 0; hit = 0; oe = []
        for k_, b_ in zip(*sb):
            m_ = (gk == k_) & (gb == b_)
            if not m_.any(): continue
            has += 1
            if (ev & m_).any(): hit += 1; oe.append(abs(float(on_fr[ev & m_].min()) - EVF[int(ton[k_, b_])]))
        nm = np.nonzero((clsA == 0) & qmA); fb = [bool((ev & (gk == k_) & (gb == b_)).any()) for k_, b_ in zip(*nm) if ((gk == k_) & (gb == b_)).any()]
        C[det] = dict(where=cnt, precision_still=ns / (ns + nn + nbg) if ns + nn + nbg else None, struck_bodies=nstr, struck_with_grid_point=has, struck_detected=hit, recall_all=hit / nstr if nstr else None, recall_covered=hit / has if has else None,
                      onset_err_mean=float(np.mean(oe)) if oe else None, onset_err_median=float(np.median(oe)) if oe else None, never_moving_bodies_with_point=len(fb), never_moving_bodies_flagged=float(np.mean(fb)) if fb else None,
                      background_track_flag_rate=nbg / cnt['background']['tracks'] if cnt['background']['tracks'] else None)
        c = C[det]; log('COT (c) mask-free %s: struck bodies %d (a grid point on %d), detected %d -> recall %s (of those with a point %s), onset error %s frames | event tracks on struck / never-moving / background / moving: %d / %d / %d / %d -> precision over still content %s | never-moving bodies flagged %s, background tracks flagged %s' % (
            det, nstr, has, hit, c['recall_all'], c['recall_covered'], c['onset_err_mean'], ns, nn, nbg, cnt['moving']['events'], c['precision_still'], c['never_moving_bodies_flagged'], c['background_track_flag_rate']))
    res['maskfree'] = dict(grid=a.grid, points_per_clip=G, context_velocity_known=float(GA['ctx'].mean()), **C)
    np.savez_compressed(out + '/rows.tmp.npz', clips=np.array(te), stems=np.array([stems[c] for c in te]), evf=np.array(EVF), pred=Pd, truth=dA.astype(np.float32), val=valA, qm=qmA, cls=clsA, covered=cov, n_query=nq, n_visible=nvis,
                        **{'grid_' + k_: v for k_, v in GA.items()}); os.replace(out + '/rows.tmp.npz', out + '/rows.npz')
    json.dump(res, open(out + '/result.tmp.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)); os.replace(out + '/result.tmp.json', out + '/result.json'); log('COT_DONE %s/result.json (%d clips, %d s)' % (out, len(te), res['sec']))


if __name__ == '__main__': main()
