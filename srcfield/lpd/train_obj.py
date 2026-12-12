#!/usr/bin/env python3
"""train_obj.py -- LPD M11: the state organised by object with explicit pairwise interaction (model_obj.py), trained and scored exactly like
E0 (train_dyn.py): same clips and splits, same targets (exact body COM tracks of gt.npz), same horizon schedule, optimiser, checkpoint rule
(best val ade68_c of the dynamic bodies) and the same score() -> result.json has the keys of the E0 runs, so the numbers compare directly with
runs/lpd-e0n/<split>-<source>-v3-s0 (ade68_c: h3ctx 2.142, h3ctx+hist 2.080, oracle 1.948; zero 3.444).

  --source  h3ctx (with --layers) | oracle | ... (train_dyn.load_feats): what the extractor sees
  --k       number of nearest bodies in the pairwise term (0 = no interaction between bodies: the ablation)
  --hist    every body also gets its own observed context motion (COM at frames 0 / 4 / 8 / 12 relative to 16) as a node input
Loss = the body terms of train_dyn.loss_fn (mov, sta, vel, u0), per clip then over clips; no dense token terms: the token field of this model
is body_field(), by construction 0 outside the bodies.
Oracle input (see model_obj.py): the token -> body map and the COM of the last context frame.

2026-12-07 (see model_obj.py): --inert, --rad, --geo-aux, --geo-in, --modes K.
  body size   g['rad'] (n, Q): the radius (tokens) of the disc with the area of the body's contour at frame 16 (mask16.npz, own camera;
              0 = no contour / not a simulator clip). Used as a training target (--geo-aux, term 'rad') or as an input (--geo-in, a control).
  --modes K   the loss of a clip is the loss of its BEST mode (0.95 best + 0.05 mean over the modes, so that no mode dies), term 'cls' trains the
              scorer to name the best mode. Scores: 'model' = the mode the scorer picks (what a sampler would use), 'model_minK' = the best mode
              per clip chosen with the truth (how much of the error is 'one of several possible outcomes')."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, model_obj as MO, train_dyn as TD
from train_dyn import log, TTR, TEV, EVF, DW


def h1(x, beta=0.5):
    n = x.abs(); return torch.where(n < beta, 0.5 * n * n / beta, n - 0.5 * beta)


def loss_fn(D, u0, fr, g, idx, T, w, aux=None):
    """D (B, F, Q, 2) at frames fr (1-based). aux (geom '3d'): 'dep' (B, 1 + F, Q) predicted depth at frame 16 and at fr; the depth terms count
    only where the true depth is known (g['dep'] > 0: simulator clips)"""
    keep = [j for j, f in enumerate(fr) if f <= T]; fi = torch.tensor([fr[j] - 1 for j in keep], device=D.device); pred = D[:, keep].transpose(1, 2)
    tgt, val, cls, qm = g['d'][idx][:, :, fi], g['val'][idx][:, :, fi], g['cls'][idx], g['qm'][idx]
    e = TD.huber(pred - tgt); mv = (val & (cls > 0)[..., None]).float(); st = (val & (cls == 0)[..., None]).float()
    L = dict(mov=TD.cmean(e, mv), sta=TD.cmean(e, st))
    if len(keep) > 1:
        dtf = (fi[1:] - fi[:-1]).float()[None, None, :, None]; ev = TD.huber(((pred[:, :, 1:] - pred[:, :, :-1]) - (tgt[:, :, 1:] - tgt[:, :, :-1])) / dtf * 4.0)
        L['vel'] = TD.cmean(ev, mv[:, :, 1:] * mv[:, :, :-1])
    v0 = -g['hist'][idx][:, :, 0] / 4.0; L['u0'] = TD.cmean(TD.huber((u0 - v0) * 10.0, 0.5), (qm & (cls < 2)).float())
    if aux is not None and 'dep' in aux and (w.get('dep', 0.0) > 0 or w.get('d0', 0.0) > 0):
        td = g['dep'][idx]; t0 = td[:, :, 0]; m0 = (qm & (t0 > 0)).float(); L['d0'] = TD.cmean(h1(5.0 * (aux['dep'][:, 0].log() - t0.clamp(min=1e-3).log())), m0)
        tf_ = td[:, :, fi + 1]; mf = (val & (tf_ > 0)).float(); pf = aux['dep'][:, [j + 1 for j in keep]].transpose(1, 2)
        L['dep'] = TD.cmean(h1(5.0 * (pf.log() - tf_.clamp(min=1e-3).log())), mf)
    if aux is not None and 'rad' in aux and w.get('rad', 0.0) > 0:                         # --geo-aux: the node must contain the body's size and depth
        tr_ = g['rad'][idx]; L['rad'] = TD.cmean(h1(2.0 * (aux['rad'].clamp(min=1e-3).log() - tr_.clamp(min=1e-3).log())), (qm & (tr_ > 0)).float())
    if aux is not None and 'ldep' in aux and w.get('dp0', 0.0) > 0:
        t0 = g['dep'][idx][:, :, 0]; L['dp0'] = TD.cmean(h1(2.0 * (aux['ldep'] - (t0.clamp(min=1e-3) / MO.ObjDynamics.D0).log())), (qm & (t0 > 0)).float())
    return sum(w.get(k, 0.0) * v for k, v in L.items()), {k: float(v) for k, v in L.items()}


def loss_modes(D, u0, fr, g, idx, T, w, aux, eps=0.05):
    """--modes K: D (B, K, F, Q, 2), u0 (B, K, Q, 2). Every term is first a per-clip mean for every mode (the same quantities as loss_fn);
    a clip's mode loss = the weighted sum of its terms; the clip then counts with (1 - eps) x its best mode + eps x the mean over the modes.
    Terms are averaged over the clips that have entries, as in loss_fn. 'cls': cross-entropy of the scorer against the best mode."""
    B, K = D.shape[:2]; keep = [j for j, f in enumerate(fr) if f <= T]; fi = torch.tensor([fr[j] - 1 for j in keep], device=D.device); pred = D[:, :, keep].transpose(2, 3)   # (B, K, Q, F, 2)
    tgt, val, cls, qm = g['d'][idx][:, :, fi], g['val'][idx][:, :, fi], g['cls'][idx], g['qm'][idx]
    def pc(e, m):                                                            # e (B, K, ...), m (B, ...) -> per-clip mean (B, K), clip has entries (B,)
        c = m.flatten(1).sum(1); return (e * m[:, None]).flatten(2).sum(2) / c.clamp(min=1)[:, None], c > 0
    e = TD.huber(pred - tgt[:, None]); mv = (val & (cls > 0)[..., None]).float(); st = (val & (cls == 0)[..., None]).float(); P = dict(mov=pc(e, mv), sta=pc(e, st))
    if len(keep) > 1:
        dtf = (fi[1:] - fi[:-1]).float()[None, None, None, :, None]; ev = TD.huber(((pred[:, :, :, 1:] - pred[:, :, :, :-1]) - (tgt[:, :, 1:] - tgt[:, :, :-1])[:, None]) / dtf * 4.0)
        P['vel'] = pc(ev, mv[:, :, 1:] * mv[:, :, :-1])
    v0 = -g['hist'][idx][:, :, 0] / 4.0; P['u0'] = pc(TD.huber((u0 - v0[:, None]) * 10.0, 0.5), (qm & (cls < 2)).float())
    tot = sum(w.get(k, 0.0) * v for k, (v, _) in P.items()); best = tot.argmin(1); bi = best[:, None]                # (B, K) -> (B,)
    L = {}
    for k, (v, has) in P.items():
        x = (1 - eps) * v.gather(1, bi)[:, 0] + eps * v.mean(1); L[k] = (x * has).sum() / has.sum().clamp(min=1)
    L['cls'] = torch.nn.functional.cross_entropy(aux['logits'].float(), best.detach())
    if 'rad' in aux and w.get('rad', 0.0) > 0:
        tr_ = g['rad'][idx]; L['rad'] = TD.cmean(h1(2.0 * (aux['rad'].clamp(min=1e-3).log() - tr_.clamp(min=1e-3).log())), (qm & (tr_ > 0)).float())
    if 'ldep' in aux and w.get('dp0', 0.0) > 0:
        t0 = g['dep'][idx][:, :, 0]; L['dp0'] = TD.cmean(h1(2.0 * (aux['ldep'] - (t0.clamp(min=1e-3) / MO.ObjDynamics.D0).log())), (qm & (t0 > 0)).float())
    parts = {k: float(v) for k, v in L.items()}; parts['top1'] = float((aux['logits'].argmax(1) == best).float().mean()); parts['used'] = float(len(torch.unique(best))) / K
    return sum(w.get(k, 0.0) * v for k, v in L.items()), parts


def geo_of(g, j):
    """--geo-in (control): (log radius, known, log depth / D0, known) of the simulator for the bodies of clips j"""
    r, dp = g['rad'][j], g['dep'][j][:, :, 0]; kr, kd = (r > 0).float(), (dp > 0).float()
    return torch.stack([r.clamp(min=1e-3).log() * kr, kr, (dp.clamp(min=1e-3) / MO.ObjDynamics.D0).log() * kd, kd], -1)


def body_rad(root, stems, Q, dev):
    """(n, Q) float32: radius (tokens) of the disc with the area of each body's contour at frame 16 (mask16.py), 0 where there is none.
    Without <root>/mask16.npz (or for another clip list, e.g. gt_allcam.npz): all 0, said in the log."""
    f = root + '/mask16.npz'; n = len(stems); out = np.zeros((n, Q), np.float32)
    if not os.path.exists(f): log('no body sizes: %s does not exist' % f); return torch.from_numpy(out).to(dev)
    z = np.load(f)
    if [str(s_) for s_ in z['stems']] != list(stems): log('no body sizes: %s is for another clip list' % f); return torch.from_numpy(out).to(dev)
    mk, have = z['mask'], z['have']
    for i in range(n):
        if have[i]: c = np.bincount(mk[i].ravel(), minlength=Q + 1)[1:Q + 1]; assert int(mk[i].max()) <= Q, (stems[i], int(mk[i].max()), Q); out[i] = np.sqrt(c / math.pi) / 32.0
    log('body sizes from %s: clips %d of %d, bodies with a contour %d, radius (tokens) median %.2f p90 %.2f' % (f, int(have.sum()), n, int((out > 0).sum()), float(np.median(out[out > 0])), float(np.percentile(out[out > 0], 90))))
    return torch.from_numpy(out).to(dev)


def pick(net, D):
    """D of run(): (B, F, Q, 2), or with --modes (B, K, F, Q, 2) -> the mode the scorer names (B, F, Q, 2)"""
    if D.dim() == 4: return D
    k = net.dyn.aux['logits'].argmax(1); return D[torch.arange(len(D), device=D.device), k]


def run(net, xs, g, j, T, hist, fx=None):
    """fx: the features of clips j, already fetched (host-memory features are fetched one step ahead in a thread)"""
    z0 = g['dep'][j][:, :, 0] if getattr(net, 'z0gt', False) else None                 # --z0 gt: the true depth at the last context frame where known
    return net(fx if fx is not None else [x[j] for x in xs], g['q'][j], g['qm'][j], g['tok'][j], T, g['hist'][j] if hist else None, z0, geo_of(g, j) if net.dyn.geo_in else None)


def load_wisa(root, dev, Q, ngrp):
    """the WISA clips as rows of the same tables (lpd/wisa_tracks.py: dense Lagrangian tracks by chained optical flow; a measurement, not truth).
    No bodies are known, so EVERY TOKEN IS ITS OWN NODE: node i = the material in token i at frame 16, q = the token centre, target = the
    token's track, observed motion = the token's track over the context. A node exists where the track is valid at the first future frame and
    over the whole context. No depth. -> g-like dict (same keys as train_dyn.load_gt), stems, labels"""
    z = np.load(root + '/tracks.npz'); stems = [str(s) for s in z['stems']]; lab = [str(s) for s in z['label']]; n = len(stems); N = M.GH * M.GW; assert Q >= N, (Q, N)
    assert json.load(open(root + '/stems.json'))['stems'] == stems, 'tracks.npz and the feature cache are in different clip orders'
    D, valid, hist, hv = z['D'], z['valid'], z['hist'], z['hist_valid']; assert D.shape == (n, N, 90, 2) and hist.shape == (n, N, 4, 2), (D.shape, hist.shape)
    assert (valid[:, :, 1:] <= valid[:, :, :-1]).all(), 'valid must be a prefix mask (valid until first lost)'
    qm = valid[:, :, 0] & hv.all(-1); val = valid & qm[..., None]; t = lambda a_: torch.from_numpy(a_).to(dev)
    pad = lambda a_: torch.cat([a_, torch.zeros((n, Q - N) + tuple(a_.shape[2:]), dtype=a_.dtype, device=dev)], 1) if Q > N else a_
    g = dict(q=pad(M.grid_xy(dev)[None].repeat(n, 1, 1) * t(qm)[..., None]), d=pad(t(D * val[..., None])), val=pad(t(val)), qm=pad(t(qm)), hist=pad(t(hist * qm[..., None, None])))
    g['tok'] = torch.where(t(qm), torch.arange(N, device=dev)[None].expand(n, -1), torch.full((n, N), -1, device=dev))
    dmax = (g['d'][:, :, :TTR].norm(dim=-1) * g['val'][:, :, :TTR]).amax(-1); v0 = g['hist'][:, :, 0].norm(dim=-1) / 4
    g['cls'] = torch.where(dmax > 0.25, torch.where(v0 > 0.015, 1, 2), 0); g['v0'] = v0; names = sorted(set(lab)); g['grp'] = t(np.array([ngrp + names.index(s) for s in lab], np.int64))
    g['dep'] = torch.zeros(n, Q, 91, device=dev); g['rad'] = torch.zeros(n, Q, device=dev)
    log('WISA: %d clips; nodes (tokens with a valid track at frame 17 and over the context) %.3f of all tokens; moving %.3f, triggered %.3f, static %.3f of the nodes' % (
        n, float(g['qm'].float().sum() / (n * N)), *[float(((g['cls'] == c) & g['qm']).sum() / g['qm'].sum()) for c in (1, 2, 0)]))
    return g, stems, lab


def merge(ga, gb):
    """rows of ga, then rows of gb; the body-indexed tables of the one with fewer nodes are padded (no body there)"""
    Q = max(ga['q'].shape[1], gb['q'].shape[1]); out = {}; assert set(ga) == set(gb), (sorted(ga), sorted(gb))
    pad = lambda x: torch.cat([x, torch.zeros((x.shape[0], Q - x.shape[1]) + tuple(x.shape[2:]), dtype=x.dtype, device=x.device)], 1) if x.shape[1] < Q else x
    for k_, b in gb.items():
        a_ = ga[k_]
        if k_ not in ('tok', 'grp', 'rank'): a_, b = pad(a_), pad(b)
        assert a_.shape[1:] == b.shape[1:] and a_.dtype == b.dtype, (k_, a_.shape, b.shape, a_.dtype, b.dtype); out[k_] = torch.cat([a_, b])
    return out


def load_h3_host(parts, layers, tag):
    """h3ctx features of several caches (dir, rows) in ONE host-memory tensor per layer (float32 as cached, nothing clipped), rows in the order
    of `parts`; copied in chunks so that no second copy is held"""
    xs = []
    for lay in layers:
        ms = [np.load('%s/feat_h3ctx_l%02d%s.npy' % (c, int(lay), tag), mmap_mode='r') for c, _ in parts]
        for m_, (c, n_) in zip(ms, parts): assert len(m_) == n_ and m_.shape[1:] == ms[0].shape[1:] and m_.dtype == np.float32, (c, m_.shape, n_, m_.dtype)
        x = torch.empty((sum(n_ for _, n_ in parts),) + ms[0].shape[1:], dtype=torch.float32); o = 0
        for m_ in ms:                                     # plain sequential reads straight into the tensor (page-faulting the memmap was 47 MB / s)
            mv = memoryview(x[o:o + len(m_)].numpy()).cast('B'); assert len(mv) == m_.nbytes, (len(mv), m_.nbytes); got = 0
            with open(m_.filename, 'rb', buffering=0) as f:
                f.seek(m_.offset)
                while got < len(mv):
                    r = f.readinto(mv[got:got + (1 << 30)]); assert r and r > 0, ('short read', m_.filename, got); got += r
            assert float(x[o].abs().sum()) == float(np.abs(m_[0]).sum(dtype=np.float32)) or torch.allclose(x[o], torch.from_numpy(np.array(m_[0]))), 'first row differs from the file'
            assert torch.equal(x[o + len(m_) - 1], torch.from_numpy(np.array(m_[len(m_) - 1]))), 'last row differs from the file'; o += len(m_)
        xs.append(x); log('layer %s in host memory: %s, %.1f GB' % (lay, tuple(x.shape), x.numel() * 4 / 2 ** 30))
    return xs


@torch.no_grad()
def evaluate(net, xs, g, idx, hist, bs=16):
    if len(idx) == 0: return None
    net.eval(); fr = net.dyn.frames(TEV); keep = [fr.index(f) for f in EVF]; idx_t = torch.as_tensor(idx, device=g['q'].device); preds, deps, alls, tops, rads = [], [], [], [], []
    for i in range(0, len(idx_t), bs):
        j = idx_t[i:i + bs]; D, _ = run(net, xs, g, j, TEV, hist); preds.append(pick(net, D)[:, keep].transpose(1, 2))
        if D.dim() == 5: alls.append(D[:, :, keep].transpose(2, 3)); tops.append(net.dyn.aux['logits'].argmax(1))
        if net.dyn.geom == '3d': deps.append(net.dyn.aux['dep'][:, 0])
        elif 'rad' in net.dyn.aux: rads.append(net.dyn.aux['rad'])
    pred = torch.cat(preds); assert torch.isfinite(pred).all(), 'non-finite prediction'; res = dict(model=TD.score(pred, g, idx_t))
    if alls:                                                                 # --modes: the best mode per clip, chosen with the truth (dynamic bodies, frames <= 68)
        A = torch.cat(alls); top = torch.cat(tops); K = A.shape[1]; fi = torch.tensor([f - 1 for f in EVF], device=A.device); tgt, val = g['d'][idx_t][:, :, fi], g['val'][idx_t][:, :, fi]
        mk = (val & (g['cls'][idx_t] > 0)[..., None] & (torch.tensor(EVF, device=A.device) <= TTR)[None, None]).float(); e = (A - tgt[:, None]).norm(dim=-1)
        pcl = (e * mk[:, None]).flatten(2).sum(2) / mk.flatten(1).sum(1).clamp(min=1)[:, None]; bk = pcl.argmin(1); has = mk.flatten(1).sum(1) > 0
        res['model_min%d' % K] = TD.score(A[torch.arange(len(A), device=A.device), bk], g, idx_t)
        res['modes'] = dict(K=K, scorer_picks_best=float((top == bk)[has].float().mean()) if bool(has.any()) else None, picked=[int((top == k_).sum()) for k_ in range(K)], best=[int((bk[has] == k_).sum()) for k_ in range(K)],
                            spread68=float(((A[:, :, :, EVF.index(68)] - A[:, :, :, EVF.index(68)].mean(1, keepdim=True)).norm(dim=-1) * mk[:, None, :, EVF.index(68)]).sum() / (mk[:, :, EVF.index(68)].sum().clamp(min=1) * K)))
    if rads:
        rp = torch.cat(rads); tr_ = g['rad'][idx_t]; k0 = g['qm'][idx_t] & (tr_ > 0)
        if bool(k0.any()): e = (rp[k0].log() - tr_[k0].log()).abs(); res['radius'] = dict(n=int(k0.sum()), med_abs_log=float(e.median()), med_ratio=float((rp[k0] / tr_[k0]).median()), pred_median=float(rp[g['qm'][idx_t]].median()), pred_p10_p90=[float(x) for x in torch.quantile(rp[g['qm'][idx_t]].float(), torch.tensor([0.1, 0.9], device=rp.device))],
                                                                                          corr_log=float(torch.corrcoef(torch.stack([rp[k0].log(), tr_[k0].log()]))[0, 1]) if int(k0.sum()) > 2 else None)
    if deps:
        d0 = torch.cat(deps); t0 = g['dep'][idx_t][:, :, 0]; k0 = g['qm'][idx_t] & (t0 > 0) & (g['cls'][idx_t] > 0)
        if bool(k0.any()): e = (d0[k0].log() - t0[k0].log()).abs(); res['depth0'] = dict(n=int(k0.sum()), med_abs_log=float(e.median()), mean_abs_log=float(e.mean()), med_ratio=float((d0[k0] / t0[k0]).median()))
    fa = torch.tensor(EVF, device=pred.device).float()[None, None, :, None]; v0 = -g['hist'][idx_t][:, :, 0] / 4.0
    res['cv'] = TD.score(v0[:, :, None] * fa, g, idx_t); res['zero'] = TD.score(torch.zeros_like(pred), g, idx_t); res['clips'] = len(idx)
    net.train(); return res


@torch.no_grad()
def repeat_floor(net, xs, g, i1, i2, hist, bs=16):
    """rows i1 (take 1) and i2 (take 2 of the same scenario and view, aligned): the take-2 track of the material in the same token scored as a
    prediction of take 1, on the nodes and frames valid in BOTH takes; the model, constant velocity and zero on the same mask (so the four are
    comparable; this mask is smaller than the usual one). Classes are those of take 1."""
    dv = g['q'].device; a1, a2 = torch.as_tensor(i1, device=dv), torch.as_tensor(i2, device=dv); fi = torch.tensor([f - 1 for f in EVF], device=dv)
    val = g['val'].clone(); val[a1] = g['val'][a1] & g['val'][a2]; g2 = dict(d=g['d'], val=val, cls=g['cls'], grp=g['grp'])
    net.eval(); fr = net.dyn.frames(TEV); keep = [fr.index(f) for f in EVF]; preds = []
    for i in range(0, len(a1), bs): D, _ = run(net, xs, g, a1[i:i + bs], TEV, hist); preds.append(pick(net, D)[:, keep].transpose(1, 2))
    pred = torch.cat(preds); fa = torch.tensor(EVF, device=dv).float()[None, None, :, None]; v0 = -g['hist'][a1][:, :, 0] / 4.0; net.train()
    full = float((g['val'][a1][:, :, fi] & (g['cls'][a1] > 0)[..., None]).sum()); both = float((val[a1][:, :, fi] & (g['cls'][a1] > 0)[..., None]).sum())
    return dict(take2=TD.score(g['d'][a2][:, :, fi], g2, a1), model=TD.score(pred, g2, a1), cv=TD.score(v0[:, :, None] * fa, g2, a1), zero=TD.score(torch.zeros_like(pred), g2, a1),
                clips=len(a1), share_of_dyn_node_frames_valid_in_both=both / max(1.0, full))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--source', required=True); ap.add_argument('--k', type=int, default=8); ap.add_argument('--hist', action='store_true')
    ap.add_argument('--layers', default='19,29,39'); ap.add_argument('--tag', default=''); ap.add_argument('--split', default='id')
    ap.add_argument('--mix', default='global', choices=['global', 'token'], help='layer mix of the extractor: one weight per layer, or chosen per token (model.Extractor)')
    ap.add_argument('--cache', default=DW + '/data/nvsynth/mt3sub/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-obj')
    ap.add_argument('--steps', type=int, default=4000); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.05); ap.add_argument('--dim', type=int, default=256); ap.add_argument('--step', type=int, default=2); ap.add_argument('--dyn-layers', type=int, default=4)
    ap.add_argument('--val-every', type=int, default=200); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gt', default='gt.npz', help="'gt_allcam.npz': every camera of each clip (labels only, so --source oracle)"); ap.add_argument('--extra-cams', type=int, default=0, help='other cameras of the training clips added to the training set')
    ap.add_argument('--train-frac', type=float, default=1.0); ap.add_argument('--w', default='mov=1,sta=0.3,vel=1,u0=1,dep=1,d0=1,rad=0.5,dp0=0.5,cls=0.2')
    ap.add_argument('--inert', action='store_true', help='inertia by construction: start velocity = the observed one (+ a learned correction), acceleration behind a gate that starts closed')
    ap.add_argument('--rad', action='store_true', help='implicit geometry: a learned effective radius per body; the pairwise term sees the gap between the discs')
    ap.add_argument('--geo-aux', action='store_true', help='the node must also predict the simulator\'s body size and depth (training targets only)')
    ap.add_argument('--geo-in', action='store_true', help='CONTROL: the true body size and depth are node inputs')
    ap.add_argument('--select', default='val', choices=['val', 'last'], help='which weights are scored and saved: the best validation step (default) or the last step (overfitting checks: how far does the fit of the training clips go)')
    ap.add_argument('--modes', type=int, default=1, help='K hypotheses per clip, trained winner-takes-all; the scorer picks one')
    ap.add_argument('--geom', default='2d', choices=['2d', '3d'], help="3d: the state lives in a pinhole frame (model_obj); needs gt_tracks.py --depth for the depth terms")
    ap.add_argument('--z0', default='pred', choices=['pred', 'gt'], help='geom 3d: the depth at the last context frame is predicted, or given where known (a control)')
    ap.add_argument('--no-grav', action='store_true', help='geom 3d: without the shared gravity vector')
    ap.add_argument('--wisa', default='off', choices=['off', 'eval', 'train'], help='the 157 WISA clips (every token a node) and the sets of --wisa-more: only scored, or also trained on')
    ap.add_argument('--no-nv', action='store_true', help='with --wisa train: train on the WISA clips only (the simulator clips are still scored)')
    ap.add_argument('--wisa-cache', default=DW + '/data/wisa/lpd')
    ap.add_argument('--wisa-more', default='', help="more real-video sets of the same form, with --wisa eval|train: 'name:role:dir[,name:role:dir...]'. role split = split by the md5 "
                    "bucket of the stem like the first set (train rows are used with --wisa train); role test = never trained on, all rows scored "
                    "(stems ending in _t1 / _t2, Physics-IQ: test_<name> = take 1, test_<name>_t2 = take 2, and the take-2 track is scored as a prediction of take 1 = the repeat floor)")
    ap.add_argument('--eval-ckpt', default='', help='no training: load this train_obj.py checkpoint (its architecture arguments and its input standardisation) and score every set')
    ap.add_argument('--extra', default='', help='another cache dir of simulator clips (gt.npz [+ depth, feat_*.npy]), ALL added to the training set; val / test stay those of --cache')
    ap.add_argument('--feat-dev', default='gpu', choices=['gpu', 'host'], help='host: the h3ctx features stay in host memory and go to the GPU per batch (several caches do not fit on one GPU)')
    a = ap.parse_args(); a.variant = 'obj'; assert all(f % a.step == 0 for f in EVF), 'the scored frames must be predicted frames'; dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    eck = None
    if a.eval_ckpt:
        eck = torch.load(a.eval_ckpt, map_location='cpu', weights_only=True); ca = eck['args']; assert ca.get('variant') == 'obj' and eck.get('feat') is not None, 'needs a train_obj.py checkpoint that stores its input standardisation'
        for k_ in ('source', 'k', 'hist', 'layers', 'tag', 'mix', 'dim', 'step', 'dyn_layers', 'geom', 'no_grav', 'z0'): setattr(a, k_, ca[k_])
        for k_, d_ in (('inert', False), ('rad', False), ('geo_aux', False), ('geo_in', False), ('modes', 1)): setattr(a, k_, ca.get(k_, d_))
        a.steps = 0; log('EVAL ONLY: %s (%s), architecture arguments taken from the checkpoint' % (a.eval_ckpt, ca['name']))
    assert (a.gt == 'gt.npz' and a.extra_cams == 0) or a.source == 'oracle', 'features are cached for the clip\'s own camera only'
    host = a.feat_dev == 'host'; assert not host or a.source == 'h3ctx', '--feat-dev host: h3ctx only'; nl = len(a.layers.split(','))
    g, stems, scene, held = TD.load_gt(a.cache, dev, a.gt); xs, dims, tc, ln, rgb = ([], [5376] * nl, 5, True, False) if host else TD.load_feats(a, g, dev); n = len(stems); parts = [(a.cache, n)]
    assert all(len(x) == n for x in xs), ('feature / gt clip count mismatch', [len(x) for x in xs], n)
    g['rad'] = body_rad(a.cache, stems, g['q'].shape[1], dev) if a.gt == 'gt.npz' else torch.zeros(n, g['q'].shape[1], device=dev)
    Q = g['q'].shape[1]; assert g['tok'].shape == (n, M.GH * M.GW) and int(g['tok'].max()) < Q, (g['tok'].shape, int(g['tok'].max()), Q)
    nb = g['qm'].sum(1).float(); own = (g['tok'] >= 0).float().mean(1); seen = torch.zeros(n, Q, device=dev).scatter_add_(1, g['tok'].clamp(min=0), (g['tok'] >= 0).float()) > 0
    log('bodies per clip: median %d, max %d; tokens owned by a body: mean %.3f; valid bodies that own at least one token: %.3f; dynamic bodies that do: %.3f'
        % (int(nb.median()), int(nb.max()), float(own.mean()), float((seen & g['qm']).sum() / g['qm'].sum()), float((seen & g['qm'] & (g['cls'] > 0)).sum() / (g['qm'] & (g['cls'] > 0)).sum())))
    sp = TD.splits(a.split, stems, scene, held, g, a.extra_cams)
    assert not a.no_nv or a.wisa == 'train', '--no-nv needs --wisa train'
    if a.extra:
        assert a.split == 'id' and not a.limit and (host or a.source == 'oracle'), '--extra: id split, no --limit, and h3ctx features only with --feat-dev host'
        g2, st2, sc2, _ = TD.load_gt(a.extra, dev, a.gt); assert sorted(set(sc2)) == sorted(set(scene)), 'the scene index (grp) of the two sets must agree'
        g2['rad'] = body_rad(a.extra, st2, g2['q'].shape[1], dev) if a.gt == 'gt.npz' else torch.zeros(len(st2), g2['q'].shape[1], device=dev)
        tm = lambda d_: (lambda z_: str(z_['time_mode']) if 'time_mode' in z_.files else 'near24')(np.load(d_ + '/' + a.gt))      # the frame mapping a set was built with (probe_prep/scripts/nvtime.py); unstamped = the legacy 24 fps one
        assert tm(a.cache) == tm(a.extra), 'the two sets use different frame mappings (%s: %s, %s: %s): never mix a 24 fps set with a native 30 fps one' % (a.cache, tm(a.cache), a.extra, tm(a.extra))
        rk2 = g2['rank'].cpu().numpy() if 'rank' in g2 else np.zeros(len(st2), np.int64); assert not set(st2) & set(stems), 'the extra set repeats clips of --cache'
        if not host: x2 = TD.load_feats(a, g2, dev)[0]; xs = [torch.cat([x, y]) for x, y in zip(xs, x2)]; del x2
        ex = n + np.nonzero(rk2 <= a.extra_cams)[0]; sp['train'] = np.concatenate([sp['train'], ex]); g = merge(g, g2); Q = g['q'].shape[1]; parts.append((a.extra, len(st2)))
        log('extra set %s: rows %d..%d, added to training %d (cameras per clip <= %d); training rows now %d; depth known for %d of the extra rows' % (
            a.extra, n, n + len(st2) - 1, len(ex), a.extra_cams + 1, len(sp['train']), int((g2['dep'][:, :, 0] > 0).any(1).sum())))
        stems = list(stems) + st2; scene = list(scene) + sc2; n = len(stems); del g2
    if a.geom == '3d': log('geom 3d: clips with depth %d of %d' % (int((g['dep'][:, :, 0] > 0).any(1).sum()), n))
    wsets = []                                                              # (name, role) of the real-video sets, in row order
    if a.wisa != 'off':
        assert a.source == 'h3ctx' and a.gt == 'gt.npz' and not a.limit, 'WISA rows: h3ctx features, the plain gt.npz, no --limit'; g.pop('rank', None)
        todo = [('wisa', 'split', a.wisa_cache)] + [tuple(x.split(':', 2)) for x in a.wisa_more.split(',') if x]
        assert len({t[0] for t in todo}) == len(todo) and all(len(t) == 3 and t[1] in ('split', 'test') and t[0].isidentifier() for t in todo), todo
        trw_all, valw = [], []; pairs = {}
        for wname, role, wdir in todo:
            gw, wst, wlab = load_wisa(wdir, dev, max(Q, M.GH * M.GW), int(g['grp'].max()) + 1); assert not set(wst) & set(stems), ('clips repeated between sets', wname)
            g = merge(g, gw); Q = g['q'].shape[1]; parts.append((wdir, len(wst)))
            for l_, lay in enumerate(a.layers.split(',') if not host else []):
                xw = torch.from_numpy(np.load('%s/feat_h3ctx_l%02d%s.npy' % (wdir, int(lay), a.tag), mmap_mode='r')[:]); assert xw.shape[1:] == xs[l_].shape[1:] and len(xw) == len(wst), (xw.shape, xs[l_].shape)
                xs[l_] = torch.cat([xs[l_], xw.to(dev)]); del xw
            wi = n + np.arange(len(wst))
            if role == 'split':
                bw = np.array([TD.bucket(s_) for s_ in wst]); sp['test_' + wname] = wi[bw <= 1]; sp['val_' + wname] = wi[bw == 2]; trw = wi[bw > 2]; trw_all.append(trw); valw.append(sp['val_' + wname])
                log('%s rows %d..%d: train %d (used: %s), val %d, test %d' % (wname.upper(), n, n + len(wst) - 1, len(trw), a.wisa == 'train', len(sp['val_' + wname]), len(sp['test_' + wname])))
            else:
                tk = np.array([s_[-3:] for s_ in wst]); paired = set(tk) == {'_t1', '_t2'}
                if paired:
                    i1 = wi[tk == '_t1']; row = {s_: n + j for j, s_ in enumerate(wst)}; sp['test_' + wname] = i1; sp['test_' + wname + '_t2'] = wi[tk == '_t2']
                    pr = [(j, row[wst[j - n][:-3] + '_t2']) for j in i1 if wst[j - n][:-3] + '_t2' in row]; pairs[wname] = (np.array([x[0] for x in pr]), np.array([x[1] for x in pr]))   # a take may be missing
                else: sp['test_' + wname] = wi
                log('%s rows %d..%d: TEST ONLY, %s' % (wname.upper(), n, n + len(wst) - 1, {k_: len(v_) for k_, v_ in sp.items() if k_.startswith('test_' + wname)}))
            scene = list(scene) + [wname + ':' + l_ for l_ in wlab]; stems = list(stems) + wst; n = len(stems); wsets.append((wname, role)); del gw
        sp['val_wisa_all'] = np.concatenate(valw)                           # the model-selection set of a WISA-only run (= val_wisa when there is one set)
        if a.wisa == 'train': sp['train'] = np.concatenate(trw_all) if a.no_nv else np.concatenate([sp['train']] + trw_all)
    else: assert not a.wisa_more, '--wisa-more needs --wisa eval|train'
    if a.limit: sp = {k: v[:a.limit] for k, v in sp.items()}
    if a.train_frac < 1.0:
        k = max(8, int(round(len(sp['train']) * a.train_frac))); sp['train'] = np.sort(np.random.RandomState(20261203).permutation(sp['train'])[:k]); log('TRAIN SUBSET: %d clips (--train-frac %g)' % (k, a.train_frac))
    if host: assert a.gt == 'gt.npz', 'cached features exist for the own camera only'; xs = load_h3_host(parts, a.layers.split(','), a.tag); assert all(len(x) == n for x in xs), ([len(x) for x in xs], n)
    if ln:
        xs = [TD.Feat(x, sp['train'], dev) for x in xs]; log('standardised streams; near-constant channels per stream:', [x.sat for x in xs])
    log('run', a.name, 'source', a.source, 'obj k', a.k, 'hist', a.hist, 'split', a.split, {k: len(v) for k, v in sp.items()}, 'dims', dims, 'tc', tc)
    net = MO.ObjLPD(dims, tc, a.dim, 8, ln, rgb, a.step, a.k, a.hist, 2, a.dyn_layers, mix=a.mix, geom=a.geom, grav=not a.no_grav, inert=a.inert, rad=a.rad, geo_in=a.geo_in, geo_aux=a.geo_aux, modes=a.modes).to(dev); net.z0gt = a.geom == '3d' and a.z0 == 'gt'; npar = sum(p.numel() for p in net.parameters())
    log('params %.2f M (extractor %.2f M, dynamics %.2f M)' % (npar / 1e6, sum(p.numel() for p in net.ext.parameters()) / 1e6, sum(p.numel() for p in net.dyn.parameters()) / 1e6))
    if eck is not None:
        assert ln and len(eck['feat']) == len(xs) and eck['dims'] == dims and eck['tc'] == tc, (len(eck['feat']), len(xs), eck['dims'], dims)
        for x_, (mu_, sd_) in zip(xs, eck['feat']): assert mu_.shape == x_.mu.shape; x_.mu, x_.sd = mu_.to(dev), sd_.to(dev)
        net.load_state_dict(eck['state']); log('loaded the weights and the input standardisation of', a.eval_ckpt)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd); warm = min(200, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))
    w = {k: float(v) for k, v in (kv.split('=') for kv in a.w.split(','))}; tr = torch.as_tensor(sp['train'], device=dev); SEL = 'ade68_c'; VK = 'val_wisa_all' if a.no_nv else 'val'
    if a.geo_aux or a.geo_in: assert bool((g['rad'][tr] > 0).any()), '--geo-aux / --geo-in: no training clip has body sizes (run mask16.py for the set)'
    if not a.geo_aux: w['rad'] = 0.0; w['dp0'] = 0.0
    if a.geom == '3d' and a.z0 == 'pred' and w.get('d0', 0) > 0: assert bool((g['dep'][tr][:, :, 0] > 0).any()) or a.no_nv, 'geom 3d with a depth loss, but no training clip has depth (run gt_tracks.py --depth)'
    gen = torch.Generator(device=dev).manual_seed(a.seed); best = (1e9, -1, None); lf = open(out + '/log.jsonl', 'a'); t0 = time.time(); acc = {}
    draw = lambda: tr[torch.randint(len(tr), (a.bs,), device=dev, generator=gen)]                      # the same sequence of batches with or without prefetching
    if host: import concurrent.futures; pool = concurrent.futures.ThreadPoolExecutor(1); i0 = draw(); nxt = (i0, pool.submit(lambda j=i0: [x[j] for x in xs]))
    for s in range(a.steps):
        T = int(min(TTR, 12 + (TTR - 12) * s / max(1, 0.3 * a.steps))); T = max(4, T // 4 * 4)
        if host:
            idx, fut = nxt; fx = fut.result()
            if s + 1 < a.steps: i1 = draw(); nxt = (i1, pool.submit(lambda j=i1: [x[j] for x in xs]))
        else: idx = draw(); fx = None
        D, u0 = run(net, xs, g, idx, T, a.hist, fx)
        loss, parts = loss_modes(D, u0, net.dyn.frames(T), g, idx, T, w, net.dyn.aux) if a.modes > 1 else loss_fn(D, u0, net.dyn.frames(T), g, idx, T, w, net.dyn.aux)
        if not torch.isfinite(loss): log('non-finite loss at step', s, parts); break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        if (s + 1) % a.val_every == 0 or s + 1 == a.steps:
            r = evaluate(net, xs, g, sp[VK], a.hist); va = r['model']['dyn'][SEL] if r else 0.0; ne = max(1, (s + 1) % a.val_every or a.val_every)
            rec = dict(step=s + 1, T=T, sec=round(time.time() - t0), train={k: round(v / ne, 4) for k, v in acc.items()}, val_ade68=round(va, 4),
                       val_cv=round(r['cv']['dyn'][SEL], 4) if r else None, alpha=[round(float(x), 3) for x in net.ext.alpha.softmax(0)])
            rec['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1); lf.write(json.dumps(rec) + '\n'); lf.flush(); log(json.dumps(rec)); acc = {}
            if T == TTR and (a.select == 'last' or va < best[0]): best = (va, s + 1, copy.deepcopy(net.state_dict()))
    if best[2] is not None: net.load_state_dict(best[2])
    res = dict(name=a.name, args=vars(a), params=npar, best_step=best[1], best_val_ade68=best[0], sizes={k: len(v) for k, v in sp.items()},
               alpha=[float(x) for x in net.ext.alpha.softmax(0)], sec=round(time.time() - t0), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    wkeys = tuple(k_ for k_ in sp if k_.startswith(('val_', 'test_')) and k_ not in ('test_id', 'test_ood', 'val_wisa_all'))      # val_wisa, test_wisa, and those of --wisa-more
    for k in ('val', 'test_id', 'test_ood') + wkeys: res[k] = evaluate(net, xs, g, sp[k], a.hist)
    if a.geom == '3d' and net.dyn.aux.get('g') is not None: res['gravity'] = dict(mean=[float(x) for x in (net.dyn.aux['g'] / net.dyn.G0).mean(0)], note='last evaluated batch, units of g, (X right, Y down, depth)')
    for wname, role in wsets:
        kk = 'test_' + wname; sc_ = np.array(scene)[sp[kk]]; res[kk + '_label'] = {}
        for s_ in sorted(set(sc_)):
            r = evaluate(net, xs, g, sp[kk][sc_ == s_], a.hist); res[kk + '_label'][s_] = {m: r[m]['dyn'] for m in ('model', 'cv', 'zero')}
        if kk + '_t2' in sp:                                                 # two takes of the same scenario and view: how far apart are two real repeats?
            res[kk + '_repeat'] = repeat_floor(net, xs, g, pairs[wname][0], pairs[wname][1], a.hist); fl = res[kk + '_repeat']
            log('REPEAT %s (%d pairs, nodes valid in both takes): take 2 as a prediction of take 1 %s %.3f | model %.3f | cv %.3f | zero %.3f | cos68 between the takes %.3f' % (
                kk, fl['clips'], SEL, fl['take2']['dyn'][SEL], fl['model']['dyn'][SEL], fl['cv']['dyn'][SEL], fl['zero']['dyn'][SEL], fl['take2']['dyn'].get('cos68', float('nan'))))
    if a.mix == 'token': res['mix_w'] = TD.mix_stats(net, xs, g, sp['test_id']); log('layer weights chosen per token (test_id):', json.dumps(res['mix_w']))
    sub = sp['train'][:: max(1, len(sp['train']) // 73)][:73]; res['train_sub'] = evaluate(net, xs, g, sub, a.hist)      # the fit on training clips (generalisation gap)
    for k in ('test_id', 'test_ood'):
        sc = np.array(scene)[sp[k]]; res[k + '_scene'] = {}
        for s_ in sorted(set(sc)):
            r = evaluate(net, xs, g, sp[k][sc == s_], a.hist); res[k + '_scene'][s_] = {m: r[m]['dyn'] for m in ('model', 'cv')}
    if eck is None: torch.save(dict(state=net.state_dict(), args=vars(a), dims=dims, tc=tc, feat=[(x.mu.cpu(), x.sd.cpu()) for x in xs] if ln else None), out + '/ckpt.pt')   # feat: the input standardisation this model was trained with
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    for k in ('test_id', 'test_ood') + tuple(k_ for k_ in wkeys if k_.startswith('test_')):
        t = res[k]
        if t: log('RESULT %s %s dyn %s %.3f (moving %.3f, triggered %.3f; cv %.3f, zero %.3f) fde68 %.3f ade88x_c %.3f static mag68 %.3f | train_sub %.3f' % (a.name, k, SEL,
                  t['model']['dyn'][SEL], t['model']['moving'][SEL], t['model']['triggered'][SEL], t['cv']['dyn'][SEL], t['zero']['dyn'][SEL], t['model']['dyn']['fde68'],
                  t['model']['dyn']['ade88x_c'], t['model']['static']['mag68'], res['train_sub']['model']['dyn'][SEL]))
    log('RUN_DONE', a.name)


if __name__ == '__main__':
    main()
