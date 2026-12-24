#!/usr/bin/env python3
"""probe_h3.py MODE -- where does the FROZEN MiniMax H3 hold physics: every transformer block x several noise levels
(user 2026-12-07, after arXiv 2603.14294 "Seeking Physics in Diffusion Noise": a video is noised to a level, ONE frozen forward, linear probes
on the block outputs). Nothing is trained in H3; the probes are closed-form ridge regressions.

Layers: 0 = the input of block 1 (embedded rows, no transformer computation), l = the output of block l (1..50). Baseline 'vae' = the same
probes on the noised input rows themselves (96 numbers per token), as the paper's VAE-latent baseline.
Noise: the R1 layout of h3rig.py -- the 5 context latents (frames 0..16) are clean, the 27 future latents sit at sigma. sigma = 1: the
future is pure noise, so anything decodable is a PREDICTION from the context; sigma -> 0: the future is visible (PERCEPTION).

MODE sim (simulator clips with ground truth, LPD_SUB/lpd):
  body probes  one feature per body and layer: 'ctx' = mean of the last context latent over the tokens the body owns at frame 16 (a body that
               owns no token: bilinear at its centre), 'fut' = the same token positions averaged over the 27 future latents.
               targets -> test metric:  future trajectory at the 22 scored frames (TD.score dyn ade68_c, the number of every state model);
               observed motion of the last 16 frames (R2); will the body move > 2 tokens (AUC); depth at frame 16 (R2).
               Training / validation clips: at most --cap bodies (dynamic first); test clips: every valid body.
  clip probes  mean over all tokens of [context | future thirds] (4 x hidden): 'ctx' = the first, 'fut' = the three future ones.
               time reversal: the same clip played backwards (pixels reversed, re-encoded by the VAE) vs forwards -> AUC, paired accuracy
               (clips with a dynamic body only);  event: does a body at rest get set in motion later (cls 2) -> AUC.
MODE gen (the paper's verifier on OUR generated videos): the samples of several arms of runs/lpd-s1 (the same 73 test clips, the same
  noise for every version of a clip), label = the object position error of the generated video against the simulator (result.json),
  centred per clip; 5 folds over clips; -> can a linear probe pick the physically better of two versions of one clip (pairwise accuracy,
  pairs that differ by > 0.5 token), what a best-of-N choice by the probe would gain; the same for PSNR and for the error with PSNR
  regressed out (the 'visual quality' control of the paper).
-> runs/lpd-probe/<name>/result.json (rewritten after every noise level). GPU job."""
import os, sys, json, time, math, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD, cache_lat as CL
from h3rig import NC, NL, P, NF, log
FOUR = os.environ.get('PROBE_FOUR', '') == '1'    # only the four read-out heads of the paired-video comparison (per-body history / per-body H3 layer 36 / attention + history / attention + history + H3 layer 36)
EXPD = os.environ.get('PROBE_EXPORT', '')        # a folder: every mlp / setnet head writes its test prediction to <folder>/<run name>/<head>/pred_test.npz (the format of dit_state.py --export, read by sample.py --state-file)
ST = os.environ.get('PROBE_ST', '') == '1'        # with PROBE_KONLY: the event head with an explicit TIME axis (one token per body and scored frame; the time coordinate is a learned embedding, a sinusoid or a temporal RoPE)
TFUT = os.environ.get('PROBE_TFUT', '') == '1'    # the H3 read-out with the future latents kept APART (27 tokens per body, last layer of --xlayers) instead of their mean; with / without a time coordinate
TOK = os.environ.get('PROBE_TOK', '') == '1'      # experiment 1b: the event head reads the body's own TOKENS on the 5 context latents (layer = the middle one of --xlayers), no pooling; --lean / --extra
TW, TDM = 2, 192                                 # window half-width in tokens ((2 TW + 1)^2 tokens per latent), width of the fixed random projection of a token
SEL = os.environ.get('PROBE_SEL', '') == '1'      # only: can the H3 features CHOOSE among the K trajectories of the set head? (features enter the logits only)
KONLY = os.environ.get('PROBE_KONLY', '') == '1'      # only the heads that need no H3 feature (no forward runs): the set head on positions + observed motion, its K-trajectory versions, hit rate per frame
DW = H3.DW; EVF = TD.EVF; NFV = len(EVF); GH, GW = TD.GH, TD.GW; LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]; RULER = ('billiards', 'bowling', 'dominoes', 'towers')
GRP = [(0, NC), (NC, NC + 9), (NC + 9, NC + 18), (NC + 18, NL)]            # context | three thirds of the future latents


def rope1(x, pos):
    """rotary position code on x (..., T, d), d even; pos (T,) float: attention then depends on the DIFFERENCE of positions"""
    d = x.shape[-1]; fr = 1.0 / (100.0 ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)); a = pos.float()[:, None] * fr[None]; c, s = a.cos(), a.sin(); x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Att(torch.nn.Module):
    """self-attention over the second axis of x (N, T, d); pos (T,): rotary code on queries and keys; pad (N, T) True = not a key"""
    def __init__(s, d, h): super().__init__(); s.h = h; s.qkv = torch.nn.Linear(d, 3 * d); s.o = torch.nn.Linear(d, d)
    def forward(s, x, pos=None, pad=None):
        N, T, d = x.shape; q, k, v = s.qkv(x).view(N, T, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        if pos is not None: q, k = rope1(q, pos), rope1(k, pos)
        return s.o(torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None if pad is None else (~pad)[:, None, None, :]).transpose(1, 2).reshape(N, T, d))


class SeqBlk(torch.nn.Module):
    """pre-norm block over one sequence axis"""
    def __init__(s, d, h): super().__init__(); s.n1, s.n2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d); s.a = Att(d, h); s.m = torch.nn.Sequential(torch.nn.Linear(d, 2 * d), torch.nn.GELU(), torch.nn.Linear(2 * d, d))
    def forward(s, x, pos=None, pad=None): x = x + s.a(s.n1(x), pos, pad); return x + s.m(s.n2(x))


class STBlk(torch.nn.Module):
    """x (C clips, m bodies, T time tokens, d): attention along TIME within a body (pos: rotary), then between the BODIES of a clip at the same time, then an MLP"""
    def __init__(s, d, h): super().__init__(); s.n1, s.n2, s.n3 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d), torch.nn.LayerNorm(d); s.ta, s.sa = Att(d, h), Att(d, h); s.m = torch.nn.Sequential(torch.nn.Linear(d, 2 * d), torch.nn.GELU(), torch.nn.Linear(2 * d, d))
    def forward(s, x, pad, pos):
        C, m, T, d = x.shape; x = x + s.ta(s.n1(x).reshape(C * m, T, d), pos).reshape(C, m, T, d)
        x = x + s.sa(s.n2(x).permute(0, 2, 1, 3).reshape(C * T, m, d), None, pad[:, None].expand(C, T, m).reshape(C * T, m)).reshape(C, T, m, d).permute(0, 2, 1, 3); return x + s.m(s.n3(x))


class Tap:
    """block outputs of the video rows of every forward: cb(layer, h (NL, P, HD) float32) with layer 0 = the input of block 1"""
    def __init__(self, rig):
        self.rig, self.cb = rig, None; bl = rig.T.transformer_blocks; self.L = len(bl) + 1
        for b in range(len(bl)): bl[b].register_forward_pre_hook(lambda m, args, b=b: self._grab(b, args[0]))
        bl[-1].register_forward_hook(lambda m, args, out: self._grab(len(bl), out[0] if isinstance(out, (tuple, list)) else out))
    def _grab(self, l, h):
        if self.cb is not None:
            assert h.dim() == 3 and h.shape[1] == self.rig.S, (l, h.shape); v = h[0, self.rig.vs:self.rig.vs + NL * P].detach().float().view(NL, P, -1)
            assert bool(torch.isfinite(v).all()), 'non-finite hidden state at layer %d' % l; self.cb(l, v)
        return None


def pool_clip(h): return torch.stack([h[a:b].mean((0, 1)) for a, b in GRP])                              # (4, D)
def pool_body(h, A): return torch.stack([A @ h[NC - 1], A @ h[NC:].mean(0)], 1)                          # (B, 2, D): ctx, fut


def body_weights(g, ci, bodies, dev):
    """(B, P): the mean over the tokens a body owns at frame 16; a body without a token: bilinear weights at its centre"""
    tok = g['tok'][ci]; A = torch.zeros(len(bodies), P, device=dev)
    for r, b in enumerate(bodies):
        m = tok == int(b)
        if bool(m.any()): A[r] = m.float() / m.sum()
        else:
            x = float(g['q'][ci, b, 0]) - 0.5; y = float(g['q'][ci, b, 1]) - 0.5; x = min(max(x, 0.0), GW - 1.0); y = min(max(y, 0.0), GH - 1.0)
            x0, y0 = min(int(x), GW - 2), min(int(y), GH - 2); fx, fy = x - x0, y - y0
            for dy, dx, w in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)): A[r, (y0 + dy) * GW + x0 + dx] += w
    assert bool(((A.sum(1) - 1).abs() < 1e-4).all()); return A


def auc(score, pos):
    pos = pos.bool(); n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0: return None
    r = torch.empty_like(score, dtype=torch.float64); r[score.argsort()] = torch.arange(1, len(score) + 1, dtype=torch.float64, device=score.device)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def r2(pred, y, mean):
    return None if len(y) < 2 else float(1 - (pred - y).square().sum() / (y - mean).square().sum().clamp(min=1e-12))


def stdz(X, tr):
    mu = X[tr].mean(0, keepdim=True); sd = X[tr].std(0, keepdim=True).clamp(min=1e-6); return (X - mu) / sd


def ridge(X, Y, tr):
    """X standardised (N, D) float64, Y (N, K); fit on rows tr -> [prediction (N, K) per lambda of LAMS] (primal, Cholesky)"""
    Xt = X[tr]; n, D = Xt.shape; ym = Y[tr].mean(0, keepdim=True); G = Xt.T @ Xt / n; B = Xt.T @ (Y[tr] - ym) / n; I = torch.eye(D, dtype=X.dtype, device=X.device)
    return [X @ torch.cholesky_solve(B, torch.linalg.cholesky(G + lam * I)) + ym for lam in LAMS]


def kridge(X, y, tr):
    """dual ridge for few samples and many features: X standardised (N, D), y (N,); -> [prediction (N,) per lambda]"""
    Xt = X[tr]; n = len(Xt); K = Xt @ Xt.T / X.shape[1]; s = float(K.diagonal().mean()); ym = y[tr].mean(); Ka = X @ Xt.T / X.shape[1]; I = torch.eye(n, dtype=X.dtype, device=X.device)
    return [Ka @ torch.linalg.solve(K + lam * s * I, (y[tr] - ym)[:, None])[:, 0] + ym for lam in LAMS]


def best(preds, fn_val, fn_test, higher=True):
    """the lambda with the best validation value -> (its test value, validation value, lambda)"""
    vs = [fn_val(p) for p in preds]; vs_ = [(-1e30 if v is None or not math.isfinite(v) else (v if higher else -v)) for v in vs]; k = int(np.argmax(vs_)); return fn_test(preds[k]), vs[k], LAMS[k]


def dump(res, out):
    json.dump(res, open(out + '/result.tmp.json', 'w')); os.replace(out + '/result.tmp.json', out + '/result.json')


# ------------------------------------------------------------------------------------------------------------------ simulator clips
@torch.no_grad()
def run_sim(a, dev):
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g)
    lim = lambda v, k: [int(i) for i in (v[:k] if a.limit else v)]; tr, va, te = lim(sp['train'], a.limit), lim(sp['val'], max(2, a.limit // 2)), lim(sp['test_id'], max(2, a.limit // 2))
    lean = bool(a.extra) or a.lean; lat2 = None; tr0 = list(tr)
    if a.extra:                                                              # ALL own-camera clips of another set added to the TRAINING rows (as dit_state.py --extra); only the read-out heads of --xlayers are run (memory)
        import train_obj as TO
        assert a.xlayers, '--extra needs --xlayers'; g2, st2, sc2, _ = TD.load_gt(a.extra, dev); assert sorted(set(sc2)) == sorted(set(scene)), 'the scene index (grp) of the two sets must agree'
        tm = lambda d_: (lambda z_: str(z_['time_mode']) if 'time_mode' in z_.files else 'near24')(np.load(d_ + '/gt.npz'))
        assert tm(a.cache) == tm(a.extra), 'the two sets use different frame mappings (%s, %s): never mix a 24 fps set with a native 30 fps one' % (tm(a.cache), tm(a.extra))
        assert not set(st2) & set(stems), 'the extra set repeats clips of --cache'; rk2 = g2['rank'].cpu().numpy() if 'rank' in g2 else np.zeros(len(st2), np.int64); h2 = g2['qm'].any(1).cpu().numpy()
        ex = [n + int(i) for i in np.nonzero(rk2 <= 0)[0] if h2[i]]; ex = ex[:4 * a.limit] if a.limit else ex; lat2 = H3.lat_loader(a.extra, len(st2), dev); g = TO.merge(g, g2); tr = tr + ex
        log('extra set %s: %d clips, %d added to training; training clips now %d (of --cache: %d)' % (a.extra, len(st2), len(ex), len(tr), len(tr0)))
    used = tr + va + te; pos = {ci: k for k, ci in enumerate(used)}; cs = torch.tensor([0] * len(tr) + [1] * len(va) + [2] * len(te)); rng = np.random.RandomState(0)
    fi = torch.tensor([f - 1 for f in EVF], device=dev); mvt = ((g['d'].norm(dim=-1) * g['val']).amax(-1) > 2.0) & g['qm']; hasdyn = ((g['cls'] > 0) & g['qm']).any(1); event = ((g['cls'] == 2) & g['qm']).any(1)
    rows = []                                                                # (clip, body, split)
    for ci in used:
        ix = g['qm'][ci].nonzero()[:, 0].cpu().numpy(); s = int(cs[pos[ci]])
        if s < 2 and len(ix) > a.cap:
            dyn = ix[(g['cls'][ci][ix] > 0).cpu().numpy()]; sta = np.setdiff1d(ix, dyn); dyn = rng.permutation(dyn)[:a.cap]; ix = np.sort(np.concatenate([dyn, rng.permutation(sta)[:a.cap - len(dyn)]]))
        rows += [(ci, int(b), s) for b in ix]
    rc = torch.tensor([r[0] for r in rows], device=dev); rb = torch.tensor([r[1] for r in rows], device=dev); rs = torch.tensor([r[2] for r in rows], device=dev); NB = len(rows)
    r0 = {}; k = 0
    for ci in used: m = int((rc == ci).sum()); r0[ci] = (k, k + m); k += m                # rows are stored clip by clip in the order of 'used'
    assert k == NB
    Ytr = torch.stack([TD.held_d(g, ci)[b][fi].reshape(-1) for ci, b, _ in rows]).double(); Yh = g['hist'][rc, rb].reshape(NB, 8).double(); ymv = mvt[rc, rb]; ydep = g['dep'][rc, rb, 0].double(); cls = g['cls'][rc, rb]
    Y = torch.cat([Ytr, Yh, ymv.double()[:, None] * 2 - 1], 1); btr, bva, bte = rs == 0, rs == 1, rs == 2; dk = ydep > 0; dyn = cls > 0
    vfi = g['val'][rc, rb][:, fi] & (torch.tensor(EVF, device=dev) <= TD.TTR)[None]                                    # (NB, NFV) scored frames up to 68
    def ade_rows(p, m):                                                      # mean error of the dynamic rows m over their valid frames <= 68 (the validation criterion)
        e = (p[:, :2 * NFV].reshape(-1, NFV, 2) - Ytr.reshape(-1, NFV, 2)).norm(dim=-1); w = (vfi & (m & dyn)[:, None]).double(); return float((e * w).sum() / w.sum().clamp(min=1))
    def hit_rows(p, m, thr=1.0):                                             # share of (dynamic body, valid frame <= 68) with the forecast within thr tokens: per body -> per clip -> over clips (the aggregation of eval_gt's hit rate)
        e = (p[:, :2 * NFV].reshape(-1, NFV, 2) - Ytr.reshape(-1, NFV, 2)).norm(dim=-1); w = vfi & (m & dyn)[:, None]; cnt = w.double().sum(1); has = cnt > 0; bh = ((e <= thr) & w).double().sum(1)[has] / cnt[has]; c_ = rc[has]
        return float(np.mean([float(bh[c_ == ci].mean()) for ci in c_.unique().tolist()]))
    # PROBE_WAVES=1: the triggered test bodies (still in the context, moved later) by the ORDER in which they start to move in their clip (first scored frame with > 0.5 token; wave 1 = the earliest onset time of the clip, wave 2 = the next, ...): a proxy for the depth of the causal chain
    WV = os.environ.get('PROBE_WAVES', '') == '1'; _mv = (Ytr.reshape(NB, NFV, 2).norm(dim=-1) > 0.5) & vfi; _on = torch.where(_mv.any(1), _mv.double().argmax(1), torch.full((NB,), 99, device=dev)); _wave = torch.zeros(NB, dtype=torch.long, device=dev); _tg = bte & (cls == 2) & (_on < 99)
    for ci in rc[_tg].unique().tolist():
        m_ = _tg & (rc == ci); _wave[m_] = torch.searchsorted(_on[m_].unique(sorted=True), _on[m_]) + 1
    stl = (cls == 0) | (cls == 2); hitm = (cls == 2) & (_on < 99); nle = int((torch.tensor(EVF) <= TD.TTR).sum()); Yev = torch.stack([hitm.double() * 2 - 1, _on.clamp(max=nle).double() / nle], 1)      # EVENT labels of every row: still in the context / will be set in motion / onset index (nle = never)
    def waves(p, tag, o):                                                    # mean error (tokens, valid frames <= 68) per body, pooled over the bodies of the group; n_* = bodies
        e = (p[:, :2 * NFV].reshape(-1, NFV, 2) - Ytr.reshape(-1, NFV, 2)).norm(dim=-1); w = vfi.double(); eb = (e * w).sum(1) / w.sum(1).clamp(min=1)
        for nm, m_ in (('w1', _wave == 1), ('w2', _wave == 2), ('w3', _wave == 3), ('w4p', _wave >= 4), ('on_le16', (_wave > 0) & (_on <= 3)), ('on_20_36', (_wave > 0) & (_on >= 4) & (_on <= 8)), ('on_40p', (_wave > 0) & (_on >= 9)), ('mov', bte & (cls == 1))):
            if bool(m_.any()): o['%s_%s' % (tag, nm)] = float(eb[m_].mean()); o['n_%s' % nm] = int(m_.sum())
        # the EVENT itself, among the test bodies that are still in the context: which of them will be hit (AUC of the forecast's peak displacement, triggered vs never moving), and when (onset = first scored frame with > 0.5 token)
        pn = p[:, :2 * NFV].reshape(-1, NFV, 2).norm(dim=-1); st_ = bte & ((cls == 0) | (cls == 2)); pk_ = (pn * vfi.double()).amax(1); pv_ = (pn > 0.5) & vfi; nle = int((torch.tensor(EVF) <= TD.TTR).sum()); pon = torch.where(pv_.any(1), pv_.double().argmax(1), torch.full((NB,), nle, device=dev))
        if bool((st_ & (cls == 2)).any()) and bool((st_ & (cls == 0)).any()): o[tag + '_hit_auc'] = float(auc(pk_[st_], (cls == 2)[st_])); o['n_still'] = int(st_.sum()); o['n_trig'] = int((st_ & (cls == 2)).sum())
        if bool(_tg.any()): o[tag + '_onset_err_fr'] = float((pon[_tg] - _on[_tg]).abs().double().mean() * 4.0); o[tag + '_onset_pred_share'] = float(pv_[_tg].any(1).double().mean()); o[tag + '_false_move_share'] = float(pv_[bte & (cls == 0)].any(1).double().mean()) if bool((bte & (cls == 0)).any()) else float('nan')
        return True
    it = torch.tensor(te, device=dev); zero = TD.score(torch.zeros(len(te), g['qm'].shape[1], NFV, 2, device=dev), g, it)
    kte = torch.tensor([te.index(int(c)) for c in rc[bte]], device=dev)
    def test_traj(p):
        Pd = torch.zeros(len(te), g['qm'].shape[1], NFV, 2, device=dev); Pd[kte, rb[bte]] = p[bte][:, :2 * NFV].reshape(-1, NFV, 2).float()
        s = TD.score(Pd, g, it); return dict(ade68_c=s['dyn']['ade68_c'], moving=s['moving']['ade68_c'], triggered=s['triggered']['ade68_c'], fde68=s['dyn']['fde68'], cos68=s['dyn'].get('cos68'), spd68=s['dyn'].get('spd68'), static_mag68=s['static']['mag68'])
    # time reversal: the clip played backwards, re-encoded
    rev_c = [] if lean else [ci for ci in tr0 if bool(hasdyn[ci])][:a.nrev] + [ci for ci in va + te if bool(hasdyn[ci])]; smp = CL.load_sampler(a.model, dev); lat1 = H3.lat_loader(a.cache, n, dev); lat = (lambda ci: lat1(ci) if int(ci) < n else lat2(int(ci) - n)) if lat2 is not None else lat1; rev = {}; t0 = time.time()
    for k, ci in enumerate(rev_c):
        fr = CL.read_frames(stems[ci])
        if k == 0:                                                           # the encoder used here reproduces the cached latents
            z = smp.patchify(smp.encode_clip(fr)); dmax = float((z.reshape(NL * P, 96).float() - lat(ci)).abs().max()); log('self-check: re-encoded forward clip vs lat_full.npy, max abs difference %.4f' % dmax); assert dmax < 0.05, dmax
        z = smp.patchify(smp.encode_clip(np.ascontiguousarray(fr[::-1]))).reshape(NL * P, 96).float(); assert bool(torch.isfinite(z).all()); rev[ci] = z.cpu()
        if k % 100 == 0: log('reversed clips encoded %d / %d (%.0f s)' % (k + 1, len(rev_c), time.time() - t0))
    del smp; torch.cuda.empty_cache(); rpos = {ci: len(used) + k for k, ci in enumerate(rev_c)}; NV = len(used) + len(rev_c)
    rig = H3.Rig(a.model, dev, act_ckpt=False); tap = Tap(rig); L, HD = tap.L, rig.HD; sigs = [float(s) for s in a.sigmas.split(',')]
    log('sim: clips train %d / val %d / test %d, body rows %d (train %d, val %d, test %d; dynamic %d), reversed clips %d; layers %d, hidden %d; sigmas %s; test zero ade68_c %.3f' % (
        len(tr), len(va), len(te), NB, int(btr.sum()), int(bva.sum()), int(bte.sum()), int(dyn.sum()), len(rev_c), L, HD, sigs, zero['dyn']['ade68_c']))
    res = dict(name=a.name, mode='sim', args=vars(a), layers=L, hidden=HD, lams=LAMS, n=dict(train=len(tr), val=len(va), test=len(te), rows=NB, rows_train=int(btr.sum()), rows_test=int(bte.sum()), rev=len(rev_c)), zero=zero['dyn']['ade68_c'], zero_moving=zero['moving']['ade68_c'], zero_triggered=zero['triggered']['ade68_c'], sigma={})
    XL = [int(x) for x in a.xlayers.split(',')] if a.xlayers else []; LI = {l: i for i, l in enumerate(XL)} if lean else {l: l for l in range(L)}                   # lean: only the layers of --xlayers are kept
    Fb = torch.zeros(len(LI), NB, 2, HD); Fc = torch.zeros(1 if lean else L, 1 if lean else NV, 4, HD); Vb = torch.zeros(NB, 2, 96); Vc = torch.zeros(NV, 4, 96); cur = {}; AW = {}
    def cb(l, h):
        if not lean: Fc[l, cur['v']] = pool_clip(h).cpu()
        if cur['A'] is not None and l in LI: Fb[LI[l], cur['r'][0]:cur['r'][1]] = pool_body(h, cur['A']).cpu()
        if TFUT and cur['A'] is not None and l == LF: r_ = cur['r']; TFb[r_[0]:r_[1]] = ((cur['A'] @ h[NC:]).permute(1, 0, 2) @ Rp2).cpu()
        if TOK and cur['A'] is not None and l == LT: r_ = cur['r']; TKb[r_[0]:r_[1]] = (h[:NC][:, tix[r_[0]:r_[1]]].permute(1, 0, 2, 3).reshape(r_[1] - r_[0], NC * W2, -1) @ Rp).half().cpu()
    W2 = (2 * TW + 1) ** 2; NFU = NL - NC
    if TFUT:                                                                 # per body and FUTURE latent: the hidden state pooled over the body's frame-16 tokens (layer LF), randomly projected to 512 numbers
        assert lean and XL, 'PROBE_TFUT needs --lean / --extra and --xlayers'; LF = XL[-1]; gp2_ = torch.Generator(); gp2_.manual_seed(1); Rp2 = (torch.randn(HD, 512, generator=gp2_) / math.sqrt(512)).to(dev); TFb = torch.zeros(NB, NFU, 512)      # float32: the projected hidden states overflow half precision
    if TOK:                                                                  # per body: the tokens of a (2 TW + 1)^2 window around its frame-16 centre on each of the NC context latents, randomly projected to TDM numbers
        assert lean and XL, 'PROBE_TOK needs --lean / --extra and --xlayers'; LT = XL[len(XL) // 2]; gq = g['q'][rc, rb]; cx = gq[:, 0].floor().long().clamp(0, GW - 1); cy = gq[:, 1].floor().long().clamp(0, GH - 1)
        oy, ox = torch.meshgrid(torch.arange(-TW, TW + 1, device=dev), torch.arange(-TW, TW + 1, device=dev), indexing='ij'); xx = cx[:, None] + ox.flatten()[None]; yy = cy[:, None] + oy.flatten()[None]
        tok_ok = (xx >= 0) & (xx < GW) & (yy >= 0) & (yy < GH); tix = yy.clamp(0, GH - 1) * GW + xx.clamp(0, GW - 1); assert tix.shape == (NB, W2) and int(tix.max()) < P
        gp_ = torch.Generator(); gp_.manual_seed(0); Rp = (torch.randn(HD, TDM, generator=gp_) / math.sqrt(TDM)).to(dev); TKb = torch.zeros(NB, NC * W2, TDM, dtype=torch.float16)
    tap.cb = cb
    # clip-level labels
    vc = torch.tensor(used + rev_c, device=dev); vsplit = torch.cat([cs, torch.tensor([int(cs[pos[ci]]) for ci in rev_c])]).to(dev); vrev = torch.tensor([0] * len(used) + [1] * len(rev_c), device=dev).bool()
    in_rev = torch.tensor([ci in rpos for ci in used] + [True] * len(rev_c), device=dev); fwd = ~vrev; yev = event[vc]
    def clip_probes(F4):                                                     # F4 (NV, 4, D) float32 on the CPU
        o = {}
        for fs, X_ in (('ctx', F4[:, 0]), ('fut', F4[:, 1:].reshape(NV, -1))):
            X = X_.to(dev).double(); e = {}
            m = in_rev; Xs = stdz(X, m & (vsplit == 0)); pr = kridge(Xs, vrev.double() * 2 - 1, m & (vsplit == 0)); tm = m & (vsplit == 2)
            def pair(p):                                                     # per test clip: the reversed version scores higher than the forward one
                ok = [float(p[rpos[ci]] > p[pos[ci]]) for ci in rev_c if int(cs[pos[ci]]) == 2]; return float(np.mean(ok)) if ok else None
            e['rev_auc'], e['rev_val'], e['rev_lam'] = best(pr, lambda p: auc(p[m & (vsplit == 1)], vrev[m & (vsplit == 1)]), lambda p: dict(auc=auc(p[tm], vrev[tm]), pair=pair(p)))
            Xs = stdz(X, fwd & (vsplit == 0)); pr = kridge(Xs, yev.double() * 2 - 1, fwd & (vsplit == 0)); tm = fwd & (vsplit == 2)
            e['event_auc'], e['event_val'], e['event_lam'] = best(pr, lambda p: auc(p[fwd & (vsplit == 1)], yev[fwd & (vsplit == 1)]), lambda p: auc(p[tm], yev[tm]))
            o[fs] = e
        return o
    def body_probes(F2):                                                     # F2 (NB, 2, D) float32 on the CPU
        o = {}
        for f_, fs in enumerate(('ctx', 'fut')):
            X = stdz(F2[:, f_].to(dev).double(), btr); pr = ridge(X, Y, btr); e = {}
            e['traj'], e['traj_val'], e['traj_lam'] = best(pr, lambda p: ade_rows(p, bva), test_traj, higher=False)
            hm = Yh[btr & dyn].mean(0, keepdim=True); e['hist_r2'], _, e['hist_lam'] = best(pr, lambda p: r2(p[bva & dyn][:, 2 * NFV:2 * NFV + 8], Yh[bva & dyn], hm), lambda p: r2(p[bte & dyn][:, 2 * NFV:2 * NFV + 8], Yh[bte & dyn], hm))
            e['move_auc'], _, e['move_lam'] = best(pr, lambda p: auc(p[bva][:, -1], ymv[bva]), lambda p: auc(p[bte][:, -1], ymv[bte]))
            if int((dk & btr).sum()) > 10 and int((dk & bte).sum()) > 10:
                pd = ridge(X, ydep[:, None], btr & dk); dm = ydep[btr & dk].mean(); e['depth_r2'], _, e['depth_lam'] = best(pd, lambda p: r2(p[bva & dk][:, 0], ydep[bva & dk], dm), lambda p: r2(p[bte & dk][:, 0], ydep[bte & dk], dm))
            s_tr, s_va, s_te = btr & stl, bva & stl, bte & stl      # the EVENT, linearly, among the bodies still in the context: will it be hit (AUC), and when (onset, frames; struck bodies)
            if int((s_tr & hitm).sum()) > 10 and int((s_va & hitm).sum()) > 2 and int((s_te & hitm).sum()) > 5:
                pe = ridge(X, Yev, s_tr); e['hit_auc'], _, e['hit_lam'] = best(pe, lambda p: auc(p[s_va][:, 0], hitm[s_va]), lambda p: auc(p[s_te][:, 0], hitm[s_te]))
                e['onset_err_fr'] = best(pe, lambda p: -float((p[bva & hitm][:, 1] - Yev[bva & hitm][:, 1]).abs().mean()), lambda p: float((p[bte & hitm][:, 1] - Yev[bte & hitm][:, 1]).abs().mean()) * nle * 4.0)[0]
            o[fs] = e
        return o
    def extra_probes():
        """is the gap to the external state model a matter of the READ-OUT HEAD? Trajectory only, on the features of this noise level:
        lin+hist  one layer (context tokens) + the observed motion and the position as inputs (what every state model is given)
        multi     layers XL, context and future tokens concatenated, linear (dual ridge)
        mlp*      a small MLP (in -> 1024 -> 512 -> 44, Huber, AdamW, the epoch with the best validation error) on one layer / on the
                  concatenation / on the concatenation + observed motion and position"""
        o = {}; WV and waves(torch.zeros_like(Ytr), 'zero', o); o['zero_hit1'] = hit_rows(torch.zeros_like(Ytr), bte); o['zero_hit05'] = hit_rows(torch.zeros_like(Ytr), bte, 0.5); aux = torch.cat([Yh / 2.0, (g['q'][rc, rb] / torch.tensor([GW, GH], device=dev)).double()], 1); aux = stdz(aux, btr)
        for l in ([] if KONLY or TOK or TFUT or FOUR else XL):
            X = torch.cat([stdz(Fb[LI[l], :, 0].to(dev).double(), btr), aux * 8.0], 1); o['lin+hist_l%d' % l] = best(ridge(X, Y, btr), lambda p: ade_rows(p, bva), test_traj, higher=False)[0]['ade68_c']      # x8: the 10 extra inputs must not be drowned by 5376 features under one ridge penalty
        XM = None if KONLY or TOK or TFUT or FOUR else torch.cat([stdz(Fb[LI[l], :, f_].to(dev).float(), btr) for l in XL for f_ in (0, 1)], 1)                                                                    # (NB, len(XL) * 2 * HD) float32
        if not lean: Xd = XM.double(); Xt = Xd[btr]; K = Xt @ Xt.T / Xd.shape[1]; s_ = float(K.diagonal().mean()); ym = Y[btr].mean(0, keepdim=True); Ka = Xd @ Xt.T / Xd.shape[1]; I = torch.eye(len(Xt), dtype=K.dtype, device=dev)
        if not lean: o['multi_lin'] = best([Ka @ torch.linalg.solve(K + lam * s_ * I, Y[btr] - ym) + ym for lam in LAMS], lambda p: ade_rows(p, bva), test_traj, higher=False)[0]['ade68_c']; del Xd, Xt, K, Ka, I
        def export(bp, tag):                                                    # the head's prediction on the test clips as a state file (no ground truth in it: D is the prediction, 0 for bodies without a row)
            if not EXPD: return
            Pd = torch.zeros(len(te), g['qm'].shape[1], NFV, 2, device=dev); Pd[kte, rb[bte]] = bp[bte][:, :2 * NFV].reshape(-1, NFV, 2).float(); Qs = int(np.diff(np.load(a.cache + '/gt.npz')['off']).max()); assert float(Pd[:, Qs:].abs().sum()) == 0.0
            od = '%s/%s/%s' % (EXPD, a.name, tag.replace('+', '_')); os.makedirs(od, exist_ok=True); assert not os.path.exists(od + '/pred_test.npz') or a.name == 'sm', 'an export exists already: ' + od
            np.savez(od + '/pred_test.tmp.npz', clips=np.array(te, np.int64), stems=np.array([stems[c] for c in te]), frames=np.array(EVF, np.int64), D=Pd[:, :Qs].cpu().numpy(), step=0, ade68_c=o[tag], moving=o[tag + '_moving'], triggered=o[tag + '_triggered'], head=tag, train_clips=len(tr)); os.replace(od + '/pred_test.tmp.npz', od + '/pred_test.npz'); log('EXPORT %s -> %s/pred_test.npz (ade68_c %.4f, triggered %.4f)' % (tag, od, o[tag], o[tag + '_triggered']))
        def mlp(Xin, tag):
            torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(Xin.shape[1], 1024), torch.nn.GELU(), torch.nn.Linear(1024, 512), torch.nn.GELU(), torch.nn.Linear(512, 2 * NFV)).to(dev)
            torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05); itr = btr.nonzero()[:, 0]; Yt = Ytr.float(); bv, bp = 1e9, None; ep_ = 40
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=ep_ * math.ceil(len(itr) / 256))
            with torch.enable_grad():
                for ep in range(ep_):
                    net.train(); pm = itr[torch.randperm(len(itr), device=dev)]
                    for k_ in range(0, len(pm), 256):
                        ix = pm[k_:k_ + 256]; loss = torch.nn.functional.huber_loss(net(Xin[ix]), Yt[ix]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
                    net.eval()
                    with torch.no_grad(): pr = torch.cat([net(Xin[k_:k_ + 2048]) for k_ in range(0, len(Xin), 2048)]).double(); v = ade_rows(pr, bva)
                    if v < bv: bv, bp, be = v, pr, ep
            tt_ = test_traj(bp); o[tag] = tt_['ade68_c']; o[tag + '_hit1'] = hit_rows(bp, bte); o[tag + '_hit05'] = hit_rows(bp, bte, 0.5); o[tag + '_moving'] = tt_['moving']; o[tag + '_triggered'] = tt_['triggered']; o[tag + '_val'] = bv; o[tag + '_epoch'] = be; WV and waves(bp, tag, o); export(bp, tag)
        for l in ([] if KONLY or SEL or TOK or TFUT or FOUR else XL): mlp(stdz(Fb[LI[l], :, 0].to(dev).float(), btr), 'mlp_l%d' % l)
        if not (KONLY or SEL or TOK or TFUT or FOUR): mlp(XM, 'mlp_multi'); mlp(torch.cat([XM, aux.float()], 1), 'mlp_multi+hist'); mlp(aux.float(), 'mlp_hist_only')
        def fr_(p, tag):                                                     # per scored frame <= 68, pooled over the dynamic test bodies: share within 1 token, mean error (tokens)
            e = (p[:, :2 * NFV].reshape(-1, NFV, 2) - Ytr.reshape(-1, NFV, 2)).norm(dim=-1); w = vfi & (bte & dyn)[:, None]
            for j_ in range(NFV):
                if bool(w[:, j_].any()): c_ = w[:, j_].double().sum(); o['%s_hit1_f%02d' % (tag, EVF[j_])] = float(((e[:, j_] <= 1.0) & w[:, j_]).double().sum() / c_); o['%s_err_f%02d' % (tag, EVF[j_])] = float((e[:, j_] * w[:, j_]).sum() / c_)
        def setnet(Xin, tag, ep_=40, bs=32, d=512, Xf=None, bn=64):
            """the same inputs, but the bodies of a clip ATTEND TO EACH OTHER (3 transformer layers over the bodies of the clip): is the gap between the
            per-body MLP and the external state model the interaction between objects? Positions and observed motion are in aux.
            Xf: H3 features as a SECOND stream (dropout 0.3 -> a bn-wide bottleneck -> zero-initialised projection, added to the embedding of Xin), so the
            head starts as the Xin-only head and the 16k features cannot drown the 10 motion inputs: do the features add anything to motion + interaction?"""
            torch.manual_seed(0)
            class SN(torch.nn.Module):
                def __init__(s_):
                    super().__init__(); s_.inp = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(Xin.shape[1], 1024), torch.nn.GELU(), torch.nn.Linear(1024, d))
                    s_.enc = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 8, 1024, dropout=0.1, batch_first=True, norm_first=True), 3, enable_nested_tensor=False); s_.out = torch.nn.Linear(d, 2 * NFV)
                    torch.nn.init.zeros_(s_.out.weight); torch.nn.init.zeros_(s_.out.bias); s_.f = None
                    if Xf is not None: s_.f = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(Xf.shape[1], bn), torch.nn.GELU(), torch.nn.Linear(bn, d)); torch.nn.init.zeros_(s_.f[-1].weight); torch.nn.init.zeros_(s_.f[-1].bias)
                def forward(s_, x, pad, xf=None): h = s_.inp(x); return s_.out(s_.enc(h if xf is None else h + s_.f(xf), src_key_padding_mask=pad))
            net = SN().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.05); Yt = Ytr.float(); ctr = [ci for ci in tr if r0[ci][1] > r0[ci][0]]; call = [ci for ci in used if r0[ci][1] > r0[ci][0]]
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=ep_ * math.ceil(len(ctr) / bs)); bv, bp, be = 1e9, None, -1
            def batch(cl):
                n_ = [r0[ci][1] - r0[ci][0] for ci in cl]; m_ = max(n_); ix = torch.zeros(len(cl), m_, dtype=torch.long, device=dev); pad = torch.ones(len(cl), m_, dtype=torch.bool, device=dev)
                for i_, ci in enumerate(cl): ix[i_, :n_[i_]] = torch.arange(r0[ci][0], r0[ci][1], device=dev); pad[i_, :n_[i_]] = False
                return ix, pad
            g_ = torch.Generator(); g_.manual_seed(0)
            with torch.enable_grad():
                for ep in range(ep_):
                    net.train(); pm = torch.randperm(len(ctr), generator=g_).tolist()
                    for k_ in range(0, len(pm), bs):
                        ix, pad = batch([ctr[i_] for i_ in pm[k_:k_ + bs]]); p = net(Xin[ix], pad, None if Xf is None else Xf[ix]); loss = torch.nn.functional.huber_loss(p[~pad], Yt[ix][~pad]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
                    net.eval(); pr = torch.zeros(NB, 2 * NFV, dtype=torch.float64, device=dev)
                    with torch.no_grad():
                        for k_ in range(0, len(call), 64):
                            ix, pad = batch(call[k_:k_ + 64]); pr[ix[~pad]] = net(Xin[ix], pad, None if Xf is None else Xf[ix])[~pad].double()
                    v = ade_rows(pr, bva)
                    if v < bv: bv, bp, be = v, pr, ep
            tt_ = test_traj(bp); o[tag] = tt_['ade68_c']; o[tag + '_hit1'] = hit_rows(bp, bte); o[tag + '_hit05'] = hit_rows(bp, bte, 0.5); o[tag + '_moving'] = tt_['moving']; o[tag + '_triggered'] = tt_['triggered']; o[tag + '_val'] = bv; o[tag + '_epoch'] = be; WV and waves(bp, tag, o); export(bp, tag)
            if KONLY: fr_(bp, tag)
        def setk(Xin, tag, K, ep_=40, bs=32, d=512, Xf=None, cw=0.1):      # Xf: H3 features that enter ONLY the K logits (dropout 0.3 -> 256 -> K, zero-initialised): the trajectories stay a function of Xin, the features may only choose; cw = weight of the cross-entropy
            """the set head with K trajectories per body + one logit per trajectory (relaxed winner-takes-all per body, cross-entropy on the winner).
            _min = the trajectory closest to the truth per body (minADE_K of trajectory forecasting: what the best of K sampled states could reach),
            _top = the trajectory the head itself ranks first. Does ONE trajectory fall between several possible outcomes?"""
            torch.manual_seed(0); NO = 2 * NFV
            class SK(torch.nn.Module):
                def __init__(s_):
                    super().__init__(); s_.inp = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(Xin.shape[1], 1024), torch.nn.GELU(), torch.nn.Linear(1024, d))
                    s_.enc = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 8, 1024, dropout=0.1, batch_first=True, norm_first=True), 3, enable_nested_tensor=False); s_.out = torch.nn.Linear(d, K * NO + K)
                    torch.nn.init.normal_(s_.out.weight, std=0.02); torch.nn.init.zeros_(s_.out.bias); s_.g = None
                    if Xf is not None: s_.g = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(Xf.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, K)); torch.nn.init.zeros_(s_.g[-1].weight); torch.nn.init.zeros_(s_.g[-1].bias)
                def forward(s_, x, pad, xf=None): y = s_.out(s_.enc(s_.inp(x), src_key_padding_mask=pad)); return y if xf is None else torch.cat([y[..., :K * NO], y[..., K * NO:] + s_.g(xf)], -1)
            net = SK().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.05); Yt = Ytr.float(); ctr = [ci for ci in tr if r0[ci][1] > r0[ci][0]]; call = [ci for ci in used if r0[ci][1] > r0[ci][0]]
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=ep_ * math.ceil(len(ctr) / bs)); bv, bp, bt, be = 1e9, None, None, -1; ar = torch.arange(NB, device=dev)
            def batch(cl):
                n_ = [r0[ci][1] - r0[ci][0] for ci in cl]; m_ = max(n_); ix = torch.zeros(len(cl), m_, dtype=torch.long, device=dev); pad = torch.ones(len(cl), m_, dtype=torch.bool, device=dev)
                for i_, ci in enumerate(cl): ix[i_, :n_[i_]] = torch.arange(r0[ci][0], r0[ci][1], device=dev); pad[i_, :n_[i_]] = False
                return ix, pad
            def pick(pk):                                                    # (NB, K, NO) -> per body the index of the trajectory with the smallest mean error over its valid frames <= 68
                e = (pk.reshape(NB, K, NFV, 2) - Ytr.reshape(NB, 1, NFV, 2)).norm(dim=-1); ww = vfi[:, None].double(); return ((e * ww).sum(-1) / ww.sum(-1).clamp(min=1)).argmin(1)
            g_ = torch.Generator(); g_.manual_seed(0)
            with torch.enable_grad():
                for ep in range(ep_):
                    net.train(); pm = torch.randperm(len(ctr), generator=g_).tolist()
                    for k_ in range(0, len(pm), bs):
                        ix, pad = batch([ctr[i_] for i_ in pm[k_:k_ + bs]]); p = net(Xin[ix], pad, None if Xf is None else Xf[ix])[~pad]; y = Yt[ix][~pad]; tk = p[:, :K * NO].reshape(-1, K, NO)
                        lk = torch.nn.functional.huber_loss(tk, y[:, None].expand_as(tk), reduction='none').mean(-1); win = lk.argmin(1).detach()
                        loss = 0.95 * lk.gather(1, win[:, None]).mean() + 0.05 * lk.mean() + cw * torch.nn.functional.cross_entropy(p[:, K * NO:], win); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
                    net.eval(); pk = torch.zeros(NB, K, NO, dtype=torch.float64, device=dev); lg = torch.zeros(NB, K, dtype=torch.float64, device=dev)
                    with torch.no_grad():
                        for k_ in range(0, len(call), 64):
                            ix, pad = batch(call[k_:k_ + 64]); q = net(Xin[ix], pad, None if Xf is None else Xf[ix])[~pad].double(); pk[ix[~pad]] = q[:, :K * NO].reshape(-1, K, NO); lg[ix[~pad]] = q[:, K * NO:]
                    pmin = pk[ar, pick(pk)]; ptop = pk[ar, lg.argmax(1)]; v = ade_rows(pmin, bva)
                    if v < bv: bv, bp, bt, be = v, pmin, ptop, ep
            tm, tt_ = test_traj(bp), test_traj(bt); o[tag + '_min'] = tm['ade68_c']; o[tag + '_min_hit1'] = hit_rows(bp, bte); o[tag + '_min_hit05'] = hit_rows(bp, bte, 0.5); o[tag + '_min_moving'] = tm['moving']; o[tag + '_min_triggered'] = tm['triggered']
            o[tag + '_top'] = tt_['ade68_c']; o[tag + '_top_hit1'] = hit_rows(bt, bte); o[tag + '_top_hit05'] = hit_rows(bt, bte, 0.5); o[tag + '_top_moving'] = tt_['moving']; o[tag + '_top_triggered'] = tt_['triggered']; o[tag + '_val_min'] = bv; o[tag + '_epoch'] = be; fr_(bp, tag + '_min'); fr_(bt, tag + '_top'); WV and waves(bp, tag + '_min', o); WV and waves(bt, tag + '_top', o)
        def setev(Xin, tag, tw=1.0, ev=True, ep_=40, bs=32, d=512):
            """the set head with the EVENT as an explicit target: besides the trajectory, for the bodies still in the context a hit logit (BCE) and an onset class
            (cross-entropy over the scored frames <= 68 + 'never'); the struck bodies weigh tw in every loss (they are ~8 % of the dynamic bodies and the
            per-body mean drowns them). ev=False: only the weights. Reported: the trajectory scores + waves() of the trajectory, and _ev_* read from the logits."""
            torch.manual_seed(0); NO = 2 * NFV; NE = (nle + 2) if ev else 0
            class SE(torch.nn.Module):
                def __init__(s_):
                    super().__init__(); s_.inp = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(Xin.shape[1], 1024), torch.nn.GELU(), torch.nn.Linear(1024, d))
                    s_.enc = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 8, 1024, dropout=0.1, batch_first=True, norm_first=True), 3, enable_nested_tensor=False); s_.out = torch.nn.Linear(d, NO + NE)
                    torch.nn.init.zeros_(s_.out.weight); torch.nn.init.zeros_(s_.out.bias)
                def forward(s_, x, pad): return s_.out(s_.enc(s_.inp(x), src_key_padding_mask=pad))
            net = SE().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.05); Yt = Ytr.float(); ctr = [ci for ci in tr if r0[ci][1] > r0[ci][0]]; call = [ci for ci in used if r0[ci][1] > r0[ci][0]]
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=ep_ * math.ceil(len(ctr) / bs)); bv, bp, be = 1e9, None, -1; wrow = torch.where(hitm, float(tw), 1.0).float(); onc = _on.clamp(max=nle); hitf = hitm.float(); Fn = torch.nn.functional
            def batch(cl):
                n_ = [r0[ci][1] - r0[ci][0] for ci in cl]; m_ = max(n_); ix = torch.zeros(len(cl), m_, dtype=torch.long, device=dev); pad = torch.ones(len(cl), m_, dtype=torch.bool, device=dev)
                for i_, ci in enumerate(cl): ix[i_, :n_[i_]] = torch.arange(r0[ci][0], r0[ci][1], device=dev); pad[i_, :n_[i_]] = False
                return ix, pad
            g_ = torch.Generator(); g_.manual_seed(0)
            with torch.enable_grad():
                for ep in range(ep_):
                    net.train(); pm = torch.randperm(len(ctr), generator=g_).tolist()
                    for k_ in range(0, len(pm), bs):
                        ix, pad = batch([ctr[i_] for i_ in pm[k_:k_ + bs]]); p = net(Xin[ix], pad)[~pad]; r_ = ix[~pad]; w = wrow[r_]; loss = (Fn.huber_loss(p[:, :NO], Yt[r_], reduction='none').mean(1) * w).sum() / w.sum(); sm = stl[r_]
                        if ev and bool(sm.any()): ws = w[sm]; loss = loss + 0.5 * ((Fn.binary_cross_entropy_with_logits(p[sm, NO], hitf[r_][sm], reduction='none') * ws).sum() + (Fn.cross_entropy(p[sm, NO + 1:], onc[r_][sm], reduction='none') * ws).sum()) / ws.sum()
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
                    net.eval(); pr = torch.zeros(NB, NO + NE, dtype=torch.float64, device=dev)
                    with torch.no_grad():
                        for k_ in range(0, len(call), 64):
                            ix, pad = batch(call[k_:k_ + 64]); pr[ix[~pad]] = net(Xin[ix], pad)[~pad].double()
                    v = ade_rows(pr, bva)
                    if v < bv: bv, bp, be = v, pr, ep
            tt_ = test_traj(bp); o[tag] = tt_['ade68_c']; o[tag + '_hit1'] = hit_rows(bp, bte); o[tag + '_hit05'] = hit_rows(bp, bte, 0.5); o[tag + '_moving'] = tt_['moving']; o[tag + '_triggered'] = tt_['triggered']; o[tag + '_val'] = bv; o[tag + '_epoch'] = be; waves(bp, tag, o); fr_(bp, tag)
            if ev:
                s_te = bte & stl; pb = bp[:, NO] > 0; pon = bp[:, NO + 1:].argmax(1); a_ = auc(bp[s_te][:, NO], hitm[s_te]); o[tag + '_ev_hit_auc'] = float('nan') if a_ is None else a_
                if bool(_tg.any()): o[tag + '_ev_onset_err_fr'] = float((pon[_tg] - _on[_tg]).abs().double().mean() * 4.0); o[tag + '_ev_pred_share'] = float(pb[_tg].double().mean())
                if bool((bte & (cls == 0)).any()): o[tag + '_ev_false_share'] = float(pb[bte & (cls == 0)].double().mean())
        def tokset(Xin, tag, tw=5.0, ep_=40, bs=32, d=512, dt=256):
            """the event head (setev) + the body's own view of the CONTEXT: its NC x (2 TW + 1)^2 tokens (TKb) -> linear -> + position embedding -> a 2-layer transformer
            with a class token -> zero-initialised projection added to the embedding of Xin (so the head starts as setev). Can the head get the motion and the coming
            contact from the tokens of the 5 context latents itself, instead of being handed the observed motion / a mask-pooled feature of one latent?"""
            torch.manual_seed(0); NO = 2 * NFV; NE = nle + 2; NT = NC * W2; itr = btr.nonzero()[:2000, 0].cpu(); mu = TKb[itr].float().mean((0, 1)).to(dev); sd_ = TKb[itr].float().std((0, 1)).clamp(min=1e-3).to(dev); okt = tok_ok.repeat(1, NC); assert okt.shape == (NB, NT)
            def tk(ix): return (TKb[ix.cpu()].to(dev).float() - mu) / sd_, okt[ix]                                     # (C, m, NT, TDM), (C, m, NT)
            class TS_(torch.nn.Module):
                def __init__(s_):
                    super().__init__(); s_.inp = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(Xin.shape[1], 1024), torch.nn.GELU(), torch.nn.Linear(1024, d))
                    s_.tin = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(TDM, dt)); s_.pos = torch.nn.Parameter(torch.zeros(NT + 1, dt)); torch.nn.init.normal_(s_.pos, std=0.02)
                    s_.tenc = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(dt, 4, 512, dropout=0.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s_.tout = torch.nn.Linear(dt, d); torch.nn.init.zeros_(s_.tout.weight); torch.nn.init.zeros_(s_.tout.bias)
                    s_.enc = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 8, 1024, dropout=0.1, batch_first=True, norm_first=True), 3, enable_nested_tensor=False); s_.out = torch.nn.Linear(d, NO + NE)
                    torch.nn.init.zeros_(s_.out.weight); torch.nn.init.zeros_(s_.out.bias)
                def forward(s_, x, pad, t, ok):
                    C, m = x.shape[:2]; z = s_.tin(t.reshape(C * m, NT, TDM)); z = torch.cat([torch.zeros(C * m, 1, dt, device=z.device, dtype=z.dtype), z], 1) + s_.pos[None]
                    km = torch.cat([torch.zeros(C * m, 1, dtype=torch.bool, device=z.device), ~ok.reshape(C * m, NT)], 1); return s_.out(s_.enc(s_.inp(x) + s_.tout(s_.tenc(z, src_key_padding_mask=km)[:, 0].reshape(C, m, dt)), src_key_padding_mask=pad))
            net = TS_().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.05); Yt = Ytr.float(); ctr = [ci for ci in tr if r0[ci][1] > r0[ci][0]]; call = [ci for ci in used if r0[ci][1] > r0[ci][0]]
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=ep_ * math.ceil(len(ctr) / bs)); bv, bp, be = 1e9, None, -1; wrow = torch.where(hitm, float(tw), 1.0).float(); onc = _on.clamp(max=nle); hitf = hitm.float(); Fn = torch.nn.functional
            def batch(cl):
                n_ = [r0[ci][1] - r0[ci][0] for ci in cl]; m_ = max(n_); ix = torch.zeros(len(cl), m_, dtype=torch.long, device=dev); pad = torch.ones(len(cl), m_, dtype=torch.bool, device=dev)
                for i_, ci in enumerate(cl): ix[i_, :n_[i_]] = torch.arange(r0[ci][0], r0[ci][1], device=dev); pad[i_, :n_[i_]] = False
                return ix, pad
            g_ = torch.Generator(); g_.manual_seed(0)
            with torch.enable_grad():
                for ep in range(ep_):
                    net.train(); pm = torch.randperm(len(ctr), generator=g_).tolist()
                    for k_ in range(0, len(pm), bs):
                        ix, pad = batch([ctr[i_] for i_ in pm[k_:k_ + bs]]); p = net(Xin[ix], pad, *tk(ix))[~pad]; r_ = ix[~pad]; w = wrow[r_]; loss = (Fn.huber_loss(p[:, :NO], Yt[r_], reduction='none').mean(1) * w).sum() / w.sum(); sm = stl[r_]
                        if bool(sm.any()): ws = w[sm]; loss = loss + 0.5 * ((Fn.binary_cross_entropy_with_logits(p[sm, NO], hitf[r_][sm], reduction='none') * ws).sum() + (Fn.cross_entropy(p[sm, NO + 1:], onc[r_][sm], reduction='none') * ws).sum()) / ws.sum()
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
                    net.eval(); pr = torch.zeros(NB, NO + NE, dtype=torch.float64, device=dev)
                    with torch.no_grad():
                        for k_ in range(0, len(call), 4):
                            ix, pad = batch(call[k_:k_ + 4]); pr[ix[~pad]] = net(Xin[ix], pad, *tk(ix))[~pad].double()
                    v = ade_rows(pr, bva)
                    if v < bv: bv, bp, be = v, pr, ep
            tt_ = test_traj(bp); o[tag] = tt_['ade68_c']; o[tag + '_hit1'] = hit_rows(bp, bte); o[tag + '_hit05'] = hit_rows(bp, bte, 0.5); o[tag + '_moving'] = tt_['moving']; o[tag + '_triggered'] = tt_['triggered']; o[tag + '_val'] = bv; o[tag + '_epoch'] = be; waves(bp, tag, o); fr_(bp, tag)
            s_te = bte & stl; pb = bp[:, NO] > 0; pon = bp[:, NO + 1:].argmax(1); a_ = auc(bp[s_te][:, NO], hitm[s_te]); o[tag + '_ev_hit_auc'] = float('nan') if a_ is None else a_
            if bool(_tg.any()): o[tag + '_ev_onset_err_fr'] = float((pon[_tg] - _on[_tg]).abs().double().mean() * 4.0); o[tag + '_ev_pred_share'] = float(pb[_tg].double().mean())
            if bool((bte & (cls == 0)).any()): o[tag + '_ev_false_share'] = float(pb[bte & (cls == 0)].double().mean())
        def evrep(bp, tag, NO, hit_s, pon, said):                               # the event numbers of a head: hit_s (NB,) score, pon (NB,) onset index (nle = never), said (NB,) bool
            s_te = bte & stl; a_ = auc(hit_s[s_te].double(), hitm[s_te]); o[tag + '_ev_hit_auc'] = float('nan') if a_ is None else a_
            if bool(_tg.any()): o[tag + '_ev_onset_err_fr'] = float((pon[_tg] - _on[_tg]).abs().double().mean() * 4.0); o[tag + '_ev_pred_share'] = float(said[_tg].double().mean()); o[tag + '_ev_onset_err_said_fr'] = float((pon[_tg & said] - _on[_tg & said]).abs().double().mean() * 4.0) if bool((_tg & said).any()) else float('nan')
            if bool((bte & (cls == 0)).any()): o[tag + '_ev_false_share'] = float(said[bte & (cls == 0)].double().mean())
        def trep(bp, bv, be, tag):
            tt_ = test_traj(bp); o[tag] = tt_['ade68_c']; o[tag + '_hit1'] = hit_rows(bp, bte); o[tag + '_hit05'] = hit_rows(bp, bte, 0.5); o[tag + '_moving'] = tt_['moving']; o[tag + '_triggered'] = tt_['triggered']; o[tag + '_val'] = bv; o[tag + '_epoch'] = be; waves(bp, tag, o); fr_(bp, tag)
        def setst(Xin, tag, tmode, tw=1.0, ep_=40, bs=32, d=256):
            """the event head with a TIME AXIS: per body one context token + one token per scored frame; 3 blocks of (attention along time within the body, attention between
            the bodies at the same time, MLP); every time token outputs the displacement at its frame and a 'has left its place' logit. The time coordinate (tmode):
            learned = a learned embedding per frame, sin = a sinusoid of the frame index, rope = nothing added, a rotary code in the temporal attention (relative to the
            context token at position 0). The one-shot head (setev) writes the whole trajectory from one token: there time exists only as the index of the output."""
            torch.manual_seed(0); NO = 2 * NFV; T1 = NFV + 1; tpos = torch.arange(T1, device=dev).float()
            class STN(torch.nn.Module):
                def __init__(s_):
                    super().__init__(); s_.inp = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(Xin.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, d)); s_.cemb = torch.nn.Parameter(torch.zeros(d)); torch.nn.init.normal_(s_.cemb, std=0.02)
                    s_.temb = torch.nn.Parameter(torch.zeros(NFV, d)) if tmode == 'learned' else None
                    if s_.temb is not None: torch.nn.init.normal_(s_.temb, std=0.02)
                    if tmode == 'sin': fr_q = 1.0 / (100.0 ** (torch.arange(0, d, 2).float() / d)); a_ = torch.arange(1, T1).float()[:, None] * fr_q[None]; s_.register_buffer('sinb', torch.stack([a_.sin(), a_.cos()], -1).flatten(1))
                    s_.blk = torch.nn.ModuleList([STBlk(d, 4) for _ in range(3)]); s_.nf = torch.nn.LayerNorm(d); s_.out = torch.nn.Linear(d, 3); torch.nn.init.zeros_(s_.out.weight); torch.nn.init.zeros_(s_.out.bias)
                def forward(s_, x, pad):
                    e = s_.inp(x); q = e[:, :, None].expand(-1, -1, NFV, -1)
                    if tmode == 'learned': q = q + s_.temb
                    if tmode == 'sin': q = q + s_.sinb
                    t = torch.cat([(e + s_.cemb)[:, :, None], q], 2)
                    for b_ in s_.blk: t = b_(t, pad, tpos if tmode == 'rope' else None)
                    return s_.out(s_.nf(t[:, :, 1:]))                           # (C, m, NFV, 3)
            net = STN().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.05); Yt = Ytr.float(); ctr = [ci for ci in tr if r0[ci][1] > r0[ci][0]]; call = [ci for ci in used if r0[ci][1] > r0[ci][0]]
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=ep_ * math.ceil(len(ctr) / bs)); bv, bp, be = 1e9, None, -1; wrow = torch.where(hitm, float(tw), 1.0).float(); Fn = torch.nn.functional; mvf = _mv.float(); vff = vfi.float()
            def batch(cl):
                n_ = [r0[ci][1] - r0[ci][0] for ci in cl]; m_ = max(n_); ix = torch.zeros(len(cl), m_, dtype=torch.long, device=dev); pad = torch.ones(len(cl), m_, dtype=torch.bool, device=dev)
                for i_, ci in enumerate(cl): ix[i_, :n_[i_]] = torch.arange(r0[ci][0], r0[ci][1], device=dev); pad[i_, :n_[i_]] = False
                return ix, pad
            g_ = torch.Generator(); g_.manual_seed(0)
            with torch.enable_grad():
                for ep in range(ep_):
                    net.train(); pm = torch.randperm(len(ctr), generator=g_).tolist()
                    for k_ in range(0, len(pm), bs):
                        ix, pad = batch([ctr[i_] for i_ in pm[k_:k_ + bs]]); p = net(Xin[ix], pad)[~pad]; r_ = ix[~pad]; w = wrow[r_]; loss = (Fn.huber_loss(p[..., :2].reshape(len(r_), NO), Yt[r_], reduction='none').mean(1) * w).sum() / w.sum(); sm = stl[r_]
                        if bool(sm.any()): vm = vff[r_][sm]; ws = w[sm]; loss = loss + 0.5 * (((Fn.binary_cross_entropy_with_logits(p[sm][..., 2], mvf[r_][sm], reduction='none') * vm).sum(1) / vm.sum(1).clamp(min=1)) * ws).sum() / ws.sum()
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
                    net.eval(); pr = torch.zeros(NB, NO + NFV, dtype=torch.float64, device=dev)
                    with torch.no_grad():
                        for k_ in range(0, len(call), 4):
                            ix, pad = batch(call[k_:k_ + 4]); q_ = net(Xin[ix], pad)[~pad].double(); pr[ix[~pad]] = torch.cat([q_[..., :2].reshape(len(q_), NO), q_[..., 2]], 1)
                    v = ade_rows(pr, bva)
                    if v < bv: bv, bp, be = v, pr, ep
            trep(bp, bv, be, tag); lg = bp[:, NO:].masked_fill(~vfi, -1e9); sd_ = lg > 0; said = sd_.any(1); evrep(bp, tag, NO, lg.amax(1), torch.where(said, sd_.double().argmax(1), torch.full((NB,), nle, device=dev)), said)
        def tfut(tag, tmode, tw=1.0, ep_=40, dt=256):
            """what H3 says per FUTURE latent (TFb: 27 tokens per body, layer LF, sigma of this pass) + the body's position, per body (no attention between bodies, no observed motion):
            mean = the 27 tokens averaged (what every earlier probe did: no time), bag = a transformer over the 27 tokens WITHOUT a time coordinate, learned = + a learned
            position embedding, rope = a rotary code with the latent's frame offset. Outputs as setev (trajectory + hit logit + onset class). Does a time coordinate let the head read WHEN?"""
            assert bool(torch.isfinite(TFb).all()), 'non-finite future-latent features'; torch.manual_seed(0); NO = 2 * NFV; NE = nle + 2; itr = btr.nonzero()[:, 0]; sub = itr[:3000].cpu(); mu = TFb[sub].float().mean((0, 1)).to(dev); sd_ = TFb[sub].float().std((0, 1)).clamp(min=1e-3).to(dev); ax = aux[:, 8:].float()
            fpos = torch.tensor([0.0] + [1.0 + f / 4.0 for f in H3.FUT], device=dev); assert len(fpos) == NFU + 1
            def tk(ix): return (TFb[ix.cpu()].to(dev).float() - mu) / sd_
            class TF(torch.nn.Module):
                def __init__(s_):
                    super().__init__(); s_.tin = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(512, dt)); s_.cin = torch.nn.Linear(2, dt); s_.pe = torch.nn.Parameter(torch.zeros(NFU + 1, dt)) if tmode == 'learned' else None
                    if s_.pe is not None: torch.nn.init.normal_(s_.pe, std=0.02)
                    s_.blk = torch.nn.ModuleList([SeqBlk(dt, 4) for _ in range(2)]); s_.out = torch.nn.Sequential(torch.nn.LayerNorm(dt), torch.nn.Linear(dt, 512), torch.nn.GELU(), torch.nn.Linear(512, NO + NE)); torch.nn.init.zeros_(s_.out[-1].weight); torch.nn.init.zeros_(s_.out[-1].bias)
                def forward(s_, t, a_):
                    z = s_.tin(t); z = z.mean(1, keepdim=True) if tmode == 'mean' else z; q = torch.cat([s_.cin(a_)[:, None], z], 1)
                    if tmode == 'learned': q = q + s_.pe
                    for b_ in s_.blk: q = b_(q, fpos if tmode == 'rope' else None)
                    return s_.out(q[:, 0])
            net = TF().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.05); Yt = Ytr.float(); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=ep_ * math.ceil(len(itr) / 256)); bv, bp, be = 1e9, None, -1
            wrow = torch.where(hitm, float(tw), 1.0).float(); onc = _on.clamp(max=nle); hitf = hitm.float(); Fn = torch.nn.functional
            with torch.enable_grad():
                for ep in range(ep_):
                    net.train(); pm = itr[torch.randperm(len(itr), device=dev)]
                    for k_ in range(0, len(pm), 256):
                        r_ = pm[k_:k_ + 256]; p = net(tk(r_), ax[r_]); w = wrow[r_]; loss = (Fn.huber_loss(p[:, :NO], Yt[r_], reduction='none').mean(1) * w).sum() / w.sum(); sm = stl[r_]
                        if bool(sm.any()): ws = w[sm]; loss = loss + 0.5 * ((Fn.binary_cross_entropy_with_logits(p[sm, NO], hitf[r_][sm], reduction='none') * ws).sum() + (Fn.cross_entropy(p[sm, NO + 1:], onc[r_][sm], reduction='none') * ws).sum()) / ws.sum()
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
                    net.eval()
                    with torch.no_grad(): pr = torch.cat([net(tk(torch.arange(k_, min(k_ + 2048, NB), device=dev)), ax[k_:k_ + 2048]) for k_ in range(0, NB, 2048)]).double()
                    v = ade_rows(pr, bva)
                    if v < bv: bv, bp, be = v, pr, ep
            trep(bp, bv, be, tag); evrep(bp, tag, NO, bp[:, NO], bp[:, NO + 1:].argmax(1), bp[:, NO] > 0)
        if FOUR:     # the four heads of the paired-video comparison, nothing else (same inputs, seeds and training as in the full --lean / --extra run)
            X36 = stdz(Fb[LI[XL[len(XL) // 2]], :, 0].to(dev).float(), btr); WV and waves(torch.zeros_like(Ytr), 'zero', o); mlp(aux.float(), 'mlp_hist_only'); mlp(X36, 'mlp_l%d' % XL[len(XL) // 2]); setnet(aux.float(), 'set_hist_only'); setnet(aux.float(), 'set2_l%d+hist' % XL[len(XL) // 2], Xf=X36); return o
        if TFUT:     # the time-resolved H3 read-out: a reference without H3 (positions only), then the 27 future-latent tokens with / without a time coordinate
            waves(torch.zeros_like(Ytr), 'zero', o); fr_(torch.zeros_like(Ytr), 'zero'); setev(aux[:, 8:].float(), 'setev_pos_w1', tw=1.0); tfut('tf_mean', 'mean'); tfut('tf_bag', 'bag'); tfut('tf_learned', 'learned'); tfut('tf_rope', 'rope'); return o
        if KONLY and ST:   # the event head with a time axis, three time coordinates; reference = the one-shot event head
            waves(torch.zeros_like(Ytr), 'zero', o); fr_(torch.zeros_like(Ytr), 'zero'); setev(aux.float(), 'setev_w1', tw=1.0); setst(aux.float(), 'st_learned_w1', 'learned'); setst(aux.float(), 'st_sin_w1', 'sin'); setst(aux.float(), 'st_rope_w1', 'rope'); setst(aux.float(), 'st_rope_w5', 'rope', tw=5.0); return o
        if TOK:      # experiment 1b: references without tokens (motion given / positions only), then the same event head with the context tokens
            waves(torch.zeros_like(Ytr), 'zero', o); fr_(torch.zeros_like(Ytr), 'zero'); setev(aux.float(), 'setev_w5', tw=5.0); setev(aux[:, 8:].float(), 'setev_pos_w5', tw=5.0); tokset(aux[:, 8:].float(), 'tok_pos_w5'); tokset(aux.float(), 'tok_hist_w5'); return o
        if SEL:
            X36 = stdz(Fb[LI[XL[len(XL) // 2]], :, 0].to(dev).float(), btr); setnet(aux.float(), 'set_hist_only')
            for cw_ in (0.1, 1.0):
                setk(aux.float(), 'setk4_hist_c%g' % cw_, 4, cw=cw_); setk(aux.float(), 'setk4_sel36_c%g' % cw_, 4, Xf=X36, cw=cw_); setk(aux.float(), 'setk4_selM_c%g' % cw_, 4, Xf=XM.float(), cw=cw_)
            return o
        if KONLY and os.environ.get('PROBE_EV', '') == '1':      # the event head (experiment 2): weights only / event targets with weights 1, 5, 20 / without the observed motion
            waves(torch.zeros_like(Ytr), 'zero', o); fr_(torch.zeros_like(Ytr), 'zero'); setnet(aux.float(), 'set_hist_only'); setev(aux.float(), 'set_w5', tw=5.0, ev=False); setev(aux.float(), 'setev_w1', tw=1.0); setev(aux.float(), 'setev_w5', tw=5.0); setev(aux.float(), 'setev_w20', tw=20.0); setev(aux[:, 8:].float(), 'setev_pos_w5', tw=5.0); return o
        if KONLY:
            fr_(torch.zeros_like(Ytr), 'zero'); setnet(aux.float(), 'set_hist_only'); setk(aux.float(), 'setk4_hist', 4); setk(aux.float(), 'setk8_hist', 8); setnet(aux[:, 8:].float(), 'set_pos_only'); setk(aux[:, 8:].float(), 'setk4_pos', 4); setk(aux[:, 8:].float(), 'setk8_pos', 8); return o
        if lean: setnet(torch.cat([XM, aux.float()], 1), 'set_multi+hist'); setnet(aux.float(), 'set_hist_only'); setnet(torch.cat([stdz(Fb[LI[XL[len(XL) // 2]], :, 0].to(dev).float(), btr), aux.float()], 1), 'set_l%d+hist' % XL[len(XL) // 2]); setnet(aux.float(), 'set2_multi+hist', Xf=XM.float()); setnet(aux.float(), 'set2_l%d+hist' % XL[len(XL) // 2], Xf=stdz(Fb[LI[XL[len(XL) // 2]], :, 0].to(dev).float(), btr)); setnet(aux.float(), 'set2w_multi+hist', Xf=XM.float(), bn=256)
        if lean: setnet(aux[:, 8:].float(), 'set_pos_only'); setnet(aux[:, 8:].float(), 'set2w_multi_pos', Xf=XM.float(), bn=256); setnet(aux[:, 8:].float(), 'set2_multi_pos', Xf=XM.float())      # NO observed motion given (aux = 8 motion + 2 position columns): what the head has on a real video, where nothing hands it the motion
        return o
    for j, sg in enumerate(sigs):
        t0 = time.time(); sa = rig.audio_sigma(sg); Fb.zero_(); Fc.zero_()
        assert lean or not KONLY, 'PROBE_KONLY needs --lean or --extra'
        for k, ci in enumerate([] if KONLY else used + rev_c):
            isrev = k >= len(used); x0 = rev[ci].to(dev) if isrev else lat(ci); gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j) + int(isrev)); eps, na_ = rig.draw(gen); xin = rig.noised(x0, eps, sg)
            cur['v'] = rpos[ci] if isrev else pos[ci]; cur['r'] = None if isrev else r0[ci]; cur['A'] = None if isrev or r0[ci][0] == r0[ci][1] else AW.setdefault(ci, body_weights(g, ci, [r[1] for r in rows[r0[ci][0]:r0[ci][1]]], dev) if ci not in AW else None)
            h = xin.view(NL, P, 96).float()
            if not lean: Vc[cur['v']] = pool_clip(h).cpu()
            if cur['A'] is not None: Vb[cur['r'][0]:cur['r'][1]] = pool_body(h, cur['A']).cpu()
            rig.forward(xin, sa * na_, sg, sa)
            if k % 200 == 0: log('sigma %.2f: forward %d / %d (%.2f s each)' % (sg, k + 1, NV, (time.time() - t0) / (k + 1)))
        tf = time.time()
        if lean:
            rec = dict(extra=extra_probes()); log('EXTRA %s sigma %.2f (layers %s, training clips %d): %s' % (a.name, sg, XL, len(tr), json.dumps({k: round(v, 3) for k, v in rec['extra'].items() if not k.endswith('_epoch')})))
            res['sigma']['%.3f' % sg] = rec; res['sec'] = res.get('sec', 0) + round(time.time() - t0); dump(res, out); continue
        rec = dict(vae=dict(body=body_probes(Vb), clip=clip_probes(Vc)), layers=[])
        for l in range(L):
            rec['layers'].append(dict(body=body_probes(Fb[l]), clip=clip_probes(Fc[l])))
            if l % 10 == 0: e = rec['layers'][-1]; log('sigma %.2f layer %d: traj ade68_c ctx %.3f fut %.3f | move auc ctx %s | reversal auc ctx %s fut %s' % (sg, l, e['body']['ctx']['traj']['ade68_c'], e['body']['fut']['traj']['ade68_c'], e['body']['ctx']['move_auc'], e['clip']['ctx']['rev_auc']['auc'], e['clip']['fut']['rev_auc']['auc']))
        if XL: rec['extra'] = extra_probes(); log('EXTRA %s sigma %.2f (layers %s): %s' % (a.name, sg, XL, json.dumps({k: round(v, 3) for k, v in rec['extra'].items() if not k.endswith('_epoch')})))
        res['sigma']['%.3f' % sg] = rec; res['sec'] = res.get('sec', 0) + round(time.time() - t0); dump(res, out)
        bl = min(range(L), key=lambda l: rec['layers'][l]['body']['ctx']['traj']['ade68_c']); bf = min(range(L), key=lambda l: rec['layers'][l]['body']['fut']['traj']['ade68_c'])
        log('PROBE %s sigma %.2f: forwards %.0f s, probes %.0f s | trajectory (zero %.3f, vae ctx %.3f): best ctx layer %d %.3f, best fut layer %d %.3f' % (a.name, sg, tf - t0, time.time() - tf, zero['dyn']['ade68_c'],
            rec['vae']['body']['ctx']['traj']['ade68_c'], bl, rec['layers'][bl]['body']['ctx']['traj']['ade68_c'], bf, rec['layers'][bf]['body']['fut']['traj']['ade68_c']))
    log('PROBE_DONE', a.name, out)


# ------------------------------------------------------------------------------------------------------------------ generated videos
@torch.no_grad()
def run_gen(a, dev):
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); arms = a.arms.split(','); R = {x: json.load(open('%s/%s/result.json' % (a.s1, x))) for x in arms}; clips = R[arms[0]]['clips']
    assert all(R[x]['clips'] == clips for x in arms), 'the arms were not sampled on the same clips'; clips = clips[:a.limit] if a.limit else clips; NA, NK = len(arms), len(clips)
    PC = {x: {p['ci']: p for p in R[x]['per_clip']} for x in arms}; mm = {x: np.load('%s/%s/samples.npy' % (a.s1, x), mmap_mode='r') for x in arms}; assert all(m.shape[1:] == (NL, P, 96) for m in mm.values())
    NV = NK * NA; vk = torch.arange(NV, device=dev) // NA; nan = float('nan'); LB = None
    if a.labels:                                                             # the object error of eval_gt.py (true masks, no optical flow) instead of sample.py's flow-based obj_ade
        LB = {}
        for f in a.labels.split(','):
            for x, rs in json.load(open(f))['per_clip'].items(): LB.setdefault(x, {}).update({r['ci']: r.get('loc') for r in rs})
        assert all(x in LB and all(ci in LB[x] for ci in clips) for x in arms), 'labels missing for ' + str([x for x in arms if x not in LB])
    lab = (lambda x, ci: LB[x][ci]) if LB is not None else (lambda x, ci: PC[x][ci].get('obj_ade'))
    ade = torch.tensor([[lab(x, ci) if lab(x, ci) is not None else nan for x in arms] for ci in clips], dtype=torch.float64, device=dev)
    psn = torch.tensor([[PC[x][ci]['psnr'] for x in arms] for ci in clips], dtype=torch.float64, device=dev); okc = torch.isfinite(ade).all(1); ruler = torch.tensor([PC[arms[0]][ci]['scene'] in RULER for ci in clips], device=dev)
    cen = lambda m: m - m.mean(1, keepdim=True); yA, yP = cen(ade), cen(-psn); bta = float((yA[okc] * yP[okc]).sum() / yP[okc].square().sum()); yR = yA - bta * yP                # error with PSNR regressed out (within clip)
    rig = H3.Rig(a.model, dev, act_ckpt=False); tap = Tap(rig); L, HD = tap.L, rig.HD; sigs = [float(s) for s in a.sigmas.split(',')]; fold = torch.arange(NK, device=dev) % 5
    log('gen: %d arms x %d clips = %d videos (clips with an object error in every arm: %d, ruler scenes %d); error spread within a clip (std) %.2f tokens; corr(error, -PSNR) within clip %.3f; sigmas %s' % (
        NA, NK, NV, int(okc.sum()), int((okc & ruler).sum()), float(yA[okc].std()), float((yA[okc] * yP[okc]).sum() / (yA[okc].square().sum() * yP[okc].square().sum()).sqrt()), sigs))
    res = dict(name=a.name, mode='gen', label='eval_gt loc' if LB is not None else 'flow obj_ade', args=vars(a), arms=arms, layers=L, hidden=HD, lams=LAMS, n=dict(videos=NV, clips=NK, clips_ok=int(okc.sum())), beta_psnr=bta, sigma={})
    Fc = torch.zeros(L, NV, 4, HD); Vc = torch.zeros(NV, 4, 96); cur = {}
    def cb(l, h): Fc[l, cur['v']] = pool_clip(h).cpu()
    tap.cb = cb
    def pairs(pred, y, sel, thr):                                             # within-clip pairs that differ by > thr: share ordered correctly
        ok = tot = 0
        for k in sel.nonzero()[:, 0].tolist():
            d = y[k][:, None] - y[k][None]; dp = pred[k][:, None] - pred[k][None]; m = d > thr; ok += int((dp[m] > 0).sum()); tot += int(m.sum())
        return (ok / tot if tot else None), tot
    def probe(F4):
        o = {}
        for fs, X_ in (('fut', F4[:, 1:].reshape(NV, -1)), ('ctx', F4[:, 0])):
            X = X_.to(dev).double(); e = {}
            for tn, y, thr in (('err', yA, 0.5), ('psnr', yP, 0.5), ('err_res', yR, 0.5)):
                pred = torch.zeros(NK, NA, dtype=torch.float64, device=dev); lam = []
                for f in range(5):
                    te_, va_ = fold == f, fold == (f + 1) % 5; tr_ = ~te_ & ~va_ & okc; mtr = tr_[vk]; Xs = stdz(X, mtr); pr = kridge(Xs, y.reshape(-1), mtr)
                    vs = [pairs(p.reshape(NK, NA), y, va_ & okc, thr)[0] or 0.0 for p in pr]; k_ = int(np.argmax(vs)); lam.append(LAMS[k_]); pred[te_] = pr[k_].reshape(NK, NA)[te_]
                acc, npair = pairs(pred, y, okc, thr); e[tn] = dict(pair=acc, pairs=npair, lam=lam)
                if tn == 'err':
                    e[tn]['pair_ruler'], e[tn]['pairs_ruler'] = pairs(pred, y, okc & ruler, thr); pick = pred.argmin(1); sel = ade[torch.arange(NK, device=dev), pick]
                    e[tn]['pick'] = float(sel[okc].mean()); e[tn]['pick_ruler'] = float(sel[okc & ruler].mean()) if bool((okc & ruler).any()) else None
            o[fs] = e
        return o
    res['ref'] = dict(mean=float(ade[okc].mean()), oracle=float(ade[okc].min(1)[0].mean()), mean_ruler=float(ade[okc & ruler].mean()) if bool((okc & ruler).any()) else None, oracle_ruler=float(ade[okc & ruler].min(1)[0].mean()) if bool((okc & ruler).any()) else None,
                      best_arm=float(ade[okc].mean(0).min()), psnr_pair=pairs(yP, yA, okc, 0.5)[0])                                      # psnr_pair: ordering the versions by -PSNR (needs the truth; an oracle of visual closeness)
    for j, sg in enumerate(sigs):
        t0 = time.time(); sa = rig.audio_sigma(sg)
        for k, ci in enumerate(clips):
            for ai, x in enumerate(arms):
                x0 = torch.from_numpy(np.ascontiguousarray(mm[x][k])).to(dev).view(NL * P, 96).float(); assert bool(torch.isfinite(x0).all()); gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j))
                eps, na_ = rig.draw(gen); xin = rig.noised(x0, eps, sg); cur['v'] = k * NA + ai; Vc[cur['v']] = pool_clip(xin.view(NL, P, 96).float()).cpu(); rig.forward(xin, sa * na_, sg, sa)
            if k % 10 == 0: log('sigma %.2f: clip %d / %d (%.2f s per forward)' % (sg, k + 1, NK, (time.time() - t0) / ((k + 1) * NA)))
        rec = dict(vae=probe(Vc), layers=[probe(Fc[l]) for l in range(L)]); res['sigma']['%.3f' % sg] = rec; dump(res, out); bl = max(range(L), key=lambda l: rec['layers'][l]['fut']['err']['pair'] or 0)
        log('PROBE %s sigma %.2f (%.0f s): pick the physically better version, pairwise accuracy: vae %s | best layer %d %s (PSNR target %s, error with PSNR removed %s) | best-of-%d by the probe %.3f (mean %.3f, oracle %.3f)' % (
            a.name, sg, time.time() - t0, rec['vae']['fut']['err']['pair'], bl, rec['layers'][bl]['fut']['err']['pair'], rec['layers'][bl]['fut']['psnr']['pair'], rec['layers'][bl]['fut']['err_res']['pair'], NA, rec['layers'][bl]['fut']['err']['pick'], res['ref']['mean'], res['ref']['oracle']))
    log('PROBE_DONE', a.name, out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['sim', 'gen']); ap.add_argument('--name', required=True); ap.add_argument('--sigmas', default='1.0,0.95,0.85,0.7,0.4,0.1')
    ap.add_argument('--cache', default=H3.SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-probe'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--cap', type=int, default=24, help='sim: bodies per training / validation clip'); ap.add_argument('--nrev', type=int, default=250, help='sim: training clips that also get a reversed version')
    ap.add_argument('--lean', action='store_true', help='sim: only the read-out heads of --xlayers (as with --extra), on the clips of --cache'); ap.add_argument('--extra', default='', help='sim: another cache dir; all its own-camera clips are added to the training rows, and only the read-out heads of --xlayers are run'); ap.add_argument('--xlayers', default='', help='sim: also the read-out-head probes (hist inputs, several layers, MLP) on these layers, e.g. 24,36,42'); ap.add_argument('--arms', default='', help='gen: arms of --s1'); ap.add_argument('--labels', default='', help='gen: eval_gt.py result files (comma list): their loc is the label instead of the flow-based obj_ade'); ap.add_argument('--s1', default=DW + '/runs/lpd-s1'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); torch.manual_seed(0); np.random.seed(0); torch.backends.cuda.matmul.allow_tf32 = False; dev = torch.device('cuda')
    if os.path.exists('%s/%s/result.json' % (a.out, a.name)) and set(json.load(open('%s/%s/result.json' % (a.out, a.name)))['sigma']) == {'%.3f' % float(s) for s in a.sigmas.split(',')}: log('done already'); return
    (run_sim if a.mode == 'sim' else run_gen)(a, dev)


if __name__ == '__main__': main()
