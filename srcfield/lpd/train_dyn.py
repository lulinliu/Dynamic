#!/usr/bin/env python3
"""train_dyn.py -- LPD experiment E0: train Extract + Evolve on frozen context features, score future body tracks. One GPU, no video model.

  --source   h3ctx | h3fut1 (with --layers, e.g. 19,29,39) | vae | rgb | vjepa | oracle
             oracle = no image at all: every body's own GT displacement over the context (frames 0/4/8/12 -> 16) splatted on the grid.
             It knows the kinematics exactly and nothing about the scene: the 'state extraction solved, scene unknown' reference.
  --variant  v1 direct planner | v2 recurrent latent | v3 structured (model.py)
  --split    id            test = the 73 held-out clips (lists/heldout_sub_nv.txt), val = md5 bucket 1, train = the rest
             loso:<scene>  the scene is removed from train and val; test_ood = all its clips; test_id = held-out clips of the other scenes
             speed         per scene the fastest quarter of clips (largest body speed at the last context frame) is removed from train / val
Targets: body COM tracks of gt.npz (exact). Trained on frames 1..68 after the context (horizon grows 12 -> 68 over the first 30 % of the steps),
scored up to 88 (frames 69..88 were never trained: horizon extrapolation). Checkpoint = best val ADE of moving bodies; test scored once with it.
Body classes (by the GT over frames 1..68): static (never > 0.25 token away), moving (already moving at frame 16: > 0.015 token / frame),
triggered (at rest at frame 16, moves later: needs an event, cannot be extrapolated).
Metrics per class, in tokens (1 token = 32 px of 672 x 384): ade68 / ade88x (mean error over frames 4..68 / 72..88), fde20 / fde68 / fde88,
cos20 (direction of the displacement at frame 20), spd68 (median |pred| / |gt| at 68), and for static bodies mean |pred| at 68.
The same numbers for two parameter-free references on the same bodies: 'cv' (constant velocity from frames 12 -> 16) and 'zero'.
Weighting (--norm clip, the default since 2026-12-02): every loss term is a mean per clip, then a mean over the clips of the batch, so a clip
with 185 bodies (rolling_ramp_objects: ~60 % of all moving bodies) counts as much as a clip with 3. --norm body = the first E0 runs (one mean
over all bodies of the batch). Metrics: the pooled-over-bodies numbers above are kept, and every ade also comes as <key>_c (mean per clip, then
over clips) and <key>_s (mean per clip, then per scene, then over scenes). With --norm clip the checkpoint is chosen by the val ade68_c."""
import os, sys, json, time, math, copy, hashlib, argparse, threading
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
REF, TTR, TEV, NFR, GH, GW = 16, 68, 88, 107, 12, 21


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
def bucket(stem): return int(hashlib.md5(stem.encode()).hexdigest()[:8], 16) % 10


def load_gt(root, dev, name='gt.npz'):
    """name 'gt_allcam.npz' (gt_tracks.py --allcam): one row per (clip, camera); stems repeat per camera and g['rank'] is 0 for the clip's own camera"""
    z = np.load(root + '/' + name); ZP, ZOK = z['P'], z['ok']; stems = [str(s) for s in z['stems']]; scene = [str(s) for s in z['scene']]; off = z['off']; n = len(stems)
    Q = int(np.diff(off).max()); NT = NFR - 1 - REF                                                    # 90 future frames
    q = np.zeros((n, Q, 2), np.float32); d = np.zeros((n, Q, NT, 2), np.float32); val = np.zeros((n, Q, NT), bool); qm = np.zeros((n, Q), bool)
    hist = np.zeros((n, Q, 4, 2), np.float32); dp = root + '/' + name[:-4] + '_depth.npz'; ZD = None; dep = np.zeros((n, Q, NT + 1), np.float32)
    if os.path.exists(dp): zd = np.load(dp); assert (zd['off'] == off).all(), 'depth file does not match ' + name; ZD = zd['depth']
    for i in range(n):
        P = ZP[off[i]:off[i + 1]]; ok = ZOK[off[i]:off[i + 1]]; nb = len(P); p0 = P[:, REF]
        inf = ok[:, REF] & (p0[:, 0] >= 0) & (p0[:, 0] <= GW) & (p0[:, 1] >= 0) & (p0[:, 1] <= GH) & ok[:, :REF + 1].all(1)
        q[i, :nb] = p0; qm[i, :nb] = inf; d[i, :nb] = P[:, REF + 1:] - p0[:, None]
        fut = P[:, REF + 1:]; near = (fut[..., 0] > -2) & (fut[..., 0] < GW + 2) & (fut[..., 1] > -2) & (fut[..., 1] < GH + 2)
        v = ok[:, REF + 1:] & near; val[i, :nb] = np.logical_and.accumulate(v, 1) & inf[:, None]        # valid until the body first leaves
        hist[i, :nb] = np.stack([P[:, REF - 4 * j] - p0 for j in (1, 2, 3, 4)], 1)
        if ZD is not None: dep[i, :nb] = ZD[off[i]:off[i + 1], REF:] * np.concatenate([inf[:, None], val[i, :nb]], 1)   # frame 16, then the future; 0 = not known
    d[~val] = 0; hist[~qm] = 0
    t = lambda a: torch.from_numpy(a).to(dev)
    g = dict(q=t(q), d=t(d), val=t(val), qm=t(qm), hist=t(hist), tok=t(z['tok'].astype(np.int64)))
    if 'rank' in z.files: g['rank'] = t(z['rank'].astype(np.int64))
    g['dep'] = t(dep)                                                                                      # (n, Q, 91) metres; all 0 without a depth file
    dmax = (g['d'][:, :, :TTR].norm(dim=-1) * g['val'][:, :, :TTR]).amax(-1); v0 = g['hist'][:, :, 0].norm(dim=-1) / 4
    g['cls'] = torch.where(dmax > 0.25, torch.where(v0 > 0.015, 1, 2), 0)                              # 0 static, 1 moving, 2 triggered
    g['v0'] = v0; names = sorted(set(scene)); g['grp'] = t(np.array([names.index(s) for s in scene], np.int64))
    return g, stems, scene, np.asarray(z['heldout'], bool)


def held_d(g, ci):
    """(Q, 90, 2): the body displacements of clip ci with the LAST VALID value held after a body left the frame (g['d'] is zeroed there, which
    would snap a dense displacement field built from it back to 'not moved'). val is a prefix mask (valid until the body first leaves)."""
    d, v = g['d'][ci], g['val'][ci]; nv = v.sum(-1); last = d[torch.arange(len(d), device=d.device), (nv - 1).clamp(min=0)] * (nv > 0)[:, None]
    return torch.where(v[..., None], d, last[:, None])


def splits(kind, stems, scene, held, g, extra_cams=0):
    """with gt_allcam.npz: val / test are the clip's own camera only (the same rows as with gt.npz); train = the own camera + the first
    extra_cams other cameras of the TRAINING clips (a clip's split is decided by its stem, so no view of a val / test clip is trained on)"""
    rk = g['rank'].cpu().numpy() if 'rank' in g else np.zeros(len(stems), np.int64); own = rk == 0; assert own.all() or kind == 'id', 'other cameras: id split only'
    n = len(stems); bk = np.array([bucket(s) for s in stems]); sc = np.array(scene); test = held.copy(); valm = (bk == 1) & ~test; ood = np.zeros(n, bool)
    if kind.startswith('loso:'):
        ood = sc == kind[5:]; assert ood.any(), 'no clips of scene ' + kind[5:]
    elif kind == 'speed':
        sp = (g['v0'] * g['qm']).amax(1).cpu().numpy()
        for s in set(scene): ood |= (sc == s) & (sp >= np.quantile(sp[sc == s], 0.75))
    else: assert kind == 'id', kind
    tr = ~test & ~valm & ~ood & (rk <= extra_cams)
    return dict(train=np.nonzero(tr)[0], val=np.nonzero(valm & ~ood & own)[0], test_id=np.nonzero(test & ~ood & own)[0], test_ood=np.nonzero(ood & own)[0])


def load_feats(a, g, dev):
    """-> list of tensors on the GPU (indexed by clip), stream dims, context length, LayerNorm on the input?, rgb?"""
    ld = lambda name: torch.from_numpy(np.load('%s/feat_%s.npy' % (a.cache, name), mmap_mode='r')[:]).to(dev)
    if a.source in ('h3ctx', 'h3fut1'):
        xs = [ld('%s_l%02d%s' % (a.source, int(l), a.tag)) for l in a.layers.split(',')]; return xs, [x.shape[-1] for x in xs], xs[0].shape[1], True, False
    if a.source == 'vjepa': x = ld('vjepa'); return [x], [x.shape[-1]], x.shape[1], True, False
    if a.source == 'vae': x = ld('vae'); return [x], [x.shape[-1]], x.shape[1], False, False
    if a.source == 'rgb': x = ld('rgb'); return [x], [a.dim], x.shape[1], False, True
    assert a.source == 'oracle', a.source
    n, Q = g['q'].shape[:2]; x = torch.zeros(n, GH * GW, 9, device=dev); val = torch.cat([g['hist'].flatten(2) / 2.0, torch.ones(n, Q, 1, device=dev)], -1) * g['qm'][..., None]
    fx = (g['q'][..., 0] - 0.5).clamp(0, GW - 1 - 1e-4); fy = (g['q'][..., 1] - 0.5).clamp(0, GH - 1 - 1e-4); x0, y0 = fx.floor().long(), fy.floor().long()
    for dx in (0, 1):
        for dy in (0, 1):
            w = (1 - (fx - x0 - dx).abs()).clamp(0, 1) * (1 - (fy - y0 - dy).abs()).clamp(0, 1)
            idx = (y0 + dy).clamp(max=GH - 1) * GW + (x0 + dx).clamp(max=GW - 1)
            x.scatter_add_(1, idx[..., None].expand(-1, -1, 9), val * w[..., None])
    return [x[:, None]], [9], 1, False, False


class Feat:
    """a cached feature stream with per-channel standardisation (mean / std over up to 96 TRAINING clips, all frames and tokens); nothing is clipped.
    Needed for H3 hidden states: a few channels are orders of magnitude larger than the rest (block 39: rms 1380, max 2.9e6), and would otherwise swamp the input LayerNorm."""
    def __init__(self, x, train_idx, dev=None):
        """x may live in host memory (too large for the GPU): then dev = the device the batches are moved to"""
        self.x = x; self.shape = x.shape; ids = torch.as_tensor(train_idx[:: max(1, len(train_idx) // 96)][:96], device=x.device); dev = dev or x.device
        v = x[ids].to(dev).float().flatten(0, 2); self.mu = v.mean(0); sd = v.std(0); self.sd = sd.clamp(min=1e-2 * float(sd.median()) + 1e-8)
        self.sat = int((sd < 1e-2 * float(sd.median())).sum()); self.buf = None; self.lock = threading.Lock()
    def __len__(self): return len(self.x)
    def __getitem__(self, j):
        if self.x.device == self.mu.device: return (self.x[j.to(self.x.device) if torch.is_tensor(j) else j].float() - self.mu) / self.sd
        with self.lock:                                   # host memory -> a pinned buffer -> GPU (a blocking copy, so the buffer is free again on return)
            jc = (j.to('cpu') if torch.is_tensor(j) else torch.as_tensor(j)).reshape(-1); k = len(jc)
            if self.buf is None or len(self.buf) < k: self.buf = torch.empty((max(k, 32),) + tuple(self.x.shape[1:]), dtype=self.x.dtype).pin_memory()
            torch.index_select(self.x, 0, jc, out=self.buf[:k]); xj = self.buf[:k].to(self.mu.device)
        return (xj.float() - self.mu) / self.sd


def huber(e, beta=0.5):
    n = e.norm(dim=-1); return torch.where(n < beta, 0.5 * n * n / beta, n - 0.5 * beta)


def mmean(x, m): return (x * m).sum() / m.sum().clamp(min=1)


def cmean(x, m):
    """mean of x over the entries of mask m PER CLIP (first axis), then over the clips that have any entry"""
    s = (x * m).flatten(1).sum(1); c = m.flatten(1).sum(1); k = c > 0
    return (s[k] / c[k]).mean() if bool(k.any()) else (x * m).sum() * 0.0


def cagg(x, m, grp):
    """-> (mean over clips of the per-clip mean, mean over scenes of the per-scene mean of per-clip means, number of clips); grp (n,) scene ids"""
    s = (x * m).flatten(1).sum(1); c = m.flatten(1).sum(1); k = c > 0
    if not bool(k.any()): return float('nan'), float('nan'), 0
    v = s[k] / c[k]; gk = grp[k]
    return float(v.mean()), float(torch.stack([v[gk == u].mean() for u in gk.unique()]).mean()), int(k.sum())


def loss_fn(D, u0, fr, g, idx, T, w, norm='clip'):
    """D (B, F, N, 2) at frames fr (1-based); body loss via readout + dense token loss + velocity loss (+ initial velocity for v3)"""
    mmean = cmean if norm == 'clip' else globals()['mmean']
    keep = [j for j, f in enumerate(fr) if f <= T]; fi = torch.tensor([fr[j] - 1 for j in keep], device=D.device); D = D[:, keep]
    q, tgt, val, cls, qm = g['q'][idx], g['d'][idx][:, :, fi], g['val'][idx][:, :, fi], g['cls'][idx], g['qm'][idx]
    pred = M.readout(D, q); e = huber(pred - tgt); mv = (val & (cls > 0)[..., None]).float(); st = (val & (cls == 0)[..., None]).float()
    L = dict(mov=mmean(e, mv), sta=mmean(e, st))
    if len(keep) > 1:
        dtf = (fi[1:] - fi[:-1]).float()[None, None, :, None]; ev = huber(((pred[:, :, 1:] - pred[:, :, :-1]) - (tgt[:, :, 1:] - tgt[:, :, :-1])) / dtf * 4.0)
        L['vel'] = mmean(ev, mv[:, :, 1:] * mv[:, :, :-1])
    tok = g['tok'][idx]; B, Fk, N, _ = D.shape                                                           # dense: (B, N) -1 static / body / -2 unknown
    L['dsta'] = mmean(huber(D), (tok == -1)[:, None].float().expand(-1, Fk, -1))
    tb = tok.clamp(min=0); tt = torch.gather(tgt, 1, tb[:, :, None, None].expand(-1, -1, Fk, 2)); tv = torch.gather(val, 1, tb[:, :, None].expand(-1, -1, Fk)) & (tok >= 0)[..., None]
    L['dbody'] = mmean(huber(D.transpose(1, 2) - tt), tv.float())
    if u0 is not None:
        v0 = -g['hist'][idx][:, :, 0] / 4.0; pu = M.readout(u0[:, None], q)[:, :, 0]; L['u0'] = mmean(huber((pu - v0) * 10.0, 0.5), (qm & (cls < 2)).float())
    tot = sum(w.get(k, 0.0) * v for k, v in L.items())
    return tot, {k: float(v) for k, v in L.items()}


EVF = list(range(4, TEV + 1, 4))


def score(pred, g, idx):
    """pred (n, Q, len(EVF), 2) at frames EVF for clips idx -> metric dict per body class"""
    fi = torch.tensor([f - 1 for f in EVF], device=pred.device); tgt, val, cls = g['d'][idx][:, :, fi], g['val'][idx][:, :, fi], g['cls'][idx]
    err = (pred - tgt).norm(dim=-1); a = torch.tensor(EVF, device=pred.device); out = {}
    at = lambda f: EVF.index(f)
    for name, c in (('moving', cls == 1), ('triggered', cls == 2), ('dyn', cls > 0), ('static', cls == 0)):
        m = (val & c[..., None]).float(); r = dict(n=int(m[:, :, 0].sum()))
        r['ade68'] = float(mmean(err, m * (a <= TTR))); r['ade88x'] = float(mmean(err, m * (a > TTR)))
        r['ade68_c'], r['ade68_s'], r['nclip'] = cagg(err, m * (a <= TTR), g['grp'][idx]); r['ade88x_c'], r['ade88x_s'], _ = cagg(err, m * (a > TTR), g['grp'][idx])
        for f in (20, 68, 88): r['fde%d' % f] = float(mmean(err[:, :, at(f)], m[:, :, at(f)]))
        if name == 'static': r['mag68'] = float(mmean(pred[:, :, at(68)].norm(dim=-1), m[:, :, at(68)]))
        else:
            for f in (20, 68):
                p_, t_ = pred[:, :, at(f)], tgt[:, :, at(f)]; s = (m[:, :, at(f)] > 0) & (t_.norm(dim=-1) > 0.25)
                if s.any():
                    r['cos%d' % f] = float(F.cosine_similarity(p_[s], t_[s], dim=-1).mean()); r['spd%d' % f] = float((p_[s].norm(dim=-1) / t_[s].norm(dim=-1)).median())
                    r['moved%d' % f] = float((p_[s].norm(dim=-1) > 0.25).float().mean())
        out[name] = r
    return out


@torch.no_grad()
def evaluate(net, xs, g, idx, bs=16):
    if len(idx) == 0: return None
    net.eval(); fr = net.dyn.frames(TEV); keep = [fr.index(f) for f in EVF]; idx_t = torch.as_tensor(idx, device=g['q'].device); preds = []
    for i in range(0, len(idx_t), bs):
        j = idx_t[i:i + bs]; D, _ = net([x[j] for x in xs], TEV); preds.append(M.readout(D[:, keep], g['q'][j]))
    pred = torch.cat(preds); res = dict(model=score(pred, g, idx_t))
    fa = torch.tensor(EVF, device=pred.device).float()[None, None, :, None]; v0 = -g['hist'][idx_t][:, :, 0] / 4.0
    res['cv'] = score(v0[:, :, None] * fa, g, idx_t); res['zero'] = score(torch.zeros_like(pred), g, idx_t); res['clips'] = len(idx)
    net.train(); return res


@torch.no_grad()
def mix_stats(net, xs, g, idx, bs=16):
    """per-token layer weights of the extractor (mix = 'token') on the clips idx: mean per layer over all tokens, per context frame, on the tokens of
    a body that moves later / of a body that stays / of no body (last context frame), and the spread over tokens (0 = the choice is not adaptive)"""
    net.eval(); idx_t = torch.as_tensor(idx, device=g['q'].device); ws = []
    for i in range(0, len(idx_t), bs): net.ext([x[idx_t[i:i + bs]] for x in xs], M.grid_xy(g['q'].device)); ws.append(net.ext.last_w)
    w = torch.cat(ws); tok = g['tok'][idx_t]; own = tok >= 0                                              # w (n, Tc, N, L)
    dyn = (g['d'][idx_t].norm(dim=-1).amax(-1) > 0.25) & g['qm'][idx_t]; tdyn = torch.gather(dyn, 1, tok.clamp(min=0)) & own   # token of a body that moves > 0.25 token later
    r3 = lambda t: [round(float(v), 4) for v in t]; wl = w[:, -1]; net.train()
    return dict(mean=r3(w.mean((0, 1, 2))), per_frame=[r3(w[:, t].mean((0, 1))) for t in range(w.shape[1])], moving_body=r3(wl[tdyn].mean(0)), static_body=r3(wl[own & ~tdyn].mean(0)),
                background=r3(wl[~own].mean(0)), std_over_tokens=r3(w.flatten(0, 2).std(0)), n_tokens=dict(moving=int(tdyn.sum()), static=int((own & ~tdyn).sum()), background=int((~own).sum())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--source', required=True); ap.add_argument('--variant', required=True)
    ap.add_argument('--layers', default='19,29,39'); ap.add_argument('--tag', default=''); ap.add_argument('--split', default='id')
    ap.add_argument('--mix', default='global', choices=['global', 'token'], help='layer mix of the extractor: one weight per layer, or chosen per token (model.Extractor)')
    ap.add_argument('--cache', default=DW + '/data/nvsynth/mt3sub/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-e0')
    ap.add_argument('--steps', type=int, default=4000); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.05); ap.add_argument('--dim', type=int, default=256); ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--val-every', type=int, default=200); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--train-frac', type=float, default=1.0, help='learning curve: train on a fixed random subset of the training clips (val / test unchanged)')
    ap.add_argument('--w', default='mov=1,sta=0.3,vel=1,dsta=0.1,dbody=0.5,u0=1'); ap.add_argument('--norm', default='clip', choices=['clip', 'body'])
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    g, stems, scene, held = load_gt(a.cache, dev); xs, dims, tc, ln, rgb = load_feats(a, g, dev); n = len(stems)
    assert all(len(x) == n for x in xs), ('feature / gt clip count mismatch', [len(x) for x in xs], n)
    sp = splits(a.split, stems, scene, held, g)
    if a.limit: sp = {k: v[:a.limit] for k, v in sp.items()}
    if a.train_frac < 1.0:
        k = max(8, int(round(len(sp['train']) * a.train_frac))); sp['train'] = np.sort(np.random.RandomState(20261203).permutation(sp['train'])[:k]); log('TRAIN SUBSET: %d clips (--train-frac %g)' % (k, a.train_frac))
    if ln:
        xs = [Feat(x, sp['train']) for x in xs]; log('standardised streams; near-constant channels per stream:', [x.sat for x in xs])
    log('run', a.name, 'source', a.source, 'variant', a.variant, 'split', a.split, {k: len(v) for k, v in sp.items()}, 'dims', dims, 'tc', tc)
    net = M.LPD(dims, tc, a.variant, a.dim, 8, ln, rgb, a.step, mix=a.mix).to(dev); npar = sum(p.numel() for p in net.parameters())
    log('params %.2f M (extractor %.2f M, dynamics %.2f M)' % (npar / 1e6, sum(p.numel() for p in net.ext.parameters()) / 1e6, sum(p.numel() for p in net.dyn.parameters()) / 1e6))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd); warm = min(200, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    w = {k: float(v) for k, v in (kv.split('=') for kv in a.w.split(','))}; tr = torch.as_tensor(sp['train'], device=dev)
    SEL = 'ade68_c' if a.norm == 'clip' else 'ade68'
    gen = torch.Generator(device=dev).manual_seed(a.seed); best = (1e9, -1, None); lf = open(out + '/log.jsonl', 'a'); t0 = time.time(); acc = {}
    for s in range(a.steps):
        T = int(min(TTR, 12 + (TTR - 12) * s / max(1, 0.3 * a.steps))); T = max(4, T // 4 * 4)
        idx = tr[torch.randint(len(tr), (a.bs,), device=dev, generator=gen)]
        D, u0 = net([x[idx] for x in xs], T); loss, parts = loss_fn(D, u0, net.dyn.frames(T), g, idx, T, w, a.norm)
        if not torch.isfinite(loss): log('non-finite loss at step', s, parts); break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        if (s + 1) % a.val_every == 0 or s + 1 == a.steps:
            r = evaluate(net, xs, g, sp['val']); va = r['model']['dyn'][SEL] if r else 0.0; ne = max(1, (s + 1) % a.val_every or a.val_every)
            rec = dict(step=s + 1, T=T, sec=round(time.time() - t0), train={k: round(v / ne, 4) for k, v in acc.items()}, val_ade68=round(va, 4),
                       val_cv=round(r['cv']['dyn'][SEL], 4) if r else None, alpha=[round(float(x), 3) for x in net.ext.alpha.softmax(0)])
            lf.write(json.dumps(rec) + '\n'); lf.flush(); log(json.dumps(rec)); acc = {}
            if T == TTR and va < best[0]: best = (va, s + 1, copy.deepcopy(net.state_dict()))
    if best[2] is not None: net.load_state_dict(best[2])
    res = dict(name=a.name, args=vars(a), params=npar, best_step=best[1], best_val_ade68=best[0], sizes={k: len(v) for k, v in sp.items()},
               alpha=[float(x) for x in net.ext.alpha.softmax(0)], sec=round(time.time() - t0))
    for k in ('val', 'test_id', 'test_ood'): res[k] = evaluate(net, xs, g, sp[k])
    if a.mix == 'token': res['mix_w'] = mix_stats(net, xs, g, sp['test_id']); log('layer weights chosen per token (test_id):', json.dumps(res['mix_w']))
    for k in ('test_id', 'test_ood'):                                                                   # per scene (model and cv, dynamic bodies)
        sc = np.array(scene)[sp[k]]; res[k + '_scene'] = {}
        for s_ in sorted(set(sc)):
            r = evaluate(net, xs, g, sp[k][sc == s_]); res[k + '_scene'][s_] = {m: r[m]['dyn'] for m in ('model', 'cv')}
    torch.save(dict(state=net.state_dict(), args=vars(a), dims=dims, tc=tc), out + '/ckpt.pt')
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    t = res['test_id']
    if t: log('RESULT %s test_id dyn %s %.3f (cv %.3f, zero %.3f) pooled ade68 %.3f fde68 %.3f ade88x %.3f' % (a.name, SEL, t['model']['dyn'][SEL], t['cv']['dyn'][SEL],
              t['zero']['dyn'][SEL], t['model']['dyn']['ade68'], t['model']['dyn']['fde68'], t['model']['dyn']['ade88x']))
    log('RUN_DONE', a.name)


if __name__ == '__main__':
    main()
