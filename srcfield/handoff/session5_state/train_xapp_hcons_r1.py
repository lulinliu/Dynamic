#!/usr/bin/env python3
"""train_xapp_hcons_r1.py -- session 5, r1 of train_xapp_hcons.py (committed 16e521b, unchanged) after the user's review: XAPP_HCONS_PREREG_ADD1.md
(L_C status / degenerate-denominator guard, lambda undefined -> exit 6, one lambda table for all arms (--calibrate-only writes it, the arms load it),
both data sources re-encoded vs the cache in the smoke, TF32 flags recorded; outputs under xhc-r1-*). Original docstring:
the cross-appearance h-consistency trial (XAPP_HCONS_PREREG.md, written before this file; design by session 2,
session2_A/DESIGN_xapp_hcons.md, as modified by the user). Three arms from ONE selected G1 checkpoint, 600 steps, same stream / samples / compute:
  A  two views, augmentation only: L_A = 1/2 (L_G1(view 1) + L_G1(view 2)), same labels
  B  L_A + lam_B * L_B: read-out consistency (displacement slots and velocity: Huber; leave logit: symmetric Bernoulli KL), same body / same k
  C  L_A + lam_C * L_C: ||h1 - h2||^2 / D_eff^2 per body (h: last round, 28 rows flattened), D_eff = max(sg median pairwise h1 distance in the clip,
     0.05 * mean ||h1||); clips with < 2 bodies give no L_C
View 1 = the cached context latents; view 2 = frames 0-16 of the clip's own 30 fps set, one random photometric transform of the TRAINING family
(hue +-40 deg, saturation x[0.8, 1.2], brightness x(1 +- 0.08), contrast x[0.9, 1.1]), re-encoded with X1b's path (encode_ctx + patchify). Same
clip, bodies, q / hist, mirror noise, perm and rounds for both views. Stream: cgen (seed 0, G1's draws) and tgen (seed 1, 4 uniforms per step) --
arm independent. lam_B / lam_C: 0.25 x L_A / L_cons on 16 TRAINING clips at the start weights (locked, logged). Only the state pathway trains.
  --cpu-selftest is in selftest_xapp_hcons_cpu.py; --smoke: S1-S6 of the pre-registration with 20 steps for each of A, B, C in one process.
No test clip, no validation-based selection (the evaluation script runs after step 600). Output runs/lpd-s5/xhc-<arm>/{result.json, log.jsonl, sp_final.pt}."""
import os, sys, json, time, math, argparse, hashlib, copy
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, HERE)
import pst_core as PC, pst_data as PD, train_g1 as TG
from pst_core import NC, NL, P, NK, EVF, EVI
log = TG.log; W = TG.W; NFR = 17
ROOTS = (DW + '/data/nvsynth/mt3sub30', DW + '/data/nvsynth/nvx30')


# ---------------------------------------------------------------- photometric transforms (uint8 (T, H, W, 3) -> same; no spatial change)
def rgb2hsv(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]; mx = x.max(-1); mn = x.min(-1); d = mx - mn; v = mx; s = np.where(mx > 0, d / np.maximum(mx, 1e-12), 0.0)
    h = np.zeros_like(mx); nz = d > 0; dd = np.maximum(d, 1e-12)
    rc = (mx - r) / dd; gc = (mx - g) / dd; bc = (mx - b) / dd
    h = np.where(nz & (mx == r), bc - gc, h); h = np.where(nz & (mx == g) & (mx != r), 2.0 + rc - bc, h); h = np.where(nz & (mx == b) & (mx != r) & (mx != g), 4.0 + gc - rc, h)
    return (h / 6.0) % 1.0, s, v


def hsv2rgb(h, s, v):
    i = np.floor(h * 6.0); f = h * 6.0 - i; p = v * (1 - s); q = v * (1 - s * f); t = v * (1 - s * (1 - f)); i = i.astype(np.int64) % 6
    r = np.choose(i, [v, q, p, p, t, v]); g = np.choose(i, [t, v, v, q, p, p]); b = np.choose(i, [p, p, t, v, v, q]); return np.stack([r, g, b], -1)


def photometric(fr, theta=0.0, sat=1.0, bright=0.0, contrast=1.0, gains=(1.0, 1.0, 1.0)):
    x = fr.astype(np.float32) / 255.0
    if tuple(gains) != (1.0, 1.0, 1.0): x = np.clip(x * np.asarray(gains, np.float32), 0, 1)
    if theta != 0.0 or sat != 1.0:
        h, s, v = rgb2hsv(x); x = hsv2rgb((h + theta / 360.0) % 1.0, np.clip(s * sat, 0, 1), v).astype(np.float32)
    if bright != 0.0: x = x * (1.0 + bright)
    if contrast != 1.0:
        mu = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]).mean(axis=(1, 2), keepdims=True)[..., None]; x = (x - mu) * contrast + mu
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def train_params(u):
    """4 uniforms in [0, 1) -> the training family's parameters"""
    return dict(theta=float(-40.0 + 80.0 * u[0]), sat=float(0.8 + 0.4 * u[1]), bright=float(-0.08 + 0.16 * u[2]), contrast=float(0.9 + 0.2 * u[3]))


TRAIN_RANGE = dict(theta=(-40.0, 40.0), sat=(0.8, 1.2), bright=(-0.08, 0.08), contrast=(0.9, 1.1), gains=(1.0, 1.0, 1.0))
EVAL_FAMILY = dict(E1=dict(theta=120.0), E2='grey', E3=dict(gains=(1.10, 1.0, 0.85), sat=0.6))


def e3(fr): return photometric(fr, gains=(1.10, 1.0, 0.85), sat=0.6)


# ---------------------------------------------------------------- consistency losses
def loss_B(dec1, dec2):
    dp1, v1, l1 = dec1[0][:, 1:], dec1[1][:, 1:], dec1[2][:, 1:]; dp2, v2, l2 = dec2[0][:, 1:], dec2[1][:, 1:], dec2[2][:, 1:]
    skl = ((torch.sigmoid(l1) - torch.sigmoid(l2)) * (l1 - l2)).mean()                        # KL(p||q) + KL(q||p) for Bernoulli = (p - q)(logit p - logit q)
    return F.huber_loss(dp1, dp2) + F.huber_loss(v1, v2) + skl


def loss_C(h1, h2, rel=0.05, tiny=1e-8):
    """-> (value or None, status): 'ok' | 'single' (< 2 bodies) | 'degenerate' (D_eff <= tiny, e.g. view-1 h all zero). The denominator is view 1's
    (not symmetric as a whole; only the numerator is). Non-finite h raises."""
    B = h1.shape[0]
    if not (bool(torch.isfinite(h1).all()) and bool(torch.isfinite(h2).all())): raise FloatingPointError('non-finite h in L_C')
    if B < 2: return None, 'single'
    a = h1.reshape(B, -1); b = h2.reshape(B, -1)
    with torch.no_grad():
        D = torch.pdist(a.float()).median(); D_eff = torch.maximum(D, rel * a.float().norm(dim=-1).mean())
    if not bool(torch.isfinite(D_eff)) or float(D_eff) <= tiny: return None, 'degenerate'
    return ((a - b).float().square().sum(-1) / D_eff.square()).mean(), 'ok'


class LamError(Exception): pass


def lam_from(mean_LA, mean_LB, mean_LC):
    """lam_B = 0.25 L_A / L_B, lam_C = 0.25 L_A / L_C; any undefined / non-positive / non-finite input or result -> LamError (exit 6 upstream)"""
    for nm, v in (('L_A', mean_LA), ('L_B', mean_LB), ('L_C', mean_LC)):
        if v is None or not math.isfinite(v) or v <= 0: raise LamError('%s mean is %r' % (nm, v))
    lB, lC = 0.25 * mean_LA / mean_LB, 0.25 * mean_LA / mean_LC
    if not (math.isfinite(lB) and math.isfinite(lC) and lB > 0 and lC > 0): raise LamError('lambda not finite / positive: %r %r' % (lB, lC))
    return lB, lC


# ---------------------------------------------------------------- the trial
class HCons:
    def __init__(self, a):
        import cache_lat as CL
        self.a = a; bk = torch.load(a.init, map_location='cpu', weights_only=False); ga = argparse.Namespace(**bk['args']); ga.limit = a.limit; ga.smoke = False; ga.steps = a.steps
        torch.manual_seed(ga.seed); self.G = TG.G1(ga); self.G.sp.load_state_dict(bk['sp']); self.init_sp = copy.deepcopy(bk['sp']); self.init_step = bk.get('step'); self.ga = ga
        self.smp = CL.load_sampler(a.model, self.G.dev); self.checked = set(); self.lam = None
        log('HCONS start: G1 %s (step %s); train %d clips; VAE loaded' % (a.init, self.init_step, len(self.G.D['train'])))

    def reset(self, arm):
        G, ga = self.G, self.ga; G.sp.load_state_dict(self.init_sp); self.arm = arm; gl, go = G.sp.groups()
        self.opt = torch.optim.AdamW(([dict(params=gl, lr=ga.lr_lora, weight_decay=0.0)] if gl else []) + [dict(params=go, lr=ga.lr, weight_decay=0.01)])
        warm = min(100, max(1, self.a.steps // 10)); f = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, self.a.steps))))
        self.sch = torch.optim.lr_scheduler.LambdaLR(self.opt, f); self.cgen = torch.Generator().manual_seed(ga.seed); self.tgen = torch.Generator().manual_seed(ga.seed + 1); self.perm = []; self.step = 0; self.stream = []; self.lc_status = {}

    def read_ctx(self, ci):
        import av
        root = ROOTS[0] if int(ci) < self.G.D['n_main'] else ROOTS[1]; st = self.G.D['stems'][ci]; c = av.open('%s/clips/%s.mp4' % (root, st)); s = c.streams.video[0]
        if st not in self.checked: assert s.average_rate == 30, ('not 30 fps', st, s.average_rate); self.checked.add(st)
        fr = []
        for f_ in c.decode(video=0):
            fr.append(f_.to_ndarray(format='rgb24'))
            if len(fr) == NFR: break
        c.close(); x = np.stack(fr); assert x.shape[0] == NFR, x.shape; return x

    @torch.no_grad()
    def enc(self, fr):
        lat = self.smp.encode_ctx(fr); r = self.smp.patchify(lat); return r.reshape(-1, r.shape[-1]).float().to(self.G.dev)

    def views(self, ci, bodies, perm, n, ctx2, grad=True):
        """both views through G1's own path -> per view (L_G1, decoded, h), and the shared inputs"""
        G = self.G; out = []
        for v in (0, 1):
            lf = None if v == 0 else (lambda cc: torch.cat([ctx2, G.D['lat'](cc)[NC * P:]], 0))
            m = G.mem(ci) if v == 0 else G.mem(ci, lat=lf); tg, q, kin, base = G.inputs(ci, bodies, m)
            with torch.set_grad_enabled(grad):
                hn, o, ph = G.rollout(m, base, kin, q, perm, n + 1, grad_last=grad)[-1]; dec = PC.decode(o, ph, q); L, parts = PC.clip_loss(dec[0], dec[1], dec[2], dec[3], tg, W)
            out.append(dict(L=L, dec=dec, h=hn, q=q, kin=kin, tgD=tg['D']))
        assert torch.equal(out[0]['q'], out[1]['q']) and torch.equal(out[0]['kin'], out[1]['kin']) and torch.equal(out[0]['tgD'], out[1]['tgD']), 'the two views must share geometry and labels'
        return out

    def losses(self, out):
        LA = 0.5 * (out[0]['L'] + out[1]['L']); LB = loss_B(out[0]['dec'], out[1]['dec']); LC, st = loss_C(out[0]['h'], out[1]['h']); self.lc_status[st] = self.lc_status.get(st, 0) + 1; return LA, LB, LC

    def calibrate(self):
        G = self.G; tr = G.D['train']; cal = [tr[i] for i in torch.randperm(len(tr), generator=torch.Generator().manual_seed(7))[:16].tolist()]; cg = torch.Generator().manual_seed(11); A_, B_, C_, gn = [], [], [], []
        sp_params = [p for gg in self.opt.param_groups for p in gg['params']]
        for c in cal:
            u = torch.rand(4, generator=cg).tolist(); fr = self.read_ctx(c); ctx2 = self.enc(photometric(fr, **train_params(u)))
            bodies = PC.select_bodies(G.g['qm'][c], G.g['v0'][c], self.ga.cap, torch.Generator().manual_seed(int(c))); B = len(bodies)
            out = self.views(c, bodies, torch.arange(B, device=G.dev), self.ga.nref - 1, ctx2); LA, LB, LC = self.losses(out)
            row = []
            for L in (LA, LB, LC):
                if L is None: row.append(None); continue
                gr = torch.autograd.grad(L, sp_params, retain_graph=True, allow_unused=True); row.append(float(torch.sqrt(sum((x.float() ** 2).sum() for x in gr if x is not None))))
            gn.append(row); A_.append(float(LA)); B_.append(float(LB)); C_.append(None if LC is None else float(LC))
        cv = [x for x in C_ if x is not None]; mA, mB, mC = float(np.mean(A_)), float(np.mean(B_)), (float(np.mean(cv)) if cv else None)
        lB, lC = lam_from(mA, mB, mC)                                                          # raises LamError (-> exit 6) when undefined
        lam = dict(B=lB, C=lC, mean_LA=mA, mean_LB=mB, mean_LC=mC, clips=[int(x) for x in cal], grad_norms=gn, clips_without_LC=sum(x is None for x in C_), init=self.a.init, init_step=self.init_step)
        log('HCONS lambda (training clips, start weights): lam_B %.5g lam_C %.5g | mean L_A %.4f L_B %.4f L_C %.4f | clips without L_C %d' % (lB, lC, mA, mB, mC, lam['clips_without_LC'])); return lam

    def load_lam(self, path):
        t = json.load(open(path)); assert t['init'] == self.a.init and t['init_step'] == self.init_step, ('the lambda table was calibrated on another start', t['init'], t['init_step'], self.a.init, self.init_step)
        lam_from(t['mean_LA'], t['mean_LB'], t['mean_LC']); self.lam = t; log('HCONS lambda table %s: lam_B %.5g lam_C %.5g' % (path, t['B'], t['C']))

    def next_clip(self):
        if not self.perm: self.perm = [self.G.D['train'][i] for i in torch.randperm(len(self.G.D['train']), generator=self.cgen).tolist()]
        return self.perm.pop()

    def train_step(self):
        G, ga = self.G, self.ga; ci = self.next_clip(); bodies = PC.select_bodies(G.g['qm'][ci], G.g['v0'][ci], ga.cap, self.cgen); B = len(bodies)
        perm = torch.randperm(G.sp.eid.shape[0], generator=self.cgen)[:B].to(G.dev); n = int(torch.randint(ga.nref, (1,), generator=self.cgen))
        u = torch.rand(4, generator=self.tgen).tolist(); prm = train_params(u); t0 = time.time(); fr = self.read_ctx(ci); ctx2 = self.enc(photometric(fr, **prm)); t_enc = time.time() - t0
        out = self.views(ci, bodies, perm, n, ctx2); LA, LB, LC = self.losses(out)
        L = LA + (self.lam['B'] * LB if self.arm == 'B' else 0.0) + (self.lam['C'] * LC if (self.arm == 'C' and LC is not None) else 0.0)
        assert torch.isfinite(L), ('non-finite', ci)
        self.opt.zero_grad(set_to_none=True); L.backward(); gn = float(torch.nn.utils.clip_grad_norm_([p for gg in self.opt.param_groups for p in gg['params']], 1.0)); self.opt.step(); self.sch.step(); self.step += 1
        rec = dict(step=self.step, clip=int(ci), B=B, perm=hashlib.sha256(str(perm.tolist()).encode()).hexdigest()[:12], n=n, prm={k: round(v, 6) for k, v in prm.items()}); self.stream.append(rec)
        return dict(L=float(L), LA=float(LA), LB=float(LB), LC=None if LC is None else float(LC), gn=gn, t_enc=t_enc, stream=rec)

    def save(self, out):
        torch.save(dict(sp=self.G.sp.state_dict(), arm=self.arm, step=self.step, lam=self.lam, init=self.a.init, init_step=self.init_step, args=vars(self.a)), out + '/sp_final.pt.tmp'); os.replace(out + '/sp_final.pt.tmp', out + '/sp_final.pt')


def smoke(H, a):
    G = H.G; res = {}; dev = G.dev
    H.reset('A'); lam = H.calibrate(); tab = a.out_dir + '/lam_table.json'; json.dump(lam, open(tab, 'w'), indent=1, default=str); H.load_lam(tab)
    # ADD1 item 4: both sources re-encoded as they are == the cached first 5 rows (tolerance 0.05, cache_lat's)
    n_main = G.D['n_main']; src = {'main': next(int(c) for c in G.D['train'] if int(c) < n_main), 'extra': next((int(c) for c in G.D['train'] if int(c) >= n_main), None)}; s0 = {}
    for nm, cc in src.items():
        if cc is None: s0[nm] = 'no clip of this source in the sample'; continue
        s0[nm] = dict(clip=cc, max_abs=float((H.enc(H.read_ctx(cc)) - G.D['lat'](cc)[:NC * P]).abs().max()))
    res['S0_reencode_vs_cache'] = s0; log('CHECK S0 identity re-encode vs cache per source:', s0)
    assert all(isinstance(v, dict) and v['max_abs'] <= 0.05 for v in s0.values()), s0
    c = int(G.D['train'][0]); bodies = G.g['qm'][c].nonzero()[:, 0].cpu(); B = len(bodies); fr = H.read_ctx(c)
    # S2 leakage: (a) view 2 only from frames 0-16; (b) future labels shuffled -> both views' states identical; (c) shared geometry asserted inside views()
    import cache_lat as CL
    root = ROOTS[0] if c < G.D['n_main'] else ROOTS[1]; full = []
    import av
    cc = av.open('%s/clips/%s.mp4' % (root, G.D['stems'][c]))
    for f_ in cc.decode(video=0): full.append(f_.to_ndarray(format='rgb24'))
    cc.close(); full = np.stack(full); prm = train_params([0.3, 0.6, 0.2, 0.8]); z1 = H.enc(photometric(full[:NFR], **prm)); fz = full.copy(); fz[NFR:] = 0; z2 = H.enc(photometric(fz[:NFR], **prm))
    res['S2a_view2_frames_0_16_only'] = dict(reader_equals_full_prefix=bool(np.array_equal(fr, full[:NFR])), latent_diff_future_changed=float((z1 - z2).abs().max()))
    def st_(): return [x['h'].detach().clone() for x in H.views(c, bodies, torch.arange(B, device=dev), H.ga.nref - 1, z1, grad=False)]
    h0 = st_(); g = G.g; save = {k: g[k][c].clone() for k in ('d', 'val', 'dep', 'cls')}; Qn = g['d'].shape[1]; pb = torch.roll(torch.arange(Qn, device=dev), 1)
    try:
        g['d'][c] = -save['d'][pb]; g['val'][c] = torch.ones_like(save['val']); g['dep'][c][:, 1:] = 0; g['cls'][c] = torch.roll(save['cls'], 1); h1 = st_()
    finally:
        for k, v in save.items(): g[k][c] = v
    res['S2b_future_labels_shuffled'] = [float((x - y).abs().max()) for x, y in zip(h0, h1)]
    log('CHECK S2 leakage:', res['S2a_view2_frames_0_16_only'], res['S2b_future_labels_shuffled'])
    assert res['S2a_view2_frames_0_16_only']['reader_equals_full_prefix'] and res['S2a_view2_frames_0_16_only']['latent_diff_future_changed'] == 0 and all(v == 0 for v in res['S2b_future_labels_shuffled'])
    # S3 gradients per loss term and parameter group
    sp = G.sp; grp = dict(lora=list(sp.lora.parameters()), head256=[p for m_ in (sp.proj, sp.rln, sp.mlp) for p in m_.parameters()], readout12=list(sp.hn.parameters()) + list(sp.head.parameters()))
    ids = set(id(p) for v in grp.values() for p in v); grp['trunk_other'] = [p for p in sp.parameters() if id(p) not in ids and p.requires_grad]
    out = H.views(c, bodies, torch.arange(B, device=dev), H.ga.nref - 1, z1); LA, LB, LC = H.losses(out); allp = [p for v in grp.values() for p in v]; s3 = {}
    for nm, L in (('L_A', LA), ('L_B', LB), ('L_C', LC)):
        if L is None: s3[nm] = None; continue
        gr = torch.autograd.grad(L, allp, retain_graph=True, allow_unused=True); k = 0; s3[nm] = {}
        for gname, ps in grp.items():
            s3[nm][gname] = float(torch.sqrt(sum(((gr[k + j].float() ** 2).sum() if gr[k + j] is not None else torch.zeros((), device=dev)) for j in range(len(ps))))); k += len(ps)
    res['S3_grad_norms'] = s3; log('CHECK S3 gradient norms per loss / group:', json.dumps(s3))
    assert all(s3['L_A'][gn] > 0 for gn in grp) and s3['L_B']['readout12'] > 0 and s3['L_B']['lora'] > 0, s3
    if s3['L_C'] is not None: assert s3['L_C']['lora'] > 0 and s3['L_C']['head256'] > 0 and s3['L_C']['readout12'] == 0, s3['L_C']
    # S1 / S4 / S5 / S6: 20 steps for each arm; streams and lambdas must be identical across arms
    streams = {}; cost = {}; torch.cuda.reset_peak_memory_stats()
    for arm in ('A', 'B', 'C'):
        H.reset(arm); H.load_lam(tab); l2 = H.calibrate(); assert abs(l2['B'] - lam['B']) <= 1e-6 * abs(lam['B']) and abs(l2['C'] - lam['C']) <= 1e-6 * abs(lam['C']), ('re-calibrated lambda differs from the table', l2['B'], l2['C'], lam['B'], lam['C'])
        t0 = time.time(); rs = [H.train_step() for _ in range(a.steps)]; cost[arm] = dict(s_per_step=round((time.time() - t0) / a.steps, 2), enc_s=round(float(np.mean([r['t_enc'] for r in rs])), 2), L_first=rs[0]['L'], L_last=rs[-1]['L'])
        streams[arm] = H.stream; log('SMOKE arm %s: %s' % (arm, cost[arm]))
        for r in rs[:3]: log('STREAM arm %s step %d clip %d B %d perm %s n %d prm %s' % (arm, r['stream']['step'], r['stream']['clip'], r['stream']['B'], r['stream']['perm'], r['stream']['n'], r['stream']['prm']))
    res['LC_status_last_arm'] = dict(H.lc_status); res['S4_same_stream'] = streams['A'] == streams['B'] == streams['C']; res['S1_peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1); res['S5_cost'] = cost; res['S6_lambda'] = {k: v for k, v in lam.items() if k != 'grad_norms'}
    log('CHECK S4 same stream across arms: %s | S1 peak %.1f GB | S5 %s' % (res['S4_same_stream'], res['S1_peak_gb'], cost)); assert res['S4_same_stream']
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', choices=['A', 'B', 'C']); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--calibrate-only', action='store_true'); ap.add_argument('--lam-table', default='')
    ap.add_argument('--init', default=DW + '/runs/lpd-s5/g1-main/ckpt_best.pt'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=DW + '/runs/lpd-s5'); ap.add_argument('--log-every', type=int, default=25)
    a = ap.parse_args(); assert a.smoke or a.arm or a.calibrate_only, '--arm, --smoke or --calibrate-only'; assert a.smoke or a.calibrate_only or a.lam_table, 'a formal arm needs --lam-table'; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; t0 = time.time()
    name = 'xhc-r1-smoke' if a.smoke else ('xhc-r1-lam' if a.calibrate_only else 'xhc-r1-%s' % a.arm); out = '%s/%s' % (a.out, name); os.makedirs(out, exist_ok=True); a.out_dir = out
    tf32 = dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32), cudnn=bool(torch.backends.cudnn.allow_tf32))
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    H = HCons(a)
    try:
        if a.smoke: res = smoke(H, a); res['tf32'] = tf32; res['sec'] = round(time.time() - t0); json.dump(res, open(out + '/result.json', 'w'), indent=1, default=str); log('SMOKE_OK xapp hcons r1', out); return
        if a.calibrate_only:
            H.reset('A'); lam = H.calibrate(); lam['tf32'] = tf32; json.dump(lam, open(out + '/lam_table.json', 'w'), indent=1, default=str); json.dump(dict(done=True, lam_B=lam['B'], lam_C=lam['C']), open(out + '/result.json', 'w'))
            log('LAM_TABLE_DONE', out + '/lam_table.json'); return
        H.reset(a.arm); H.load_lam(a.lam_table)
    except LamError as e:
        print('HCONS_STOP lambda undefined: %s' % e, flush=True); sys.exit(6)
    lf = open(out + '/log.jsonl', 'a'); acc = []; torch.cuda.reset_peak_memory_stats()
    while H.step < a.steps:
        r = H.train_step(); acc.append(r)
        if H.step <= 5: log('STREAM step %d clip %d B %d perm %s n %d prm %s' % (H.step, r['stream']['clip'], r['stream']['B'], r['stream']['perm'], r['stream']['n'], r['stream']['prm']))
        if H.step % a.log_every == 0:
            mk = lambda k: float(np.mean([x[k] for x in acc[-a.log_every:] if x[k] is not None])) if any(x[k] is not None for x in acc[-a.log_every:]) else float('nan')
            rec = dict(step=H.step, L=mk('L'), LA=mk('LA'), LB=mk('LB'), LC=mk('LC'), gn=mk('gn'), s=round(time.time() - t0)); lf.write(json.dumps(rec) + '\n'); lf.flush()
            log('step %d arm %s L %.4f (A %.4f, B %.4f, C %.4f) gn %.2f | peak %.1f GB' % (H.step, a.arm, rec['L'], rec['LA'], rec['LB'], rec['LC'], rec['gn'], torch.cuda.max_memory_allocated() / 2 ** 30))
    H.save(out); res = dict(arm=a.arm, steps=H.step, init=a.init, init_step=H.init_step, lam_table=a.lam_table, tf32=tf32, lc_status=dict(H.lc_status), lam={k: v for k, v in H.lam.items() if k != 'grad_norms'}, stream_sha=hashlib.sha256(json.dumps(H.stream).encode()).hexdigest(),
                            peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), sec=round(time.time() - t0), note='fixed step, no validation-based selection; evaluate with the evaluation script')
    json.dump(res, open(out + '/result.json', 'w'), indent=1, default=str); log('RUN_DONE xhc', a.arm, 'stream sha', res['stream_sha'][:16])


if __name__ == '__main__': main()
