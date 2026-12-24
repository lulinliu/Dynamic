#!/usr/bin/env python3
"""xapp_x1b.py -- session 5: X1b context recolouring, data preparation and the G1 4k validation S1 (XAPP_X1B_PREREG.md, locked before this file).
Frames 0-16 only (30 fps, frame-rate guard), the cache's own VAE path (h3e_core.Sampler.encode_ctx + patchify):
  A   the cached lat_full[:5 x 252] (whole-clip encode)     A'  the frames as they are, re-encoded     B  hue + 120 deg (= RGB cycle (r,g,b)->(b,r,g))
  G   grey Y = round(0.299 R + 0.587 G + 0.114 B)
  --phase 1  8 main-set training clips: N1 identity (A' twice bitwise), N2 A' vs A (<= 0.05; the latent floor), N3 prefix independent of the future
             (whole-clip encode with frames 17-106 black: first 5 rows within 1e-4), P1 colour change (B, G move the latents > 10 x the floor),
             P2 hue equivalence (colorsys vs the channel cycle on 2,000 random pixels). Any failure -> exit 5.
  --phase 2  the 83 validation clips: A', B, G encoded (pixel change per clip; < 2 grey levels -> that transform is 'not effective' there), then
             G1 4k (runs/lpd-s5/g1-main/ckpt_best.pt, step 4000, weights fixed): state from A, A', B, G (only the context latents differ) ->
             M1 read-out change, M2 event AUC change, M3 onset change, M4 h distance ratio (B - A', G - A'; A' - A = the floor), correctness
             (all / triggered per source) kept apart; clip bootstrap 2,000 (seed 0). Labels are used for scoring only.
No test clip, no training. Outputs under runs/lpd-s5/xapp/ (never overwritten); lines prefixed X1B. Exit 0 / 3 budget / 5 phase-1 check / 7 guard."""
import os, sys, json, time, argparse, colorsys, types
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, HERE)
import pst_core as PC, pst_data as PD
from pst_core import NC, P, NK, EVF, EVI
NFR = 17


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def guard(cache):
    sub = os.path.realpath(os.path.dirname(os.path.realpath(cache))); env = os.environ.get('LPD_SUB', '')
    if not (env and os.path.realpath(env) == sub): print('X1B_STOP LPD_SUB=%r is not the cache set %s' % (env, sub)); sys.exit(7)
    import cache_lat as CL, h3rig as H3
    if not (os.path.realpath(CL.SUB) == sub and os.path.realpath(H3.SUB) == sub): print('X1B_STOP cache_lat.SUB / h3rig.SUB differ'); sys.exit(7)
    if json.load(open(sub + '/time.json')).get('mode') != 'seq30': print('X1B_STOP time mode is not seq30'); sys.exit(7)
    return CL


def fps_ok(sub, stems):
    import av
    bad = []
    for s in stems:
        c = av.open('%s/clips/%s.mp4' % (sub, s)); r = c.streams.video[0].average_rate; c.close()
        if r != 30: bad.append((s, str(r)))
    return bad


def tf(fr, kind):
    if kind == 'A1': return fr.copy()
    if kind == 'B': return np.ascontiguousarray(fr[..., [2, 0, 1]])                         # (r, g, b) -> (b, r, g) = hue + 120 deg
    if kind == 'G':
        y = np.round(0.299 * fr[..., 0] + 0.587 * fr[..., 1] + 0.114 * fr[..., 2]).clip(0, 255).astype(np.uint8); return np.repeat(y[..., None], 3, -1)
    raise ValueError(kind)


def enc_ctx(smp, fr):
    lat = smp.encode_ctx(fr); r = smp.patchify(lat); r = r.reshape(-1, r.shape[-1]); assert r.shape == (NC * P, 96), r.shape; return r.float().cpu()


def enc_full(smp, fr):
    lat = smp.encode_clip(fr); r = smp.patchify(lat); r = r.reshape(-1, r.shape[-1]); return r[:NC * P].float().cpu()


def phase1(a, CL, D, lat, smp):
    clips = [int(c) for c in D['train'] if int(c) < D['n_main']][:8]; res = dict(clips=clips, per_clip=[]); fails = []
    for c in clips:
        st = D['stems'][c]; fr = CL.read_frames(st, n=NFR); A = lat(c)[:NC * P].float()
        A1 = enc_ctx(smp, fr); A1b = enc_ctx(smp, fr); full = CL.read_frames(st); fz = full.copy(); fz[NFR:] = 0
        F0 = enc_full(smp, full); F1 = enc_full(smp, fz); B = enc_ctx(smp, tf(fr, 'B')); Gr = enc_ctx(smp, tf(fr, 'G'))
        n2max, n2mean = float((A1 - A).abs().max()), float((A1 - A).abs().mean())
        r = dict(ci=c, N1_identity_bitwise=bool(torch.equal(A1, A1b)), N2_max=n2max, N2_mean=n2mean, N3_prefix_max=float((F0 - F1).abs().max()), full_vs_cache_max=float((F0 - A).abs().max()),
                 P1_B_mean=float((B - A1).abs().mean()), P1_G_mean=float((Gr - A1).abs().mean()), pix_B=float(np.abs(tf(fr, 'B').astype(np.int16) - fr).mean()), pix_G=float(np.abs(tf(fr, 'G').astype(np.int16) - fr).mean()))
        res['per_clip'].append(r)
        if not r['N1_identity_bitwise']: fails.append((c, 'N1'))
        if n2max > 0.05: fails.append((c, 'N2', n2max))
        if r['N3_prefix_max'] > 1e-4: fails.append((c, 'N3', r['N3_prefix_max']))
        if not (r['P1_B_mean'] > 10 * max(n2mean, 1e-7) and r['P1_G_mean'] > 10 * max(n2mean, 1e-7)): fails.append((c, 'P1', r['P1_B_mean'], r['P1_G_mean'], n2mean))
        log('X1B phase1 clip %d: N1 %s | N2 max %.3g mean %.3g | N3 %.3g | full vs cache %.3g | P1 B %.3g G %.3g | pixel change B %.1f G %.1f' % (
            c, r['N1_identity_bitwise'], n2max, n2mean, r['N3_prefix_max'], r['full_vs_cache_max'], r['P1_B_mean'], r['P1_G_mean'], r['pix_B'], r['pix_G']))
    rng = np.random.RandomState(0); px = rng.randint(0, 256, (2000, 3)); worst = 0
    for p in px:
        h, s, v = colorsys.rgb_to_hsv(*(p / 255.0)); q = np.array(colorsys.hsv_to_rgb((h + 1 / 3) % 1.0, s, v)) * 255; worst = max(worst, float(np.abs(q - p[[2, 0, 1]]).max()))
    res['P2_hue_equivalence_max_grey'] = worst
    if worst > 1.0: fails.append(('P2', worst))
    res['failures'] = fails; return res, (5 if fails else 0)


def auc_fast(score, pos):
    s = np.asarray(score, float); p = np.asarray(pos, bool); n1, n0 = int(p.sum()), int((~p).sum())
    if n1 == 0 or n0 == 0: return float('nan')
    o = np.argsort(s, kind='mergesort'); sv = s[o]; first = np.r_[True, np.diff(sv) != 0]; grp = np.cumsum(first) - 1
    st_ = np.nonzero(first)[0]; en_ = np.r_[st_[1:], len(s)]; r = np.empty(len(s)); r[o] = ((st_ + en_ - 1) / 2.0 + 1.0)[grp]          # average ranks of ties, vectorised
    return float((r[p].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def phase2(a, CL, D, lat, smp, t0):
    import train_g1 as TG, train_dyn as TD
    va = [int(c) for c in D['val']]; assert all(c < D['n_main'] for c in va); assert not set(va) & set(int(c) for c in D['test'])
    ctx = {k: {} for k in ('A1', 'B', 'G')}; pix = {k: {} for k in ('B', 'G')}
    for c in va:
        fr = CL.read_frames(D['stems'][c], n=NFR)
        for k in ctx: ctx[k][c] = enc_ctx(smp, tf(fr, k))
        for k in pix: pix[k][c] = float(np.abs(tf(fr, k).astype(np.int16) - fr).mean())
        if time.time() - t0 > a.budget_min * 60: print('X1B_BUDGET during encoding'); sys.exit(3)
    np.savez(a.out + '/x1b_val_ctx.npz', clips=np.array(va), **{'%s_ctx' % k: np.stack([ctx[k][c].numpy() for c in va]).astype(np.float32) for k in ctx}, **{'pix_%s' % k: np.array([pix[k][c] for c in va]) for k in pix})
    log('X1B phase2: %d validation clips encoded (A1, B, G); pixel change B median %.1f, G median %.1f' % (len(va), float(np.median(list(pix['B'].values()))), float(np.median(list(pix['G'].values())))))
    del smp; torch.cuda.empty_cache()
    bk = torch.load(a.g1, map_location='cpu', weights_only=False)
    if int(bk.get('step', -1)) != 4000: print('X1B_STOP the G1 checkpoint is step %s, not 4000' % bk.get('step')); sys.exit(7)
    ga = argparse.Namespace(**bk['args']); ga.limit = 0; ga.smoke = False; torch.manual_seed(ga.seed); G = TG.G1(ga); G.sp.load_state_dict(bk['sp']); g, dev = G.g, G.dev
    Q = g['q'].shape[1]; n = len(va); SRC = ('A', 'A1', 'B', 'G'); rows = PC.FR_ROW[EVI].to(dev)
    PR_ = {s: torch.zeros(n, Q, len(EVF), 2, device=dev) for s in SRC}; LG = {s: torch.full((n, Q, len(EVF)), -1e4, device=dev) for s in SRC}; per = []
    with torch.no_grad():
        for i, c in enumerate(va):
            b = g['qm'][c].nonzero()[:, 0].cpu(); B = len(b)
            if B == 0: per.append(dict(ci=c, bodies=0)); continue
            out = {}
            for s in SRC:
                lf = G.D['lat'] if s == 'A' else (lambda cc, s=s: torch.cat([ctx[s][c].to(dev), G.D['lat'](cc)[NC * P:]], 0))
                m = G.mem(c, lat=lf); tg, q, kin, base = G.inputs(c, b, m); rr = G.rollout(m, base, kin, q, torch.arange(B, device=dev), G.a.nref, qchunk=4096); hn, o, ph = rr[-1]
                dp, _, left, _, _ = PC.decode(o, ph, q); pf = PC.frames_of(dp); bd = b.to(dev); PR_[s][i, bd] = pf[:, EVI]; LG[s][i, bd] = left[:, rows]
                out[s] = dict(pf=pf, h=hn.reshape(B, -1).float())
            cls = g['cls'][c][b.to(dev)]; rec = dict(ci=c, bodies=B)
            for X, Y in (('B', 'A1'), ('G', 'A1'), ('A1', 'A')):
                d1 = (out[X]['pf'][:, EVI] - out[Y]['pf'][:, EVI]).norm(dim=-1).mean(-1); rec['M1_%s' % X] = float(d1.mean())
                def onset(pf):
                    mv = pf[:, :68].norm(dim=-1) > 0.5; return torch.where(mv.any(-1), mv.float().argmax(-1) + 1, torch.full((B,), 69, device=dev)).float()
                tr = cls == 2
                rec['M3_%s' % X] = float((onset(out[X]['pf']) - onset(out[Y]['pf']))[tr].abs().mean()) if bool(tr.any()) else None
                if B >= 2:
                    hy = out[Y]['h']; pd_ = torch.pdist(hy); den = float(pd_.median()); ok = den > 1e-6 * float(hy.norm(dim=-1).mean())
                    rec['M4_%s' % X] = float(((out[X]['h'] - hy).norm(dim=-1) / den).median()) if ok else None
                else: rec['M4_%s' % X] = None
            rec.update(pix_B=pix['B'][c], pix_G=pix['G'][c]); per.append(rec)
            if time.time() - t0 > a.budget_min * 60:
                json.dump(dict(partial=True, per_clip=per), open(a.out + '/x1b_s1_g1.partial.json', 'w'), default=str); print('X1B_BUDGET during S1 at clip %d / %d' % (i + 1, n)); sys.exit(3)
    mx = types.SimpleNamespace(TD=TD, g=g, dev=dev); MET = {s: TG.G1.metrics(mx, PR_[s], va, LG[s]) for s in SRC}
    # per-body event scores for the AUC bootstrap (G1.metrics' definition)
    it = torch.tensor(va, device=dev); Yd = torch.stack([TD.held_d(g, c)[:, EVI] for c in va]); ev = torch.tensor(EVF, device=dev); vfi = g['val'][it][:, :, EVI] & (ev <= TD.TTR)
    clsv, qmv = g['cls'][it], g['qm'][it]; mv = (Yd.norm(dim=-1) > 0.5) & vfi; tgm = qmv & (clsv == 2) & mv.any(-1); stv = qmv & ((clsv == 0) | (clsv == 2))
    SC = {s: LG[s].masked_fill(~vfi, -1e9).amax(-1) for s in SRC}; ids = torch.arange(n, device=dev)[:, None].expand(n, Q)
    sel = stv.cpu().numpy(); cid = ids.cpu().numpy()[sel]; lab = tgm.cpu().numpy()[sel]; scr = {s: SC[s].cpu().numpy()[sel] for s in SRC}
    for s in SRC:
        if MET[s].get('ev_auc') is not None and abs(auc_fast(scr[s], lab) - MET[s]['ev_auc']) > 2e-3: print('X1B_WARN AUC replica differs for', s, auc_fast(scr[s], lab), MET[s]['ev_auc'])
    # per-clip correctness (TD.score ade68_c before the clip mean)
    fi = torch.tensor(EVI, device=dev); tgt = g['d'][it][:, :, fi]; vl = g['val'][it][:, :, fi]
    def pclip(pred, selc):
        m_ = (vl & selc(clsv)[..., None]).float() * (ev <= TD.TTR).float(); e = (pred - tgt).norm(dim=-1); s_ = (e * m_).flatten(1).sum(1); c_ = m_.flatten(1).sum(1)
        return torch.where(c_ > 0, s_ / c_.clamp(min=1), torch.full_like(s_, float('nan'))).double().cpu().numpy()
    PCV = {s: dict(all=pclip(PR_[s], lambda x: x > 0), triggered=pclip(PR_[s], lambda x: x == 2)) for s in SRC}
    rng = np.random.RandomState(0); IX = rng.randint(0, n, (a.boot, n)); uc = np.arange(n)
    def ci_(vals):
        v = np.array([np.nan if x is None else x for x in vals], float); ok = np.isfinite(v)
        if ok.sum() == 0: return dict(mean=None, lo=None, hi=None, n=0)
        bs = np.array([np.nanmean(v[ix]) if np.isfinite(v[ix]).any() else np.nan for ix in IX]); return dict(mean=float(np.nanmean(v)), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)), n=int(ok.sum()))
    S1 = {}
    for X, Y in (('B', 'A1'), ('G', 'A1'), ('A1', 'A')):
        eff = [True] * n if X == 'A1' else [per[i].get('pix_%s' % X, 0) >= 2.0 for i in range(n)]
        pick = lambda key: [per[i].get(key) if (eff[i] and per[i].get('bodies', 0) > 0) else None for i in range(n)]
        o = dict(effective_clips=int(sum(eff)), not_effective_clips=int(n - sum(eff)), M1=ci_(pick('M1_%s' % X)), M3=ci_(pick('M3_%s' % X)), M4=ci_(pick('M4_%s' % X)), M4_denominator_collapsed_or_single=int(sum(1 for i in range(n) if eff[i] and per[i].get('bodies', 0) > 0 and per[i].get('M4_%s' % X) is None)))
        keep = np.array([eff[cc] for cc in cid]); d_auc = auc_fast(scr[X][keep], lab[keep]) - auc_fast(scr[Y][keep], lab[keep]); bsa = []
        for ix in IX:
            ixs = [j for j in ix if eff[j]]; mk = np.concatenate([np.nonzero(cid == j)[0] for j in ixs]) if ixs else np.array([], int)
            bsa.append(auc_fast(scr[X][mk], lab[mk]) - auc_fast(scr[Y][mk], lab[mk]) if len(mk) else np.nan)
        o['M2'] = dict(delta=float(d_auc), lo=float(np.nanpercentile(bsa, 2.5)), hi=float(np.nanpercentile(bsa, 97.5)))
        o['correctness'] = {k: ci_([(PCV[X][k][i] - PCV[Y][k][i]) if eff[i] else None for i in range(n)]) for k in ('all', 'triggered')}
        def cls_(m, thr, mode):
            if m['mean'] is None: return 'no data'
            if mode == 'abs': return 'holds' if (m['mean'] <= thr and m['hi'] <= thr) else ('degraded' if m['lo'] > thr else 'undecided')
        o['reading'] = dict(M1=cls_(o['M1'], 0.05, 'abs'), M3=cls_(o['M3'], 2.0, 'abs'), M4=cls_(o['M4'], 0.2, 'abs'),
                            M2=('holds' if abs(o['M2']['delta']) <= 0.01 and -0.01 <= o['M2']['lo'] and o['M2']['hi'] <= 0.01 else ('degraded' if abs(o['M2']['delta']) > 0.01 and (o['M2']['lo'] > 0 or o['M2']['hi'] < 0) else 'undecided')),
                            correctness_all=('worse' if (o['correctness']['all']['lo'] or -1) > 0.05 else ('no measurable change' if (o['correctness']['all']['lo'] is not None and o['correctness']['all']['lo'] <= 0 <= o['correctness']['all']['hi']) else 'other (report)')))
        S1['%s-%s' % (X, Y)] = o
        log('X1B S1 %s - %s: effective clips %d | M1 %s | M2 %s | M3 %s | M4 %s (collapsed %d) | correctness all %s | readings %s' % (X, Y, o['effective_clips'], o['M1'], o['M2'], o['M3'], o['M4'], o['M4_denominator_collapsed_or_single'], o['correctness']['all'], o['reading']))
    fl = S1['A1-A']; floor_ok = (fl['M1']['mean'] is not None and fl['M1']['mean'] <= 0.02) and (fl['M4']['mean'] is None or fl['M4']['mean'] <= 0.05)
    res = dict(g1=a.g1, g1_step=bk.get('step'), clips=va, correctness={s: dict(all=MET[s]['all'], triggered=MET[s]['triggered'], ev_auc=MET[s].get('ev_auc')) for s in SRC}, S1=S1, floor_ok=floor_ok,
               verdict=('per-metric readings of S1 B-A1 / G-A1 as pre-registered' if floor_ok else 'numeric floor too high (A1-A): invariance not judgeable, B / G not read'),
               scope='context appearance transform (robustness, not a counterfactual); out of distribution for H3; one checkpoint (G1 4k); validation clips; invariance != correctness', per_clip=per)
    log('X1B correctness (all / triggered / ev_auc): %s | floor ok %s' % ({s: (round(MET[s]['all'], 4), round(MET[s]['triggered'], 4), MET[s].get('ev_auc')) for s in SRC}, floor_ok))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--phase', type=int, required=True, choices=[1, 2]); ap.add_argument('--cache', default=DW + '/data/nvsynth/mt3sub30/lpd'); ap.add_argument('--extra', default=DW + '/data/nvsynth/nvx30/lpd')
    ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3'); ap.add_argument('--g1', default=DW + '/runs/lpd-s5/g1-main/ckpt_best.pt'); ap.add_argument('--out', default=DW + '/runs/lpd-s5/xapp')
    ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--budget-min', type=float, default=50)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time(); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; fo = a.out + ('/x1b_phase1.json' if a.phase == 1 else '/x1b_s1_g1.json')
    if os.path.exists(fo): log('exists already (not overwritten):', fo); return
    CL = guard(a.cache); import h3rig as H3
    D = PD.load(a.cache, a.extra, torch.device('cpu'), 0); lat = H3.lat_loader(a.cache, D['n_main'], torch.device('cpu'))
    use = ([int(c) for c in D['train'] if int(c) < D['n_main']][:8]) if a.phase == 1 else [int(c) for c in D['val']]; bad = fps_ok(os.path.dirname(a.cache), [D['stems'][c] for c in use])
    if bad: print('X1B_STOP clips not at 30 fps:', bad[:3]); sys.exit(7)
    log('X1B guard ok: LPD_SUB = %s, seq30, %d clip headers at 30 fps; phase %d' % (os.path.dirname(a.cache), len(use), a.phase))
    smp = CL.load_sampler(a.model, torch.device('cuda'))
    if a.phase == 1: res, rc = phase1(a, CL, D, lat, smp)
    else: res, rc = phase2(a, CL, D, lat, smp, t0), 0
    res['sec'] = round(time.time() - t0); json.dump(res, open(fo + '.tmp', 'w'), indent=1, default=str); os.replace(fo + '.tmp', fo)
    print('X1B_PHASE%d_DONE rc=%d -> %s (%d s)%s' % (a.phase, rc, fo, res['sec'], (' failures %s' % res.get('failures')) if rc else '')); sys.exit(rc)


if __name__ == '__main__': main()
