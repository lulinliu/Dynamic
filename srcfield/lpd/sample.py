#!/usr/bin/env python3
"""sample.py -- LPD sampling evaluation (M4): the frozen MiniMax-H3 GENERATES the future of the held-out NVIDIA clips, without and with the
injected state of an R1 arm, and the generated video is measured: is the motion right, and does it follow the injected state?
One arm per process, one GPU (the 4 CPUs of the job run OpenCV DIS). Never on the login node.

Protocol
  clips     the 73 test_id clips of train_dyn.splits('id') (--limit n: the first n). One sample per clip (--nsamp k: k samples).
  noise     torch.Generator(cuda).manual_seed(424243 + clip index + 100000 k): the SAME in every arm (paired), drawn as h3rig.Rig.draw.
  sampling  h3rig.Rig.sample: the R1 layout (empty prompt, no keyframe, 5 clean context latents from lat_full.npy), 30 forwards on the official
            shift-12 grid, no CFG, audio = the training placeholder ('zero').
  arms      base = the frozen H3; --ckpt runs/lpd-r1/<arm>/ckpt.pt = that arm rebuilt by h3rig.R1State: the state is computed ONCE from the
            context and held for all 30 forwards (the current design; ctrl: D = 0, gtd: ground-truth D, lpd: Extract + Evolve).
Index conventions (all checked against corr_eval / label_base at start-up)
  latent k (0..31) ends at clip frame tf(k) = 17 (k // 5) + [0, 4, 8, 12, 16][k % 5]; latents 0..4 = context (frames 0..16), 5..31 = future.
  field row k (0..30) = the transition latent k -> k + 1, frames tf(k) -> tf(k + 1) (4 frames, or 1 for k % 5 == 4); rows 0..3 lie inside the
  context, rows 4..30 are generated (row 4 = frames 16 -> 17). Token p = y * 21 + x, token (x, y) spans [x, x + 1) x [y, y + 1) token units,
  vectors are (dx, dy) in tokens (32 px). Future frame f (1..90) = clip frame 16 + f; the state's D[f - 1] = displacement at future frame f.
Measurements (result.json; every aggregate also per clip)
  1 latent   squared error of the sampled rows against the real rows per future token (mean over the 96 channels): all / moving / rest
             (simulator labels, h3rig.MovLabels) and per future latent (27). Pixel PSNR per future frame (clip frames 17..106) of the decoded
             sample against the DECODED real latents (so the VAE's own error cancels), and of the context frames (must be ~identical).
  2 motion   the DIS field of the decoded video by label_base.run_labeler (the rule of labels_dis, unchanged), scored with corr_eval's
             functions, unchanged: token level (token_stats: EPE4, cos, speed ratio on rows 4..30, windows 4-8 / 9-18 / 19-30) against the
             simulator field (labels_simgt) and against labels_dis; object level (follow: every rigid body visible at frame 16 is followed
             through the generated field from its exact COM; ADE / FDE against the exact COM track of gt.npz, before / after the body's
             first event (body_events), flags missed / spurious / wrong direction: agg_obj). corr_eval's structured correction is NOT
             applied (variant 'raw' only). Own addition: path ratio = |generated net displacement| / |GT net displacement| per moving body.
             'real' = the same measurement on the decoded REAL latents: the measurement floor, reported next to every arm.
  3 adherence (state arms) per generated row k and per frame-16 token i whose state moves over the transition (|dD| per 4 frames > 0.06
             token, dD = D(tf(k + 1)) - D(tf(k))): the generated vector of the token under the material's current place, centre_i + D_i(tf(k)),
             against dD: EPE4, 'followed' (that token moves in the video), cos and speed ratio where it does; 'uncovered' = share of the
             generated moving tokens on which no state-moving material sits.
             Counterfactual (gtd / lpd arms, the first --ncf test clips with a dynamic body): the same noise with D' = 0 and D' = 1.5 D
             (Z unchanged): motion 'mass' (sum over rows >= 4 and tokens of |v|), path length of the followed GT-moving bodies, and the
             adherence of the 1.5 x sample to 1.5 D. A video that follows the state gives ratios ~1.5 and ~0.
  4 seam     mean |frame 17 - frame 16| (grey) against the median frame step inside the generated part and inside the context; also for 'real'.
Checks: the VAE decode against the clip file (first clip), the decoded-real field against labels_dis, and, when the R1 result exists, PARITY:
Rig.fm_err (+ R1State) with render.py's evaluation seed must reproduce render.py's test_clip numbers of the first 4 clips.
Output <out>/<arm>/: result.json, samples.npy (n, 32, 252, 96) float32 (nothing clipped), fields.npz, sheet.mp4 (8 clips, real | generated)."""
import os, sys, json, time, math, hashlib, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M, train_dyn as TD, render as RD, cache_lat as CL, h3rig as H3      # noqa: F401  (before corr: its modules add directories to sys.path)
_ENV = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
CORR = os.path.dirname(HERE) + '/corr'; sys.path.insert(1, CORR)
import corr_eval as CE, label_base as LB                                              # read-only reuse; both set the thread variables to 1 on import
for k_, v_ in _ENV.items():
    if v_ is None: os.environ.pop(k_, None)
    else: os.environ[k_] = v_
import cv2
cv2.setNumThreads(1)                                                                  # as when labels_dis were made

DW = H3.DW; SUB = H3.SUB; NC, NL, P, NF, NFU, TRO = H3.NC, H3.NL, H3.P, H3.NF, H3.NFU, H3.TRO; GH, GW = 12, 21; R = NL - 1; K0 = CE.K0
SEED0 = 424243 + 100000 * int(os.environ.get('LPD_SEEDK', '0')); TAU = LB.TAU; NAMES = ['raw', 'cv_ctx', 'zero']
assert all(CE.tf(k) == H3.tf(k) == LB.tf(k) for k in range(NL)) and K0 == 4 == NC - 1 and CE.GRID['nv'] == (GH, GW) and LB.nrows('nv') == R
assert LB.GEOM['nv'] == dict(H=H3.H, W=H3.W, GH=GH, GW=GW, NF=NF) and LB.TOK == 32 and CE.tf(K0) == 16 and CE.tf(R) == NF - 1
TFS = [CE.tf(k) for k in range(NL)]


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def fnum(x): return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def field(frames):
    """(107, 384, 672, 3) uint8 RGB -> label_base's field: v (31, 252, 2) tokens over the transition (0 where not moving), m, ok, ..."""
    grey = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames]
    z = LB.run_labeler(grey, 0, 0, LB.GEOM['nv'], TFS, 4.0); assert z['v'].shape == (R, P, 2) and bool(z['ok'].all()), (z['v'].shape, z['ok'])
    g = np.stack(grey).astype(np.float32); d = np.abs(g[1:] - g[:-1]).mean((1, 2)); gm, cm = float(np.median(d[17:])), float(np.median(d[:16]))
    z['seam'] = dict(seam_mae=float(d[16]), gen_step_med=gm, ctx_step_med=cm, ratio=float(d[16] / max(gm, 1e-6)))
    return z


def refs_of(stem):
    s = np.load('%s/labels_simgt/nvpool/labels/%s.npz' % (SUB, stem)); d = np.load('%s/labels_dis/nvpool/labels/%s.npz' % (SUB, stem))
    assert s['v'].shape == d['v'].shape == (R, P, 2), (stem, s['v'].shape, d['v'].shape); one = np.ones(R, bool)
    return dict(sim=dict(v=s['v'], m=s['m'], valid=s['c1'] > 0, ok=one), dis=dict(v=d['v'], m=d['m'], valid=np.ones_like(d['m']), ok=one))


def clip_rec(stem, F, refs, Pb, okb):
    """corr_eval.clip_job for the raw field only (no structured correction, no control): the same record layout, so agg_tok / agg_obj apply"""
    out = dict(stem=stem, tok={}, obj=[])
    for rn, r in refs.items(): out['tok'][('gen', 'raw', rn)] = CE.token_stats(F['v'], F['m'], r['v'], r['m'], r['valid'], r['ok'] & F['ok'], CE.WIN['nv'])
    fr = [CE.tf(k) for k in range(K0, R + 1)]
    for b in range(len(Pb)):                                                           # --- corr_eval.clip_job, 'bodies' block, unchanged
        x0 = Pb[b, 16]
        if not (okb[b, 16] and 0 <= x0[0] <= GW and 0 <= x0[1] <= GH): continue
        okf = okb[b, fr].copy(); okf[0] = False; gt = Pb[b, fr]; ev = CE.body_events(Pb[b], okb[b]); v_ctx = (Pb[b, 16] - Pb[b, 12]) / 4.0
        pg = CE.follow(F['v'], F['m'], [F['v']], x0, GH, GW, R)[0]
        rec = dict(b=b, ev=ev, triggered=bool(np.linalg.norm(v_ctx) < 0.01), gt_disp=float(np.linalg.norm(gt[okf][-1] - gt[0])) if okf.any() else 0.0,
                   gt_vec=(gt[okf][-1] - gt[0]).tolist() if okf.any() else [0, 0], fr=fr, ok=okf.tolist())
        rec['err'] = {'raw': np.linalg.norm(pg - gt, axis=1).tolist()}; rec['gen_vec'] = (pg[-1] - pg[0]).tolist()
        u = F['v'][3].reshape(GH, GW, 2)[min(GH - 1, int(x0[1])), min(GW - 1, int(x0[0]))] / 4.0
        rec['err']['cv_ctx'] = np.linalg.norm(x0 + np.outer(np.array(fr) - 16, u) - gt, axis=1).tolist()
        rec['err']['zero'] = np.linalg.norm(x0 - gt, axis=1).tolist()                  # --- end of the copied block
        rec['path_len'] = float(np.linalg.norm(np.diff(pg, axis=0), axis=1).sum())     # own addition (counterfactual response)
        out['obj'].append(rec)
    return out


def path_ratios(recs):
    """own addition: |generated net displacement| / |GT net displacement| of every body whose GT net displacement is > 0.5 token"""
    return [float(np.linalg.norm(o['gen_vec']) / o['gt_disp']) for r in recs for o in r['obj'] if o['gt_disp'] > 0.5]


def motion_summary(recs, stems=None):
    """-> dict: token level vs sim / dis (agg_tok), object level (agg_obj), flags, path ratio; stems = restrict to these clips"""
    ss = set(r['stem'] for r in recs) if stems is None else set(stems); rr = [r for r in recs if r['stem'] in ss]
    obj, fl = CE.agg_obj(rr, ss, NAMES); pr = path_ratios(rr)
    return dict(tok_sim=CE.agg_tok(rr, 'gen', 'raw', 'sim', ss), tok_dis=CE.agg_tok(rr, 'gen', 'raw', 'dis', ss), obj={n: dict(v) for n, v in obj.items()}, flags=dict(fl),
                path_ratio=dict(n=len(pr), median=float(np.median(pr)) if pr else None, mean=float(np.mean(pr)) if pr else None))


CEN = np.stack([np.tile(np.arange(GW) + 0.5, GH), np.repeat(np.arange(GH) + 0.5, GW)], 1).astype(np.float32)     # token centres (x, y), p = y * GW + x


def adherence(F, Dd):
    """generated field vs the injected Lagrangian displacement Dd (90, 252, 2) (docstring, 3). -> sums:
    [EPE4 sum, n state-moving material tokens inside the frame, n followed, cos sum, ratio sum, n both, |gen| sum, |dD| sum, uncovered gen tokens, gen moving tokens]"""
    Dp = np.concatenate([np.zeros((1, P, 2), np.float32), Dd.astype(np.float32)], 0); assert Dp.shape == (TRO + 1, P, 2), Dp.shape; a = np.zeros(10)
    for k in range(K0, R):
        if not F['ok'][k]: continue
        f0, f1 = TFS[k] - 16, TFS[k + 1] - 16; s = 4.0 / (f1 - f0); dD = Dp[f1] - Dp[f0]; pos = CEN + Dp[f0]
        ix, iy = np.floor(pos[:, 0]).astype(int), np.floor(pos[:, 1]).astype(int)
        sel = (np.linalg.norm(dD, axis=1) * s > TAU) & (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH); tok = (iy * GW + ix)[sel]
        gv, gm, d = F['v'][k][tok], F['m'][k][tok], dD[sel]
        a[0] += float(np.linalg.norm(gv - d, axis=1).sum() * s); a[1] += int(sel.sum()); a[2] += int(gm.sum())
        if gm.any():
            x, y = gv[gm], d[gm]; nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1); ok = (nx > 0) & (ny > 0)
            a[3] += float(((x[ok] * y[ok]).sum(1) / (nx[ok] * ny[ok])).sum()); a[4] += float((nx[ok] / ny[ok]).sum()); a[5] += int(ok.sum())
            a[6] += float(nx[ok].sum()); a[7] += float(ny[ok].sum())
        cov = np.zeros(P, bool); cov[tok] = True; a[8] += int((F['m'][k] & ~cov).sum()); a[9] += int(F['m'][k].sum())
    return a


def adh_summary(a):
    return dict(epe4=fnum(a[0] / a[1]) if a[1] else None, n=int(a[1]), followed=fnum(a[2] / a[1]) if a[1] else None, cos=fnum(a[3] / a[5]) if a[5] else None,
                speed_ratio=fnum(a[4] / a[5]) if a[5] else None, speed_ratio_of_sums=fnum(a[6] / a[7]) if a[7] else None, n_both=int(a[5]),
                uncovered=fnum(a[8] / a[9]) if a[9] else None, n_gen_moving=int(a[9]))


def mass(F): return float(np.linalg.norm(F['v'][K0:], axis=-1).sum())


def psnr_frames(a, b):
    """(T, H, W, 3) uint8 x 2 -> PSNR per frame (T,), capped at 99 dB"""
    mse = np.array([np.mean((a[t].astype(np.float32) - b[t].astype(np.float32)) ** 2) for t in range(len(a))])
    return np.minimum(99.0, 10.0 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12)))


def half(fr): return np.stack([cv2.resize(f, (H3.W // 2, H3.H // 2), interpolation=cv2.INTER_AREA) for f in fr])


def write_sheet(path, cells, fps=24):
    """cells: list of (label, real (107, 192, 336, 3), gen (107, 192, 336, 3)) -> one mp4, 2 columns x 4 rows of 'real | generated' pairs"""
    import av
    h, w = H3.H // 2, H3.W; canvas = np.zeros((NF, 4 * h, 2 * w, 3), np.uint8)
    for j, (lab, a, b) in enumerate(cells[:8]):
        cell = np.concatenate([a, b], 2).copy()
        for t in range(NF):
            cv2.putText(cell[t], lab, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(cell[t], 'real | generated   frame %d%s' % (t, '' if t > 16 else ' (context)'), (4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1, cv2.LINE_AA)
        canvas[:, (j // 2) * h:(j // 2 + 1) * h, (j % 2) * w:(j % 2 + 1) * w] = cell
    tmp = path + '.tmp.mp4'; o = av.open(tmp, 'w'); s = o.add_stream('libx264', rate=fps); s.width, s.height, s.pix_fmt = canvas.shape[2], canvas.shape[1], 'yuv420p'
    s.options = {'crf': '18', 'preset': 'medium'}
    for im in canvas:
        for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(im), format='rgb24')): o.mux(pk)
    for pk in s.encode(): o.mux(pk)
    o.close(); os.replace(tmp, path)


def parity(rig, st, lat, mov, rj):
    """Rig.fm_err (+ the armed R1State) against render.py's test_clip numbers of the first 4 clips x its sigmas"""
    r = json.load(open(rj)); clips = r['clips_test'][:4]; ref = np.array(r['test_clip'], float)[:4]; SIG = r['sigmas']; o = np.full(ref.shape, np.nan); dev = rig.dev
    for i, ci in enumerate(clips):
        mk = mov(ci)
        for j, sg in enumerate(SIG):
            gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j))
            if st is not None: st.arm(ci)
            err, _ = rig.fm_err(lat(ci), sg, gen)
            if st is not None: st.disarm()
            o[i, j] = [float(err.mean()), float(err[mk].mean()) if bool(mk.any()) else np.nan, float(err[~mk].mean())]
    ok = np.isfinite(ref) & np.isfinite(o); assert ok.any() and bool((np.isfinite(ref) == np.isfinite(o)).all()), (ref, o)
    rel = np.abs(o - ref)[ok] / np.maximum(np.abs(ref[ok]), 1e-9); mx = float(rel.max())
    res = dict(file=rj, clips=[int(c) for c in clips], sigmas=SIG, max_rel_diff=mx, max_abs_diff=float(np.abs(o - ref)[ok].max()), ok_1e4=bool(mx < 1e-4),
               ours=np.round(o, 6).tolist(), render=ref.tolist())
    log('PARITY with %s: max relative difference %.3g (abs %.3g) over %d numbers -> %s' % (rj, mx, res['max_abs_diff'], int(ok.sum()),
        'identical within 1e-4' if mx < 1e-4 else ('NUMERICAL NOISE ONLY (bf16 / rounding to 6 decimals)?' if mx < 2e-2 else 'MISMATCH')))
    assert mx < 2e-2, 'parity with render.py failed (%.3g relative): h3rig / R1State do not reproduce render.py' % mx
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, help="output name; 'base' = the frozen H3 without --ckpt"); ap.add_argument('--ckpt', default='', help='runs/lpd-r1/<arm>/ckpt.pt')
    ap.add_argument('--out', default=DW + '/runs/lpd-s1'); ap.add_argument('--cache', default=SUB + '/lpd'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--r1', default=DW + '/runs/lpd-r1', help='for the base arm: where render.py wrote base/result.json (parity check)')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--steps', type=int, default=30); ap.add_argument('--nsamp', type=int, default=1)
    ap.add_argument('--state-from', default=os.environ.get('LPD_STATE_FROM', ''), help='an E0 checkpoint (train_dyn.py, source h3ctx, split id): ITS predicted displacement field is injected into the arm of --ckpt instead of the arm\'s own (e.g. a Render trained on the true state, driven by a predicted state)')
    ap.add_argument('--state-file', default=os.environ.get('LPD_STATE_FILE', ''), help='a pred_test.npz of dit_state.py --export: the state read INSIDE H3 (per-body displacements at a few frames), injected like an object state of --state-from (--state-thr applies)')
    ap.add_argument('--state-gate', default=os.environ.get('LPD_STATE_GATE', ''), choices=['', 'move'], help="with --state-file: 'move' = a body moves only where the file's move / stay output (dit_state.py --move-head) says so (> 0.5); the other bodies get field 0")
    ap.add_argument('--state-mix', type=float, default=float(os.environ.get('LPD_STATE_MIX', '1')), help='with --state-from, for an arm whose own state is the true field: inject true + mix * (predicted - true) (1 = the predicted state): how accurate must the state be?')
    ap.add_argument('--state-part', default=os.environ.get('LPD_STATE_PART', ''), choices=['', 'mov', 'bg'], help='with --state-from, for an arm whose own state is the true field: the predicted state only on the tokens that truly move (mov; the true field elsewhere) or only on the truly static ones (bg): which part of the state error costs the video?')
    ap.add_argument('--state-thr', type=float, default=float(os.environ.get('LPD_STATE_THR', '0')), help='with --state-from: the predicted field is set to zero on every token whose largest predicted displacement over the 90 frames is below this (token units); 0 = off. A training-free test of the background leak')
    ap.add_argument('--transport', default=os.environ.get('LPD_TRANSPORT', ''), choices=['', 'dense', 'com'], help='Render by transport (transport.py), no checkpoint: the field carries frame 16, H3 completes. dense = the simulator token field, com = the COM field R1 / M6 called the true state')
    ap.add_argument('--tr-slo', type=float, default=float(os.environ.get('LPD_TR_SLO', '0.7')), help='transport: carried content is held on the preview while sigma > this')
    ap.add_argument('--tr-preview', action='store_true', default=os.environ.get('LPD_TR_PREVIEW', '') == '1', help='transport: no sampling, the preview itself is scored (the ceiling of the field)')
    ap.add_argument('--lora', default=os.environ.get('LPD_LORA', ''), help='a lora_render.py checkpoint: its LoRA is injected into H3 after the parity check of the base model (bridge arm: use with --transport com --tr-warp pix and the same --tr-slo / --steps it was trained for)')
    ap.add_argument('--event-edit', default=os.environ.get('LPD_EVENT_EDIT', ''), choices=['', 'freeze', 'delay', 'drop', 'stay', 'avoid', 'avoid2', 'pin'], help='(drop / stay / avoid, 2026-12-12: ONE event per clip from --edit-file, the carried tokens are selected from the ORIGINAL true field: drop = the target has no carrier, stay = the target is carried at its place, avoid = the striker stops 6 frames before the onset and the target and the later-struck bodies stay. freeze / delay are the first version, which silently DROPPED the carriers of the edited bodies.) for an arm that injects the TRUE field: edit the EVENT of the bodies that are still in the context and get struck later (cls 2): freeze = they never move (the collision does not happen for them), delay = they start 16 frames later; every other token keeps its true state. Does the video follow the edited event?')
    ap.add_argument('--edit-file', default=os.environ.get('LPD_EDIT_FILE', ''), help='four_pick.py output: the events (target, striker, onset, later_struck) of the test clips, for --event-edit drop / stay / avoid')
    ap.add_argument('--state-none', action='store_true', default=os.environ.get('LPD_STATE_NONE', '') == '1', help='with --carry: the carrier LoRA WITHOUT any state (a zero field: no carrier row) -- the no-state control of the same checkpoint')
    ap.add_argument('--carry', default=os.environ.get('LPD_CARRY', ''), help='a dit_carry.py checkpoint: carrier tokens at the positions the state gives (the true field, or --state-from); LoRA injected after the parity check of the base model')
    ap.add_argument('--tr-warp', default=os.environ.get('LPD_TR_WARP', 'block'), choices=['block', 'pix', 'pixs', 'mix'], help='transport: block = 32 px blocks of the token field; mix = pix for the bodies with a contour + blocks for the moving bodies without one; pix = per pixel along the body contours (mask16.npz), per-body displacements; pixs = pix + scaling by the true depth (true state only)')
    ap.add_argument('--tr-holes', default=os.environ.get('LPD_TR_HOLES', 'free'), choices=['free', 'bg'], help='transport: the vacated places are free from the start, or held on the background fill while sigma > --tr-slo')
    ap.add_argument('--tr-shole', type=float, default=float(os.environ.get('LPD_TR_SHOLE', '-1')), help='transport with --tr-holes bg: the holes are held while sigma > this (default: --tr-slo)')
    ap.add_argument('--ncf', type=int, default=24, help='clips of the counterfactual test (state arms)'); ap.add_argument('--parity-only', action='store_true')
    a = ap.parse_args(); dev = torch.device('cuda'); t0 = time.time(); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    assert (a.arm == 'base') == (not a.ckpt and not a.transport and not a.lora and not a.carry), 'the base arm takes no --ckpt; every other arm needs one (or --transport, or --lora, or --carry)'
    assert not a.carry or not (a.ckpt or a.transport or a.lora), '--carry is used alone (with or without --state-from)'
    assert (a.transport or not a.tr_preview) and not (a.ckpt and a.tr_preview), '--tr-preview needs --transport and takes no --ckpt (--ckpt + --transport = transport with the trained adapters)'
    out = '%s/%s' % (a.out, a.arm); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json') and not a.parity_only: log('done already:', out); return
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g)
    _cs = os.environ.get('LPD_CLIP_STRIDE', ''); tid = [int(i) for i in sp['test_id']]      # 'S' or 'S:O': every S-th test clip from offset O, BEFORE --limit (seed-variance runs: LPD_SEEDK = k gives the noise of sample k of the seed rule)
    if _cs: tid = tid[(int(_cs.split(':')[1]) if ':' in _cs else 0)::int(_cs.split(':')[0])]
    _cl = os.environ.get('LPD_CLIPS', '')                                    # LPD_CLIPS=ci,ci,...: only these test clips (paired small samples)
    if _cl: _w = [int(x) for x in _cl.split(',')]; assert set(_w) <= set(tid), 'LPD_CLIPS names a clip that is not a test clip'; tid = [c for c in tid if c in _w]
    idx = tid[:a.limit] if a.limit else tid; assert len(idx) > 0
    z = np.load(a.cache + '/gt.npz'); Pall, okall, off = z['P'], z['ok'], z['off']; assert [str(s) for s in z['stems']] == stems
    rig = H3.Rig(a.model, dev, act_ckpt=False); lat = H3.lat_loader(a.cache, n, dev); mov = H3.MovLabels(stems, dev)
    st = None
    if a.ckpt:
        if 'iface' in torch.load(a.ckpt, map_location='cpu', weights_only=True)['args']:      # an arm of render_if.py (M6): xattn / splat / seq
            import render_if as RI
            st = RI.IfState(rig, a.ckpt, a.cache, g, sp['train'])
            if st.iface.kind == 'seq':                                                         # seq: the forward has M more rows while the arm is set
                _fw = rig.forward
                rig.forward = lambda v, au, sv, sa, grad=False: st.iface.seq.forward(v, au, sv, sa, grad) if st.iface.seq.cur is not None else _fw(v, au, sv, sa, grad)
        else: st = H3.R1State(rig, a.ckpt, a.cache, g, sp['train'])
    kind = (('%s/%s' % (st.iface.kind, st.kind)) if hasattr(st, 'iface') else st.kind) if st else 'base'; st_ad = st
    if a.transport:                                                                            # Render by transport; with --ckpt the trained adapters stay active (transport.WithAdapter)
        import transport as TR
        assert not (hasattr(st, 'iface') and st.iface.kind == 'seq'), 'transport + seq adapters is not supported'
        tr = TR.Transport(rig, a.cache, g, stems, sp['train'], a.transport, a.tr_slo, a.tr_holes, None if a.tr_shole < 0 else a.tr_shole, warp=a.tr_warp)
        hl = ('' if a.tr_holes == 'free' else (' holes=bg' if a.tr_shole < 0 else ' holes>%.2f' % a.tr_shole)) + ('' if a.tr_warp == 'block' else ' warp=' + a.tr_warp)
        kind = ('preview/%s' % a.transport) if a.tr_preview else 'transport/%s s_lo=%.2f%s%s' % (a.transport, a.tr_slo, hl, (' + ' + kind) if st is not None else '')
        st = TR.WithAdapter(tr, st) if st is not None else tr
    if a.carry:                                                                                # carrier tokens (dit_carry.py): the checkpoint is loaded after the parity check
        import dit_carry as DC
        st = DC.CarryArm(rig, a.cache, g, stems, sp['train']); kind = 'carry'
    def draw(x0, gen): return torch.cat([x0[:NC * P], st.xa], 0) if a.tr_preview else rig.sample(x0[:NC * P], gen, a.steps)      # armed state -> rows (NL P, 96)
    def own_D(ci):                                                                             # the field the arm injects by itself (90, 252, 2)
        if hasattr(st, 'memory'): return st.memory(ci)[1]
        if hasattr(st, 'field'): return st.field(ci)
        D = st.arm(ci); st.disarm(); return D
    dsrc = None
    if a.state_from:                                                       # the state comes from another model: an E0 Extract + Evolve
        import model as M
        assert st is not None, '--state-from needs a Render arm (--ckpt)'; ck = torch.load(a.state_from, map_location='cpu', weights_only=True); ca = ck['args']
        assert ca['source'] == 'h3ctx' and ca['split'] == 'id' and ca['layers'] == st.args['layers'] and ck['tc'] == NC, ca
        fe = ck.get('feat')                                                  # the input standardisation the state model was trained with (train_obj.py, from 2026-12-06); older checkpoints: the arm's own (same clips)
        def sfeat(it):
            xs_ = [x[it] for x in st.xs]
            return xs_ if fe is None else [((v * x.sd + x.mu) - mu.to(dev)) / sd.to(dev) for v, x, (mu, sd) in zip(xs_, st.xs, fe)]
        obj = ca['variant'] == 'obj'                                         # train_obj.py: one node per body; its token field = the body displacements on the tokens gt_field gives to that body
        if obj:
            import model_obj as MO, gen_dyn as GD
            netp = MO.ObjLPD(ck['dims'], ck['tc'], ca['dim'], 8, True, False, ca['step'], ca['k'], ca['hist'], 2, ca['dyn_layers'], mix=ca.get('mix', 'global'), geom=ca.get('geom', '2d'), grav=not ca.get('no_grav', False), inert=ca.get('inert', False), rad=ca.get('rad', False), geo_in=ca.get('geo_in', False), geo_aux=ca.get('geo_aux', False), modes=ca.get('modes', 1)).to(dev); fro = netp.dyn.frames(H3.TRO); assert not ca.get('geo_in', False), 'a --geo-in control cannot drive the Render (it reads simulator geometry)'
            assert H3.TRO % ca['step'] == 0, (H3.TRO, ca['step']); fa = torch.arange(1, H3.TRO + 1, device=dev); lo = fa // ca['step'] * ca['step']; wt = ((fa - lo).float() / ca['step'])[:, None, None]
            def obj_field(ci):
                it = torch.tensor([int(ci)], device=dev); Db = netp(sfeat(it), g['q'][it], g['qm'][it], g['tok'][it], H3.TRO, g['hist'][it] if ca['hist'] else None)[0][0]
                if Db.dim() == 4: Db = Db[int(netp.dyn.aux['logits'][0].argmax())]                                              # --modes: the hypothesis the scorer picks
                assert Db.shape == (len(fro), g['q'].shape[1], 2) and bool(torch.isfinite(Db).all()), Db.shape
                full = torch.cat([torch.zeros_like(Db[:1]), Db], 0); k0 = lo // ca['step']; Df = full[k0] + wt * (full[(k0 + 1).clamp(max=len(fro))] - full[k0])      # frames 1..90, linear between the predicted frames
                GD.gt_field(g, ci); own = GD._OWN[id(g)][0][int(ci)]; keep = (own >= 0) & g['qm'][int(ci)][own.clamp(min=0)]
                BODY.clear(); BODY[int(ci)] = Df * g['qm'][int(ci)][None, :, None].to(Df.dtype)                                    # (90, Q, 2) per body: the per-pixel warp moves bodies, not tokens
                return Df[:, own.clamp(min=0)] * keep[None, :, None].to(Df.dtype)
            BODY = {}
            @torch.no_grad()
            def body_src(ci):                                                # the predicted body displacements, with the same move / stay rule as the token field (--state-thr)
                if int(ci) not in BODY: obj_field(ci)
                Db = BODY[int(ci)]; return Db * (Db.norm(dim=-1).amax(0) > a.state_thr)[None, :, None].to(Db.dtype) if a.state_thr > 0 else Db
            if a.transport and a.tr_warp != 'block':
                assert a.tr_warp in ('pix', 'mix') and a.state_mix == 1.0 and not a.state_part, 'the per-pixel warp takes a predicted object state as it is (no --state-mix / --state-part), without depth scaling'
                tr.body_src = body_src
        else:
            assert not (a.transport and a.tr_warp != 'block'), 'the per-pixel warp needs an object state (per-body displacements); a token state has none'
            netp = M.LPD(ck['dims'], ck['tc'], ca['variant'], ca['dim'], 8, True, False, ca['step'], mix=ca.get('mix', 'global')).to(dev)
        netp.load_state_dict(ck['state']); netp.eval(); kind = kind + '<-' + ca['name'] + ('' if a.state_mix == 1.0 else ' x%.2f' % a.state_mix) + ((' part=' + a.state_part) if a.state_part else '') + ((' thr=%.2f' % a.state_thr) if a.state_thr > 0 else '')
        assert not a.state_part or (st.kind == 'gtd' and a.state_mix == 1.0), '--state-part needs an arm that injects the true field, without --state-mix'
        assert a.state_mix == 1.0 or st.kind == 'gtd', '--state-mix < 1 needs an arm that injects the true field'
        assert a.state_thr >= 0 and not (a.state_thr > 0 and (a.state_part or a.state_mix != 1.0)), '--state-thr is used alone'
        @torch.no_grad()
        def dsrc(ci):
            it = torch.tensor([int(ci)], device=dev); D = obj_field(ci) if obj else netp(sfeat(it), H3.TRO)[0][0]; assert D.shape == (H3.TRO, P, 2), D.shape
            if a.state_thr > 0: D = D * (D.norm(dim=-1).amax(0) > a.state_thr)[None, :, None].to(D.dtype)     # whole tokens: a token either keeps its full predicted track or stays
            if a.state_mix != 1.0: Dt = own_D(ci); assert Dt.shape == D.shape, Dt.shape; D = Dt + a.state_mix * (D - Dt)
            if a.state_part:
                Dt = own_D(ci); assert Dt.shape == D.shape, Dt.shape; mov = (Dt.norm(dim=-1).amax(0) > 0.25)[None, :, None]     # (1, 252, 1): tokens that truly move (> 0.25 token at some frame)
                D = torch.where(mov, D, Dt) if a.state_part == 'mov' else torch.where(mov, Dt, D)
            return D
        log('state from', a.state_from, '(%s) injected into the Render of %s' % (ca['name'], a.ckpt))
    if a.state_file:                                                       # the state was read inside H3 (dit_state.py --export): per-body displacements at a few frames, linear in between
        import gen_dyn as GD
        assert not a.state_from and st is not None and a.state_mix == 1.0 and not a.state_part and a.state_thr >= 0, '--state-file is used with a Render arm, without --state-from / --state-mix / --state-part'
        zf = np.load(a.state_file); fcl = [int(c) for c in zf['clips']]; ffr = [int(f) for f in zf['frames']]; FD = zf['D']; FM = None
        if a.state_gate == 'move': assert 'move' in zf.files, 'the state file has no move / stay output (train with dit_state.py --move-head)'; FM = zf['move']; assert FM.shape == FD.shape[:2] and bool(np.isfinite(FM).all()), FM.shape
        assert [str(s_) for s_ in zf['stems']] == [stems[c] for c in fcl] and set(idx) <= set(fcl), 'the state file is for other clips'
        assert ffr == sorted(set(ffr)) and ffr[0] >= 1 and H3.TRO - 4 <= ffr[-1] <= H3.TRO and FD.shape == (len(fcl), g['q'].shape[1], len(ffr), 2) and bool(np.isfinite(FD).all()), (ffr, FD.shape)
        kf = torch.tensor([0] + ffr, device=dev).float(); fa = torch.arange(1, H3.TRO + 1, device=dev).float(); j1 = torch.searchsorted(kf, fa).clamp(max=len(ffr)); j0 = j1 - 1; wt = ((fa - kf[j0]) / (kf[j1] - kf[j0]))[:, None, None]
        assert int(j0.min()) == 0 and float(wt.min()) > 0 and float(wt.max()) <= 1.0 + (H3.TRO - ffr[-1]) / (ffr[-1] - ffr[-2]), (float(wt.min()), float(wt.max()))     # past the last predicted frame: the last segment continued
        BODY = {}
        def obj_field(ci):
            Db = torch.from_numpy(FD[fcl.index(int(ci))]).to(dev).float().transpose(0, 1); full = torch.cat([torch.zeros_like(Db[:1]), Db], 0); Df = full[j0] + wt * (full[j1] - full[j0])      # (90, Q, 2), tokens
            if FM is not None: Df = Df * (torch.from_numpy(FM[fcl.index(int(ci))]).to(dev) > 0.5)[None, :, None].to(Df.dtype)                      # the state's own move / stay decision
            own = own_of(ci); keep = (own >= 0) & g['qm'][int(ci)][own.clamp(min=0)]
            BODY.clear(); BODY[int(ci)] = Df * g['qm'][int(ci)][None, :, None].to(Df.dtype)
            return Df[:, own.clamp(min=0)] * keep[None, :, None].to(Df.dtype)
        @torch.no_grad()
        def body_src(ci):
            if int(ci) not in BODY: obj_field(ci)
            Db = BODY[int(ci)]; return Db * (Db.norm(dim=-1).amax(0) > a.state_thr)[None, :, None].to(Db.dtype) if a.state_thr > 0 else Db
        if a.transport and a.tr_warp != 'block':
            assert a.tr_warp in ('pix', 'mix'), a.tr_warp; tr.body_src = body_src
        @torch.no_grad()
        def dsrc(ci):
            D = obj_field(ci); assert D.shape == (H3.TRO, P, 2), D.shape
            return D * (D.norm(dim=-1).amax(0) > a.state_thr)[None, :, None].to(D.dtype) if a.state_thr > 0 else D
        kind = kind + '<-file:' + os.path.basename(os.path.dirname(os.path.abspath(a.state_file))) + ((' thr=%.2f' % a.state_thr) if a.state_thr > 0 else '') + (' gate=move' if FM is not None else '')
        log('state from the file', a.state_file, '(step %s, ade68_c %s on its %d clips)' % (zf['step'], zf['ade68_c'], len(fcl)))

    # ---------------- parity with render.py
    rj = (os.path.dirname(os.path.abspath(a.ckpt)) if a.ckpt else a.r1 + '/base') + '/result.json'; par = None
    if os.path.exists(rj): par = parity(rig, st_ad, lat, mov, rj)                              # the adapters alone (no anchor): a transport arm without --ckpt = the base H3
    else: log('no parity check: %s does not exist (yet)' % rj)
    if a.parity_only:
        assert par is not None, 'parity-only run but %s is missing' % rj
        f = out + '/result.json'
        if os.path.exists(f):
            r = json.load(open(f)); r.setdefault('checks', {})['parity'] = par; json.dump(r, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f); log('parity added to', f)
        else: json.dump(par, open(out + '/parity.json', 'w'), indent=1); log('wrote', out + '/parity.json')
        log('RUN_DONE parity', a.arm); return

    WHO, EDIT = {}, {}; OWNM = os.environ.get('LPD_OWN', ''); assert OWNM in ('', 'mask16'), OWNM      # LPD_OWN=mask16: which tokens belong to a body comes from the FRAME-16 instance mask only (four_pick2.py), not from the dense field's ownership, which is built from what the material does afterwards
    if OWNM:
        a.own = OWNM; a.own_file = os.environ.get('LPD_OWN_FILE', DW + '/runs/lpd-four/pick30b_own16.npz'); kind = kind + ' own=mask16'      # recorded in result.json (args, kind): before 2026-12-12 07:30 the ownership mode was only in the job log
        _zo = np.load(a.own_file); _oc = [int(c) for c in _zo['clips']]; _oo = _zo['own16']
    DROPF = None; _df = os.environ.get('LPD_DROP_FILE', '')              # LPD_DROP_FILE=<json {'drop': {clip: [token, ...]}}> (2026-12-12, own16 diagnostic): these frame-16 tokens get NO carrier; the written field D and every other token are unchanged
    if _df:
        assert a.carry and not a.event_edit and not a.state_none, 'LPD_DROP_FILE: a carrier arm with a state, without --event-edit'
        _dj = json.load(open(_df)); DROPF = {int(k): sorted(set(int(x) for x in v)) for k, v in _dj['drop'].items()}; a.drop_file = _df; a.drop_tag = str(_dj.get('tag', '')); kind = kind + ' drop=' + os.path.basename(_df)
    def own_of(ci):
        import gen_dyn as GD
        if OWNM: return torch.from_numpy(_oo[_oc.index(int(ci))].astype(np.int64)).to(dev)
        GD.gt_field(g, ci); return GD._OWN[id(g)][0][int(ci)]
    if a.state_none:
        assert a.carry and dsrc is None and not a.event_edit, '--state-none is the carrier LoRA alone'
        def dsrc(ci): return torch.zeros(H3.TRO, P, 2, device=dev)
        kind = kind + ' nostate'
    if a.event_edit in ('drop', 'stay', 'avoid', 'avoid2', 'pin'):
        import gen_dyn as GD
        assert dsrc is None and st is not None and a.carry and a.edit_file, '--event-edit drop / stay / avoid: a carrier arm with the TRUE field and --edit-file'
        EVS = {int(c['ci']): c for c in json.load(open(a.edit_file))['clips']}
        def choose(ci):                                                      # ONE event per clip: a mask-confirmed contact whose target and striker both own tokens, the largest peak displacement
            own = own_of(ci); nt = lambda b: int((own == b).sum())
            ev = [e for e in EVS[int(ci)]['events'] if e['contact'] == 'mask' and e['striker'] >= 0 and nt(e['target']) > 0 and nt(e['striker']) > 0]
            return (max(ev, key=lambda e: e['peak']) if ev else None), own
        @torch.no_grad()
        def dsrc(ci):
            D0 = own_D(ci).clone(); assert D0.shape == (H3.TRO, P, 2), D0.shape; e, own = choose(ci); e = e if (e is not None or a.event_edit != 'pin') else dict(target=-2, striker=-2, onset=4, peak=0.0, later_struck=[]); assert e is not None, 'clip %d has no usable event: restrict the run with LPD_CLIPS' % ci
            T = own == e['target']; S = own == e['striker']; L = torch.zeros_like(T)
            for b in e['later_struck']: L |= own == b
            D = D0.clone(); who = D0.clone(); extra = {}
            if a.event_edit == 'pin':                                            # control: a static body that nothing ever covers is carried AT ITS PLACE (how much does a carrier at rest pin the picture by itself?)
                Bd = EVS[int(ci)]['bodies']; cand = [(int((own == int(b)).sum()), int(b)) for b, r in Bd.items() if r.get('clear') and int((own == int(b)).sum()) > 0]; assert cand, 'clip %d has no clear static body with tokens' % ci
                pb = max(cand)[1]; T = own == pb; who[:, T] = 1.0; D[:, T] = 0; e = dict(e, target=pb, striker=-1, onset=4, later_struck=[]); S = torch.zeros_like(T); L = torch.zeros_like(T); extra = dict(pinned=pb)
            elif a.event_edit == 'avoid2':                                       # the consistent version: the striker stops 2 frames before the target's FINE start (COM > 0.05 token), and every class-2 body that starts after that stays
                Bd = EVS[int(ci)]['bodies']; o5 = Bd[str(e['target'])].get('onset005', -1); ts = max((o5 if o5 > 0 else int(e['onset'])) - 2, 1); fz = [int(b) for b, r in Bd.items() if r['cls'] == 2 and int(b) not in (e['target'], e['striker']) and (r.get('onset005', -1) > ts or (r.get('onset005', -1) < 0 and r['onset'] > ts))]
                L = torch.zeros_like(T)
                for b in fz: L |= own == b
                D[ts:, S] = D0[ts - 1, S][None]; D[:, T] = 0; D[:, L] = 0; extra = dict(stop=ts, frozen=fz, target_onset005=o5)
            elif a.event_edit == 'drop': who[:, T] = 0                           # the target loses its carriers, nothing else changes
            elif a.event_edit == 'stay': D[:, T] = 0                           # the target is carried AT ITS PLACE while the striker keeps its true path (physically inconsistent on purpose)
            elif a.event_edit == 'avoid': ts = max(int(e['onset']) - 6, 1); D[ts:, S] = D0[ts - 1, S][None]; D[:, T] = 0; D[:, L] = 0      # the striker stops before the contact; the target and everything struck later stay
            WHO[int(ci)] = who; EDIT[int(ci)] = dict(mode=a.event_edit, target=int(e['target']), striker=int(e['striker']), onset=int(e['onset']), later_struck=[int(b) for b in e['later_struck']], target_tokens=int(T.sum()), striker_tokens=int(S.sum()), later_tokens=int(L.sum()),
                                                     target_carried=int((T & (who.norm(dim=-1).amax(0) > 0.25)).sum()), target_peak_written=float(D[:, T].norm(dim=-1).max()) if bool(T.any()) else 0.0, **extra)
            return D
        kind = kind + ' edit=' + a.event_edit; log('EVENT EDIT %s: one event per clip (%s), carriers selected from the original true field' % (a.event_edit, a.edit_file))
    if a.event_edit in ('freeze', 'delay'):
        import gen_dyn as GD
        assert dsrc is None and st is not None, '--event-edit edits the TRUE field of a state arm (no --state-from / --state-file)'
        @torch.no_grad()
        def dsrc(ci):
            D = own_D(ci).clone(); assert D.shape == (H3.TRO, P, 2), D.shape; GD.gt_field(g, ci); own = GD._OWN[id(g)][0][int(ci)]; trg = (own >= 0) & (g['cls'][int(ci)][own.clamp(min=0)] == 2)
            if a.event_edit == 'freeze': D[:, trg] = 0
            else: sh = 16; D[sh:, trg] = D[:H3.TRO - sh, trg].clone(); D[:sh, trg] = 0
            return D
        kind = kind + ' edit=' + a.event_edit; log('EVENT EDIT %s: the struck bodies (cls 2) of every clip, the rest of the true field unchanged' % a.event_edit)
    if a.carry:
        cck = st.load(a.carry); st.pred = dsrc is not None; kind = kind + ':%s(%s)' % (cck['args']['name'], cck['args']['arm'])
    if a.lora:                                                             # LoRA on H3 (lora_render.py), injected only now: the parity above is the base model's
        import lora_render as LR
        lck = LR.load(rig.T, a.lora); la = lck['args']; kind = kind + ' +lora:%s(%s)' % (la['name'], la['arm'])
        if la['arm'] == 'bridge':
            assert a.transport == 'com' and (a.tr_warp == la['warp'] or la['warp'] == 'xg' or (la['warp'] == 'pix' and a.tr_warp == 'mix')) and not a.ckpt and not a.tr_preview, 'a bridge LoRA is for --transport com with the warp it was trained with (xg: any; a pix LoRA may be tried on mix), without other adapters'
            if a.steps == la['sample_steps']: assert abs(LR.sigma_star(a.tr_slo, a.steps) - lck['sigma_star']) < 1e-6, ('the LoRA was trained for another anchor threshold', a.tr_slo, lck['sigma_star'])
            else: log('NOTE: %d sampling steps, the LoRA was trained for %d (sigma* differs): smoke only' % (a.steps, la['sample_steps']))
        elif la['arm'] == 'read':                                          # adaptive transport: the preview is read by the trained input layer, nothing is anchored
            assert a.transport == 'com' and a.tr_warp == la['warp'] and not a.ckpt and not a.tr_preview and st is tr, 'a read LoRA is for --transport com with the warp it was trained with, without other adapters'
            rd_ = lck['reader']; arm0 = tr.arm
            def arm_read(ci, D=None): Dr = arm0(ci, D); rd_.set(tr.xa.float(), tr.m); rig.anchor = None; return Dr
            def disarm_read(): rd_.clear(); rig.anchor = None
            tr.arm, tr.disarm = arm_read, disarm_read
        else: assert not a.transport and not a.ckpt, 'a ctrl LoRA is sampled without transport / adapters'

    # ---------------- samples file (resumable: a clip whose rows are already there is not sampled again)
    shp = (len(idx), NL, P, 96) if a.nsamp == 1 else (len(idx), a.nsamp, NL, P, 96); fs = out + '/samples.npy'; ft = '%s/samples.s%d.n%d.k%d.tmp' % (out, a.steps, len(idx), a.nsamp)
    if os.path.exists(ft):
        mm = np.lib.format.open_memmap(ft, mode='r+'); assert mm.shape == shp and mm.dtype == np.float32, (mm.shape, shp); log('resuming from', ft)
    else: mm = np.lib.format.open_memmap(ft, mode='w+', dtype=np.float32, shape=shp)

    sheet_ids = []
    for s_ in sorted(set(scene[i] for i in idx)):
        sheet_ids.append(next(i for i in idx if scene[i] == s_))
    sheet_ids = sheet_ids[:8]; cells = {}
    has_dyn = lambda ci: bool(((g['cls'][ci] > 0) & g['qm'][ci]).any())
    cf_ids = [ci for ci in idx if has_dyn(ci)][:a.ncf] if (st is not None and st.kind in ('gtd', 'lpd') and dsrc is None) else []
    log('arm %s (%s): %d clips, %d steps, %d sample(s) per clip, counterfactual clips %d, sheet clips %s' % (a.arm, kind, len(idx), a.steps, a.nsamp, len(cf_ids), sheet_ids))

    recs, recs_real, per_clip, checks = [], [], [], {}; FG = {k: [] for k in ('v', 'm', 'vr', 'mr')}; DS = []; adh = np.zeros(10); cf = []
    lat_by, psnr_by, nsampled = [], [], 0
    for i, ci in enumerate(idx):
        tc = time.time(); stem = stems[ci]; x0 = lat(ci); Pb, okb = Pall[off[ci]:off[ci + 1]], okall[off[ci]:off[ci + 1]]; refs = refs_of(stem); mk = mov(ci)
        fr_real = rig.decode(x0); Fr = field(fr_real); rr = clip_rec(stem, Fr, refs, Pb, okb); recs_real.append(rr)
        if i == 0:                                                                     # the decode itself: against the clip file
            ps = psnr_frames(fr_real, CL.read_frames(stem)); checks['vae_recon_psnr'] = dict(clip=stem, mean=float(ps.mean()), min=float(ps.min()))
            log('check: VAE decode of the real latents vs the clip file: PSNR mean %.2f min %.2f dB' % (ps.mean(), ps.min()))
            assert ps.mean() > 22.0, 'decoded real latents do not look like the clip (PSNR %.1f dB): unpatchify / decode is wrong' % ps.mean()
        Dd = (dsrc(ci) if dsrc is not None else own_D(ci)) if st is not None else None; Wd = WHO.pop(int(ci), None); carried = None
        if DROPF is not None and Dd is not None and DROPF.get(int(ci)):
            assert Wd is None and max(DROPF[int(ci)]) < P; Wd = Dd.clone(); Wd[:, torch.as_tensor(DROPF[int(ci)], device=Wd.device, dtype=torch.long)] = 0     # the dropped tokens are not selected as carriers (as --event-edit drop does for one target)
        if a.carry and Dd is not None:                                          # which bodies actually get carrier tokens (selection = tokens that move > 0.25 token in the selecting field)
            import gen_dyn as GD
            own_ = own_of(ci); sel_ = (Wd if Wd is not None else Dd).norm(dim=-1).amax(0) > 0.25
            carried = dict(tokens=int(sel_.sum()), bodies={str(int(b)): int(((own_ == b) & sel_).sum()) for b in own_[sel_].unique().tolist() if b >= 0}, peak={str(int(b)): float(Dd[:, own_ == b].norm(dim=-1).max()) for b in own_[sel_].unique().tolist() if b >= 0})
        if carried is not None and DROPF is not None: carried['dropped_tokens'] = len(DROPF.get(int(ci), [])); carried['tokens_before_drop'] = int((Dd.norm(dim=-1).amax(0) > 0.25).sum())
        for k in range(a.nsamp):
            row = mm[i] if a.nsamp == 1 else mm[i, k]; x0c = x0.view(NL, P, 96)[:NC].cpu().numpy()
            if bool(np.any(row[-1] != 0)) and np.array_equal(row[:NC], x0c): x = torch.from_numpy(np.array(row)).to(dev).view(NL * P, 96)
            else:
                gen = torch.Generator(device=dev); gen.manual_seed(SEED0 + ci + 100000 * k)
                if st is not None: st.arm(ci, D=Dd if dsrc is not None else None, **({'who': Wd} if Wd is not None else {}))
                x = draw(x0, gen)
                if st is not None: st.disarm()
                row[:] = x.view(NL, P, 96).cpu().numpy(); nsampled += 1
            fr = rig.decode(x); F = field(fr); rec = clip_rec(stem, F, refs, Pb, okb); recs.append(rec)
            e = (x - x0)[NC * P:].square().mean(-1).view(NFU, P); pf = psnr_frames(fr[17:], fr_real[17:]); pc = psnr_frames(fr[:17], fr_real[:17])
            lat_by.append(e.mean(1).cpu().numpy()); psnr_by.append(pf)
            ms, mr_ = motion_summary([rec]), motion_summary([rr])
            pcr = dict(ci=ci, stem=stem, scene=scene[ci], k=k, latent_all=float(e.mean()), latent_mov=float(e[mk].mean()) if bool(mk.any()) else None, latent_rest=float(e[~mk].mean()),
                       psnr=float(pf.mean()), psnr_ctx_min=float(pc.min()), seam=F['seam'], seam_real=Fr['seam'],
                       tok_epe4_sim=ms['tok_sim'].get('all', {}).get('epe4'), tok_speed_ratio_sim=ms['tok_sim'].get('all', {}).get('speed_ratio'), tok_cos_sim=ms['tok_sim'].get('all', {}).get('cos'),
                       obj_ade=ms['obj']['raw'].get('ade'), obj_fde=ms['obj']['raw'].get('fde'), obj_pre=ms['obj']['raw'].get('pre'), obj_post=ms['obj']['raw'].get('post'),
                       obj_ade_zero=ms['obj']['zero'].get('ade'), path_ratio=ms['path_ratio']['median'], flags=ms['flags'],
                       real_tok_epe4_sim=mr_['tok_sim'].get('all', {}).get('epe4'), real_obj_ade=mr_['obj']['raw'].get('ade'), real_path_ratio=mr_['path_ratio']['median'], mass=mass(F), mass_real=mass(Fr))
            if Dd is not None:
                ad = adherence(F, Dd.cpu().numpy()); adh += ad; pcr['adherence'] = adh_summary(ad)
            if carried is not None: pcr['carried'] = carried
            if int(ci) in EDIT: pcr['edit'] = EDIT[int(ci)]
            per_clip.append(pcr)
            if k == 0:
                FG['v'].append(F['v']); FG['m'].append(F['m']); FG['vr'].append(Fr['v']); FG['mr'].append(Fr['m'])
                if Dd is not None: DS.append(np.concatenate([np.zeros((1, P, 2), np.float32), Dd.cpu().numpy()], 0)[[t - 16 for t in TFS[K0:]]])
                if ci in sheet_ids: cells[ci] = ('%s  %s' % (scene[ci], stem), half(fr_real), half(fr))
                if ci in cf_ids:                                                       # counterfactual states, the same noise
                    c = dict(ci=ci, stem=stem, mass={'1': mass(F)}, body_len={'1': {o['b']: o['path_len'] for o in rec['obj'] if o['gt_disp'] > 0.5}})
                    for sc_ in (0.0, 1.5):
                        gen = torch.Generator(device=dev); gen.manual_seed(SEED0 + ci); D2 = Dd * sc_; st.arm(ci, D=D2); x2 = draw(x0, gen); st.disarm()
                        F2 = field(rig.decode(x2)); r2 = clip_rec(stem, F2, refs, Pb, okb); key = '%g' % sc_
                        c['mass'][key] = mass(F2); c['body_len'][key] = {o['b']: o['path_len'] for o in r2['obj'] if o['gt_disp'] > 0.5}
                        c['tok_sim_' + key] = CE.agg_tok([r2], 'gen', 'raw', 'sim').get('all'); c['obj_ade_' + key] = motion_summary([r2])['obj']['raw'].get('ade')
                        if sc_ > 0: c['adh_sums_' + key] = adherence(F2, D2.cpu().numpy()).tolist()
                        c['latent_diff_' + key] = float((x2 - x)[NC * P:].square().mean())       # 0 = the sample ignores the change of the state
                    cf.append(c)
        mm.flush()
        if i % 5 == 0 or i + 1 == len(idx):
            log('clip %d/%d %s %.0fs | latent %.4f psnr %.2f | obj ADE %s (real %s) | tok EPE4 %s' % (i + 1, len(idx), stem, time.time() - tc, pcr['latent_all'], pcr['psnr'],
                pcr['obj_ade'], pcr['real_obj_ade'], pcr['tok_epe4_sim']))
        if i == 0:                                                                     # the context latents are identical by construction; this only tells
            checks['ctx_psnr_min_first_clip'] = pcr['psnr_ctx_min']                    # whether the VAE decodes the context chunk independently of the future
            log('check: context frames of the sample vs the decoded real context: min PSNR %.1f dB%s' % (pcr['psnr_ctx_min'], '' if pcr['psnr_ctx_min'] > 40 else
                '  (NOT identical: the decoder mixes the future into the context frames; field rows 0..3 then differ slightly between sample and real)'))
    mm.flush(); del mm; os.replace(ft, fs)

    # ---------------- aggregates
    lb = np.stack(lat_by); pb = np.stack(psnr_by); mean_of = lambda key: fnum(float(np.mean([p[key] for p in per_clip if p[key] is not None]))) if any(p[key] is not None for p in per_clip) else None
    agg = motion_summary(recs); real = motion_summary(recs_real)
    agg['latent'] = dict(all=mean_of('latent_all'), mov=mean_of('latent_mov'), rest=mean_of('latent_rest'), by_latent=[float(x) for x in lb.mean(0)])
    agg['psnr'] = dict(mean=float(pb.mean()), frames_17_33=float(pb[:, :17].mean()), frames_34_67=float(pb[:, 17:51].mean()), frames_68_106=float(pb[:, 51:].mean()),
                       by_frame=[round(float(x), 3) for x in pb.mean(0)], ctx_min=float(min(p['psnr_ctx_min'] for p in per_clip)))
    for d_, key in ((agg, 'seam'), (real, 'seam_real')):
        d_['seam'] = {q: float(np.median([p[key][q] for p in per_clip])) for q in ('seam_mae', 'gen_step_med', 'ctx_step_med', 'ratio')}; d_['seam']['ratio_p90'] = float(np.percentile([p[key]['ratio'] for p in per_clip], 90))
    agg['mass'] = mean_of('mass'); real['mass'] = mean_of('mass_real')
    if st is not None: agg['adherence'] = adh_summary(adh)
    # the decoded-real field against the existing labels_dis (made from the clip file): how much the VAE round trip changes the measurement
    checks['real_field_vs_labels_dis'] = real['tok_dis'].get('all'); checks['parity'] = par
    if a.transport: checks['transport'] = st.stats()
    if a.carry: checks['carry'] = st.stats(); assert a.state_none or checks['carry']['forwards_with_carriers'] > 0, 'no forward ran with carrier rows'
    per_scene = {s_: dict(n=len([1 for i in idx if scene[i] == s_]), gen=motion_summary(recs, [stems[i] for i in idx if scene[i] == s_]), real=motion_summary(recs_real, [stems[i] for i in idx if scene[i] == s_]))
                 for s_ in sorted(set(scene[i] for i in idx))}
    cfs = None
    if cf:
        def ratios(key, num):
            x = [c[key][num] / c[key]['1'] for c in cf if c[key]['1'] > 1.0]; return dict(n=len(x), median=float(np.median(x)) if x else None, ratio_of_means=fnum(sum(c[key][num] for c in cf) / max(1e-9, sum(c[key]['1'] for c in cf))))
        def bl(num):
            x = [c['body_len'][num][b] / v for c in cf for b, v in c['body_len']['1'].items() if v > 0.5 and b in c['body_len'][num]]; return dict(n=len(x), median=float(np.median(x)) if x else None)
        a15 = np.sum([c['adh_sums_1.5'] for c in cf], 0)
        cfs = dict(clips=[c['ci'] for c in cf], mass_mean={k_: float(np.mean([c['mass'][k_] for c in cf])) for k_ in ('0', '1', '1.5')}, mass_ratio_0=ratios('mass', '0'), mass_ratio_1p5=ratios('mass', '1.5'),
                   body_path_ratio_0=bl('0'), body_path_ratio_1p5=bl('1.5'), adherence_1p5_to_own_state=adh_summary(a15),
                   obj_ade={k_: fnum(float(np.mean([c['obj_ade_' + k_] for c in cf if c.get('obj_ade_' + k_) is not None]))) if any(c.get('obj_ade_' + k_) is not None for c in cf) else None for k_ in ('0', '1.5')},
                   latent_diff={k_: float(np.mean([c['latent_diff_' + k_] for c in cf])) for k_ in ('0', '1.5')}, per_clip=cf,
                   note="same noise, D' = 0 and 1.5 D injected (Z unchanged); mass = sum over rows >= 4 and tokens of |v|; ratios against the 1 x sample; body path = length of the followed path of GT-moving bodies")
    for c in cf: c['body_len'] = {k_: {str(b): v for b, v in d_.items()} for k_, d_ in c['body_len'].items()}
    np.savez_compressed(out + '/fields.tmp.npz', clips=np.array(idx), stems=np.array([stems[i] for i in idx]), v=np.stack(FG['v']), m=np.stack(FG['m']), v_real=np.stack(FG['vr']), m_real=np.stack(FG['mr']),
                        **({'D_state': np.stack(DS).astype(np.float32), 'D_frames': np.array([t - 16 for t in TFS[K0:]])} if DS else {}))
    os.replace(out + '/fields.tmp.npz', out + '/fields.npz')
    order = [ci for ci in sheet_ids if ci in cells]
    if order: write_sheet(out + '/sheet.mp4', [cells[ci] for ci in order])
    res = dict(name=a.arm, kind=kind, args=vars(a), r1_args=st.args if st else None, n_clips=len(idx), clips=idx, steps=a.steps, seed_rule='424243 + clip index + 100000 k', sampled_now=nsampled,
               sha256={os.path.basename(p): sha(p) for p in (CORR + '/corr_eval.py', CORR + '/label_base.py', LB.PL.__file__, HERE + '/h3rig.py', HERE + '/sample.py')},
               checks=checks, agg=agg, real=real, per_scene=per_scene, counterfactual=cfs, per_clip=per_clip, sheet_clips=order,
               sec=round(time.time() - t0), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    json.dump(res, open(out + '/result.tmp.json', 'w'), indent=1, default=float); os.replace(out + '/result.tmp.json', out + '/result.json')
    o_ = agg['obj']['raw']; ro = real['obj']['raw']
    log('RESULT %s: latent all %.4f mov %s | PSNR %.2f | token EPE4 vs sim %.4f (real %.4f) speed ratio %.3f (real %.3f) | object ADE %s FDE %s (real ADE %s; zero %s) | path ratio %s (real %s) | flags %s%s' % (
        a.arm, agg['latent']['all'], agg['latent']['mov'], agg['psnr']['mean'], agg['tok_sim']['all']['epe4'], real['tok_sim']['all']['epe4'], agg['tok_sim']['all']['speed_ratio'], real['tok_sim']['all']['speed_ratio'],
        o_.get('ade'), o_.get('fde'), ro.get('ade'), agg['obj']['zero'].get('ade'), agg['path_ratio']['median'], real['path_ratio']['median'], json.dumps(agg['flags']),
        ' | adherence %s' % json.dumps(agg['adherence']) if st is not None else ''))
    if cfs: log('COUNTERFACTUAL %s: mass ratio 0x %s 1.5x %s | body path ratio 0x %s 1.5x %s' % (a.arm, json.dumps(cfs['mass_ratio_0']), json.dumps(cfs['mass_ratio_1p5']), json.dumps(cfs['body_path_ratio_0']), json.dumps(cfs['body_path_ratio_1p5'])))
    log('RUN_DONE', a.arm)


if __name__ == '__main__':
    main()
