#!/usr/bin/env python3
"""simgt_labels.py [SCENE ...] -- simulator ground-truth motion labels for the mt3 subset clips (all 4 cameras of every run), streamed from the
HF segmentation shards (nothing but the result is stored).

Why object-level: this version does not read the depth videos (they hold all 150 frames, but the uint16 scale differs per file and must be
calibrated; an earlier note here said 3 frames, which was wrong). What is exact per
frame: the instance segmentation (150 PNGs per camera) and every object's centre of mass (COM) in camera coordinates (physics <cam>_com.npz).
GT motion of a token = the image motion of the COM of the moving object(s) covering it = the silhouette motion the v1 labeler anchored small
objects to ('anchor = blob centroid track'). Rotation about the COM (rolling texture, toppling blocks around their own centre) is not in it.

Object identity (IMPORTANT): no colour table can be trusted to link a physics row to its rendered mask. The physics npz rows are per
segmentation colour (props are several meshes, one colour each: an armchair = back / seat / sides; parts of one body share its COM track), and
their 'segmentation_colors' equal the render colours in some runs (billiards_452790ee_1448) and are permuted in others (..._1450: the npz colour
of a moving ball is a static bumper in the PNG); joining via static.json prim_path -> the render's raw.json fixes 1450 but breaks 1448. So every
mask colour is matched by TRAJECTORY (match_colors): it goes to the moving row whose projected COM track explains the mask's centroid track up to
a constant offset (the part's place on the body), residual <= 25 px (1080p) or 0.25 x the offset, offset <= max(30, 1.5 sqrt(px)). Many colours
may go to one row (the parts of a body). Masks that visibly move but are explained by no moving row are counted in the QA (they stay static).
Projection: u = ax * x / -z + bx, v = ay * y / -z + by (USD camera, y up). Start: the camera JSON (square pixels ax = -ay = focal_length[0] * 1920,
(bx, by) = principal_point * (1920, 1080)); it is right in some runs and ~6-7 % off in others, so solve() alternates matching and a square-pixel
least-squares refit (f, bx, by) on colours that sit on their body's COM (offset <= 15 px), kept if plausible (f within 0.7-1.4 x JSON, principal
point within 15 % of the frame); the final match uses the refitted camera.

Geometry and timing = prep_nv_clips.py: content frame of latent k = clip frame tf(k) = source frame src[tf(k)], src = the mapping the set declares
(nvtime.py: legacy near24 = 24 fps timeline, nearest source frame, window centred; seq30 = consecutive source frames; set = $NV_SET or the parent of the output dir), the clip
= cover-resize to 683 x 384 + crop x 5..677. Row k (transition latent k -> k + 1, k = 0..30), per token p:
  object o moves on row k if |d_o| per 4 clip frames > 0.06 token, d_o = (proj(COM_o, src[tf(k+1)]) - proj(COM_o, src[tf(k)])) in clip px / 32
  cnt[o, p] = pixels of o's mask at frame src[tf(k)] in token p (mask mapped to the clip with INTER_NEAREST)
  m = moving-object pixels >= 16 (v1's NMIN); v = pixel-weighted mean d_o over the moving objects in the token; nvalid = min(16, ceil(px / 64));
  obj = the moving object (physics row) with most pixels (-1 none).
Writes data/nvsynth/mt3sub/simgt_allcam/<stem>.npz: '<cam>|v' (31, 252, 2) f32 (dx, dy) tokens, '<cam>|m', '<cam>|nvalid', '<cam>|obj',
'<cam>|unk', '<cam>|src' (see labels()), '<cam>|owner' (physics row matched to each palette colour, -1 none), '<cam>|offset' / '<cam>|resid'
(px), '<cam>|calib' (ax, bx, ay, by); QA per run and camera in simgt_allcam/_log/<scene>[.part<i>].jsonl."""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, time, math
import numpy as np, cv2
cv2.setNumThreads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import hfnv, nvtime as NT
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'; META = os.environ.get('NV_META', DW + '/data/nvsynth/meta'); OUT = os.environ.get('NV_SIMGT_OUT', DW + '/data/nvsynth/mt3sub/simgt_allcam')
RUNS = os.environ.get('NV_RUNS', DW + '/data/nvsynth/mt3sub/runs.txt'); LOGD = os.environ.get('NV_SIMGT_LOG', '_log')   # env overrides: another set (data/nvsynth/nvx)
WR, HR, NF, FPS, SFPS, H, W, TOK, GH, GW = 1920, 1080, 107, 24.0, 30.0, 384, 672, 32, 12, 21; P = GH * GW; NR = 31; TAU = 0.06; NMIN = 16
RTOL, MOVE_M, MINPX = 25.0, 0.01, 50
OFF = [0, 4, 8, 12, 16]; tf = lambda k: 17 * (k // 5) + OFF[k % 5]
S_ = max(W / WR, H / HR); NW, NH = int(round(WR * S_)), int(round(HR * S_)); X0, Y0 = (NW - W) // 2, (NH - H) // 2; SX, SY = NW / WR, NH / HR


SET = os.environ.get('NV_SET', os.path.dirname(os.path.abspath(OUT)))   # the set the labels belong to: its time.json decides the clip frames (nvtime.py)
def src_index(n_src=150): return NT.src_index(SET, n_src)
SRC = src_index(); CF = [SRC[tf(k)] for k in range(NR + 1)]; NEED = set(CF)
YI, XI = np.mgrid[0:NH, 0:NW]; YS, XS = YI.astype(np.float64), XI.astype(np.float64); TI = (np.arange(H)[:, None] // TOK) * GW + np.arange(W)[None, :] // TOK
QPX = 1.0 / SX   # one pixel of the 683 x 384 mask in 1080p px (2.8)


def frame_stats(png, colors):
    """-> per palette colour (count in 1080p-equivalent px, mean x, mean y in 1080p px, touches border), token pixel counts (n_col, P) on the
    clip grid, and the bounding-box centre (n_col, 2) in 1080p px. The mask is first nearest-resized to the uncropped clip scale (683 x 384:
    colours stay exact), then mapped (8x fewer pixels). The box separates a moving mask from a static surface that moving objects partly cover:
    occlusion inside a surface shifts its visible centroid but not its extent (the ramp of rolling_ramp_objects, seen from TopDown)."""
    im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if im.ndim == 2 or im.shape[2] == 3: im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA if im.ndim == 2 else cv2.COLOR_BGR2BGRA)
    sm = np.ascontiguousarray(cv2.resize(im, (NW, NH), interpolation=cv2.INTER_NEAREST))
    c = sm.view(np.uint32)[..., 0]                                                       # little-endian BGRA bytes -> A<<24 | R<<16 | G<<8 | B
    col = colors.astype(np.uint32); cc = (col[:, 3] << 24) | (col[:, 0] << 16) | (col[:, 1] << 8) | col[:, 2]
    order = np.argsort(cc); cs = cc[order]
    pos = np.clip(np.searchsorted(cs, c), 0, len(cs) - 1); idx = np.where(cs[pos] == c, order[pos], -1).astype(np.int32)
    n = len(colors); b = idx.ravel() + 1
    cnt = np.bincount(b, minlength=n + 1)[1:]; sx = np.bincount(b, XS.ravel(), n + 1)[1:]; sy = np.bincount(b, YS.ravel(), n + 1)[1:]
    edge = np.zeros(n, bool)
    for e in (idx[0], idx[-1], idx[:, 0], idx[:, -1]):
        u = np.unique(e); edge[u[u >= 0]] = True
    crop = idx[Y0:Y0 + H, X0:X0 + W]; ok = crop >= 0
    tcnt = np.bincount(crop[ok] * P + TI[ok], minlength=n * P).reshape(n, P).astype(np.int32)
    with np.errstate(invalid='ignore', divide='ignore'): mx, my = (sx / cnt + 0.5) / SX - 0.5, (sy / cnt + 0.5) / SY - 0.5
    cx = np.bincount(b * NW + XI.ravel(), minlength=(n + 1) * NW).reshape(n + 1, NW)[1:] > 0     # columns / rows each colour occupies
    cy = np.bincount(b * NH + YI.ravel(), minlength=(n + 1) * NH).reshape(n + 1, NH)[1:] > 0
    bx = (cx.argmax(1) + NW - 1 - cx[:, ::-1].argmax(1)) / 2.0; by = (cy.argmax(1) + NH - 1 - cy[:, ::-1].argmax(1)) / 2.0
    box = np.where((cnt > 0)[:, None], np.c_[(bx + 0.5) / SX - 0.5, (by + 0.5) / SY - 0.5], np.nan)
    return cnt / (SX * SY), mx, my, edge, tcnt, box


def projection(cam_json):
    fx, fy = cam_json['focal_length']; cx, cy = cam_json['principal_point']; return np.array([fx * WR, cx * WR, -fx * WR, cy * HR])


def project(com, J):
    z = np.minimum(com[..., 2], -1e-3); return np.stack([J[0] * com[..., 0] / -z + J[1], J[2] * com[..., 1] / -z + J[3]], -1)


def _tracks(com, st):
    cnt = np.stack([s[0] for s in st], 1); cen = np.stack([np.c_[s[1], s[2]] for s in st], 1); edge = np.stack([s[3] for s in st], 1)   # (ncol, F[, 2])
    c = com[:, CF]; front = c[..., 2] < -0.05; moving = (np.linalg.norm(c - c[:, :1], axis=-1).max(1) > MOVE_M) & front.any(1)
    return cnt, cen, edge, c, front, moving


def match_colors(com, st, J):
    """palette colour (mask) -> the moving physics row whose projected COM explains the mask's centroid track up to a constant offset (the
    mask is a mesh part of a rigid body: props are several meshes, one colour each; npz rows are per colour, parts of one body share its COM
    track). For colour j and moving row i, frames = mask > 50 px (unclipped frames if >= 3), row in front of the camera with its COM projected
    inside the image; diff = centroid_j - proj_i; o = median(diff); r = median |diff - o|; spread = median distance of the row's projected track
    from its median position. Admissible if >= 3 frames, |o| <= min(300, max(30, 1.5 sqrt(px))), r <= max(RTOL, 0.1 |o|), and the mask moves WITH
    the row: r <= 0.35 spread (a static mask leaves r ~ spread), or, when the row barely moves there (spread < 5 px), |o| <= 30 px.
    The colour goes to the admissible row with the least r + 0.2 |o|.
    -> owner (ncol,) row or -1, off (ncol,) |o| px, res (ncol,) r px"""
    cnt, cen, edge, c, front, moving = _tracks(com, st); ncol = cnt.shape[0]; pj = project(c, J)
    inside = (pj[..., 0] > 0) & (pj[..., 0] < WR) & (pj[..., 1] > 0) & (pj[..., 1] < HR)
    owner = np.full(ncol, -1); off = np.full(ncol, np.nan); res = np.full(ncol, np.nan)
    rows = np.nonzero(moving)[0]
    for j in range(ncol):
        vis = cnt[j] > MINPX
        if vis.sum() < 3: continue
        best = None
        for i in rows:
            v = vis & front[i] & inside[i]; cl = v & ~edge[j]; use = cl if cl.sum() >= 3 else v
            if use.sum() < 3: continue
            d = cen[j][use] - pj[i][use]; o = np.median(d, 0); r = float(np.median(np.linalg.norm(d - o, axis=1))); no = float(np.linalg.norm(o))
            spread = float(np.median(np.linalg.norm(pj[i][use] - np.median(pj[i][use], 0), axis=1)))   # how far the row's track moves in these frames
            if no > min(300.0, max(30.0, 1.5 * math.sqrt(float(np.median(cnt[j][use]))))) or r > max(RTOL, 0.1 * no): continue
            if spread >= 5.0 and r > 0.35 * spread: continue        # the mask must move WITH the row (a static mask leaves r ~ spread)
            if spread < 5.0 and no > 30.0: continue                 # a row that barely moves here: only a mask on its COM is attributable
            sc = r + 0.2 * no
            if best is None or sc < best[0]: best = (sc, i, no, r)
        if best: owner[j], off[j], res[j] = best[1], best[2], best[3]
    return owner, off, res


def mask_moves(st):
    """colours whose unclipped mask moves > 8 px between two content frames (a visibly moving mask): the centroid AND the bounding-box centre
    must both move > 8 px (a static surface partly covered by moving objects shifts only its centroid)"""
    cnt = np.stack([s[0] for s in st], 1); cen = np.stack([np.c_[s[1], s[2]] for s in st], 1); edge = np.stack([s[3] for s in st], 1)
    box = np.stack([s[5] for s in st], 1); ok = (cnt > 300) & ~edge; out = np.zeros(cnt.shape[0], bool)
    for j in range(cnt.shape[0]):
        f = np.nonzero(ok[j])[0]
        if len(f) >= 2: out[j] = (np.linalg.norm(np.diff(cen[j][f], axis=0), axis=1).max() > 8) and (np.linalg.norm(np.diff(box[j][f], axis=0), axis=1).max() > 8)
    return out


def refit(com, st, owner, off, J0):
    """least-squares square-pixel camera (f, bx, by) on colours that sit on their body's COM (|o| <= 15 px: single-mesh objects); None if
    ill-posed (< 8 points or < 2 bodies) or implausible against the JSON camera"""
    cnt, cen, edge, c, front, _ = _tracks(com, st); X, U = [], []; bodies = set()
    for j in np.nonzero((owner >= 0) & (off <= 15))[0]:
        i = owner[j]; ok = (cnt[j] > 300) & ~edge[j] & front[i]
        if ok.any(): X.append(c[i][ok][:, :2] / -c[i][ok][:, 2:3]); U.append(cen[j][ok]); bodies.add(i)
    if not X or len(bodies) < 2: return None
    X, U = np.concatenate(X), np.concatenate(U)
    if len(X) < 8 or max(np.ptp(X[:, 0]), np.ptp(X[:, 1])) < 0.02: return None
    m = len(X); A = np.zeros((2 * m, 3)); b = np.r_[U[:, 0], U[:, 1]]                     # square pixels: u = f x' + bx, v = -f y' + by
    A[:m, 0], A[:m, 1], A[m:, 0], A[m:, 2] = X[:, 0], 1, -X[:, 1], 1
    f, bx, by = np.linalg.lstsq(A, b, rcond=None)[0]
    if not (0.7 < f / J0[0] < 1.4 and abs(bx - J0[1]) < 0.15 * WR and abs(by - J0[3]) < 0.15 * HR): return None
    return np.array([f, bx, -f, by])


def solve(com, st, cam_json):
    """self-calibrating match: JSON camera -> match (loose) -> refit -> re-match (tighter) ... ; the camera JSON is wrong by ~6-7 % in some runs
    (billiards_452790ee_1448 Corner / ImpactZone: fitted focal 0.93-0.94 x JSON, 14-20 px residual after the fit), right in others."""
    J0 = projection(cam_json); J = J0; fitted = False
    for _ in range(3):
        owner, off, res = match_colors(com, st, J)
        Jn = refit(com, st, owner, off, J0)
        if Jn is None: break
        J, fitted = Jn, True
    owner, off, res = match_colors(com, st, J)
    moving = _tracks(com, st)[5]; mm = mask_moves(st); own = owner >= 0
    qa = dict(rows=int(com.shape[0]), moving_rows=int(moving.sum()), moving_rows_owning=int(len(set(owner[own].tolist()))), colours_owned=int(own.sum()),
              moving_masks=int(mm.sum()), moving_masks_unexplained=int((mm & ~own).sum()), res_med=round(float(np.nanmedian(res)), 1) if own.any() else None,
              identity=int((owner == np.arange(len(owner))).sum()), fitted=fitted, fx_over_json=round(float(J[0] / J0[0]), 3))
    return J, owner, off, res, qa


def labels(com, st, J, owner, mm):
    """(1) tokens of every colour owned by a moving row carry that row's COM displacement (src 1);
    (2) a visibly moving mask owned by no row (e.g. a tumbling prop part: its offset from the COM rotates) carries its own centroid displacement
        when the mask is unclipped on both content frames with a stable area (ratio 0.8-1.25: no occlusion change) and its bounding box moves
        with the centroid on that step (a centroid shift > 3 mask px with a box shift < 1/4 of it is occlusion, not motion: unknown) (src 2);
    (3) otherwise its pixels are UNKNOWN: tokens with >= 16 unknown px and no labelled motion get unk = True (finalize sets c1 = 0 there, so the
        probe's fut loss and metrics skip them). -> v, m, nvalid, obj (row, or -2 for src 2), unk, src (31, P) int8 0 none / 1 / 2"""
    n = com.shape[0]; pj = project(com, J); z = com[..., 2]
    cnt = np.stack([s[0] for s in st], 1); cen = np.stack([np.c_[s[1], s[2]] for s in st], 1); edge = np.stack([s[3] for s in st], 1)
    box = np.stack([s[5] for s in st], 1)
    v = np.zeros((NR, P, 2), np.float32); m = np.zeros((NR, P), bool); nv = np.zeros((NR, P), np.int8); ob = np.full((NR, P), -1, np.int8)
    unk = np.zeros((NR, P), bool); src = np.zeros((NR, P), np.int8)
    cols = np.nonzero(owner >= 0)[0]; free = np.nonzero(mm & (owner < 0))[0]
    for k in range(NR):
        a, b = CF[k], CF[k + 1]; dt = 4.0 / (tf(k + 1) - tf(k))
        d = np.stack([(pj[:, b, 0] - pj[:, a, 0]) * SX, (pj[:, b, 1] - pj[:, a, 1]) * SY], 1) / TOK   # (n, 2) tokens
        mov = (np.linalg.norm(d, axis=1) * dt > TAU) & (z[:, a] < -0.05) & (z[:, b] < -0.05)
        tc = np.zeros((n, P), np.int64)
        for j in cols:
            if mov[owner[j]]: tc[owner[j]] += st[k][4][j]
        M1 = tc.sum(0); S1 = (tc[:, :, None] * d[:, None, :]).sum(0)
        M2 = np.zeros(P, np.int64); S2 = np.zeros((P, 2)); U = np.zeros(P, np.int64)
        for j in free:
            if cnt[j, k] <= MINPX: continue
            px = st[k][4][j]
            dc = cen[j, k + 1] - cen[j, k]; db = box[j, k + 1] - box[j, k]; nc_ = np.linalg.norm(dc)
            if (cnt[j, k + 1] > MINPX and not edge[j, k] and not edge[j, k + 1] and 0.8 <= cnt[j, k + 1] / cnt[j, k] <= 1.25
                    and not (nc_ > 3 * QPX and np.linalg.norm(db) < 0.25 * nc_)):
                dj = dc * np.array([SX, SY]) / TOK
                if np.linalg.norm(dj) * dt > TAU: M2 += px; S2 += px[:, None] * dj[None]
            else: U += px
        M = M1 + M2; sel = M >= NMIN
        v[k] = np.where(sel[:, None], (S1 + S2) / np.maximum(M, 1)[:, None], 0); m[k] = sel
        nv[k] = np.where(sel, np.minimum(16, np.ceil(M / 64.0)), 0)
        ob[k] = np.where(sel & (M1 >= M2), tc.argmax(0), np.where(sel, -2, -1)); src[k] = np.where(sel, np.where(M1 >= M2, 1, 2), 0)
        unk[k] = (U >= NMIN) & ~sel
    return v, m, nv, ob, unk, src


def label_camera(com, colors, frames, cam_json):
    st = [frame_stats(frames[f], colors) for f in CF]; J, owner, off, res, qa = solve(com, st, cam_json)
    v, m, nv, ob, unk, src = labels(com, st, J, owner, mask_moves(st))
    qa.update(mov=int(m.sum()), mov_src1=int((src == 1).sum()), mov_src2=int((src == 2).sum()), unk=int(unk.sum()))
    return dict(v=v, m=m, nvalid=nv, obj=ob, unk=unk, src=src, owner=owner, offset=off, resid=res, calib=J, cf=np.array(CF, np.int16)), qa   # cf: the source frames of the 32 content frames (the mapping the labels were made with)


def finish_run(run, sc, frames, phys, cams):
    stem = 'nv_' + run; fo = '%s/%s.npz' % (OUT, stem); out = {}; info = {}
    for cam, fr in sorted(frames.items()):
        key = '%s|%s|' % (run, cam)
        if key + 'com' not in phys or len(fr) < len(NEED): info[cam] = 'missing (frames %d)' % len(fr); continue
        res, qa = label_camera(phys[key + 'com'], phys[key + 'colors'], fr, cams[run][cam])
        out.update({'%s|%s' % (cam, k): x for k, x in res.items()}); info[cam] = qa
    if out: np.savez_compressed(fo + '.tmp.npz', **out); os.replace(fo + '.tmp.npz', fo)
    return info


def one_scene(arg):
    sc, part, nparts = arg   # this process labels runs[part::nparts] of the scene (each part reads the whole local shard, skipping other runs)
    runs = sorted(l.strip() for l in open(RUNS) if l.strip() and l.strip().rsplit('_', 2)[0] == sc)
    todo = {r for r in runs[part::nparts] if not os.path.exists('%s/nv_%s.npz' % (OUT, r))}
    if not todo: print('skip', sc, part, flush=True); return
    phys = dict(np.load('%s/physics_%s.npz' % (META, sc))); cams = json.load(open('%s/cameras_%s.json' % (META, sc)))
    t0 = time.time(); cur, frames, ndone = None, {}, 0
    log = open('%s/%s/%s.jsonl' % (OUT, LOGD, sc) if nparts == 1 else '%s/%s/%s.part%d.jsonl' % (OUT, LOGD, sc, part), 'a')
    for path in hfnv.shards_for('segmentation', sc, runs):
        print(sc, 'stream', path, 'todo', len(todo), flush=True)
        for mm, b in hfnv.stream(path):
            run, fn = mm.name.split('/', 1)
            if run != cur:
                if cur in todo: log.write(json.dumps(dict(run=cur, **finish_run(cur, sc, frames, phys, cams))) + '\n'); log.flush(); ndone += 1; todo.discard(cur)
                cur, frames = run, {}
                if not todo: break
            if run not in todo or not fn.endswith('.png'): continue
            cam, fnum = fn[:-4].rsplit('_', 1)
            if int(fnum) in NEED: frames.setdefault(cam, {})[int(fnum)] = b
        if cur in todo and frames: log.write(json.dumps(dict(run=cur, **finish_run(cur, sc, frames, phys, cams))) + '\n'); ndone += 1; todo.discard(cur)
        if not todo: break
    print('SIMGT_SCENE', sc, part, 'done', ndone, 'left', len(todo), sorted(todo)[:3], '%.0fs' % (time.time() - t0), flush=True)


SPLIT = {'rolling_ramp_objects': 6, 'objects_falling': 2, 'obstruction': 2, 'towers': 2, 'wrecking_ball': 2}   # processes per scene (~200 bodies per
                                                                                                            # rolling_ramp_objects run: the slowest)
if __name__ == '__main__':
    os.makedirs(OUT + '/' + LOGD, exist_ok=True); print('set', SET, 'mapping', NT.mode_of(SET), 'content frames', CF[:6], '...', flush=True)
    from multiprocessing import Pool
    tasks = [(s, i, SPLIT.get(s, 1)) for s in (sys.argv[1:] or hfnv.SCENES) for i in range(SPLIT.get(s, 1))]
    with Pool(len(tasks)) as Pp: Pp.map(one_scene, tasks, chunksize=1)
    print('SIMGT_DONE', flush=True)
