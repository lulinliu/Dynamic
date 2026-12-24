#!/usr/bin/env python3
"""gt_tracks.py -- ground-truth physical state for LPD experiment E0 (no video generation), from the NVIDIA simulator data already on disk.
Light (numpy only, no video / segmentation decoding), but still run it inside a Slurm job (lpd_prep.sbatch), not on the login node.

Per clip of data/nvsynth/mt3sub (107 frames, 24 fps, 672 x 384, the selected camera of manifest.jsonl):
  bodies   physics rows (one per segmentation colour) with the same centre-of-mass track are one rigid body (props are several meshes)
  P        (n_body, 107, 2) float32: the body's projected COM at every clip frame, in TOKEN units (x in [0, 21], y in [0, 12], 32 px tokens;
           token i spans [i, i + 1)). Projection = simgt_labels.py: the per-run refitted camera ('calib' of the simulator-GT label file),
           clip frame f = source frame SRC[f], cover-resize 683 x 384 + crop x 5..677. EXACT for the COM (perspective included).
           SRC = the mapping the set declares (probe_prep/scripts/nvtime.py: legacy near24, or seq30 = consecutive source frames); it is
           stored in every output (time_mode, src) and checked on every input.
  ok       (n_body, 107) bool: the COM is in front of the camera at that frame
  tok      (252,) int16: what the material inside each token AT THE LAST CONTEXT FRAME (16) does afterwards, from the label rows >= 4:
             -1 static for the whole clip (never labelled moving or unknown): target displacement 0
             b >= 0 covered by body b at frame 16: the earliest row k >= 4 where the token's moving object (src 1, a matched body) is b,
                    provided b's COM is still within 0.25 token of its frame-16 place at that row (so the footprint is the frame-16 one)
             -2 unknown (everything else: later passed over by a moving object, mask-centroid motion without a body, 'unk' tokens)
           Body tokens carry the body's COM displacement: a translation-only approximation (no rotation about the COM), used only as an
           auxiliary dense training target. All reported metrics use the exact COM tracks.
Output: one file data/nvsynth/mt3sub/lpd/gt.npz (stems, scene, heldout, P, ok, off (n_clip + 1 offsets into P), tok) + a printed QA table."""
import os, sys, json, hashlib, collections
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); SUB = os.environ.get('LPD_SUB', DW + '/data/nvsynth/mt3sub'); META = os.environ.get('LPD_META', DW + '/data/nvsynth/meta')
OUT = SUB + '/lpd'
WR, HR, NF, FPS, SFPS, H, W, TOK, GH, GW = 1920, 1080, 107, 24.0, 30.0, 384, 672, 32, 12, 21; NP_ = GH * GW; NR = 31
OFF = [0, 4, 8, 12, 16]; tf = lambda k: 17 * (k // 5) + OFF[k % 5]
S_ = max(W / WR, H / HR); NW, NH = int(round(WR * S_)), int(round(HR * S_)); X0, Y0 = (NW - W) // 2, (NH - H) // 2; SX, SY = NW / WR, NH / HR
REF, K0 = 16, 4; assert tf(K0) == REF


sys.path.insert(0, DW + '/probe_prep/scripts'); import nvtime as NT       # THE clip-frame -> source-frame mapping; the set (SUB) declares which one (time.json)
def src_index(n_src=150): return NT.src_index(SUB, n_src)


def chk_cf(z, key, what):
    """a label file must have been made with the mapping of this set: its 'cf' (source frames of the 32 content frames; files made before
    2026-12-07 have none = legacy near24)"""
    S = src_index(); files = z.files if hasattr(z, 'files') else list(z)
    if key in files: assert [int(x) for x in z[key]] == [S[tf(k)] for k in range(NR + 1)], '%s was labelled with another time mapping than %s declares' % (what, SUB)
    else: assert NT.mode_of(SUB) == 'near24', '%s has no content-frame record (a legacy near24 file) but %s declares %s' % (what, SUB, NT.mode_of(SUB))


def project_tok(com, J):
    """(n, F, 3) camera coordinates (USD: y up, -z forward) -> (n, F, 2) token coordinates of the clip, (n, F) in front"""
    z = np.minimum(com[..., 2], -1e-3); u = J[0] * com[..., 0] / -z + J[1]; v = J[2] * com[..., 1] / -z + J[3]   # 1080p pixel index
    x = ((u + 0.5) * SX - X0) / TOK; y = ((v + 0.5) * SY - Y0) / TOK
    return np.stack([x, y], -1).astype(np.float32), com[..., 2] < -0.05


def bodies_of(com):
    """rows sharing one COM track (max difference < 1 mm) -> row2body (n,), representative row per body"""
    reps, r2b = [], np.zeros(len(com), np.int64)
    for i in range(len(com)):
        for b, j in enumerate(reps):
            if np.abs(com[i] - com[j]).max() < 1e-3: r2b[i] = b; break
        else: r2b[i] = len(reps); reps.append(i)
    return r2b, np.array(reps)


def one(com, J, m, unk, obj, src, SRC):
    """one clip seen by one camera: physics rows com (n, 150, 3), calibration J, label rows -> P (nb, 107, 2), ok (nb, 107), tok (252,)"""
    r2b, reps = bodies_of(com); P, ok = project_tok(com[reps][:, SRC], J)
    tok = np.where(m[K0:].any(0) | unk[K0:].any(0), -2, -1).astype(np.int16); done = np.zeros(NP_, bool)   # dense token labels at the reference frame
    for k in range(K0, NR):
        sel = (src[k] == 1) & (obj[k] >= 0) & ~done
        for p in np.nonzero(sel)[0]:
            b = int(r2b[obj[k][p]])
            if ok[b, REF] and ok[b, tf(k)] and np.linalg.norm(P[b, tf(k)] - P[b, REF]) < 0.25: tok[p] = b; done[p] = True
    return P, ok, tok


def main_allcam():
    """--allcam: the same clips as gt.npz (same order), seen by EVERY camera of the run -> gt_allcam.npz (one file). Labels only, no video and no
    features: for experiments that need no image (source 'oracle'), to ask whether more views of the same events lower the state error.
    Row = (clip, camera). rank 0 = the camera of manifest.jsonl; its P / ok / tok are COPIED from gt.npz (so every score on rank-0 rows is the
    score on gt.npz), after checking that the recomputation from simgt_allcam agrees. rank 1.. = the other cameras in name order.
    'stems' holds the clip stem (repeated per camera), so the split of a row is the split of its clip."""
    ref = np.load(OUT + '/gt.npz'); NT.check(SUB, ref, 'gt.npz'); rst = [str(s) for s in ref['stems']]; rsc = [str(s) for s in ref['scene']]; rhd = ref['heldout']; RP, ROK, RT, roff = ref['P'], ref['ok'], ref['tok'], ref['off']
    man = {}
    for l in open(SUB + '/manifest.jsonl'):
        r = json.loads(l); man[r['stem']] = r
    SRC = np.array(src_index()); phys = {}; st, sc, hd, cm, rk, Ps, oks, off, toks = [], [], [], [], [], [], [], [0], []
    qa = collections.Counter(); dpmax = 0.0; tokdiff = 0; per = collections.defaultdict(lambda: collections.Counter())
    for i, stem in enumerate(rst):
        r = man[stem]; scene, run, selcam = r['scene'], r['run'], r['camera']; assert scene == rsc[i], (stem, scene, rsc[i])
        if scene not in phys: phys[scene] = np.load('%s/physics_%s.npz' % (META, scene))
        za = np.load('%s/simgt_allcam/%s.npz' % (SUB, stem)); cams = sorted(set(k.split('|')[0] for k in za.files)); assert selcam in cams, (stem, selcam, cams); chk_cf(za, selcam + '|cf', 'simgt_allcam/' + stem)
        for rank, cam in enumerate([selcam] + [c for c in cams if c != selcam]):
            key = '%s|%s|com' % (run, cam)
            if key not in phys[scene].files: assert rank > 0, (stem, 'no physics for the selected camera'); qa['skip_no_physics'] += 1; continue
            com = phys[scene][key].astype(np.float64)
            if com.shape[1] != 150 or not np.isfinite(com).all(): assert rank > 0, (stem, 'bad physics for the selected camera'); qa['skip_bad_physics'] += 1; continue
            P, ok, tok = one(com, za[cam + '|calib'], za[cam + '|m'], za[cam + '|unk'], za[cam + '|obj'], za[cam + '|src'], SRC)
            nref = int(roff[i + 1] - roff[i])
            if rank == 0:
                Pr, okr, tr_ = RP[roff[i]:roff[i + 1]], ROK[roff[i]:roff[i + 1]], RT[i]; assert P.shape == Pr.shape, (stem, P.shape, Pr.shape)
                both = ok & okr; d = float(np.abs(P - Pr)[both].max()) if both.any() else 0.0; dpmax = max(dpmax, d); tokdiff += int((tok != tr_).sum()); qa['ok_diff'] += int((ok != okr).sum())
                assert d < 1e-2, (stem, 'selected camera: recomputed COM tracks differ from gt.npz by %.4f token' % d)
                P, ok, tok = Pr, okr, tr_
            elif len(P) != nref: qa['skip_body_count'] += 1; continue                # the body grouping must not depend on the camera
            st.append(stem); sc.append(scene); hd.append(bool(rhd[i])); cm.append(cam); rk.append(rank); Ps.append(P); oks.append(ok); off.append(off[-1] + len(P)); toks.append(tok)
            inf = ok[:, REF] & (P[:, REF, 0] >= 0) & (P[:, REF, 0] <= GW) & (P[:, REF, 1] >= 0) & (P[:, REF, 1] <= GH)
            d = np.linalg.norm(P[:, REF + 1:REF + 69] - P[:, REF:REF + 1], axis=-1).max(1); q = per['rank%d' % rank]
            q['rows'] += 1; q['bodies'] += len(P); q['in_frame'] += int(inf.sum()); q['moving'] += int((inf & (d > 0.25)).sum()); q['tok_body'] += int((tok >= 0).sum()); q['tok_unknown'] += int((tok == -2).sum())
    rk = np.array(rk, np.int8); assert int((rk == 0).sum()) == len(rst), (int((rk == 0).sum()), len(rst))
    np.savez_compressed(OUT + '/gt_allcam.tmp.npz', stems=np.array(st), scene=np.array(sc), heldout=np.array(hd), cam=np.array(cm), rank=rk, P=np.concatenate(Ps),
                        ok=np.concatenate(oks), off=np.array(off, np.int64), tok=np.stack(toks), **NT.stamp(SUB))
    os.replace(OUT + '/gt_allcam.tmp.npz', OUT + '/gt_allcam.npz')
    for k_, q in sorted(per.items()): print(k_, dict(q))
    print('selected camera, recomputed vs gt.npz: max |dP| %.5f token, differing tok entries %d of %d, differing ok entries %d' % (dpmax, tokdiff, len(rst) * NP_, qa['ok_diff']))
    print('skipped:', {k_: v for k_, v in qa.items() if k_.startswith('skip')})
    print('GT_ALLCAM_DONE rows %d (clips %d) bodies %d -> %s/gt_allcam.npz' % (len(st), len(rst), off[-1], OUT), flush=True)


def main_depth(name):
    """--depth gt.npz | gt_allcam.npz: the depth of every body's COM along the row's camera axis (metres, > 0 in front), at every clip frame
    -> lpd/<name>_depth.npz: depth (total bodies, 107) float32 in the body order of <name>, off. For the 3D state (model_obj geom '3d'):
    with the token coordinates P it gives the body's 3D position in a pinhole frame. Checked: the bodies recomputed here are the bodies of
    <name> (same count, and the recomputed projection equals the stored P for the clip's own camera)."""
    ref = np.load(OUT + '/' + name); NT.check(SUB, ref, name); rst = [str(s) for s in ref['stems']]; RP, ROK, roff = ref['P'], ref['ok'], ref['off']
    cams = [str(c) for c in ref['cam']] if 'cam' in ref.files else None; man = {}
    for l in open(SUB + '/manifest.jsonl'):
        r = json.loads(l); man[r['stem']] = r
    SRC = np.array(src_index()); phys = {}; deps = []; dpmax = 0.0; nfront = 0; ntot = 0
    for i, stem in enumerate(rst):
        r = man[stem]; scene, run = r['scene'], r['run']; cam = cams[i] if cams else r['camera']
        if scene not in phys: phys[scene] = np.load('%s/physics_%s.npz' % (META, scene))
        com = phys[scene]['%s|%s|com' % (run, cam)].astype(np.float64); r2b, reps = bodies_of(com); c = com[reps][:, SRC]; nb = int(roff[i + 1] - roff[i])
        assert len(reps) == nb, (stem, cam, len(reps), nb)
        if cam == r['camera']:
            z = np.load('%s/simgt_allcam/%s.npz' % (SUB, stem)); P, ok = project_tok(c, z[cam + '|calib']); Pr, okr = RP[roff[i]:roff[i + 1]], ROK[roff[i]:roff[i + 1]]
            both = ok & okr; d = float(np.abs(P - Pr)[both].max()) if both.any() else 0.0; dpmax = max(dpmax, d); assert d < 1e-2 and (ok == okr).all(), (stem, d)
        dep = (-c[..., 2]).astype(np.float32); okr = ROK[roff[i]:roff[i + 1]]; assert (dep[okr] > 0.05 - 1e-6).all(), (stem, float(dep[okr].min()))
        deps.append(dep); nfront += int(okr.sum()); ntot += okr.size
    dep = np.concatenate(deps); assert dep.shape == RP.shape[:2], (dep.shape, RP.shape); out = OUT + '/' + name[:-4] + '_depth'
    np.savez_compressed(out + '.tmp.npz', depth=dep, off=roff, **NT.stamp(SUB)); os.replace(out + '.tmp.npz', out + '.npz'); v = dep[ROK]
    print('own camera: recomputed vs stored max |dP| %.5f token' % dpmax)
    print('depth of bodies in front of the camera (m): min %.2f  p5 %.2f  median %.2f  p95 %.2f  max %.2f; in front %.4f of %d' % (
        float(v.min()), float(np.percentile(v, 5)), float(np.median(v)), float(np.percentile(v, 95)), float(v.max()), nfront / ntot, ntot))
    print('GT_DEPTH_DONE rows %d bodies %d -> %s.npz' % (len(rst), len(dep), out), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    hp = SUB + '/lists/heldout_sub_nv.txt'; held = set(l.strip() for l in open(hp) if l.strip()) if os.path.exists(hp) else set()   # another set (LPD_SUB) without that list: nothing held out
    stems_ok = [l.strip() for l in open(SUB + '/lists/' + os.environ.get('LPD_LIST', 'train_sub_nv.txt')) if l.strip()]
    man = {}
    for l in open(SUB + '/manifest.jsonl'):
        r = json.loads(l); man[r['stem']] = r
    SRC = np.array(src_index()); phys = {}; st, sc, hd, Ps, oks, off, toks = [], [], [], [], [], [0], []
    qa = collections.defaultdict(lambda: collections.Counter())
    for stem in sorted(stems_ok):
        r = man[stem]; scene, run, cam = r['scene'], r['run'], r['camera']
        if scene not in phys: phys[scene] = np.load('%s/physics_%s.npz' % (META, scene))
        key = '%s|%s|com' % (run, cam)
        if key not in phys[scene].files: qa[scene]['no_physics'] += 1; continue
        com = phys[scene][key].astype(np.float64)
        if com.shape[1] != 150 or not np.isfinite(com).all(): qa[scene]['bad_physics'] += 1; continue
        lp = '%s/labels_simgt/nvpool/labels/%s.npz' % (SUB, stem)
        if os.path.exists(lp): z = np.load(lp); chk_cf(z, 'cf', 'labels_simgt/' + stem)
        else: za = np.load('%s/simgt_allcam/%s.npz' % (SUB, stem)); chk_cf(za, cam + '|cf', 'simgt_allcam/' + stem); z = {k_: za[cam + '|' + k_] for k_ in ('m', 'unk', 'obj', 'src', 'calib')}   # the same arrays (finalize_labels.py copies them)
        J = z['calib']
        P, ok, tok = one(com, J, z['m'], z['unk'], z['obj'], z['src'], SRC)                 # (nb, 107, 2), (nb, 107), (252,)
        st.append(stem); sc.append(scene); hd.append(stem in held); Ps.append(P); oks.append(ok); off.append(off[-1] + len(P)); toks.append(tok)
        # QA
        inf = ok[:, REF] & (P[:, REF, 0] >= 0) & (P[:, REF, 0] <= GW) & (P[:, REF, 1] >= 0) & (P[:, REF, 1] <= GH)
        d = np.linalg.norm(P[:, REF + 1:REF + 69] - P[:, REF:REF + 1], axis=-1).max(1); v0 = np.linalg.norm(P[:, REF] - P[:, REF - 4], axis=-1) / 4
        q = qa[scene]; q['clips'] += 1; q['bodies'] += len(P); q['in_frame'] += int(inf.sum()); q['moving'] += int((inf & (d > 0.25)).sum())
        q['triggered'] += int((inf & (d > 0.25) & (v0 <= 0.015)).sum()); q['tok_static'] += int((tok == -1).sum()); q['tok_body'] += int((tok >= 0).sum())
        q['tok_unknown'] += int((tok == -2).sum()); q['dmax_sum'] += float(d[inf & (d > 0.25)].sum())
    np.savez_compressed(OUT + '/gt.tmp.npz', stems=np.array(st), scene=np.array(sc), heldout=np.array(hd), P=np.concatenate(Ps), ok=np.concatenate(oks),
                        off=np.array(off, np.int64), tok=np.stack(toks), **NT.stamp(SUB))
    os.replace(OUT + '/gt.tmp.npz', OUT + '/gt.npz')
    print('%-24s %5s %7s %8s %7s %9s %10s %9s %9s %9s' % ('scene', 'clips', 'bodies', 'in_frame', 'moving', 'triggered', 'mean_dmax', 'tok_stat', 'tok_body', 'tok_unk'))
    for s_, q in sorted(qa.items()):
        print('%-24s %5d %7d %8d %7d %9d %10.2f %9d %9d %9d  %s' % (s_, q['clips'], q['bodies'], q['in_frame'], q['moving'], q['triggered'],
              q['dmax_sum'] / max(1, q['moving']), q['tok_static'], q['tok_body'], q['tok_unknown'],
              ' '.join('%s=%d' % (k, v) for k, v in q.items() if k in ('no_physics', 'bad_physics'))))
    print('GT_DONE clips %d bodies %d heldout %d -> %s/gt.npz' % (len(st), off[-1], sum(hd), OUT), flush=True)


if __name__ == '__main__':
    if '--depth' in sys.argv[1:]: main_depth(sys.argv[sys.argv.index('--depth') + 1])
    elif '--allcam' in sys.argv[1:]: main_allcam()
    else: main()
