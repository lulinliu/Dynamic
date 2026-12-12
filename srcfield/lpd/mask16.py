#!/usr/bin/env python3
"""mask16.py -- the per-pixel BODY MAP of every clip at the last context frame (clip frame 16), for the per-pixel transport Render
(transport.py warp 'pix', 2026-12-06: the 32 px block transport tears static structure and drags background along with small objects).

Per clip of the set's lpd/gt.npz (own camera): the simulator's instance segmentation PNG of source frame SRC[16] (1080p), nearest-resized and
cropped exactly like the clip (683 x 384, crop x 5..677 = simgt_labels.frame_stats) -> for every pixel the index of the rigid body it shows
(the body order of gt.npz = gt_tracks.bodies_of), 0 = none.

Colour -> physics row (the colour table of the physics file is not reliable, see simgt_labels.py):
  1 rows that move in the clip: 'owner' of simgt_allcam/<stem>.npz (matched by trajectory).
  2 every other colour with > 50 px (static bodies, and moving bodies the trajectory match missed: seen in fewer than 3 label frames,
    tumbling parts ...). If every owned colour of this run and camera is its own row (owner[j] == j: the table is right here) and row j
    does not move: the colour's own row j; otherwise the row (in front of the camera) whose projected COM at this frame is nearest to the
    mask's centroid, within min(300, max(30, 1.5 sqrt(px))) px (1080p). No row -> the pixel stays 'none' (background).
    A LARGE mask (> 2 % of the frame, or > 0.5 % and touching the border: floors, walls, ramps) is only given to a row that does not move:
    its centroid says little, and a floor attached to a moving ball would be carried with it.
    QA 'position agrees': on the colours of rule 1 (known owner), how often the position rule alone finds the same body.
Rule 2 matters: without it only the bodies that WILL move would have a contour, and a Render that moves 'bodies with a contour' would be told
the future. With it a body wrongly predicted to move is carried too.

Reads the local segmentation shards (tar; $SEG_LOCAL/segmentation/<scene>/*.tar, several roots separated by ':'); fails loudly when a clip's
run is in none of them. CPU job (slurm/lpd_mask16.sbatch). Output: ONE file <set>/lpd/mask16.npz: stems (= gt.npz), mask (n, 384, 672) uint16
(body + 1, 0 none), qa (json)."""
import os, sys, json, glob, tarfile, collections
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'probe_prep', 'scripts'))
import gt_tracks as GT
os.environ['NV_SET'] = GT.SUB                 # simgt_labels takes its clip frames (CF) from the set's declared mapping (nvtime.py)
import simgt_labels as SL
assert SL.SRC == GT.src_index(), 'simgt_labels and gt_tracks disagree on the time mapping'
assert (SL.NW, SL.NH, SL.X0, SL.Y0, SL.H, SL.W) == (GT.NW, GT.NH, GT.X0, GT.Y0, GT.H, GT.W)
REF = GT.REF; H, W = GT.H, GT.W; MINB = 16


def body_map(png, colors, com, owner, J, f16):
    """-> (H, W) int32 body index (-1 none), info"""
    r2b, reps = GT.bodies_of(com); n = len(com); assert len(colors) == n and len(owner) == n, (len(colors), n, len(owner))
    st = SL.frame_stats(png, colors); cnt, mx, my, edge = st[0], st[1], st[2], st[3]; large = (cnt > 0.02 * SL.WR * SL.HR) | (edge & (cnt > 0.005 * SL.WR * SL.HR))                       # 1080p-equivalent px, centroid in 1080p px
    c = com[:, SL.CF]; moving = (np.linalg.norm(c - c[:, :1], axis=-1).max(1) > SL.MOVE_M) & (c[..., 2] < -0.05).any(1)
    own = owner >= 0; trusted = bool(own.any()) and bool((owner[own] == np.nonzero(own)[0]).all())
    row = np.where(own, owner, -1).astype(np.int64); pj = SL.project(com[:, f16], J); front = com[:, f16, 2] < -0.05; cand = np.nonzero(front)[0]
    nown = int(own.sum()); nid = npos = nnone = agree = nchk = npm = 0; pxm = 0.0
    cand_s = np.nonzero(front & ~moving)[0]
    def by_pos(j, c_=None):
        c_ = cand if c_ is None else c_
        if len(c_) == 0: return -1
        d = np.linalg.norm(pj[c_] - np.array([mx[j], my[j]]), axis=1); k = int(d.argmin())
        return int(c_[k]) if d[k] <= min(300.0, max(30.0, 1.5 * np.sqrt(cnt[j]))) else -1
    for j in np.nonzero(own & (cnt > SL.MINPX))[0]:                                           # QA: the position rule on colours whose owner is known
        r_ = by_pos(j); nchk += 1; agree += int(r_ >= 0 and r2b[r_] == r2b[owner[j]])
    for j in np.nonzero(~own & (cnt > SL.MINPX))[0]:
        if trusted and not moving[j]: row[j] = j; nid += 1; continue
        r_ = by_pos(j, cand_s if large[j] else None)
        if r_ >= 0: row[j] = r_; npos += 1; npm += int(moving[r_]); pxm = max(pxm, float(cnt[j]) / (SL.WR * SL.HR) if moving[r_] else 0.0)
        else: nnone += 1
    # the pixel map (the same decode / resize / crop as frame_stats)
    im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if im.ndim == 2 or im.shape[2] == 3: im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA if im.ndim == 2 else cv2.COLOR_BGR2BGRA)
    sm = np.ascontiguousarray(cv2.resize(im, (SL.NW, SL.NH), interpolation=cv2.INTER_NEAREST)); cpx = sm.view(np.uint32)[..., 0]
    col = colors.astype(np.uint32); cc = (col[:, 3] << 24) | (col[:, 0] << 16) | (col[:, 1] << 8) | col[:, 2]
    order = np.argsort(cc); cs = cc[order]; pos = np.clip(np.searchsorted(cs, cpx), 0, len(cs) - 1); idx = np.where(cs[pos] == cpx, order[pos], -1)
    crop = idx[SL.Y0:SL.Y0 + H, SL.X0:SL.X0 + W]; assert crop.shape == (H, W), crop.shape
    body = np.where(row >= 0, r2b[np.clip(row, 0, n - 1)], -1); bm = np.where(crop >= 0, body[np.clip(crop, 0, n - 1)], -1).astype(np.int32)
    return bm, len(reps), dict(trusted=trusted, colours=int((cnt > SL.MINPX).sum()), by_track=nown, by_identity=nid, by_position=npos, unassigned=nnone, pos_agree=agree, pos_checked=nchk, pos_to_moving=npm, pos_to_moving_max_share=pxm)


def main():
    roots = [r for r in os.environ.get('SEG_LOCAL', '').split(':') if r]; assert roots, 'set SEG_LOCAL to the directory that holds segmentation/<scene>/*.tar'
    z = np.load(GT.OUT + '/gt.npz'); GT.NT.check(GT.SUB, z, 'gt.npz'); stems = [str(s) for s in z['stems']]; P, ok, off = z['P'], z['ok'], z['off']; held = z['heldout']
    only = set(l.strip() for l in open(os.environ['MASK_LIST'])) if os.environ.get('MASK_LIST') else None
    man = {}
    for l in open(GT.SUB + '/manifest.jsonl'):
        r = json.loads(l); man[r['stem']] = r
    SRC = GT.src_index(); f16 = SRC[REF]; assert f16 == SL.CF[GT.K0], (f16, SL.CF[GT.K0])
    want = collections.defaultdict(dict)                                                    # scene -> run -> (clip index, camera)
    for i, s in enumerate(stems):
        if only is None or s in only: r = man[s]; want[r['scene']][r['run']] = (i, r['camera'])
    mask = np.zeros((len(stems), H, W), np.uint16); have = np.zeros(len(stems), bool); Q = collections.defaultdict(collections.Counter); phys = {}
    for scene in sorted(want):
        tars = sorted(t for r in roots for t in glob.glob('%s/segmentation/%s/*.tar' % (r, scene))); need = dict(want[scene])
        ph = np.load('%s/physics_%s.npz' % (GT.META, scene))
        for tp in tars:
            if not need: break
            with tarfile.open(tp, 'r:') as tf:
                for m in tf:
                    if not m.isfile() or not m.name.endswith('.png'): continue
                    run, fn = m.name.split('/', 1)
                    if run not in need: continue
                    cam, fnum = fn[:-4].rsplit('_', 1); i, mycam = need[run]
                    if cam != mycam or int(fnum) != f16: continue
                    png = tf.extractfile(m).read(); stem = stems[i]; key = '%s|%s|' % (run, cam)
                    com = ph[key + 'com'].astype(np.float64); za = np.load('%s/simgt_allcam/%s.npz' % (GT.SUB, stem)); GT.chk_cf(za, cam + '|cf', 'simgt_allcam/' + stem)
                    bm, nb, info = body_map(png, ph[key + 'colors'], com, za[cam + '|owner'].astype(np.int64), za[cam + '|calib'], f16)
                    assert nb == int(off[i + 1] - off[i]), (stem, nb, int(off[i + 1] - off[i])); assert bm.max() < nb
                    mask[i] = (bm + 1).astype(np.uint16); have[i] = True; del need[run]
                    # QA against the exact COM tracks: which bodies have a contour
                    Pb, okb = P[off[i]:off[i + 1]], ok[off[i]:off[i + 1]]; px = np.bincount(bm[bm >= 0], minlength=nb)
                    inf = okb[:, REF] & (Pb[:, REF, 0] >= 0) & (Pb[:, REF, 0] <= GT.GW) & (Pb[:, REF, 1] >= 0) & (Pb[:, REF, 1] <= GT.GH)
                    fut = np.where(okb[:, REF + 1:, None], Pb[:, REF + 1:] - Pb[:, REF:REF + 1], 0.0); dmax = np.linalg.norm(fut, axis=-1).max(1)
                    q = Q[scene]; q['clips'] += 1; q['trusted'] += int(info['trusted']); q['bodies_in_frame'] += int(inf.sum()); q['with_mask'] += int((inf & (px >= MINB)).sum())
                    q['moving'] += int((inf & (dmax > 0.25)).sum()); q['moving_with_mask'] += int((inf & (dmax > 0.25) & (px >= MINB)).sum())
                    q['static'] += int((inf & (dmax <= 0.25)).sum()); q['static_with_mask'] += int((inf & (dmax <= 0.25) & (px >= MINB)).sum())
                    q['px_body'] += int((bm >= 0).sum()); q['px'] += bm.size
                    for k_ in ('colours', 'by_track', 'by_identity', 'by_position', 'unassigned', 'pos_agree', 'pos_checked', 'pos_to_moving'): q[k_] += info[k_]
                    q['pos_to_moving_max_share_x1000'] = max(q['pos_to_moving_max_share_x1000'], int(1000 * info['pos_to_moving_max_share']))
                    # the COM of a body with a contour should lie near its contour: median distance COM -> mask centroid (px of the clip)
                    ys, xs = np.nonzero(bm >= 0); b_ = bm[ys, xs]; cx = np.bincount(b_, xs, nb) / np.maximum(px, 1); cy = np.bincount(b_, ys, nb) / np.maximum(px, 1)
                    s_ = inf & (px >= MINB)
                    if s_.any(): q['com_dist_sum'] += float(np.hypot(cx[s_] + 0.5 - Pb[s_, REF, 0] * GT.TOK, cy[s_] + 0.5 - Pb[s_, REF, 1] * GT.TOK).sum()); q['com_dist_n'] += int(s_.sum())
        print(scene, 'done', q_line(Q[scene]), 'missing runs', len(need), sorted(need)[:3], flush=True)
        if need: Q[scene]['missing'] = len(need)
    sel = np.array([only is None or s in only for s in stems]); miss = [s for s, a, b in zip(stems, sel, have) if a and not b]
    assert not miss, 'no segmentation frame found for %d clips, e.g. %s (is the shard of these runs under SEG_LOCAL?)' % (len(miss), miss[:5])
    tot = collections.Counter()
    for q in Q.values(): tot.update(q)
    tot['pos_to_moving_max_share_x1000'] = max([q['pos_to_moving_max_share_x1000'] for q in Q.values()], default=0)
    print('ALL', q_line(tot), flush=True); qa = dict(per_scene={k: dict(v) for k, v in Q.items()}, all=dict(tot), frame=int(f16), clips=int(have.sum()), heldout=int((have & held).sum()))
    out = GT.OUT + '/mask16'; np.savez_compressed(out + '.tmp.npz', stems=np.array(stems), mask=mask, have=have, qa=json.dumps(qa), **GT.NT.stamp(GT.SUB)); os.replace(out + '.tmp.npz', out + '.npz')
    print('MASK16_DONE', out + '.npz', 'clips', int(have.sum()), 'of', len(stems), 'held-out', int((have & held).sum()), flush=True)


def q_line(q):
    d = lambda a, b: '%.3f' % (q[a] / max(1, q[b]))
    return 'clips %d (colour table right in %d) | bodies in frame %d: with contour %s (moving %s of %d, static %s of %d) | pixels on a body %s | colours: track %d identity %d position %d (to a moving row %d, largest %.3f of the frame) none %d | position agrees %s of %d | COM to contour centroid %.1f px' % (
        q['clips'], q['trusted'], q['bodies_in_frame'], d('with_mask', 'bodies_in_frame'), d('moving_with_mask', 'moving'), q['moving'], d('static_with_mask', 'static'), q['static'],
        d('px_body', 'px'), q['by_track'], q['by_identity'], q['by_position'], q['pos_to_moving'], q['pos_to_moving_max_share_x1000'] / 1000.0, q['unassigned'], d('pos_agree', 'pos_checked'), q['pos_checked'], q['com_dist_sum'] / max(1, q['com_dist_n']))


if __name__ == '__main__': main()
