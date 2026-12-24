#!/usr/bin/env python3
"""qa_nv30.py OLD NEW META -- does the re-cut set NEW (nvtime seq30: consecutive 30 fps source frames) differ from OLD (legacy near24) ONLY in the
time mapping? Set names under data/nvsynth (mt3sub mt3sub30 meta | nvx nvx30 nvx/meta). CPU job; prints a report, writes NEW/qa_nv30.json.
  A frames   one clip per scene: PSNR of clip frame 16 old vs new (the same source frame); every new clip frame k against the cover-resized
             source frames 12 + k, 13 + k, 14 + k (it must be 13 + k); the mean |frame k+1 - frame k| by k mod 4 (judder = a period-4 pattern)
  B labels   same clips / held-out flags / body counts; COM at frame 16; simulator labels of the selected camera (moving tokens, unknown share,
             calibration, colour owners; share of fitted cameras from the logs); body tokens; mask16 against the old one
  C features feats.json next to the old one"""
import os, sys, json, glob, collections
import numpy as np
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); N = DW + '/data/nvsynth'
sys.path.insert(0, DW + '/probe_prep/scripts'); import nvtime as NT
OLD, NEW, META = N + '/' + sys.argv[1], N + '/' + sys.argv[2], N + '/' + sys.argv[3]; REP = {}
psnr = lambda a, b: float(10 * np.log10(255.0 ** 2 / max(1e-9, np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))))


def frames(path, n=None):
    import av
    c = av.open(path); fr = []
    for f in c.decode(video=0):
        fr.append(f.to_ndarray(format='rgb24'))
        if n and len(fr) == n: break
    c.close(); return fr


def part_a():
    import prep_nv_clips as PC
    mo = {json.loads(l)['stem']: json.loads(l) for l in open(OLD + '/manifest.jsonl')}; mn = {json.loads(l)['stem']: json.loads(l) for l in open(NEW + '/manifest.jsonl')}
    so, sn = NT.src_index(OLD), NT.src_index(NEW); assert so[16] == sn[16], (so[16], sn[16]); pick = {}
    for s in sorted(mn): pick.setdefault(mn[s]['scene'], s)
    rows = []; mad = dict(old=np.zeros(4), new=np.zeros(4)); cnt = np.zeros(4)
    for sc, stem in sorted(pick.items()):
        r = mn[stem]; assert r['camera'] == mo[stem]['camera'] and r['src_frames'] == sn and mo[stem]['src_frames'] == so, stem
        a, b = frames('%s/clips/%s.mp4' % (OLD, stem)), frames('%s/clips/%s.mp4' % (NEW, stem)); assert len(a) == len(b) == 107
        S = [PC.cover(f)[0] for f in frames('%s/%s/%s/%s.mp4' % (PC.RAW, r['scene'], r['run'], r['camera']))]; assert len(S) == 150
        p0 = np.array([psnr(b[k], S[sn[k]]) for k in range(107)]); pm = np.array([psnr(b[k], S[sn[k] - 1]) for k in range(107)]); pp = np.array([psnr(b[k], S[sn[k] + 1]) for k in range(107)])
        q0 = np.array([psnr(a[k], S[so[k]]) for k in range(107)]); moving = np.minimum(pm, pp) < 45.0      # frames where the neighbours differ at all
        da = np.array([np.abs(a[k + 1].astype(np.int16) - a[k]).mean() for k in range(106)]); db = np.array([np.abs(b[k + 1].astype(np.int16) - b[k]).mean() for k in range(106)])
        for j in range(4): mad['old'][j] += da[j::4].mean(); mad['new'][j] += db[j::4].mean()
        cnt += 1
        rows.append(dict(scene=sc, stem=stem, camera=r['camera'], psnr_frame16_old_vs_new=round(psnr(a[16], b[16]), 2), new_vs_own_source_min=round(float(p0.min()), 2), new_vs_own_source_mean=round(float(p0.mean()), 2),
                         new_vs_prev_source_mean=round(float(pm.mean()), 2), new_vs_next_source_mean=round(float(pp.mean()), 2), own_is_best=round(float((p0 > np.maximum(pm, pp))[moving].mean()), 3) if moving.any() else None,
                         frames_with_motion=int(moving.sum()), old_vs_its_source_mean=round(float(q0.mean()), 2)))
        print('A', json.dumps(rows[-1]), flush=True)
    REP['frames'] = dict(clips=rows, mean_abs_frame_difference_by_k_mod_4=dict(old=[round(float(x), 3) for x in mad['old'] / cnt], new=[round(float(x), 3) for x in mad['new'] / cnt]),
                         note='old steps k -> k+1 with k mod 4 == 3 span two source frames (source frames %s ...)' % so[:9])
    print('A mean |frame k+1 - frame k| by k mod 4: old', REP['frames']['mean_abs_frame_difference_by_k_mod_4']['old'], 'new', REP['frames']['mean_abs_frame_difference_by_k_mod_4']['new'], flush=True)


def fitted(root):
    f = k = 0
    for p in glob.glob(root + '/simgt_allcam/_log*/*.jsonl'):
        for l in open(p):
            for cam, q in json.loads(l).items():
                if isinstance(q, dict) and 'fitted' in q: k += 1; f += int(q['fitted'])
    return f, k


def part_b():
    zo, zn = np.load(OLD + '/lpd/gt.npz'), np.load(NEW + '/lpd/gt.npz'); NT.check(OLD, zo, 'old gt.npz'); NT.check(NEW, zn, 'new gt.npz')
    so, sn = [str(s) for s in zo['stems']], [str(s) for s in zn['stems']]; B = dict(clips=[len(so), len(sn)], same_stems=so == sn, same_heldout=bool((zo['heldout'] == zn['heldout']).all()) if so == sn else False)
    assert so == sn, 'the two sets do not hold the same clips'
    B['body_counts_identical'] = bool((np.diff(zo['off']) == np.diff(zn['off'])).all()); assert B['body_counts_identical']
    Po, Pn, ko, kn = zo['P'], zn['P'], zo['ok'], zn['ok']; both = ko[:, 16] & kn[:, 16]; d16 = np.abs(Po[:, 16] - Pn[:, 16]).max(-1)[both]
    B['com_frame16'] = dict(bodies=int(both.sum()), ok_equal=round(float((ko[:, 16] == kn[:, 16]).mean()), 5), abs_diff_token_median=round(float(np.median(d16)), 5), p99=round(float(np.percentile(d16, 99)), 4), max=round(float(d16.max()), 4))
    def mov(P, ok):                                                                      # the validity rule of train_dyn.load_gt: in frame at 16, valid until the body first leaves
        inf = ok[:, :17].all(1) & (P[:, 16, 0] >= 0) & (P[:, 16, 0] <= 21) & (P[:, 16, 1] >= 0) & (P[:, 16, 1] <= 12); fut = P[:, 17:]
        near = (fut[..., 0] > -2) & (fut[..., 0] < 23) & (fut[..., 1] > -2) & (fut[..., 1] < 14); val = np.logical_and.accumulate(ok[:, 17:] & near, 1) & inf[:, None]
        d = np.linalg.norm(fut - P[:, 16:17], axis=-1) * val; m = inf & (d[:, :68].max(1) > 0.25); v4 = np.linalg.norm(P[:, 16] - P[:, 12], axis=-1) / 4
        md = lambda f: round(float(np.median(d[:, f - 1][m & val[:, f - 1]])), 3)
        return dict(in_frame=int(inf.sum()), moving=int(m.sum()), median_displacement_at_20_68_88=[md(20), md(68), md(88)], valid_at_68=round(float(val[:, 67][m].mean()), 3),
                    mean_displacement_at_68_clipwise_like_zero_baseline=round(float((d[:, 3:68:4][m] * 1).sum() / max(1, val[:, 3:68:4][m].sum())), 3), median_context_speed_tok_per_frame=round(float(np.median(v4[m])), 4))
    B['bodies'] = dict(old=mov(Po, ko), new=mov(Pn, kn)); B['tok'] = dict(old=dict(body=int((zo['tok'] >= 0).sum()), unknown=int((zo['tok'] == -2).sum())), new=dict(body=int((zn['tok'] >= 0).sum()), unknown=int((zn['tok'] == -2).sum())))
    man = {json.loads(l)['stem']: json.loads(l) for l in open(NEW + '/manifest.jsonl')}; S = collections.Counter(); rel = []; own = [0, 0]
    for stem in sn:
        cam = man[stem]['camera']; a, b = np.load('%s/simgt_allcam/%s.npz' % (OLD, stem)), np.load('%s/simgt_allcam/%s.npz' % (NEW, stem)); assert sorted(set(k.split('|')[0] for k in a.files)) == sorted(set(k.split('|')[0] for k in b.files)), stem
        S['m_old'] += int(a[cam + '|m'].sum()); S['m_new'] += int(b[cam + '|m'].sum()); S['unk_old'] += int(a[cam + '|unk'].sum()); S['unk_new'] += int(b[cam + '|unk'].sum())
        S['m_ctx_old'] += int(a[cam + '|m'][:4].sum()); S['m_ctx_new'] += int(b[cam + '|m'][:4].sum())
        rel.append(float(np.abs(b[cam + '|calib'] / a[cam + '|calib'] - 1).max())); oa, ob = a[cam + '|owner'], b[cam + '|owner']; own[0] += int((oa == ob).sum()); own[1] += len(oa)
    fo, fn = fitted(OLD), fitted(NEW)
    B['simgt_selected_camera'] = dict(moving_tokens=[S['m_old'], S['m_new']], moving_tokens_context_rows=[S['m_ctx_old'], S['m_ctx_new']], unknown_per_moving=[round(S['unk_old'] / max(1, S['m_old']), 4), round(S['unk_new'] / max(1, S['m_new']), 4)],
                                      calib_rel_diff=dict(median=round(float(np.median(rel)), 5), p99=round(float(np.percentile(rel, 99)), 4), max=round(float(np.max(rel)), 4)), colour_owner_equal=round(own[0] / max(1, own[1]), 4),
                                      cameras_fitted_all_4=dict(old='%d of %d' % fo, new='%d of %d' % fn, share=[round(fo[0] / max(1, fo[1]), 4), round(fn[0] / max(1, fn[1]), 4)]))
    fa, fb = OLD + '/lpd/mask16.npz', NEW + '/lpd/mask16.npz'
    if os.path.exists(fa) and os.path.exists(fb):
        ma, mb = np.load(fa), np.load(fb); B['mask16'] = dict(pixels_equal=round(float((ma['mask'] == mb['mask']).mean()), 5), old=json.loads(str(ma['qa']))['all'], new=json.loads(str(mb['qa']))['all'])
    elif os.path.exists(fb): B['mask16'] = dict(new=json.loads(str(np.load(fb)['qa']))['all'], old='none')
    for f in ('report_labels.json',):
        if os.path.exists(OLD + '/' + f) and os.path.exists(NEW + '/' + f):
            ra, rb = json.load(open(OLD + '/' + f)), json.load(open(NEW + '/' + f)); B['report_labels_ALL'] = dict(old=dict(n=ra['n'], heldout=ra['heldout'], gt_src=ra['per_scene']['ALL']['gt_src'], all=ra['per_scene']['ALL']['all']),
                                                                                                                new=dict(n=rb['n'], heldout=rb['heldout'], gt_src=rb['per_scene']['ALL']['gt_src'], all=rb['per_scene']['ALL']['all']))
    REP['labels'] = B; print('B', json.dumps(B, indent=1), flush=True)


def part_c():
    fa, fb = OLD + '/lpd/feats.json', NEW + '/lpd/feats.json'
    if not (os.path.exists(fa) and os.path.exists(fb)): print('C features: not cached yet'); return
    a, b = json.load(open(fa)), json.load(open(fb)); REP['features'] = {k: dict(old=a.get(k), new=b[k]) for k in sorted(b)}
    for k, v in REP['features'].items(): print('C', k, 'old', v['old'], 'new', v['new'], flush=True)


if __name__ == '__main__':
    print('QA', OLD, '(%s)' % NT.mode_of(OLD), '->', NEW, '(%s)' % NT.mode_of(NEW), flush=True)
    part_b(); part_c(); part_a()
    json.dump(REP, open(NEW + '/qa_nv30.json.tmp', 'w'), indent=1); os.replace(NEW + '/qa_nv30.json.tmp', NEW + '/qa_nv30.json'); print('QA_NV30_DONE', NEW + '/qa_nv30.json', flush=True)
