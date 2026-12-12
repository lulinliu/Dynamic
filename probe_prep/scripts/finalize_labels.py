#!/usr/bin/env python3
"""finalize_labels.py -- after prep_nv_clips.py (clips + DIS labels, camera choice) and simgt_labels.py (GT for all cameras):
  1. labels_simgt/nvpool/{labels,ctxlabels}/<stem>.npz for the SELECTED camera, same keys as the DIS labels
     (v, v_DIS = v, m, m_M1 = m, nvalid, c_tok = 0, obj, unk, src; c1 = 1 where valid, 0 on UNKNOWN tokens (moving masks without a usable
     motion, see simgt_labels.labels) so the probe's fut task skips them; ctxlabels = rows 0..3 incl. c1, which the bundle's OBS_VALID patch
     uses as the obs task's valid mask)
  2. lists/train_sub_nv.txt (stems with a clip and both label sets) and lists/heldout_sub_nv.txt (int(md5(stem)[:8], 16) % 10 == 0, the
     probe's own rule = lists/nv_heldout.txt of the original)
  3. report_labels.json + a printed table: DIS vs GT on the selected camera, per scene, on all rows and on the probe's two rows
     (row 3 = obs, latent 3 -> 4 = frames 12 -> 16; row 4 = fut, latent 4 -> 5 = frames 16 -> 17):
     moving-token IoU, share of DIS-moving tokens the GT calls static, share of GT-moving tokens DIS misses, and on tokens moving in both the
     median |v_dis| / |v_gt| and the mean cos; the GT's label sources (share from mask centroids, unknown tokens per moving token); and each set's
     self-consistency row 3 -> row 4 (mean cos on tokens moving in both, share of row-3 movers still moving: the probe's cv_fut baseline)."""
import os, sys, json, hashlib, collections
import numpy as np
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'; SUB = os.environ.get('LPD_SUB', DW + '/data/nvsynth/mt3sub')   # another set of the same form: LPD_SUB
REFSET = os.environ.get('NV_REF_SET', '')   # when set: the lists written here must be identical to that set's lists (same clips, same held-out clips), else fail


def main():
    runs = set(l.strip() for l in open(SUB + '/runs.txt') if l.strip()); man = {}
    for l in open(SUB + '/manifest.jsonl'):
        r = json.loads(l)
        if r['run'] in runs: man[r['stem']] = r   # the subset only (the manifest also holds smoke-test runs outside train_mt3_nv.txt)
    for d in ('labels_simgt/nvpool/labels', 'labels_simgt/nvpool/ctxlabels', 'lists'): os.makedirs('%s/%s' % (SUB, d), exist_ok=True)
    ok, miss = [], collections.Counter(); acc = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for stem, r in sorted(man.items()):
        fd = '%s/labels_dis/nvpool/labels/%s.npz' % (SUB, stem); fg = '%s/simgt_allcam/%s.npz' % (SUB, stem); cam = r['camera']
        if not os.path.exists('%s/clips/%s.mp4' % (SUB, stem)) or not os.path.exists(fd): miss['dis'] += 1; continue
        if not os.path.exists(fg): miss['simgt'] += 1; continue
        g = np.load(fg)
        if cam + '|v' not in g.files: miss['simgt_cam'] += 1; continue
        v, m, nv, ob, cal, unk, src = (g[cam + '|' + k] for k in ('v', 'm', 'nvalid', 'obj', 'calib', 'unk', 'src')); ex = dict(cf=g[cam + '|cf']) if cam + '|cf' in g.files else {}   # cf: the mapping the labels were made with
        c1 = (((~m) | (nv > 0)) & ~unk).astype(np.float16)   # unknown tokens (moving masks with no usable motion) -> c1 = 0: the probe's fut task skips them
        np.savez_compressed('%s/labels_simgt/nvpool/labels/%s.npz' % (SUB, stem), v=v, v_DIS=v, m=m, m_M1=m, nvalid=nv, c_tok=np.zeros_like(m), c1=c1, obj=ob,
                            unk=unk, src=src, calib=cal, **ex)
        for x in (acc[r['scene']]['srcs'], acc['ALL']['srcs']):
            x['m'].append(int(m.sum())); x['src2'].append(int((src == 2).sum())); x['unk'].append(int(unk.sum()))
            x['m4'].append(int(m[4].sum())); x['unk4'].append(int(unk[4].sum()))
        np.savez_compressed('%s/labels_simgt/nvpool/ctxlabels/%s.npz' % (SUB, stem), v=v[:4], m=m[:4], nvalid=nv[:4], v_DIS=v[:4], m_M1=m[:4], c1=c1[:4])   # c1: obs validity (bundle OBS_VALID patch)
        ok.append(stem); d = np.load(fd)
        for nm, (vv, mm_) in (('self_r3r4_dis', (d['v'], d['m'])), ('self_r3r4_gt', (v, m))):   # row 3 (obs) -> row 4 (fut) on the same token: what the
            b2 = mm_[3] & mm_[4]                                                                    # probe's constant-velocity baseline cv_fut relies on
            for x in (acc[r['scene']][nm], acc['ALL'][nm]):
                x['n3'].append(int(mm_[3].sum())); x['nb'].append(int(b2.sum()))
                if b2.any():
                    na, nb = np.linalg.norm(vv[3][b2], axis=-1), np.linalg.norm(vv[4][b2], axis=-1); x['cos'].extend(((vv[3][b2] * vv[4][b2]).sum(-1) / np.maximum(na * nb, 1e-6)).tolist())
        for nm, rows in (('all', slice(None)), ('row3_obs', slice(3, 4)), ('row4_fut', slice(4, 5))):
            md, mg, vd, vg = d['m'][rows], m[rows], d['v'][rows], v[rows]; both = md & mg; a = acc[r['scene']][nm]; b = acc['ALL'][nm]
            for x in (a, b):
                x['n_dis'].append(int(md.sum())); x['n_gt'].append(int(mg.sum())); x['n_both'].append(int(both.sum())); x['n_union'].append(int((md | mg).sum()))
                if both.any():
                    na, nb = np.linalg.norm(vd[both], axis=-1), np.linalg.norm(vg[both], axis=-1)
                    x['ratio'].extend((na / np.maximum(nb, 1e-6)).tolist()); x['cos'].extend(((vd[both] * vg[both]).sum(-1) / np.maximum(na * nb, 1e-6)).tolist())
    ho = [s for s in ok if int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 10 == 0]
    open(SUB + '/lists/train_sub_nv.txt', 'w').write(''.join(s + '\n' for s in ok)); open(SUB + '/lists/heldout_sub_nv.txt', 'w').write(''.join(s + '\n' for s in ho))
    if REFSET:
        for f in ('train_sub_nv.txt', 'heldout_sub_nv.txt'): assert open('%s/lists/%s' % (SUB, f)).read() == open('%s/lists/%s' % (REFSET, f)).read(), 'lists/%s differs from %s: not the same clips (missing %s)' % (f, REFSET, dict(miss))
    rep = {}
    for sc, D in acc.items():
        rep[sc] = {}
        for nm, x in D.items():
            if nm == 'calib': continue
            if nm.startswith('self_'):
                rep[sc][nm] = dict(cos_mean=round(float(np.mean(x['cos'])), 3) if x['cos'] else None, keep=round(np.sum(x['nb']) / max(np.sum(x['n3']), 1), 3)); continue
            if nm == 'srcs':
                rep[sc]['gt_src'] = dict(moving=int(np.sum(x['m'])), share_mask_centroid=round(np.sum(x['src2']) / max(np.sum(x['m']), 1), 3),
                                         unknown_per_moving=round(np.sum(x['unk']) / max(np.sum(x['m']), 1), 3),
                                         row4_unknown_per_moving=round(np.sum(x['unk4']) / max(np.sum(x['m4']), 1), 3)); continue
            S = {k: int(np.sum(x[k])) for k in ('n_dis', 'n_gt', 'n_both', 'n_union')}
            rep[sc][nm] = dict(S, iou=round(S['n_both'] / max(S['n_union'], 1), 3), dis_not_gt=round(1 - S['n_both'] / max(S['n_dis'], 1), 3),
                               gt_not_dis=round(1 - S['n_both'] / max(S['n_gt'], 1), 3), ratio_med=round(float(np.median(x['ratio'])), 3) if x['ratio'] else None,
                               cos_mean=round(float(np.mean(x['cos'])), 3) if x['cos'] else None)
    json.dump(dict(n=len(ok), heldout=len(ho), missing=dict(miss), per_scene=rep), open(SUB + '/report_labels.json', 'w'), indent=1)
    print('FINAL clips with both label sets', len(ok), 'held-out', len(ho), 'missing', dict(miss))
    print('%-22s | %-40s | %-40s | %-6s | %-24s | %s' % ('scene', 'all rows: IoU dis!gt gt!dis |dis|/|gt| cos', 'row4 (fut): IoU dis!gt gt!dis ratio cos', 'row3',
                                                         'GT: centroid-share unk/mov', 'r3->r4 cos DIS GT'))
    for sc in sorted(rep, key=lambda s: (s == 'ALL', s)):
        a, f, o, s_ = rep[sc]['all'], rep[sc]['row4_fut'], rep[sc]['row3_obs'], rep[sc]['gt_src']
        print('%-22s | %.2f %.2f %.2f %s %s | %.2f %.2f %.2f %s %s | %.2f | %.2f %.2f | %s %s' % (sc, a['iou'], a['dis_not_gt'], a['gt_not_dis'], a['ratio_med'], a['cos_mean'],
              f['iou'], f['dis_not_gt'], f['gt_not_dis'], f['ratio_med'], f['cos_mean'], o['iou'], s_['share_mask_centroid'], s_['unknown_per_moving'],
              rep[sc]['self_r3r4_dis']['cos_mean'], rep[sc]['self_r3r4_gt']['cos_mean']))


if __name__ == '__main__':
    main()
