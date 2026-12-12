#!/usr/bin/env python3
"""maskseq.py -- per-pixel BODY MAPS of the held-out TEST clips at the last context frame AND at every scored future frame, from the
simulator's instance segmentation (user 2026-12-07: evaluate generated videos with the simulator ground truth, not with optical flow, which
loses objects). mask16.py's body_map() applied frame by frame (the same colour -> body rules, the same resize / crop as the clip).
Frames: clip frame 16 and 16 + f for f in EVF = 4, 8, ..., 88 (the frames every state model is scored on): 23 frames.
Self-check: the map at frame 16 must equal mask16.npz. Reads the local segmentation shards ($SEG_LOCAL, as mask16.py). CPU.
-> ONE file <set>/lpd/maskseq_test.npz: stems (test clips, the order of gt.npz), ci (their rows in gt.npz), frames (23 clip frames),
   mask (n, 23, 384, 672) uint16 (body + 1, 0 none)."""
import os, sys, json, glob, tarfile, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mask16 as MK
GT, SL = MK.GT, MK.SL; REF, H, W = MK.REF, MK.H, MK.W; EVF = list(range(4, 89, 4)); CFR = [REF] + [REF + f for f in EVF]


def main():
    roots = [r for r in os.environ.get('SEG_LOCAL', '').split(':') if r]; assert roots, 'set SEG_LOCAL to the directory that holds segmentation/<scene>/*.tar'
    z = np.load(GT.OUT + '/gt.npz'); GT.NT.check(GT.SUB, z, 'gt.npz'); stems = [str(s) for s in z['stems']]; off = z['off']; held = np.asarray(z['heldout'], bool)
    te = [i for i in range(len(stems)) if held[i]]; lim = int(os.environ.get('MASKSEQ_LIMIT', '0')); te = te[:lim] if lim else te; row = {i: k for k, i in enumerate(te)}
    man = {}
    for l in open(GT.SUB + '/manifest.jsonl'):
        r = json.loads(l); man[r['stem']] = r
    SRC = GT.src_index(); srcf = {int(SRC[cf]): j for j, cf in enumerate(CFR)}; assert len(srcf) == len(CFR), 'two scored clip frames map to the same source frame'
    want = collections.defaultdict(dict)
    for i in te: r = man[stems[i]]; want[r['scene']][r['run']] = (i, r['camera'])
    mask = np.zeros((len(te), len(CFR), H, W), np.uint16); have = np.zeros((len(te), len(CFR)), bool); meta = {}
    for scene in sorted(want):
        tars = sorted(t for r in roots for t in glob.glob('%s/segmentation/%s/*.tar' % (r, scene))); need = dict(want[scene]); ph = np.load('%s/physics_%s.npz' % (GT.META, scene))
        for tp in tars:
            if not need: break
            with tarfile.open(tp, 'r:') as tf:
                for m in tf:
                    if not m.isfile() or not m.name.endswith('.png'): continue
                    run, fn = m.name.split('/', 1)
                    if run not in need: continue
                    cam, fnum = fn[:-4].rsplit('_', 1); i, mycam = need[run]
                    if cam != mycam or int(fnum) not in srcf: continue
                    j = srcf[int(fnum)]; png = tf.extractfile(m).read(); stem = stems[i]; key = '%s|%s|' % (run, cam)
                    if i not in meta:
                        za = np.load('%s/simgt_allcam/%s.npz' % (GT.SUB, stem)); GT.chk_cf(za, cam + '|cf', 'simgt_allcam/' + stem)
                        meta[i] = (ph[key + 'colors'], ph[key + 'com'].astype(np.float64), za[cam + '|owner'].astype(np.int64), za[cam + '|calib'])
                    col, com, own, cal = meta[i]; bm, nb, _ = MK.body_map(png, col, com, own, cal, int(fnum)); assert nb == int(off[i + 1] - off[i]) and bm.max() < nb, (stem, nb)
                    mask[row[i], j] = (bm + 1).astype(np.uint16); have[row[i], j] = True
                    if have[row[i]].all(): del need[run]; del meta[i]
        print(scene, 'clips', len(want[scene]), 'missing', len(need), flush=True)
    assert have.all(), 'segmentation frames missing for %d (clip, frame) pairs, e.g. clip %s' % (int((~have).sum()), stems[te[int(np.nonzero(~have.all(1))[0][0])]])
    m16 = np.load(GT.OUT + '/mask16.npz'); assert [str(s) for s in m16['stems']] == stems; same = float((m16['mask'][te] == mask[:, 0]).mean()); print('self-check: frame 16 equals mask16.npz on %.6f of the pixels' % same, flush=True); assert same == 1.0
    out = GT.OUT + '/maskseq_test'
    if lim: print('MASKSEQ_SMOKE_OK', len(te), 'clips'); return
    np.savez_compressed(out + '.tmp.npz', stems=np.array([stems[i] for i in te]), ci=np.array(te, np.int64), frames=np.array(CFR, np.int64), mask=mask, **GT.NT.stamp(GT.SUB)); os.replace(out + '.tmp.npz', out + '.npz')
    print('MASKSEQ_DONE', out + '.npz', mask.shape, 'pixels on a body %.3f' % float((mask > 0).mean()), flush=True)


if __name__ == '__main__': main()
