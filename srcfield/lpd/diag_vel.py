#!/usr/bin/env python3
"""diag_vel.py -- is the motion seen in the context a usable predictor of the motion right after it? (2026-12-07, after diag_err.py: the
constant-velocity path from the last 4 context frames is WORSE than 'not moving' already 2 frames later.) Exact COM tracks of gt.npz, CPU.
Dynamic bodies (moving more than 0.25 token within 68 future frames, in frame at 16, valid to frame 20) of the held-out clips and of all clips."""
import os, sys, json
import numpy as np
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); C = os.environ.get('LPD_SUB', DW + '/data/nvsynth/mt3sub') + '/lpd'; print('set', C, flush=True)   # another set: LPD_SUB
z = np.load(C + '/gt.npz'); P, ok, off, held, scene = z['P'].astype(np.float64), z['ok'], z['off'], z['heldout'], [str(s) for s in z['scene']]
dep = np.load(C + '/gt_depth.npz')['depth']; nb = np.diff(off); clip = np.repeat(np.arange(len(nb)), nb); R = 16
inf = ok[:, :R + 5].all(1) & (P[:, R, 0] >= 0) & (P[:, R, 0] <= 21) & (P[:, R, 1] >= 0) & (P[:, R, 1] <= 12)
d = np.linalg.norm(P[:, R + 1:R + 69] - P[:, R:R + 1], axis=-1); d[~ok[:, R + 1:R + 69]] = 0; dyn = inf & (d.max(1) > 0.25)
n = lambda a: np.linalg.norm(a, axis=-1)
def rep(tag, s):
    if not s.any(): print('==', tag, 'bodies 0 (nothing to report)'); return
    vp4, vn4 = (P[s, R] - P[s, R - 4]) / 4, (P[s, R + 4] - P[s, R]) / 4; vp1, vn1 = P[s, R] - P[s, R - 1], P[s, R + 1] - P[s, R]
    e4 = n(vp4 - vn4); sp = n(vn4); cos = (vp4 * vn4).sum(-1) / np.maximum(n(vp4) * sp, 1e-9); mv = (sp > 0.02) & (n(vp4) > 0.02); srt = np.sort(e4)[::-1]
    print('==', tag, 'bodies', int(s.sum()))
    print('  speed after (tok/frame, 4-frame): mean %.3f median %.3f | speed before: mean %.3f median %.3f' % (sp.mean(), np.median(sp), n(vp4).mean(), np.median(n(vp4))))
    print('  |v before - v after|: mean %.3f median %.3f p90 %.3f | relative to the speed after, median %.3f | worst 5 %% of the bodies carry %.2f of the sum' % (e4.mean(), np.median(e4), np.percentile(e4, 90), np.median(e4[mv] / sp[mv]), srt[:max(1, len(srt) // 20)].sum() / srt.sum()))
    print('  both moving (%d): cos median %.3f, share cos < 0.5: %.3f, speed ratio after / before q10 %.2f q50 %.2f q90 %.2f' % ((mv.sum(), np.median(cos[mv]), (cos[mv] < 0.5).mean()) + tuple(np.percentile(sp[mv] / n(vp4)[mv], [10, 50, 90]))))
    print('  already at rest before (< 0.02) but moving after: %.3f of the bodies; moving before but at rest after: %.3f' % (((n(vp4) < 0.02) & (sp > 0.02)).mean(), ((n(vp4) > 0.02) & (sp < 0.02)).mean()))
    print('  1-frame: |v(15->16) - v(16->17)| mean %.3f median %.3f (speed mean %.3f)' % (n(vp1 - vn1).mean(), np.median(n(vp1 - vn1)), n(vn1).mean()))
    z16 = dep[s, R]
    for lo, hi in ((0, 0.5), (0.5, 2), (2, 6), (6, 1e9)):
        k = (z16 >= lo) & (z16 < hi)
        if k.any(): print('    depth %.1f-%.0f m: %5d bodies, speed after mean %.3f, |dv| mean %.3f, share of the summed |dv| %.2f' % (lo, min(hi, 99), k.sum(), sp[k].mean(), e4[k].mean(), e4[k].sum() / e4.sum()))
    # per-frame acceleration |P(t+1) - 2 P(t) + P(t-1)| around the end of the context: is frame 16 special, is there a resampling pattern?
    idx = np.nonzero(s)[0]; acc = {t: float(n(P[idx, t + 1] - 2 * P[idx, t] + P[idx, t - 1])[ok[idx, t - 1:t + 2].all(1)].mean()) for t in range(8, 30)}
    print('  mean |second difference| per clip frame 8..29:', ' '.join('%d:%.3f' % (t, a) for t, a in acc.items()))
rep('held-out clips', dyn & held[clip]); rep('all clips', dyn)
for sc in sorted(set(scene)):
    s = dyn & np.array([scene[c] == sc for c in clip]); vp4, vn4 = (P[s, R] - P[s, R - 4]) / 4, (P[s, R + 4] - P[s, R]) / 4; mv = (n(vn4) > 0.02) & (n(vp4) > 0.02)
    cos = (vp4 * vn4).sum(-1) / np.maximum(n(vp4) * n(vn4), 1e-9)
    print('  %-22s bodies %6d | speed after %.3f | |dv| mean %.3f median %.3f | cos median %.3f | ratio after/before median %.2f' % (sc, s.sum(), n(vn4).mean(), n(vp4 - vn4).mean(), np.median(n(vp4 - vn4)), np.median(cos[mv]) if mv.any() else float('nan'), np.median(n(vn4)[mv] / n(vp4)[mv]) if mv.any() else float('nan')))
print('DIAG_VEL_DONE')
