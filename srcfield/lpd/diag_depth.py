"""Why does the 3D state diverge with the other cameras? Depth statistics of the bodies by camera rank (0 = the clip's own camera)."""
import os
import numpy as np, sys
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))) + '/data/nvsynth/'
for name in ['mt3sub', 'nvx']:
    g = np.load(DW + name + '/lpd/gt_allcam.npz'); d = np.load(DW + name + '/lpd/gt_allcam_depth.npz')
    ok, off, rank, dep = g['ok'], g['off'], g['rank'], d['depth']; P = g['P']
    assert dep.shape == ok.shape and (d['off'] == off).all(), (dep.shape, ok.shape)
    nb = np.diff(off); brank = np.repeat(rank, nb); print('==', name, 'rows', len(rank), 'bodies', len(brank), 'P', P.shape, 'frames', ok.shape[1])
    for lab, sel in [('own camera (rank 0)', brank == 0), ('other cameras (rank>=1)', brank >= 1)]:
        o = ok[sel]; z = dep[sel]; v16 = o[:, 16]; zz = z[v16]                 # bodies valid at the last context frame = the nodes the model rolls
        z16 = zz[:, 16]; zmin = zz[:, 16:].min(1); zall = z[sel.nonzero()[0][:0]] if False else None
        print(' ', lab, 'bodies valid at frame 16:', int(v16.sum()))
        print('    depth at frame 16 (m): min %.3f  p0.1 %.3f  p1 %.3f  p5 %.3f  median %.3f  p99 %.3f' % ((z16.min(),) + tuple(np.percentile(z16, [0.1, 1, 5, 50, 99]))))
        for t in (0.25, 0.5, 1.0): print('    share with depth at frame 16 < %.2f m: %.4f   | share whose depth over frames 16..106 (valid or not) falls below it: %.4f' % (t, (z16 < t).mean(), (zmin < t).mean()))
        print('    share whose depth goes <= 0.05 m (behind / at the camera) within the 90 future frames: %.4f' % (zmin <= 0.05).mean())
        r = np.log(z16.clip(min=1e-3) / 4.0); print('    log(depth/4 m) at frame 16: mean %.3f  sd %.3f  (the head predicts this; clamp +-4)' % (r.mean(), r.std()))
        # sensitivity of the nominal projection: tokens moved per metre of lateral motion = 21 / depth
        s = 21.0 / z16.clip(min=0.05); print('    tokens per metre (21/depth): median %.1f  p99 %.1f  max %.1f' % (np.median(s), np.percentile(s, 99), s.max()))
    # per clip: sd of log depth across the bodies of one row (what a per-clip guess cannot explain)
print('DEPTH_DIAG_DONE')
