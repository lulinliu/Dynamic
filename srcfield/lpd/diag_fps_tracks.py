#!/usr/bin/env python3
"""diag_fps_tracks.py -- why is the 'zero' baseline of Physics-IQ HIGHER on the native 30 fps clips (0.821) than on the resampled 24 fps clips
(0.688), although 90 native frames are 3.0 s and 90 resampled frames 3.75 s? Same clips, same tokens (clip frame 16 is the same source frame),
tracks of lpd/wisa_tracks.py on both versions. Compared at the SAME PHYSICAL TIME after frame 16: native future frame 5k <-> resampled future
frame 4k (k / 6 s). CPU job, reads two tracks.npz, prints only."""
import os
import numpy as np
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
for name, pn, pr in (('PIQ', DW + '/data/physiq/nat/lpd/tracks.npz', DW + '/data/physiq/lpd/tracks.npz'),):
    zn, zr = np.load(pn), np.load(pr); sn = [str(s) for s in zn['stems']]; sr = [str(s) for s in zr['stems']]; assert sn == sr, 'clip order differs'
    Dn, Vn, Dr, Vr = zn['D'], zn['valid'], zr['D'], zr['valid']; t1 = np.array([s.endswith('_t1') for s in sn]); print(name, 'clips', len(sn), 'take-1', int(t1.sum()))
    for k in (4, 8, 12, 16):                                             # physical time k / 6 s
        fn, fr = 5 * k - 1, 4 * k - 1; an, ar = np.linalg.norm(Dn[:, :, fn], axis=-1), np.linalg.norm(Dr[:, :, fr], axis=-1); vn, vr = Vn[:, :, fn], Vr[:, :, fr]
        both = vn & vr & t1[:, None]; on = vn & ~vr & t1[:, None]; orr = ~vn & vr & t1[:, None]
        mv = lambda m, a: (float(a[m].mean()) if m.any() else float('nan'), float((a[m] > 0.25).mean()) if m.any() else float('nan'))
        print('  t = %.2f s (native frame %d, resampled frame %d): valid native %.4f resampled %.4f | both %d: mean |D| native %.3f resampled %.3f (agreement of the two measurements: mean |Dn - Dr| %.3f)'
              % (k / 6, fn + 1, fr + 1, vn[t1].mean(), vr[t1].mean(), int(both.sum()), an[both].mean(), ar[both].mean(), float(np.linalg.norm(Dn[:, :, fn] - Dr[:, :, fr], axis=-1)[both].mean())))
        print('      valid ONLY on native %d: mean |D| %.3f, share moving > 0.25 token %.3f | valid ONLY on resampled %d: mean |D| %.3f, share moving %.3f | among both-valid: share moving native %.3f resampled %.3f'
              % (int(on.sum()), *mv(on, an), int(orr.sum()), *mv(orr, ar), mv(both, an)[1], mv(both, ar)[1]))
    # the 'dyn' class (largest |D| over the valid frames 1..68 > 0.25 token) and its mean displacement, per version
    for lab, D, V in (('native', Dn, Vn), ('resampled', Dr, Vr)):
        nrm = np.linalg.norm(D, axis=-1); dmax = (nrm[:, :, :68] * V[:, :, :68]).max(2); dyn = (dmax > 0.25) & V[:, :, 0] & t1[:, None]
        m = V[:, :, :68] & dyn[..., None]; print('  %-9s dyn nodes %d (%.2f per take-1 clip); mean |D| over their valid frames 1..68: %.3f; their valid share at frame 68: %.3f; dyn nodes with dmax > 2 tokens: %d'
                                                 % (lab, int(dyn.sum()), dyn.sum() / t1.sum(), float(nrm[:, :, :68][m].mean()), float(V[:, :, 67][dyn].mean()), int((dmax[dyn] > 2).sum())))
print('DIAG_FPS_TRACKS_DONE')
