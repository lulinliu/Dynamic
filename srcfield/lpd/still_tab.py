#!/usr/bin/env python3
"""still_tab.py GLOB [TAU] -- tables from eval_gt's still_<NAME>.npz dumps (EVALGT_STILL): per version, the share of (body, frame <= 68) rows whose body has
LEFT its frame-16 place (RMS to frame 16 inside its frame-16 mask > TAU), split by the body's class (2 = struck later, 0 = never moves) and by whether
the REAL video has left the place in that frame. CPU, seconds."""
import sys, glob, json
import numpy as np
fs = sorted(glob.glob(sys.argv[1])); tau = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0; R = []; vers = None
for f in fs:
    z = np.load(f); v = [str(x) for x in z['vers']]; assert vers is None or v == vers, (f, v); vers = v; R.append(z['rows'])
R = np.concatenate(R); le = R[:, 2] <= 68; cls = R[:, 4].astype(int); gone = R[:, 5:] > tau; tru = gone[:, vers.index('real')]; out = {}
for nm, m in (('struck body, the real video has moved it', le & (cls == 2) & tru), ('struck body, not yet moved in the real video', le & (cls == 2) & ~tru), ('static body, still in place in the real video', le & (cls == 0) & ~tru), ('static body, gone in the real video (covered)', le & (cls == 0) & tru)):
    out[nm] = dict(n=int(m.sum()), **{v: float(gone[m, i].mean()) if m.any() else None for i, v in enumerate(vers)})
    print('STILL_TAB %-48s n %6d | ' % (nm, int(m.sum())) + ' | '.join('%s %.3f' % (v.split('/')[-1][:26], out[nm][v]) for v in vers if out[nm][v] is not None), flush=True)
print('STILL_JSON', json.dumps(out))
