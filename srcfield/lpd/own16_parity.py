#!/usr/bin/env python3
"""own16_parity.py NEW_ARM_DIR ARCHIVED_ARM_DIR -- does a re-run of an archived arm on a few clips reproduce the archived samples (own16 diagnostic,
step 0)? Compares the latent rows of the clips of NEW with the rows of the same clips in ARCHIVED: maximum absolute difference, RMS of the
difference relative to the RMS of the archived future latents, and the same for the context rows (must be identical: they are the real latents).
Exit 0 and 'OWN16_PARITY_OK' if every clip's relative RMS on the future rows is <= TOL (default 0.01); exit 7 otherwise. CPU."""
import sys, json
import numpy as np
new, old = sys.argv[1], sys.argv[2]; TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01; NC = 5
rn, ro = json.load(open(new + '/result.json')), json.load(open(old + '/result.json')); cn, co = [int(c) for c in rn['clips']], [int(c) for c in ro['clips']]
a, b = np.load(new + '/samples.npy', mmap_mode='r'), np.load(old + '/samples.npy', mmap_mode='r'); bad = []
for k in ('state_file', 'state_thr', 'steps', 'carry'): assert rn['args'].get(k) == ro['args'].get(k), (k, rn['args'].get(k), ro['args'].get(k))
print('OWN16_PARITY ownership recorded: new run %r, archive %r (arms archived before 07:30 on 2026-12-12 recorded it only in the job log; the latents decide)' % (rn['args'].get('own'), ro['args'].get('own')), flush=True)
for i, c in enumerate(cn):
    x, y = np.asarray(a[i], np.float64), np.asarray(b[co.index(c)], np.float64); d = x - y; rel = float(np.sqrt((d[NC:] ** 2).mean()) / np.sqrt((y[NC:] ** 2).mean())); ctx = float(np.abs(d[:NC]).max())
    print('OWN16_PARITY clip %d: future latents max |diff| %.3g, relative RMS %.3g (tolerance %.3g); context rows max |diff| %.3g; bitwise identical: %s' % (c, float(np.abs(d[NC:]).max()), rel, TOL, ctx, bool(np.array_equal(a[i], b[co.index(c)]))), flush=True)
    if rel > TOL or ctx > 0: bad.append(c)
print('OWN16_PARITY_OK the re-run reproduces the archived arm on %d clip(s)' % len(cn) if not bad else 'OWN16_PARITY_FAIL clips %s' % bad, flush=True); sys.exit(7 if bad else 0)
