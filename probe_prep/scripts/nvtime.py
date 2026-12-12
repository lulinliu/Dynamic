#!/usr/bin/env python3
"""nvtime.py -- THE clip-frame -> source-frame mapping of the NVIDIA sets. One definition; every script that cuts clips or reads labels at
clip frames (prep_nv_clips, nvx_clips, nv_reclip, simgt_labels, finalize_labels, gt_tracks, mask16, diag_vel) gets its frames from here.

A clip has 107 frames; the raw videos have 150 frames at 30 fps. Two mappings:
  near24  (legacy; every set made before 2026-12-07) a 24 fps timeline, each clip frame = the NEAREST source frame, window centred:
          t0 = max(0, (dur - 106 / 24 - 1e-3) / 2), SRC[k] = argmin |t_src - (t0 + k / 24)| -> 9, 10, 11, 12, 14, ...: every 4th step spans
          TWO source frames (the video judders, per-frame velocities jump by 2 x; seen in the COM tracks, lpd/diag_vel.py).
  seq30   (2026-12-07) the native 30 fps: consecutive source frames, clip frame k = source frame S0 + k with S0 = near24[16] - 16
          (= 13 for 150 source frames), so CLIP FRAME 16 IS THE SAME SOURCE FRAME (29) IN BOTH MAPPINGS: the context ends at the same instant.
          The 90 future frames then span 3.0 s instead of 3.75 s.

A set DECLARES its mapping in <set>/time.json (written once by --init, before anything else is built in the set); a set without that file is a
legacy near24 set. src_index(set) reads the declaration, so a script cannot use a mapping other than the one of the set it works in. Outputs
carry a stamp (stamp() -> time_mode, src) and readers call check(): a file built with another mapping is refused loudly.

  python nvtime.py --init <set dir> seq30      declare a new set (creates the directory; refuses to change an existing declaration)"""
import os, sys, json            # numpy only inside stamp(): --init and the mapping itself run with any python

NF, REF, SFPS, MODES = 107, 16, 30.0, ('near24', 'seq30')


def near24(n_src=150):
    dur = n_src / SFPS; t0 = max(0.0, (dur - (NF - 1) / 24.0 - 1e-3) / 2); ts = [i / SFPS for i in range(n_src)]
    return t0, [min(range(n_src), key=lambda i: (abs(ts[i] - (t0 + k / 24.0)), i)) for k in range(NF)]      # nearest source frame (ties: the earlier one, as np.argmin)


def index(mode, n_src=150):
    """the source frame of every clip frame (107,)"""
    assert mode in MODES, mode; t0, idx = near24(n_src)
    if mode == 'near24': return idx
    s0 = idx[REF] - REF; out = [s0 + k for k in range(NF)]; assert s0 >= 0 and out[-1] < n_src and out[REF] == idx[REF], (s0, n_src); return out


def mode_of(root):
    """the mapping the set at <root> declares (no time.json: a legacy set, near24); the stored frame list must be what the mode gives today"""
    f = os.path.join(root, 'time.json')
    if not os.path.exists(f): return 'near24'
    d = json.load(open(f)); assert d['mode'] in MODES and d['src'] == index(d['mode'], d['n_src']), 'time.json of %s does not match nvtime.py' % root
    return d['mode']


def src_index(root, n_src=150): return index(mode_of(root), n_src)
def clip_fps(root): return 24 if mode_of(root) == 'near24' else 30
def t0_of(root, n_src=150): return near24(n_src)[0] if mode_of(root) == 'near24' else src_index(root, n_src)[0] / SFPS
def stamp(root):
    import numpy as np
    return dict(time_mode=np.array(mode_of(root)), src=np.array(src_index(root), np.int16))


def check(root, z, what):
    """z: an opened npz (or a dict) made for the set at <root>. Files made before the stamp existed have none: they are near24 files."""
    mode = mode_of(root); keys = z.files if hasattr(z, 'files') else list(z)
    if 'time_mode' in keys:
        assert str(z['time_mode']) == mode and [int(x) for x in z['src']] == src_index(root), '%s was built with mapping %s, the set %s declares %s' % (what, str(z['time_mode']), root, mode)
    else: assert mode == 'near24', '%s carries no time stamp (a legacy near24 file) but the set %s declares %s' % (what, root, mode)


def init(root, mode, n_src=150):
    assert mode in MODES, mode; f = os.path.join(root, 'time.json'); d = dict(mode=mode, n_src=n_src, src=index(mode, n_src), clip_frames=NF, ref_frame=REF, source_fps=SFPS,
                                                                          note='clip frame k = source frame src[k]; written by probe_prep/scripts/nvtime.py --init')
    if os.path.exists(f):
        old = json.load(open(f)); assert old['mode'] == mode and old['src'] == d['src'], 'the set %s already declares %s' % (root, old['mode']); return d
    os.makedirs(root, exist_ok=True); json.dump(d, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f); return d


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--init': d = init(sys.argv[2], sys.argv[3]); print('declared', sys.argv[2], d['mode'], 'src', d['src'][:6], '...', d['src'][REF], '...', d['src'][-1])
    else:
        a, b = index('near24'), index('seq30'); print('near24', a[:20], '... [16] =', a[REF], '... last', a[-1]); print('seq30 ', b[:20], '... [16] =', b[REF], '... last', b[-1])
