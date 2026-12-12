#!/usr/bin/env python3
"""dl_nv_rot.py [SCENE ...] -- the ROTATION and VELOCITY of every object of the runs of a set (all 4 cameras), streamed from the public HF dataset
and packed one file per scene next to physics_<scene>.npz (which holds only the centre of mass):
  meta/physrot_<scene>.npz   '<run>|<cam>|rot' (N_obj, 150, 4) f32 quaternion wxyz in CAMERA coordinates (HANDOFF section 5: trusted),
                             '<run>|<cam>|vel' (N_obj, 150, 3) f32 linear velocity in camera coordinates (m/s),
                             '<run>|<cam>|colors' (N_obj, 4) u8 the segmentation colours of the rows, when the file carries them (must equal those of physics_<scene>.npz)
Same environment as dl_nv_meta.py: NV_META (output folder) and NV_RUNS (run list). A finished scene is skipped. Nothing is executed from the
download; arrays are read with numpy (no pickle). `_spin` is NOT kept (not in camera coordinates, see HANDOFF)."""
import os, sys, io, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import hfnv, dl_nv_meta as M


def one_scene(sc):
    runs = sorted(r for r in M.runs_all() if M.scene_of(r) == sc); want = set(runs); t0 = time.time(); fo = '%s/physrot_%s.npz' % (M.OUT, sc)
    if os.path.exists(fo): print('skip', sc, flush=True); return
    out = {}
    for path in hfnv.shards_for('physics', sc, runs):
        print(sc, path, flush=True)
        for m, b in hfnv.stream(path):
            run, fn = m.name.split('/', 1)
            if run not in want: continue
            for suf, key in (('_rot.npz', 'rot'), ('_velocity.npz', 'vel')):
                if fn.endswith(suf):
                    cam = fn[:-len(suf)]; z = np.load(io.BytesIO(b), allow_pickle=False); out['%s|%s|%s' % (run, cam, key)] = z['data'].astype(np.float32)
                    if key == 'rot' and 'segmentation_colors' in z.files: out['%s|%s|colors' % (run, cam)] = z['segmentation_colors'].astype(np.uint8)
    have = {k.split('|')[0] for k in out if k.endswith('|rot')}; miss = sorted(want - have); sh = sorted({tuple(v.shape[1:]) for k, v in out.items() if k.endswith('|rot')})
    np.savez_compressed(fo + '.tmp.npz', **out); os.replace(fo + '.tmp.npz', fo)
    print('ROT_SCENE', sc, 'runs', len(runs), 'with rot', len(have), 'missing', len(miss), miss[:5], 'rot shapes', sh, '%.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    os.makedirs(M.OUT, exist_ok=True); M.runs_all()
    from multiprocessing import Pool
    sc = sys.argv[1:] or hfnv.SCENES
    with Pool(min(len(sc), int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))) as P: P.map(one_scene, sc)
    print('ROT_DONE', flush=True)
