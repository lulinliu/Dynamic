#!/usr/bin/env python3
"""dl_nv_meta.py [SCENE ...] -- per-run metadata of the mt3 subset runs (all 4 cameras), packed one file per scene and modality (the lab's
project quota is near its file-count limit, so nothing is unpacked per run):
  meta/physics_<scene>.npz   '<run>|<cam>|com' (N_obj, 150, 3) f32 COM in CAMERA coordinates (USD: x right, y up, looks down -z; metres),
                             '<run>|<cam>|colors' (N_obj, 4) u8 RGBA segmentation colours of the same rows   (from <cam>_com.npz)
  meta/static_<scene>.json   {run: {cam: [objects: prim_path, segmentation_color, properties (mass, friction, restitution ...)]}}
  meta/cameras_<scene>.json  {run: {cam: {focal_length, principal_point, pose_world2cam (frame 0), constant: all 150 frames equal}}}
  meta/captions_<scene>.json {run: {cam: {vlm: <model name>, long: <VLM caption>, physics: <caption_physics.long>}}}
Runs = data/nvsynth/mt3sub/runs.txt (written here on first use: the shard-5 runs that are in train_mt3_nv.txt)."""
import os, sys, io, json, glob, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import hfnv
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'; RAW = DW + '/data/nvsynth/raw_rgb'; OUT = os.environ.get('NV_META', DW + '/data/nvsynth/meta')
LIST = DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/cdiag/mt3/lists/train_mt3_nv.txt'; RUNS = os.environ.get('NV_RUNS', DW + '/data/nvsynth/mt3sub/runs.txt')
# NV_META / NV_RUNS: another set (data/nvsynth/nvx, srcfield/slurm/lpd_nvx_*.sbatch); NV_RUNS must then exist already (it is not derived from the mt3 list)


def runs_all():
    if not os.path.exists(RUNS):
        want = set(l.strip()[3:] for l in open(LIST) if l.strip())
        rr = sorted(r for r in (os.path.basename(p.rstrip('/')) for p in glob.glob(RAW + '/*/*/')) if r in want)
        os.makedirs(os.path.dirname(RUNS), exist_ok=True); open(RUNS, 'w').write(''.join(r + '\n' for r in rr))
    return [l.strip() for l in open(RUNS) if l.strip()]


def scene_of(run): return run.rsplit('_', 2)[0]


def one_scene(sc):
    runs = sorted(r for r in runs_all() if scene_of(r) == sc); want = set(runs); t0 = time.time()
    fo = '%s/captions_%s.json' % (OUT, sc)
    if os.path.exists(fo): print('skip', sc, flush=True); return
    phys, static, cams, caps = {}, {}, {}, {}
    for mod in ('physics', 'cameras', 'captions'):
        for path in hfnv.shards_for(mod, sc, runs):
            print(sc, mod, path, flush=True)
            for m, b in hfnv.stream(path):
                run, fn = m.name.split('/', 1)
                if run not in want: continue
                if mod == 'physics':
                    if fn.endswith('_com.npz'):
                        cam = fn[:-8]; z = np.load(io.BytesIO(b)); phys['%s|%s|com' % (run, cam)] = z['data'].astype(np.float32)
                        phys['%s|%s|colors' % (run, cam)] = z['segmentation_colors'].astype(np.uint8)
                    elif fn.endswith('_static.json'):
                        static.setdefault(run, {})[fn[:-12]] = json.loads(b)['objects']
                elif mod == 'cameras' and fn.endswith('.json'):
                    c = json.loads(b)['camera']; cam = fn[:-5]
                    const = all(len(set(map(lambda x: json.dumps(x), c[k]))) == 1 for k in ('focal_length', 'principal_point', 'pose_world2cam'))
                    cams.setdefault(run, {})[cam] = dict(focal_length=c['focal_length'][0], principal_point=c['principal_point'][0],
                                                         pose_world2cam=c['pose_world2cam'][0], constant=const)
                elif mod == 'captions':
                    if fn.endswith('_physics.json'):
                        caps.setdefault(run, {}).setdefault(fn[:-13], {})['physics'] = json.loads(b).get('caption_physics', {}).get('long', '')
                    elif fn.endswith('.json') and '_' not in fn:   # <Cam>.json = the base VLM caption (camera names have no '_')
                        d = json.loads(b); k = next(iter(d)); caps.setdefault(run, {}).setdefault(fn[:-5], {}).update(vlm=k, long=d[k].get('long', ''))
    miss = dict(physics=sorted(want - {k.split('|')[0] for k in phys}), cameras=sorted(want - set(cams)), captions=sorted(want - set(caps)))
    np.savez_compressed('%s/physics_%s.npz' % (OUT, sc), **phys)
    json.dump(static, open('%s/static_%s.json' % (OUT, sc), 'w')); json.dump(cams, open('%s/cameras_%s.json' % (OUT, sc), 'w'))
    json.dump(caps, open(fo, 'w'), indent=0)
    print('META_SCENE', sc, 'runs', len(runs), 'missing', {k: len(v) for k, v in miss.items()}, '%.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); runs_all()
    from multiprocessing import Pool
    sc = sys.argv[1:] or hfnv.SCENES
    with Pool(len(sc)) as P: P.map(one_scene, sc)
    print('META_DONE', flush=True)
