#!/usr/bin/env python3
"""cache_wisa.py -- the LPD caches (Extract inputs + Render targets) for the 157 WISA clips of data/wisa/wisa_set.jsonl. GPU job
(srcfield/slurm/lpd_wisa_cache.sbatch); never on the login node.

The WISA features must not differ in procedure from the NVIDIA ones, so this file computes NOTHING itself: it runs the unmodified
main() of lpd/cache_feats.py and lpd/cache_lat.py on the WISA clips. Only two things are redirected, inside this process:
  * the clip folder: both modules read '<SUB>/clips/<stem>.mp4' through their module constant SUB, set here to data/wisa
    (a WISA stem does not exist under the NVIDIA folder, so a missed redirection fails with 'file not found' instead of caching NVIDIA)
  * the clip list: both mains read the stems from '<out>/gt.npz' (the NVIDIA ground truth). WISA has no such file; numpy.load is wrapped so
    that exactly that one path returns the stems of wisa_set.jsonl (file order). Every other numpy.load call is passed through unchanged.
Geometry is asserted to be the NVIDIA one (384 x 672, 107 frames, 5 context latents, 12 x 21 tokens); read_ctx / read_frames assert the
decoded frame shape of every clip.

Written to data/wisa/lpd/ (existing files are skipped by the two mains; .tmp -> rename when complete):
  stems.json                 the row order of every array (stems, labels), written first; an existing file with another order is an error
  feat_h3ctx_l19/29/39.npy   (n, 5, 252, 5376) float32  block inputs of the context-only forward ('ctx' mode, t = 0.999, empty prompt), never clipped
  feat_vae.npy               (n, 5, 252, 96)   float16  context latents (the NVIDIA cache's dtype; cache_feats.to16 asserts the values fit)
  feat_rgb.npy               (n, 17, 192, 336, 3) uint8 context frames at half resolution (written by the same pass; the rgb baseline's input)
  lat_full.npy               (n, 32, 252, 96)  float32  whole-clip latents (cache_lat.py, with its check against feat_vae.npy)
  feats.json                 shapes and value ranges (cache_feats.close_out)
--limit k (first k clips) is for a test only and needs another --out."""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cache_feats as CF, cache_lat as CL   # noqa: E402

DW = CF.DW; WISA = os.environ.get('LPD_WISA_ROOT', DW + '/data/wisa'); OUT = WISA + '/lpd'
SETF = os.environ.get('LPD_WISA_SET', 'wisa_set.jsonl')   # another set of the same form (data/wisa/x2, data/physiq with piq_set.jsonl)


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--layers', default='19,29,39'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--no-lat', action='store_true', help='skip cache_lat.py (lat_full.npy, the whole-clip latents: a Render target, not an input of the state model; ~3.7 s per clip)')
    a = ap.parse_args(); out = os.path.abspath(a.out)
    assert os.environ.get('SLURM_JOB_ID'), 'GPU job only: submit srcfield/slurm/lpd_wisa_cache.sbatch'
    assert (CF.H, CF.W, CF.NF, CF.NC, CF.P, CF.NCTX_F) == (384, 672, 107, 5, 252, 17) and (CL.H, CL.W, CL.NF, CL.NC, CL.P, CL.NL) == (384, 672, 107, 5, 252, 32)
    assert CF.DW == CL.DW and CF.SUB == CL.SUB, 'cache_feats / cache_lat no longer share their clip folder constant'
    rows = [json.loads(l) for l in open(WISA + '/' + SETF) if l.strip()]; stems = [r['stem'] for r in rows]; labels = [r['label'] for r in rows]
    assert len(set(stems)) == len(stems) and all(r.get('ok', True) for r in rows), SETF + ': duplicate stems or rows not ok'
    if a.limit:
        assert out != os.path.abspath(OUT), '--limit is a test: use another --out'
        stems, labels = stems[:a.limit], labels[:a.limit]
    missing = [s for s in stems if not os.path.isfile('%s/clips/%s.mp4' % (WISA, s))]; assert not missing, ('clips missing', len(missing), missing[:5])
    n = len(stems); os.makedirs(out, exist_ok=True); log('WISA clips', n, 'labels', len(set(labels)), '->', out)
    sj = out + '/stems.json'
    if os.path.exists(sj):
        old = json.load(open(sj)); assert old['stems'] == stems, 'stems.json exists with ANOTHER clip order: the cached rows would be misaligned (%s)' % sj
    else:
        json.dump(dict(n=n, stems=stems, labels=labels, source='%s/%s (file order)' % (WISA, SETF), clips=WISA + '/clips/<stem>.mp4'), open(sj + '.tmp', 'w'), indent=1)
        os.replace(sj + '.tmp', sj)

    gt = out + '/gt.npz'; assert not os.path.exists(gt), 'unexpected %s: the stems come from wisa_set.jsonl here' % gt
    CF.SUB = WISA; CL.SUB = WISA; orig = np.load; hits = []
    def load(f, *args, **kw):
        if isinstance(f, str) and os.path.abspath(f) == gt: hits.append(f); return {'stems': np.array(stems)}
        return orig(f, *args, **kw)
    np.load = load; argv0 = sys.argv
    try:
        sys.argv = ['cache_feats.py', '--out', out, '--model', a.model, '--layers', a.layers, '--layers-fut1', '', '--ctx-t', '0.999', '--tag', '', '--vjepa', '']
        log('running cache_feats.main()', ' '.join(sys.argv[1:])); CF.main(); assert len(hits) == 1, hits
        sys.argv = ['cache_lat.py', '--out', out, '--model', a.model]
        if a.no_lat: log('--no-lat: lat_full.npy is NOT written')
        else: log('running cache_lat.main()', ' '.join(sys.argv[1:])); CL.main(); assert len(hits) == 2 or os.path.exists(out + '/lat_full.npy'), hits
    finally:
        np.load = orig; sys.argv = argv0

    want = {'feat_h3ctx_l%02d' % int(l): ((n, 5, 252, 5376), np.float32) for l in a.layers.split(',')}
    want.update({'feat_vae': ((n, 5, 252, 96), np.float16), 'feat_rgb': ((n, 17, 192, 336, 3), np.uint8)})
    if not a.no_lat: want['lat_full'] = ((n, 32, 252, 96), np.float32)
    for name, (shape, dt) in want.items():
        fn = '%s/%s.npy' % (out, name); assert os.path.exists(fn), 'not written: ' + fn; assert not os.path.exists(fn + '.tmp'), 'left-over ' + fn + '.tmp'
        m = np.load(fn, mmap_mode='r'); assert m.shape == shape and m.dtype == dt, (name, m.shape, m.dtype, 'expected', shape, dt)
        x = np.asarray(m[n - 1]).astype(np.float64); assert np.isfinite(x).all() and float(np.abs(x).max()) > 0, (name, 'last row empty or non-finite: incomplete file?')
        log('ok %-16s %s %s  last-row rms %.4g amax %.4g' % (name, m.shape, m.dtype, float(np.sqrt((x * x).mean())), float(np.abs(x).max())))
    log('WISA_CACHE_DONE', n, 'clips')


if __name__ == '__main__':
    main()
