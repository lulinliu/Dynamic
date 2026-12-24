#!/usr/bin/env python3
"""a_trunc.py -- session 4, mix21_eval (EVALUATION ONLY; nothing here trains, tunes or selects). Official Physics-IQ Verified per-view metrics at a
chosen horizon with the UNMODIFIED official functions (repo data/physiq/physics-IQ-benchmark, commit in .git/refs/heads/main), imported as modules.
Run in the isolated scorer venv piq_scorer_par20 with PYTHONPATH = the official repo.

Per run (a folder of generated videos named as the descriptions' generated_video_name):
  masks  = official binary_mask_generator.generate_binary_masks(run folder, <out>/masks/<run>/16FPS, is_real=False), i.e. what the official
           ensure_binary_mask_structure writes for generated videos (running-average background subtraction; causal: mask frame t uses frames <= t,
           so the first F mask frames equal the masks of the first F video frames). Real masks = the official video-masks/real/16FPS files.
  tasks  = the official process_videos first / second pass (scenario, view, take ids from the real 16FPS testing folder; official _build_view_paths)
  metric = official process_view(paths, view, start_frame=0, end_frame=F, consider_frames=F): load_view truncates real take-1, real take-2, both
           real masks, the generated video and the generated mask to the first F frames, so the physical variance (take-1 vs take-2) uses the same F
           frames as the model terms; compute_view_metrics unchanged. F = 80 is the official 5 s; F = 48 is a 3.0 s DIAGNOSTIC (not an official score).
  table  = the official CSV layout -> IQTable.from_csv -> get_output_dict (final_score_view) and compute_scores_scenario_by_view (per-view rows,
           scenario-major, views in IQTable.views order)
  keys   = strict: descriptions 'scenario'.split('_')[-1] == CSV 'scenario' (both carry '.mp4'), view = 2nd segment; 198 unique (sid, scenario, view)
Checks against an earlier official run of the SAME inputs (--official name=csv_dir=cached_generated_mask_dir=inputs.sha256):
  inputs  every generated file's sha256 equals that run's inputs.sha256 line (same bytes scored)
  masks   every regenerated generated-mask video decodes (cv2) to the same frames as the earlier run's cached mask (count reported)
  F80     every per-view clipped score and final_score_view equal the earlier official CSV's (exact equality)
Outputs (--out, must not exist): masks/, <run>_F<F>.csv (official layout), <run>_F<F>_metrics.json (get_output_dict), per_view_F<F>.csv (all
runs), stats.json (scores, four parts, 66-scenario block bootstrap 10,000 seed 20261220, paired run differences, truncation F48 - F80 per run).
Exit: 0 all checks pass; 3 a structural failure (missing / mismatched input); 1 a check failed."""
import os, sys, csv, json, glob, argparse, hashlib, concurrent.futures, collections
import numpy as np, pandas as pd, cv2
import physiq.calculate_and_write_metrics_to_csv as CM          # official, unmodified
from physiq.calculate_iq_score_stable import IQTable             # official, unmodified
from physiq.binary_mask_generator import generate_binary_masks   # official, unmodified

VIEWS3 = ('perspective-left', 'perspective-center', 'perspective-right')
MKEYS = ('spatial_iou_v1', 'weighted_spatial_iou_v1', 'spatiotemporal_iou_v1', 'v1_mse')
SEED, NBOOT = 20261220, 10000


class Structural(Exception):
    pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def desc_items(desc):
    out = {}
    with open(desc, newline='') as f:
        for r in csv.DictReader(f):
            sid = int(r['scenario'][:4])
            if sid > 198: continue
            a = r['scenario'].split('_')
            if len(a) != 4 or a[2] != 'take-1': raise Structural('descriptions row %s' % r['scenario'])
            k = (a[3], a[1])
            if k in out: raise Structural('duplicate key %s' % (k,))
            out[k] = dict(sid=sid, cat=r['category'], scen=a[3], view=a[1], name=r['generated_video_name'])
    if len(out) != 198 or len({v['scen'] for v in out.values()}) != 66: raise Structural('expected 198 views of 66 scenarios, got %d' % len(out))
    return out


def make_take2(real_folder, items, dst):
    """reference input (scorer side only): the real take-2 16 FPS testing clip of each view, linked under the view's generated_video_name"""
    os.makedirs(dst)
    for it in items.values():
        f = sorted(glob.glob('%s/*_testing-videos_16FPS_%s_take-2_%s' % (real_folder, it['view'], it['scen'])))
        if len(f) != 1: raise Structural('take-2 clip of %04d: %s' % (it['sid'], f))
        os.symlink(f[0], os.path.join(dst, it['name']))


def tasks_like_official(real_folder, gen_folder, bin_real, bin_gen, fps=16):
    info = {}
    for f in sorted(os.listdir(real_folder)):
        if not f.endswith('.mp4'): continue
        p = f.split('_')
        if len(p) < 6: raise Structural('unexpected real file name %s' % f)
        scen, fid, view = p[5], p[0], p[3]; info.setdefault(scen, {'take-1': {}, 'take-2': {}})
        if 'take-1' in f: info[scen]['take-1'][view] = fid
        elif 'take-2' in f: info[scen]['take-2'][view] = fid
        else: raise Structural('neither take: %s' % f)
    tasks = []
    for scen, ids in info.items():
        for view in VIEWS3:
            if view not in ids['take-1'] or view not in ids['take-2']: raise Structural('missing ids %s %s' % (scen, view))
            tasks.append((scen, view, CM._build_view_paths(scen, view, ids['take-1'][view], ids['take-2'][view], int(fps), real_folder, gen_folder, bin_real, bin_gen)))
    for _, _, p in tasks:
        for fld in ('real_v1', 'real_v2', 'generated', 'mask_v1', 'mask_v2', 'mask_generated'):
            if not os.path.exists(getattr(p, fld)): raise Structural('missing %s: %s' % (fld, getattr(p, fld)))
    return list(info), tasks


def run_metrics(scens, tasks, F, nproc):
    res = collections.defaultdict(dict); done = collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=nproc) as ex:
        fut = {ex.submit(CM.process_view, paths, view, 0, F, F): scen for scen, view, paths in tasks}
        for fu in concurrent.futures.as_completed(fut):
            scen = fut[fu]; vr = fu.result()
            if vr:
                for k, v in vr.items(): res[scen][k] = [float(x) for x in v] if isinstance(v, list) else v
            done[scen] += 1
    miss = [s for s in scens if done[s] != 3 or not res[s]]
    if miss: raise Structural('views missing for %s' % miss[:5])
    for s in scens:
        n = {len(res[s][k]) for k in res[s] if isinstance(res[s][k], list)}
        if n != {F}: raise Structural('%s: list lengths %s, %d expected' % (s, n, F))
    return pd.DataFrame([{'scenario': s, **res[s]} for s in scens])


def per_view(iq, keys):
    sc = iq.compute_scores_scenario_by_view(); raw = {k: np.asarray(iq.compute_metric_scores_scenario_by_view(k)).flatten() for k in iq.metric_keys}
    rows, i = {}, 0
    for scen in iq.df['scenario']:
        for view in iq.views:
            k = (scen, view)
            if k not in keys: raise Structural('CSV key %s not in the descriptions' % (k,))
            sid = keys[k]['sid']
            if sid in rows: raise Structural('duplicate sid %d' % sid)
            rows[sid] = dict(sid=sid, scenario=scen, view=view, cat=keys[k]['cat'], final=float(sc['final_arithmetic'].iloc[i]),
                             **{m + '_score': float(np.clip(sc[m + '_score'].iloc[i], 0, 1)) for m in iq.metric_keys}, **{m + '_ratio_raw': float(raw[m][i]) for m in iq.metric_keys}); i += 1
    if len(rows) != 198: raise Structural('%d per-view rows' % len(rows))
    return rows


def boot(per_scen_vals, rng):
    names = sorted(per_scen_vals); bs = np.empty(NBOOT)
    for b in range(NBOOT):
        pick = rng.integers(0, len(names), len(names)); bs[b] = np.mean(np.concatenate([per_scen_vals[names[j]] for j in pick]))
    bs.sort(); return [float(bs[int(0.025 * NBOOT)]), float(bs[int(0.975 * NBOOT) - 1])]


def summarize(rows):
    v = list(rows.values()); out = dict(n=len(v), score_x100=100 * float(np.mean([r['final'] for r in v])), parts_x100={m: 100 * float(np.mean([r[m + '_score'] for r in v])) for m in MKEYS})
    bys = collections.defaultdict(list)
    for r in v: bys[r['scenario']].append(r['final'])
    out['ci95_x100'] = [100 * x for x in boot({k: np.array(x) for k, x in bys.items()}, np.random.default_rng(SEED))]
    cats = collections.defaultdict(list)
    for r in v: cats[r['cat']].append(r['final'])
    out['by_category_x100'] = {c: dict(n=len(x), score=100 * float(np.mean(x))) for c, x in sorted(cats.items())}; return out


def paired(A, B):
    """A - B on the same 198 views; bootstrap over the 66 scenarios"""
    d = {s: A[s]['final'] - B[s]['final'] for s in A}; bys = collections.defaultdict(list)
    for s, x in d.items(): bys[A[s]['scenario']].append(x)
    sm = [float(np.mean(x)) for x in bys.values()]
    return dict(n=len(d), diff_x100=100 * float(np.mean(list(d.values()))), ci95_x100=[100 * x for x in boot({k: np.array(x) for k, x in bys.items()}, np.random.default_rng(SEED))],
                views_higher=int(sum(x > 0 for x in d.values())), views_lower=int(sum(x < 0 for x in d.values())), views_equal=int(sum(x == 0 for x in d.values())),
                scenarios_higher=int(sum(x > 0 for x in sm)), scenarios_lower=int(sum(x < 0 for x in sm)), scenarios_equal=int(sum(x == 0 for x in sm)),
                parts_diff_x100={m: 100 * float(np.mean([A[s][m + '_score'] - B[s][m + '_score'] for s in A])) for m in MKEYS})


def read_frames(p):
    cap = cv2.VideoCapture(p); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    cap.release(); return np.stack(fr) if fr else np.zeros((0,))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--real', required=True); ap.add_argument('--real-masks', required=True); ap.add_argument('--desc', required=True)
    ap.add_argument('--run', action='append', required=True, help='name=generated_dir, or name=TAKE2 for the take-2 reference')
    ap.add_argument('--official', action='append', default=[], help='name=csv_dir=cached_generated_mask_dir=inputs.sha256')
    ap.add_argument('--frames', default='80,48'); ap.add_argument('--n-process', type=int, default=16); ap.add_argument('--out', required=True); ap.add_argument('--pairs', default='', help='a:b,c:d')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=False); Fs = [int(x) for x in a.frames.split(',')]
    off = os.environ['PYTHONPATH'].split(':')[0]; S = dict(version='mix21_eval a_trunc v1', official_repo=off, official_commit=open(os.path.join(off, '.git/refs/heads/main')).read().strip(),
                                                          official_code_sha256={f: sha256_file(os.path.join(off, 'physiq', f)) for f in ('calculate_and_write_metrics_to_csv.py', 'calculate_iq_score_stable.py', 'binary_mask_generator.py', 'calculate_iq_score.py')},
                                                          frames=Fs, runs={}, checks={}, paired={}, truncation={}, inputs={})
    try:
        keys = desc_items(a.desc); runs = []
        for x in a.run:
            name, g = x.split('=', 1)
            if g == 'TAKE2': g = os.path.join(a.out, 'inputs', name); make_take2(a.real, keys, g)
            runs.append((name, g))
        offi = {x.split('=')[0]: x.split('=')[1:] for x in a.official}
        PV = {}
        for name, gdir in runs:
            files = sorted(f for f in os.listdir(gdir) if f.endswith('.mp4')); want = sorted(it['name'] for it in keys.values())
            if files != want: raise Structural('%s: %d files, not the 198 generated_video_name files' % (name, len(files)))
            shas = {f: sha256_file(os.path.join(gdir, f)) for f in files}; S['inputs'][name] = dict(dir=gdir, n=len(files), list_sha256=hashlib.sha256(''.join('%s  %s\n' % (shas[f], f) for f in files).encode()).hexdigest())
            mdir = os.path.join(a.out, 'masks', name, '16FPS'); generate_binary_masks(gdir, mdir, False)
            if name in offi:
                csvdir, cmask, insha = offi[name]; ref = {}
                for line in open(insha):
                    h, p = line.split(None, 1); p = p.strip()
                    if p.split('/')[0] == name: ref[os.path.basename(p)] = h
                same_in = sum(ref.get(f) == shas[f] for f in files); S['checks']['%s_inputs_equal_official_run' % name] = dict(ok=same_in == 198, equal=same_in, of=198)
                nm = 0; diff = []
                for f in sorted(os.listdir(mdir)):
                    x1, x2 = read_frames(os.path.join(mdir, f)), read_frames(os.path.join(cmask, f))
                    if x1.shape == x2.shape and np.array_equal(x1, x2): nm += 1
                    else: diff.append(f)
                S['checks']['%s_masks_equal_official_cache' % name] = dict(ok=nm == 198, equal=nm, of=198, differ=diff[:10])
                print('A_CHECK %s: inputs equal %d/198, regenerated masks equal to the cache %d/198' % (name, same_in, nm), flush=True)
            scens, tasks = tasks_like_official(a.real, gdir, a.real_masks, mdir)
            if len(tasks) != 198: raise Structural('%d tasks' % len(tasks))
            for F in Fs:
                df = run_metrics(scens, tasks, F, a.n_process); cp = os.path.join(a.out, '%s_F%d.csv' % (name, F)); df.to_csv(cp, index=False)
                iq = IQTable.from_csv(cp); od = iq.get_output_dict(); json.dump(od, open(cp[:-4] + '_metrics.json', 'w'), indent=1)
                rows = per_view(iq, keys); PV[(name, F)] = rows
                S['runs']['%s_F%d' % (name, F)] = dict(summarize(rows), final_score_view=od['final_score_view'], final_score_orig=od['final_score_orig'], variance={k: od[k] for k in od if k.startswith('variance_')})
                if abs(np.mean([r['final'] for r in rows.values()]) - od['final_score_view']) > 1e-12: raise Structural('per-view mean != final_score_view')
                print('A_TRUNC %s F=%d: Verified x100 %.4f | parts x100 %s' % (name, F, 100 * od['final_score_view'], ' '.join('%s %.2f' % (m, S['runs']['%s_F%d' % (name, F)]['parts_x100'][m]) for m in MKEYS)), flush=True)
                if F == 80 and name in offi:
                    oc = os.path.join(offi[name][0], '%s.csv' % name); io_ = IQTable.from_csv(oc); orow = per_view(io_, keys); ofv = io_.get_output_dict()['final_score_view']
                    dmax = max(abs(orow[s][k] - rows[s][k]) for s in rows for k in ['final'] + [m + '_score' for m in MKEYS])
                    ok = dmax == 0.0 and ofv == od['final_score_view']
                    S['checks']['%s_F80_equals_official_run' % name] = dict(ok=bool(ok), max_abs_diff=dmax, official=ofv, recomputed=od['final_score_view'])
                    print('A_CHECK %s F=80 equals the official run: %s (max |diff| %.3g; official %.6f recomputed %.6f)' % (name, ok, dmax, 100 * ofv, 100 * od['final_score_view']), flush=True)
        for F in Fs:
            cols = ['final'] + [m + '_score' for m in MKEYS] + [m + '_ratio_raw' for m in MKEYS]
            with open(os.path.join(a.out, 'per_view_F%d.csv' % F), 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['sid', 'scenario', 'view', 'cat'] + ['%s:%s' % (n, c) for n, _ in runs for c in cols])
                for sid in sorted(PV[(runs[0][0], F)]):
                    r0 = PV[(runs[0][0], F)][sid]; w.writerow([sid, r0['scenario'], r0['view'], r0['cat']] + ['%.12g' % PV[(n, F)][sid][c] for n, _ in runs for c in cols])
            for pr in [x for x in a.pairs.split(',') if x]:
                p, q = pr.split(':'); S['paired']['%s-%s_F%d' % (p, q, F)] = paired(PV[(p, F)], PV[(q, F)])
        if 48 in Fs and 80 in Fs:
            for name, _ in runs: S['truncation']['%s_F48-F80' % name] = paired(PV[(name, 48)], PV[(name, 80)])
    except Structural as e:
        S['structural_failure'] = str(e); json.dump(S, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1); print('A_TRUNC_STRUCTURAL %s' % e, flush=True); return 3
    json.dump(S, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)
    bad = [k for k, v in S['checks'].items() if not v['ok']]
    print('A_TRUNC_DONE checks %d, failed %s' % (len(S['checks']), bad), flush=True); return 1 if bad else 0


if __name__ == '__main__': sys.exit(main())
