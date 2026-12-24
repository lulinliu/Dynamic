#!/usr/bin/env python3
"""piq_official_wrapper.py -- piq_bidi20 (session 6, 2026-12-20): LOCAL RE-COMPUTATION of the official Physics-IQ Verified score with the UNMODIFIED official
functions of physiq/run_physics_iq.py (repo data/physiq/physics-IQ-benchmark, commit 1f86fc8ef8e0d0a2973a927a165ea61f668f5549), imported as a module.
It runs the official __main__ sequence step by step with the same arguments, except ONE step:
  official  real_video_folder = ensure_real_videos_at_fps(fps, descriptions, gt)   # LISTS split-videos/testing/30FPS to derive the expected names, and would
                                                                                   # regenerate 16FPS from 30FPS if incomplete
  here      real_video_folder = <gt>/split-videos/testing/16FPS (the official 16 FPS testing clips of the Verified release), after an EXPLICIT, INDEPENDENT check
            (check_inputs): every expected file name from descriptions_base.csv (198 take-1 + 198 take-2 testing clips, 396 real masks, 198 generated videos per
            run), each decoded with OpenCV: frame count (80), FPS (16), size, mask values; the generated videos 80 frames / 16 FPS (5.0 s), 324 x 576.
            Nothing is created in place of a missing file: any gap refuses the run.
Everything else is the official code: get_video_fps, validate_video_files, ensure_binary_mask_structure (real, then generated), validate_generations (5 s check;
ffprobe = the venv's shim that reads the container duration), rename_generated_videos, is_csv_complete, process_videos(video_time_selection='first'),
process_directory. The benchmark folder is a private overlay (real folders with read-only links to the official 16FPS testing clips and real masks) because
ensure_binary_mask_structure writes the generated masks under <gt>/video-masks/generated/. Output: the official results CSV / metrics JSON per run, plus
check_inputs.json. Usage: piq_official_wrapper.py --input_folders ... --output_folder O --descriptions_file D --benchmark_base_folder B [--n_process 16]"""
import os, sys, csv, json, argparse, hashlib
import physiq.run_physics_iq as RP                      # the official module, unmodified (its __main__ block does not run on import)

N_FRAMES, FPS, VIEWS = 80, 16, ('perspective-left', 'perspective-center', 'perspective-right')


def decode(path):
    import cv2, numpy as np
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); n = 0; shape = None; vals = set()
    while True:
        ok, fr = cap.read()
        if not ok: break
        n += 1; shape = fr.shape
        if len(vals) <= 4 and n % 20 == 1: vals |= set(np.unique(fr[..., 0]).tolist()[:8])
    cap.release(); return dict(frames=n, fps=float(fps), shape=list(shape) if shape else None, values_sample=sorted(vals)[:8])


def check_inputs(desc, gt, inputs, expect_hw=(324, 576)):
    """explicit, independent completeness check of the 16 FPS evaluation inputs; returns (report, ok). expect_hw: the size every input video must have
    (our protocol videos: 324 x 576); None = any size, but one size per input folder (the scorer dry run feeds the real take-2 clips)"""
    rows = [r for r in csv.DictReader(open(desc, newline='')) if int(r['scenario'][:4]) <= 198]
    rep = dict(descriptions=os.path.basename(desc), n_take1=len(rows), testing={}, masks={}, generated={}, problems=[])
    tdir, mdir = os.path.join(gt, 'split-videos', 'testing', '16FPS'), os.path.join(gt, 'video-masks', 'real', '16FPS')
    tfiles, mfiles = sorted(os.listdir(tdir)), sorted(os.listdir(mdir))
    for kind, files, d in (('testing', tfiles, tdir), ('masks', mfiles, mdir)):
        for take in ('take-1', 'take-2'):
            got = [f for f in files if '_%s_' % take in f]
            if len(got) != 198: rep['problems'].append('%s %s: %d files, 198 expected' % (kind, take, len(got)))
        bad = []
        for f in files:
            if not f.endswith('.mp4'): continue
            info = decode(os.path.join(d, f)); rep[kind][f] = info
            if info['frames'] != N_FRAMES or abs(info['fps'] - FPS) > 1e-6: bad.append((f, info['frames'], info['fps']))
        if bad: rep['problems'].append('%s: %d files without %d frames at %d FPS, e.g. %s' % (kind, len(bad), N_FRAMES, FPS, bad[:3]))
    # every take-1 sample of the descriptions has its testing clip, take-2 clip and both masks (matched by view + scenario)
    for r in rows:
        sid, view, take, scen = r['scenario'][:-4].split('_')
        for take_ in ('take-1', 'take-2'):
            for kind, files in (('testing', tfiles), ('masks', mfiles)):
                if not [f for f in files if f.endswith('_%s_%s_%s.mp4' % (view, take_, scen))]: rep['problems'].append('missing %s %s %s %s' % (kind, take_, view, scen))
    names = {r['generated_video_name'] for r in rows}
    for inp in inputs:
        files = sorted(f for f in os.listdir(inp) if f.endswith('.mp4')); g = {}
        if set(files) != names: rep['problems'].append('%s: file names differ from descriptions (%d vs %d)' % (os.path.basename(inp), len(files), len(names)))
        for f in files:
            info = decode(os.path.join(inp, f)); g[f] = info
            if info['frames'] != N_FRAMES or abs(info['fps'] - FPS) > 1e-6 or info['shape'] is None or (expect_hw is not None and info['shape'][:2] != list(expect_hw)):
                rep['problems'].append('%s/%s: %s' % (os.path.basename(inp), f, info))
        sizes = sorted({tuple(v['shape'][:2]) for v in g.values() if v['shape']})
        if len(sizes) != 1: rep['problems'].append('%s: %d different frame sizes %s' % (os.path.basename(inp), len(sizes), sizes[:3]))
        rep['generated'][os.path.basename(inp)] = dict(n=len(files), frame_sizes=[list(s) for s in sizes], expect_hw=list(expect_hw) if expect_hw else 'any (one size)',
                                                       all_80_frames_16fps=all(v['frames'] == N_FRAMES and abs(v['fps'] - FPS) < 1e-6 for v in g.values()))
    rep['summary'] = dict(testing_files=len([f for f in tfiles if f.endswith('.mp4')]), mask_files=len([f for f in mfiles if f.endswith('.mp4')]), problems=len(rep['problems']))
    return rep, not rep['problems']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--input_folders', nargs='+', required=True); ap.add_argument('--output_folder', required=True); ap.add_argument('--descriptions_file', required=True)
    ap.add_argument('--benchmark_base_folder', required=True); ap.add_argument('--n_process', type=int, default=0); ap.add_argument('--lazy_integrity', action='store_true')
    ap.add_argument('--expect_hw', default='324,576', help="frame size every input video must have; 'any' = one size per folder (scorer dry run on the real take-2 clips)")
    a = ap.parse_args(); gt = os.path.join(a.benchmark_base_folder, 'physics-IQ-benchmark-verified')
    ehw = None if a.expect_hw == 'any' else tuple(int(x) for x in a.expect_hw.split(','))
    rep, ok = check_inputs(a.descriptions_file, gt, a.input_folders, ehw); os.makedirs(a.output_folder, exist_ok=True)
    json.dump(rep, open(os.path.join(a.output_folder, 'check_inputs.json'), 'w'), indent=1)
    print('CHECK_INPUTS %s: testing %d, masks %d, problems %d %s' % ('OK' if ok else 'FAIL', rep['summary']['testing_files'], rep['summary']['mask_files'], len(rep['problems']), rep['problems'][:3]), flush=True)
    if not ok: return 4
    print('Using Data verified from: {} (local re-computation; testing clips at 16FPS used directly)'.format(gt))
    csv_files_folder = os.path.join(a.output_folder, 'physics-IQ-benchmark-verified', 'results'); os.makedirs(csv_files_folder, exist_ok=True)
    for input_folder in a.input_folders:
        print('\nProcessing folder: %s' % input_folder)
        RP.validate_path_exists(input_folder, 'Input folder'); RP.validate_path_exists(a.descriptions_file, 'Descriptions file')
        fps = RP.get_video_fps(input_folder)
        if abs(fps - FPS) > 1e-6: print('WRAPPER_REFUSED generated videos at %s FPS, 16 required' % fps); return 4
        real_video_folder = os.path.join(gt, 'split-videos', 'testing', '%dFPS' % int(fps))          # <- the only replaced step (ensure_real_videos_at_fps)
        expected_real_files = RP.validate_video_files(real_video_folder, a.descriptions_file, 'testing-videos', int(fps), include_take_2=True)
        expected_real_files = {f.replace('testing-videos', 'mask-videos') for f in expected_real_files}
        binary_mask_real_folder = RP.ensure_binary_mask_structure(input_folder=real_video_folder, target_fps=fps, expected_files=expected_real_files, is_real=True, gt_folder=gt)
        RP.validate_generations(input_folder=input_folder)
        RP.rename_generated_videos(generated_video_directory=input_folder, real_video_directory=real_video_folder)
        expected_generated_files = RP.validate_video_files(input_folder, a.descriptions_file, '', int(fps), include_take_2=False)
        binary_mask_generated_folder = RP.ensure_binary_mask_structure(input_folder=input_folder, target_fps=fps, expected_files=expected_generated_files, is_real=False, gt_folder=gt)
        input_folder_name = os.path.basename(input_folder.rstrip('/')); csv_file_path = os.path.join(csv_files_folder, '%s.csv' % input_folder_name)
        expected_real_scenarios = RP.validate_video_files(real_video_folder, a.descriptions_file, 'testing-videos', int(fps), include_take_2=True)
        if RP.is_csv_complete(csv_file_path, expected_real_scenarios): print('Skipping calculations for %s as it is already complete.' % csv_file_path)
        else: RP.process_videos(real_folder=real_video_folder, generated_folder=input_folder, binary_real_folder=binary_mask_real_folder, binary_generated_folder=binary_mask_generated_folder,
                                csv_file_path=csv_file_path, fps=fps, video_time_selection='first', n_processes=a.n_process)
    RP.process_directory(csv_files_folder, lazy_integrity=a.lazy_integrity)
    print('WRAPPER_DONE results in %s' % csv_files_folder); return 0


if __name__ == '__main__': sys.exit(main())
