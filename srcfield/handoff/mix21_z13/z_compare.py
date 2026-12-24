#!/usr/bin/env python3
"""mix21_z13/z_compare.py -- session 13: the paired result of the two Z arms (CPU, EVALUATION ONLY; after both evaluations are complete).
Inputs
  formal  --arm-dir zcarry=<eval dir> --arm-dir zrebuild=<eval dir>: the EXACT score folders come from each EVAL_DONE.json (jobs score_w1 /
          score_w2 -> <eval>/score_<stage>_j<job>), each verified: SCORE_DONE.json of that job with every rc 0 (official too for w2) and the
          collect summary ok on 198 views; the 3 s folder (w1) is REQUIRED. A = zcarry, B = zrebuild: every difference is A - B = zcarry - zrebuild.
  test    --a / --b NAME=EVAL=SCORE_W2=RUN[=SCORE_W1] --test: finished sets of another producer (code self-test only; no record checks).
Outputs (--out, must not exist)
  1. primary: paired official 5 s score F80 (A - B), session 4's pinned ab_report.py (66-scenario bootstrap 10,000 draws, seed 20261220,
     leave-one-category-out, top scenarios) + context steps vs round-20 bi / uni (session 4's part-B per-view file, read-only)
  2. diagnostics, reported separately: (a) the INDEPENDENT single-window F48 (3 s stage, proto_w1), paired A - B with its interval; (b) the
     5 s film truncated to F48, paired A - B; (c) per arm, the per-view difference (b) - (a): both are window 1 but two different lossy
     encodings (the libx264 lookahead sees different tails), so (c) is described, never required to be 0
  3. strong record checks (formal): per arm and view, the PRE-ENCODING protocol frames 1..48 digest equal in both stages and window 1 regenerated
     equal (rows, frames 90..106, protocol frames); across arms and per view: the same seeds / keys, video noise and plan noise digests of both
     windows, the same window-1 visual prefix (17-frame sha and prefix rows), and each arm's own generated frames 90..106 entering its window 2
  4. export of the PRE-SELECTED centre views (first centre view of each category, fixed before any score: sids 2, 38, 74, 92, 95): references
     to the existing films, a synced side-by-side MP4 (real Verified testing 16 FPS | A | B), per-view scores; MANIFEST.json (versions, files, sha)"""
import os, sys, csv, json, glob, hashlib, argparse, subprocess, importlib.util

import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = os.path.dirname(os.path.abspath(__file__))
C4 = DW + '/srcfield/handoff/mix21_eval'; VER = DW + '/data/physiq/physics-IQ-benchmark-verified'
R20C = DW + '/srcfield/handoff/piq_bidi20'; R20_COMMON_SHA = 'cc874db91b2d2ec35146399db6b0df9a5443588e5241737900b2671603ea2f5f'
CTX = DW + '/runs/mix21_eval/B/formal_ctrl3000/score_j1741728/trunc'           # session 4: per-view F80 / F48 incl. round-20 bi / uni (read-only context)
CENTRE = (2, 38, 74, 92, 95)
PY = sys.executable


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


def per_view(path, run):
    out = {}
    for r in csv.DictReader(open(path, newline='')): out[int(r['sid'])] = float(r['%s:final' % run])
    if sorted(out) != list(range(1, 199)): raise SystemExit('%s: %d views' % (path, len(out)))
    return out


def resolve(spec):
    """formal arm: NAME=<eval dir> -> dict(name, ev, s1, s2, run) from EVAL_DONE.json, every folder verified"""
    name, ev = spec.split('=', 1); evd = os.path.join(DW, ev); D = json.load(open(os.path.join(evd, 'EVAL_DONE.json'))); out = dict(name=name, ev=evd, run='z13-%s-run01' % name, checks={})
    for st in ('w1', 'w2'):
        jobs = (D.get('jobs') or {}).get('score_' + st) or []
        if len(jobs) != 1: raise SystemExit('%s: EVAL_DONE.json lists %d score_%s jobs' % (name, len(jobs), st))
        sd = os.path.join(evd, 'score_%s_j%s' % (st, jobs[0])); S = json.load(open(os.path.join(sd, 'SCORE_DONE.json'))); G = json.load(open(os.path.join(sd, 'gen_summary.json')))
        rcs = ('trunc_rc', 'oldruler_rc', 'repro_rc') + (('official_rc',) if st == 'w2' else ())
        ok = str(S.get('job')) == str(jobs[0]) and S.get('stage') == st and all(S.get(k) == 0 for k in rcs) and G.get('ok') is True and G.get('n_views') == 198
        out['checks'][st] = dict(dir=os.path.relpath(sd, DW), job=jobs[0], score_done=S, collect_ok=G.get('ok'), ok=ok)
        if not ok: raise SystemExit('%s %s score folder not clean: %s' % (name, st, out['checks'][st]))
        out['s1' if st == 'w1' else 's2'] = sd
    return out


def parse_test(x):
    name, rest = x.split('=', 1); p = rest.split('=')
    return dict(name=name, ev=os.path.join(DW, p[0]), s2=os.path.join(DW, p[1]), run=p[2], s1=os.path.join(DW, p[3]) if len(p) > 3 and p[3] else None, checks='test (no record checks)')


def ab(out, tag, keys, A, B, pathA, pathB, label, ctx=None):
    cmd = [PY, '-I', os.path.join(C4, 'ab_report.py'), '--keys', keys, '--m', '%s=official:%s:%s' % (A['name'], pathA, A['run']), '--m', '%s=official:%s:%s' % (B['name'], pathB, B['run']),
           '--step', '%s>%s:%s - %s (%s, same seeds)' % (B['name'], A['name'], A['name'], B['name'], label)]                  # ab_report step X>Y gives Y - X: here A - B
    if ctx and os.path.exists(ctx):
        cmd += ['--m', 'r20bi=official:%s:piqbidi20-bi-run01' % ctx, '--m', 'r20uni=official:%s:piqbidi20-uni-run01' % ctx]
        for n in (A['name'], B['name']): cmd += ['--step', 'r20bi>%s:%s - round-20 bi (%s)' % (n, n, label)]
    r = subprocess.run(cmd + ['--out', os.path.join(out, tag)], capture_output=True, text=True); print(r.stdout[-2500:], flush=True)
    return dict(rc=r.returncode, table=os.path.relpath(os.path.join(out, tag, 'table.md'), DW), stderr=r.stderr[-600:])


def record_checks(A, B):
    """formal strong checks (see the module docstring) -> (ok, details)"""
    bad, n = [], 0
    for sid in range(1, 199):
        R = {}
        for X in (A, B):
            d = os.path.join(X['ev'], 'items', '%04d' % sid); r1, r2 = json.load(open(os.path.join(d, 'rec_w1.json'))), json.load(open(os.path.join(d, 'rec.json'))); R[X['name']] = (r1, r2)
            if not r1.get('proto_frames_1_48_sha256') or r1['proto_frames_1_48_sha256'] != r2.get('proto_frames_1_48_sha256'): bad.append('%04d %s pre-encoding protocol frames 1..48 differ between stages' % (sid, X['name']))
            rg = r2.get('w1_regenerated_equal') or {}
            if not all(rg.get(k) is True for k in ('out_rows', 'frames90_106', 'proto_frames_1_48')): bad.append('%04d %s window 1 not regenerated equal %s' % (sid, X['name'], rg))
            if (r2.get('pair_1723994') or {}).get('w2_prefix_is_own_tail') is not True: bad.append('%04d %s window 2 prefix is not its own frames 90..106' % (sid, X['name']))
        (a1, a2), (b1, b2) = R[A['name']], R[B['name']]
        for wk, ra, rb in (('w1', a2['w1'], b2['w1']), ('w2', a2['w2'], b2['w2'])):
            keys = ('seed', 'key', 'noise_sha256', 'plan_eps_sha256') + (('frames17_sha256', 'rows_sha256') if wk == 'w1' else ())
            diff = [k for k in keys if not ra.get(k) or ra.get(k) != rb.get(k)]
            if diff: bad.append('%04d %s arms differ in %s' % (sid, wk, diff))
        n += 1
    return not bad, dict(views=n, problems=bad[:40], n_problems=len(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm-dir', action='append', default=[]); ap.add_argument('--a'); ap.add_argument('--b'); ap.add_argument('--test', action='store_true')
    ap.add_argument('--no-export', action='store_true'); ap.add_argument('--out', required=True); a = ap.parse_args()
    if a.test: A, B = parse_test(a.a), parse_test(a.b)
    else:
        if [s.split('=', 1)[0] for s in a.arm_dir] != ['zcarry', 'zrebuild']: raise SystemExit('formal compare needs --arm-dir zcarry=... --arm-dir zrebuild=... (A - B = zcarry - zrebuild)')
        A, B = resolve(a.arm_dir[0]), resolve(a.arm_dir[1])
    out = os.path.join(DW, a.out); os.makedirs(out, exist_ok=False); rep = dict(a=A, b=B, direction='%s - %s' % (A['name'], B['name']), parts={}); ok = True
    k80 = os.path.join(A['s2'], 'trunc', 'per_view_F80.csv')
    rep['parts']['primary_F80_official'] = ab(out, 'paired_F80', k80, A, B, k80, os.path.join(B['s2'], 'trunc', 'per_view_F80.csv'), 'F80 official 5 s', os.path.join(CTX, 'per_view_F80.csv'))
    k48 = os.path.join(A['s2'], 'trunc', 'per_view_F48.csv')
    rep['parts']['diag_F48_truncated_5s'] = ab(out, 'paired_F48_truncated_5s', k48, A, B, k48, os.path.join(B['s2'], 'trunc', 'per_view_F48.csv'), 'F48 of the 5 s film', os.path.join(CTX, 'per_view_F48.csv'))
    ok &= rep['parts']['primary_F80_official']['rc'] == 0 and rep['parts']['diag_F48_truncated_5s']['rc'] == 0
    if A.get('s1') and B.get('s1'):
        k1 = os.path.join(A['s1'], 'trunc', 'per_view_F48.csv')
        rep['parts']['diag_F48_single_window'] = ab(out, 'paired_F48_single_window', k1, A, B, k1, os.path.join(B['s1'], 'trunc', 'per_view_F48.csv'), 'F48 independent single window')
        ok &= rep['parts']['diag_F48_single_window']['rc'] == 0; dd = {}
        for X in (A, B):
            f1, f2 = per_view(os.path.join(X['s1'], 'trunc', 'per_view_F48.csv'), X['run']), per_view(os.path.join(X['s2'], 'trunc', 'per_view_F48.csv'), X['run'])
            d = np.array([f2[s] - f1[s] for s in range(1, 199)]); x1, x2 = np.array([f1[s] for s in range(1, 199)]), np.array([f2[s] for s in range(1, 199)])
            dd[X['name']] = dict(mean_x100=100 * float(d.mean()), median_x100=100 * float(np.median(d)), max_abs_x100=100 * float(np.abs(d).max()), views_equal=int((d == 0).sum()),
                                 pearson=float(np.corrcoef(x1, x2)[0, 1]) if x1.std() > 0 and x2.std() > 0 else None, note='two lossy encodings of the same window 1 (not a model difference)')
        rep['parts']['diag_F48_truncated_minus_single'] = dd
    elif not a.test: raise SystemExit('the 3 s (single-window) score folder is required')
    if not a.test:
        rc_ok, det = record_checks(A, B); rep['parts']['record_checks'] = det; ok &= rc_ok
    rows = []
    if not a.no_export:
        sp = importlib.util.spec_from_file_location('piq_common', os.path.join(R20C, 'piq_common.py'))
        if sha_file(os.path.join(R20C, 'piq_common.py')) != R20_COMMON_SHA: raise SystemExit('piq_common is not the pinned file')
        PC = importlib.util.module_from_spec(sp); sys.modules['piq_common'] = PC; sp.loader.exec_module(PC)
        if PC.PROTO_DIR not in sys.path: sys.path.insert(0, PC.PROTO_DIR)
        import protocol as PR, cv2
        sc = {X['name']: {F: per_view(os.path.join(X['s2'], 'trunc', 'per_view_F%s.csv' % F), X['run']) for F in ('80', '48')} for X in (A, B)}
        if A.get('s1'):
            for X in (A, B): sc[X['name']]['48w1'] = per_view(os.path.join(X['s1'], 'trunc', 'per_view_F48.csv'), X['run'])
        ex = os.path.join(out, 'centre_views'); os.makedirs(ex)

        def frames(p):
            cap = cv2.VideoCapture(p); fr = []
            while True:
                k, f = cap.read()
                if not k: break
                fr.append(f[:, :, ::-1])
            return np.stack(fr)
        for sid in CENTRE:
            ent = dict(sid=sid, arms={})
            for X in (A, B):
                r = json.load(open(os.path.join(X['ev'], 'items', '%04d' % sid, 'rec.json'))); pp = os.path.join(X['ev'], 'proto', r['name']); nat = os.path.join(X['ev'], 'items', '%04d' % sid, 'native.mp4')
                for src, tag in ((pp, 'proto'), (nat, 'native')): os.symlink(os.path.relpath(src, ex), os.path.join(ex, '%04d_%s_%s.mp4' % (sid, X['name'], tag)))
                ent['arms'][X['name']] = dict(rec=os.path.relpath(os.path.join(X['ev'], 'items', '%04d' % sid, 'rec.json'), DW), proto=os.path.relpath(pp, DW), proto_sha256=sha_file(pp), native=os.path.relpath(nat, DW),
                                              native_sha256=sha_file(nat), F80=sc[X['name']]['80'][sid], F48_truncated=sc[X['name']]['48'][sid], F48_single_window=sc[X['name']].get('48w1', {}).get(sid),
                                              scenario=r.get('scenario'), view=r.get('view'), category=r.get('category'))
            names = [r_ for r_ in glob.glob(os.path.join(VER, 'split-videos', 'testing', '16FPS', '%04d_*' % sid)) if 'take-1' in r_]
            if len(names) != 1: ent['side_by_side'] = 'real testing video not found uniquely (%d)' % len(names); ok = False; rows.append(ent); continue
            real, fa, fb = frames(names[0]), frames(os.path.join(DW, ent['arms'][A['name']]['proto'])), frames(os.path.join(DW, ent['arms'][B['name']]['proto']))
            nfr = min(len(real), len(fa), len(fb)); H, W = fa.shape[1:3]; real = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in real[:nfr]])
            panel = np.concatenate([real, fa[:nfr], fb[:nfr]], 2).copy()
            for i, t in enumerate(('real (Verified testing 16 FPS)', '%s  F80 %.3f' % (A['name'], ent['arms'][A['name']]['F80']), '%s  F80 %.3f' % (B['name'], ent['arms'][B['name']]['F80']))):
                for f in panel: cv2.putText(f, t, (8 + i * W, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            sbs = os.path.join(ex, '%04d_side_by_side_real_%s_%s.mp4' % (sid, A['name'], B['name'])); PR.write_video(sbs, panel, fps=16)
            ent['side_by_side'] = dict(path=os.path.relpath(sbs, DW), sha256=sha_file(sbs), frames=int(nfr), real=os.path.relpath(names[0], DW)); rows.append(ent)
        L = ['| sid | category | view | %s F80 | %s F80 | %s - %s F80 | %s F48 (1 window) | %s F48 (1 window) |' % (A['name'], B['name'], A['name'], B['name'], A['name'], B['name']), '|---|---|---|---|---|---|---|---|']
        for e in rows:
            if isinstance(e.get('side_by_side'), dict) or 'arms' in e:
                ea, eb = e['arms'][A['name']], e['arms'][B['name']]
                L.append('| %d | %s | %s | %.4f | %.4f | %+.4f | %s | %s |' % (e['sid'], ea['category'], ea['view'], ea['F80'], eb['F80'], ea['F80'] - eb['F80'],
                                                                         '%.4f' % ea['F48_single_window'] if ea['F48_single_window'] is not None else '-', '%.4f' % eb['F48_single_window'] if eb['F48_single_window'] is not None else '-'))
        open(os.path.join(ex, 'scores.md'), 'w').write('\n'.join(L) + '\n')
    rep['parts']['centre_views'] = rows
    vers = {}
    for X in (A, B):
        try: r = json.load(open(os.path.join(X['ev'], 'items', '0001', 'rec.json'))); vers[X['name']] = dict(model=r.get('model'))
        except OSError: vers[X['name']] = None
        for fn in ('scorer_commit.txt', 'code.sha256'):
            p = os.path.join(X['s2'], fn)
            if os.path.exists(p) and vers[X['name']] is not None: vers[X['name']][fn] = open(p).read().strip()
    files = {}
    for d, _, fs in os.walk(out):
        for f in fs:
            p = os.path.join(d, f)
            files[os.path.relpath(p, DW)] = dict(link_to=os.path.relpath(os.path.realpath(p), DW)) if os.path.islink(p) else dict(sha256=sha_file(p), bytes=os.path.getsize(p))
    rep.update(versions=vers, ok=bool(ok), compare_code=dict(z_compare=sha_file(os.path.abspath(__file__)), ab_report=sha_file(os.path.join(C4, 'ab_report.py'))))
    json.dump(dict(rep, files=files), open(os.path.join(out, 'MANIFEST.json'), 'w'), indent=1, default=str)
    print('Z13_COMPARE_%s -> %s' % ('OK' if ok else 'FAIL', os.path.relpath(out, DW)), flush=True); return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())
