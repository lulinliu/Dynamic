#!/usr/bin/env python3
"""c_report_r5h.py --records EVAL_RECORDS_r5_j<job>.json --out DIR -- chain r5h (session 4, 2026-12-21; c_report .. r5g kept) = c_report_r5g reading c_records_r5h records; before any number is computed every selected arm's score folder is checked against its pin (SCORE_PIN_j<job>, sha in records + SCORED): files equal to the pin (a re-sealed outputs.sha256 is refused), and the computed arm means must equal the pinned means; report.json carries pin + pin_sha256 per arm. c_report_r5g header: c_report_r5g = c_report_r5f reading c_records_r5g records. c_report_r5f header follows: c_report_r5f.py -- chain r5f (c_report.py / c_report_r5e.py kept) = c_report_r5e reading c_records_r5f records (selection bound to the current hand-over / FROZEN / DONE / precheck job, never by progress or short key). c_report_r5e header follows: c_report_r5e.py -- chain r5e (c_report.py kept) = c_report.py except WHICH score each arm contributes: only the report_selection that c_records_r5e.py recorded, each re-verified here (SCORED file sha256 == the record; its score_dir / run / job / gen_dir == the record); c_report.py took the newest SCORED_j*.json by job number, which could pick an unbound score. The report records the records file + sha256. c_report.py header follows: session 4, mix21_eval part C: cumulative report over every C arm scored so far (EVALUATION ONLY; products only).
Arms: the latest runs/mix21_eval/C/<arm>/SCORED_j*.json of each arm (the only place where the blind run name c-<sha12>-run01 meets the label).
Per arm, from its own score folder: official 5 s (trunc/per_view_F80.csv), 3 s diagnostic (per_view_F48.csv), old ruler 3 s (oldruler jsonl), the
official metrics JSON (final_score_view) and the generation summary. References from the same per_view files (identical videos / functions in every
arm's job; equality across arms is checked): round-20 step200 bi / uni, the part-B ctrl LoRA re-test.
Pre-specified paired comparisons (B - A, only when both are scored), at 5 s and at 3 s:
  each arm vs the ctrl LoRA re-test and vs step200 bi;  fm vs bi;  fmalign vs fm;  fm1k vs fm;  pa0 vs fm;  paback vs pa0;  joint vs fm;  joint vs pa0.
Nothing here selects, ranks for training or feeds back; the table lists arms in the fixed order bi, fm, fmalign, fm1k, pa0, paback, joint."""
import os, sys, json, glob, argparse
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ab_report as AR
import c_formal_r5h as CF                                                      # r5h: pin checks (pin_files_ok)
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); CROOT = DW + '/runs/mix21_eval/C'
ORDER = ('bi', 'fm', 'fmalign', 'fm1k', 'pa0', 'paback', 'joint')
PAIRS = [('ctrl', a) for a in ORDER] + [('bi200', a) for a in ORDER] + [('bi', 'fm'), ('fm', 'fmalign'), ('fm', 'fm1k'), ('fm', 'pa0'), ('pa0', 'paback'), ('fm', 'joint'), ('pa0', 'joint')]


def select_scored(records, dw=DW, croot=CROOT):
    """r5e: -> (scored {arm: SCORED dict + file + file_sha256}, problems, other SCORED files ignored); only c_records_r5e's report_selection, re-verified"""
    import hashlib
    RECS = json.load(open(records)); scored, bad = {}, []
    if RECS.get('version') != 'mix21_eval c_records r5h' or RECS.get('all_checks_true') is not True: return {}, ['records %s are not r5h / not all checks true' % records], {}
    for arm in ORDER:
        s = (RECS.get('report_selection') or {}).get(arm)
        if not s: continue
        f = os.path.join(dw, s['scored'])
        if not os.path.isfile(f) or hashlib.sha256(open(f, 'rb').read()).hexdigest() != s['scored_sha256']: bad.append('%s: SCORED file %s missing or sha differs from the record' % (arm, s['scored'])); continue
        d = json.load(open(f))
        if any(d.get(k) != s.get(k) for k in ('score_dir', 'run', 'job', 'gen_dir', 'pin', 'pin_sha256')) or not s.get('pin_sha256'): bad.append('%s: SCORED fields (incl. pin) differ from the record' % arm); continue
        scored[arm] = dict(d, file=s['scored'], file_sha256=s['scored_sha256'])
    others = {arm: sorted(os.path.basename(x) for x in glob.glob(os.path.join(croot, arm, 'SCORED_j*.json')) if os.path.relpath(x, dw) != (scored.get(arm) or {}).get('file')) for arm in ORDER}
    return scored, bad, others


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--records', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=False)
    import hashlib                                                               # r5e: the records' selection only, each re-verified
    scored, bad_sel, others = select_scored(a.records)
    if bad_sel: print('C_REPORT_REFUSED %s' % bad_sel); return 7
    print('C_REPORT_R5E selection from %s: %s; SCORED files not selected (ignored): %s' % (os.path.relpath(a.records, DW) if a.records.startswith(DW) else a.records, {k: v['file'] for k, v in scored.items()}, {k: v for k, v in others.items() if v}), flush=True)
    if not scored: print('C_REPORT nothing scored yet'); json.dump(dict(scored={}), open(os.path.join(a.out, 'report.json'), 'w')); return 0
    PINS, pbad = {}, []                                                          # r5h: every selected arm's folder against its pin before any number
    for arm, s in scored.items():
        pp = os.path.join(DW, s['pin']); sd = os.path.join(DW, s['score_dir'])
        if not os.path.isfile(pp) or hashlib.sha256(open(pp, 'rb').read()).hexdigest() != s['pin_sha256']: pbad.append('%s: PIN_MISMATCH pin file missing or sha differs' % arm); continue
        P = json.load(open(pp))
        if P.get('version') != CF.PIN_VERSION or P.get('score_dir') != s['score_dir'] or P.get('run') != s['run'] or P.get('job') != str(s['job']) or P.get('arm') != arm: pbad.append('%s: PIN_MISMATCH pin fields differ from the selection' % arm); continue
        w = CF.pin_files_ok(P, sd, s['run'])
        if w: pbad.append('%s: %s' % (arm, w[:3])); continue
        PINS[arm] = P
    if pbad: print('C_REPORT_REFUSED %s' % pbad, flush=True); return 7
    M, src, refs_seen = {}, {}, {}
    for arm, s in scored.items():
        sd = os.path.join(DW, s['score_dir']); t = os.path.join(sd, 'trunc')
        M[arm + '@5s'] = AR.load('official', os.path.join(t, 'per_view_F80.csv'), s['run']); M[arm + '@3s'] = AR.load('official', os.path.join(t, 'per_view_F48.csv'), s['run'])
        M[arm + '@port3s'] = AR.load('oldruler', os.path.join(sd, 'oldruler', 'oldruler_%s.jsonl' % s['run']))
        src[arm] = dict(scored=s, metrics=json.load(open(os.path.join(sd, 'out', 'physics-IQ-benchmark-verified', 'results', '%s_metrics.json' % s['run']))), gen=json.load(open(os.path.join(sd, 'gen_summary.json'))))
        for ref, run in (('bi200', 'piqbidi20-bi-run01'), ('uni200', 'piqbidi20-uni-run01'), ('ctrl', 'm21e-ctrl3000-run01')):
            for hz, F in (('5s', 80), ('3s', 48)):
                try: v = AR.load('official', os.path.join(t, 'per_view_F%d.csv' % F), run)
                except Exception: continue
                k = '%s@%s' % (ref, hz)
                if k in M and M[k] != v: refs_seen.setdefault('mismatch', []).append((k, arm))
                M.setdefault(k, v); refs_seen.setdefault(k, []).append(arm)
    K = AR.keys_from(os.path.join(DW, next(iter(scored.values()))['score_dir'], 'trunc', 'per_view_F80.csv'))
    R = dict(version='mix21_eval c_report r5h', records=os.path.relpath(a.records, DW) if a.records.startswith(DW) else a.records, records_sha256=hashlib.sha256(open(a.records, 'rb').read()).hexdigest(), selection={k: dict(file=v['file'], sha256=v['file_sha256']) for k, v in scored.items()}, arms_scored=[a_ for a_ in ORDER if a_ in scored], arms_pending=[a_ for a_ in ORDER if a_ not in scored], reference_consistency=refs_seen,
             measurements={}, steps=[], arms={a_: dict(run=src[a_]['scored']['run'], score_dir=src[a_]['scored']['score_dir'], final_score_view_x100=100 * src[a_]['metrics']['final_score_view'],
                                                     gen_ok=src[a_]['gen']['n_ok'], ckpt_sha256=src[a_]['gen']['ckpt_sha256']) for a_ in scored})
    for n, v in M.items():
        R['measurements'][n] = dict(score_x100=100 * sum(v[s]['final'] for s in K) / len(K), parts_x100={p: 100 * sum(v[s][p] for s in K) / len(K) for p in AR.PARTS})
    mbad = []                                                                    # r5h: the computed arm means must equal the pinned means (independent original table)
    for arm, P in PINS.items():
        for hz, t in (('5s', 'mean_F80'), ('3s', 'mean_F48')):
            ref = P['measures'].get(t); v = R['measurements'].get('%s@%s' % (arm, hz), {}).get('score_x100')
            if ref is None or v is None or abs(v - 100 * ref) > 1e-9: mbad.append('%s@%s = %r vs pinned %r' % (arm, hz, v, None if ref is None else 100 * ref))
        R['arms'][arm].update(pin=scored[arm]['pin'], pin_sha256=scored[arm]['pin_sha256'])
    if mbad: print('C_REPORT_REFUSED PIN_MISMATCH computed means differ from the pin: %s' % mbad, flush=True); return 7
    for A, B in PAIRS:
        for hz in ('5s', '3s'):
            ka, kb = '%s@%s' % (A, hz), '%s@%s' % (B, hz)
            if ka in M and kb in M: R['steps'].append(dict(label='%s - %s (%s)' % (B, A, hz), a=ka, b=kb, **AR.step(M[ka], M[kb], K)))
    json.dump(R, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    L = ['# mix21_eval C — cumulative PIQ Verified table (arms scored: %s; pending: %s)' % (', '.join(R['arms_scored']), ', '.join(R['arms_pending']) or 'none'), '',
         '| measurement | score x100 | spatial | weighted spatial | spatiotemporal | mse |', '|---|---|---|---|---|---|']
    for n in sorted(R['measurements'], key=lambda x: (x.split('@')[1], (ORDER + ('ctrl', 'bi200', 'uni200')).index(x.split('@')[0]) if x.split('@')[0] in ORDER + ('ctrl', 'bi200', 'uni200') else 99)):
        v = R['measurements'][n]; L.append('| %s | %.2f | %s |' % (n, v['score_x100'], ' | '.join('%.2f' % v['parts_x100'][p] for p in AR.PARTS)))
    L += ['', '| comparison (B - A) | diff x100 | 95 % interval (66 scenarios) | views +/-/= | scenarios +/-/= | leave-one-category-out |', '|---|---|---|---|---|---|']
    for s in R['steps']:
        L.append('| %s | %+.2f | [%+.2f, %+.2f] | %d / %d / %d | %d / %d / %d | %+.2f .. %+.2f |' % (s['label'], s['diff_x100'], s['ci95_x100'][0], s['ci95_x100'][1], s['views_higher'], s['views_lower'], s['views_equal'],
                 s['scenarios_higher'], s['scenarios_lower'], s['scenarios_equal'], s['leave_one_category_out_x100']['min'], s['leave_one_category_out_x100']['max']))
    open(os.path.join(a.out, 'table.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    bad = refs_seen.get('mismatch'); print('C_REPORT arms %s; reference mismatch %s' % (R['arms_scored'], bad)); return 1 if bad else 0


if __name__ == '__main__': sys.exit(main())
