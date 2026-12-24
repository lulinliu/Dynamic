#!/usr/bin/env python3
"""c_records_r5h.py --out FILE [--croot DIR] [--hroot DIR] [--frozen FILE] [--sacct-json F] [--slurm-dir D] -- the 7-arm record index of eval chain r5h (session 4,
2026-12-21; user's static review of r5g; c_records_r5c .. r5g kept). Standard library only; output name EVAL_RECORDS_r5_j<job>.json (kept for the export).
= c_records_r5g with the score pin: an attempt is 'scored' only when c_formal_r5h.scored_verified holds, i.e. the real score outputs, the pin written at
scoring time (SCORE_PIN_j<job>, sha in SCORED), the files equal to the pin (a re-sealed outputs.sha256 fails) and the score job's log naming pin + SCORED.
A SCORED whose pin / files / witness disagree -> state 'pin_mismatch', listed under arm_problems, never selected. The selection carries pin + pin_sha256 +
the pinned means, which c_report_r5h and c_formal_r5h.report_ok compare against.
SELECTION per arm (as r5g): the current precheck job = the one of the newest r5h attempt bound to the current hand-over; only its attempts are eligible;
exactly one scored -> selected; none -> no selection; more than one -> no selection for THIS arm (arm_problems). Arm-level problems never fail the index."""
import os, sys, json, glob, re, argparse
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c_formal_r5h as F

ARMS = F.ARMS


def J(p):
    try: return F.J(p)
    except Exception as e: return dict(_unreadable='%s: %s' % (type(e).__name__, e))


def arm_record(croot, arm, hroot=F.HROOT, frozen=F.FROZEN, sacct=F.sacct_state, its=None, slurm_dir=None):
    cd = os.path.join(croot, arm); R = dict(arm=arm, status='no_formal_handoff', problems=[], attempts=[], selected=None, current_precheck_job=None)
    H = os.path.join(hroot, arm, 'HANDOFF.json')
    if not os.path.isfile(H): R['receipts_without_current_handoff'] = sorted(os.path.basename(f) for f in glob.glob(os.path.join(cd, 'RECEIPT_*.json'))); return R
    okh, whyh, BKh = F.handoff_binding(arm, H, frozen); R['current'] = dict(handoff=F.rel(H), ok=okh, why=whyh, binding=BKh)
    if not okh: R['status'] = 'handoff_not_bindable'; R['problems'].append('current hand-over does not bind: %s' % whyh); return R
    ck = BKh['ckpt_sha256']; A, coll = F.attempts(cd, ck); R['status'] = 'not_submitted'
    if coll: R['problems'].append('12-hex prefix collision: %s' % coll); R['status'] = 'collision'; return R
    R['receipts_of_other_rounds'] = sorted(os.path.basename(f) for f in glob.glob(os.path.join(cd, 'RECEIPT_*.json')) if not re.match(r'^RECEIPT_%s' % ck[:12], os.path.basename(f)))
    hb = [k for k, f in A.items() if (F.receipts(cd, ck, k)[0] or {}).get('binding_version') == F.VERSION and F.hlevel((F.receipts(cd, ck, k)[0] or {}).get('binding')) == BKh]
    cur = str(((F.receipts(cd, ck, max(hb))[0] or {}).get('binding') or {}).get('precheck_job')) if hb else None; R['current_precheck_job'] = cur
    good = []
    for k, f in A.items():
        o, res = F.receipts(cd, ck, k); b = o.get('binding') or {}; K = dict(attempt=k, receipt=F.rel(f), receipt_sha256=F.sha_file(f), precheck_job=b.get('precheck_job'), checks={})
        if o.get('binding_version') != F.VERSION: K['state'] = 'not_r5h'; R['attempts'].append(K); continue
        if F.hlevel(b) != BKh or not all(b.get(x) for x in F.BK_PRECHECK): K['state'] = 'other_binding'; K['differs'] = sorted(x for x in set(BKh) | set(F.hlevel(b)) if BKh.get(x) != F.hlevel(b).get(x)); R['attempts'].append(K); continue
        if str(b.get('precheck_job')) != cur: K['state'] = 'older_precheck_job'; R['attempts'].append(K); continue
        jp = str((o.get('jobs') or {}).get('preflight')); bd = os.path.join(cd, 'preflight_j%s' % jp, 'BINDING.json')
        K['checks']['node_binding_equal'] = os.path.isfile(bd) and J(bd).get('ok') is True and J(bd).get('binding') == b
        if not K['checks']['node_binding_equal']: K['state'] = 'bound_unverified'; R['attempts'].append(K); continue
        K['state'] = 'bound'; last = (res or [o])[-1]; js = str((last.get('jobs') or {}).get('score')); st = sacct(js); K['score_job'] = js; K['score_sacct'] = list(st)
        ok, why, ev = F.scored_verified(cd, ck, k, js, croot, arm, its, slurm_dir)
        if ev.get('pin_state') == 'mismatch':
            K.update(state='pin_mismatch', scored_ok=False, scored_why=why); R['problems'].append('attempt %d: PIN_MISMATCH (score outputs differ from the pin written at scoring time): %s' % (k, [w for w in why if 'PIN_MISMATCH' in w][:4]))
        elif tuple(st) == ('COMPLETED', '0:0'):
            K.update(scored_ok=ok, scored_why=why, evidence=ev)
            if ok:
                K['state'] = 'scored'; RL = J(os.path.join(cd, 'RELEASE_j%s.json' % js))
                K['noise'] = {str(x['sid']): [x['seed_w1'], x['seed_w2'], x['noise_w1'], x['noise_w2']] for x in RL['per_sample']}; good.append(K)
        R['attempts'].append(K)
    if any(K.get('state') in ('bound', 'scored') for K in R['attempts']): R['status'] = 'bound'
    if any(K.get('state') == 'pin_mismatch' for K in R['attempts']): R['status'] = 'pin_mismatch'
    if len(good) == 1 and R['status'] != 'pin_mismatch':
        K = good[0]; ev = K['evidence']; R['status'] = 'scored'
        R['selected'] = dict(attempt=K['attempt'], receipt=K['receipt'], receipt_sha256=K['receipt_sha256'], precheck_job=K['precheck_job'], job=K['score_job'], scored=ev['scored'], scored_sha256=ev['scored_sha256'],
                             score_dir=ev['score_dir'], run=ev['run'], release=ev['release'], release_sha256=ev['release_sha256'], gen_dir=F.rel(F.gen_path(croot, arm, ck, 'formal', K['attempt'])),
                             pin=ev['pin'], pin_sha256=ev['pin_sha256'], pin_measures=ev['pin_measures'], measures=ev.get('measures'))
    elif len(good) > 1: R['status'] = 'ambiguous'; R['problems'].append('more than one scored attempt of the current precheck job %s: %s (no selection for this arm)' % (cur, [K['attempt'] for K in good]))
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--croot', default=F.CROOT); ap.add_argument('--hroot', default=F.HROOT); ap.add_argument('--frozen', default=F.FROZEN)
    ap.add_argument('--sacct-json', default=''); ap.add_argument('--slurm-dir', default=''); a = ap.parse_args(argv)
    if os.path.lexists(a.out): print('C_RECORDS_REFUSED exists', a.out); return 3
    sac = F.mock_sacct(a.sacct_json) if a.sacct_json else F.sacct_state
    arms = [arm_record(a.croot, x, a.hroot, a.frozen, sac, None, a.slurm_dir or None) for x in ARMS]
    sel = [(r['arm'], k['noise']) for r in arms for k in r['attempts'] if k.get('noise') and r['selected'] and k['attempt'] == r['selected']['attempt']]
    same = all(n == sel[0][1] for _, n in sel) if sel else None
    ok = same is not False and all(r['selected'].get('scored_sha256') and r['selected'].get('pin_sha256') for r in arms if r['selected'])
    D = dict(version='mix21_eval c_records r5h', binding=F.VERSION, pin=F.PIN, arms=arms, same_noise_across_selected_arms=same, selected_arms=[x for x, _ in sel],
             arm_problems={r['arm']: r['problems'] for r in arms if r['problems']}, report_selection={r['arm']: r['selected'] for r in arms if r['status'] == 'scored'}, all_checks_true=ok,
             status={r['arm']: r['status'] for r in arms})
    for r in D['arms']:
        for k in r['attempts']: k.pop('noise', None)
    tmp = a.out + '.tmp%d' % os.getpid(); json.dump(D, open(tmp, 'w'), indent=1, sort_keys=True, default=str); os.link(tmp, a.out); os.remove(tmp)
    print('C_RECORDS_R5H %s status %s selection %s arm_problems %s same_noise %s all_checks_true %s sha256 %s' % (F.rel(a.out), D['status'], {k: (v or {}).get('job') for k, v in D['report_selection'].items()},
          sorted(D['arm_problems']), same, ok, F.sha_file(a.out)), flush=True)
    return 0 if ok else 8


if __name__ == '__main__':
    sys.exit(main())
