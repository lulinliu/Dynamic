#!/usr/bin/env python3
"""mix21/restore.py -- session 1 (2026-12-21): restore ledgered ids that were excluded ONLY because their frozen caption row was uncertain, after a
row-by-row evidence repair (session 2's annot_s2_rep<k>) AND an independent blind review (runs/mix21/review_blind/<batch>/VERDICT.json).
User rule: never restore data withdrawals, same-footage / QC / s2_error / withheld / quality exclusions; never accept all uncertain rows.
For each id: in the ledger, excluded with reason list == ['uncertain'] (text_upgrade's record), intake-ok in the repair delivery, encoded in the repair
text shard, the batch verdict 'restore_allowed' true and the id not in the verdict's per-row clear-error list -> one LEDGER_TEXT_v2 row (the new
text, re-encoded, sha-bound) and one LEDGER_RESTORE_v1 row (history: the exclusion record, original caption row sha, repair decision + evidence
digest, old / new prompt sha, review verdict sha, per-row review sha). Requires repair.independent + a passed per-row review (see main). Under the ledger lock; idempotent. Usage: restore.py <batch> <repair intake dir rel> <text npz rel>"""
import os, sys, json, time, hashlib, fcntl, ast
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))); R = DW + '/runs/mix21'; L = R + '/ledger/LEDGER_v1.jsonl'
EX = R + '/ledger/LEDGER_EXCLUDE.jsonl'; TX = R + '/ledger/LEDGER_TEXT_v2.jsonl'; RS = R + '/ledger/LEDGER_RESTORE_v1.jsonl'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


TEXT_ONLY = ('uncertain', 's2_error', 'lint', 'tokens>')                                         # intake reasons that are about the TEXT, not the video
TEXT_LABELS = ('blind_review_v1:', 'c1_quarantine:', 'rep1_quarantine:', 'static_check:', 'c1_not_passed:')


def restorable(reason):
    """a TEXT-only exclusion (user rule: clean video, wrong text -> independent rewrite + per-row review may restore): text_upgrade's 'frozen ...'
    record whose every intake reason is a text reason, or a text-review label. QC / same-source / held-out / quality exclusions never are."""
    if any(reason.startswith(t) for t in TEXT_LABELS): return True
    for task in ('camaudit_d1: ', 'review_t2: '):                                                 # session-1 task prefixes written by exclude_ids (user: exactly these two)
        if reason.startswith(task + 'c1_quarantine:'): return True
    if not reason.startswith('frozen ') or ': ' not in reason: return False
    try: lst = ast.literal_eval(reason.split(': ', 1)[1])                                     # FIRST separator: list items may contain ': ' (validator messages)
    except Exception: return False
    return bool(lst) and all(any(str(x).startswith(t) for t in TEXT_ONLY) for x in lst)


def uncertain_only(reason):
    """text_upgrade's reason ends with the intake reason list; uncertain-only means exactly ['uncertain']"""
    if not reason.startswith('frozen ') or ': ' not in reason: return False
    try: lst = ast.literal_eval(reason.split(': ', 1)[1])                                     # FIRST separator: list items may contain ': ' (validator messages)
    except Exception: return False
    return lst == ['uncertain']


def main(batch, intake_rel, text_rel):
    import numpy as np
    V = R + '/review_blind/%s/VERDICT.json' % batch
    if not os.path.exists(V): raise SystemExit('no blind-review verdict for %s' % batch)
    ver = json.load(open(V)); vsha = sha(V)
    if not ver.get('restore_allowed'): print('RESTORE %s: verdict does not allow restoration' % batch); return 0
    bad_rows = set(ver.get('clear_error_ids', []))
    # user rule (2026-12-21): only an INDEPENDENT prefix-only rewrite (repair.independent true: the rewriter never saw the old text) that passed a
    # second, per-row, sentence-by-sentence blind frame review (correction/<batch>/ROW_REVIEW.jsonl, pinned by ROWREV_SHA; verdict 'pass' and the
    # reviewed prompt sha equal to the re-encoded one) may be restored; anything uncertain stays excluded. The batch blind verdict is an extra audit.
    RV = R + '/correction/%s/ROW_REVIEW.jsonl' % batch
    if not os.path.exists(RV) or sha(RV) != os.environ.get('ROWREV_SHA'): raise SystemExit('no pinned per-row review for %s' % batch)
    rev = {json.loads(l)['id']: json.loads(l) for l in open(RV) if l.strip()}
    quar = set()
    if os.environ.get('QUAR'):
        if sha(os.path.join(DW, os.environ['QUAR'])) != os.environ.get('QUAR_SHA'): raise SystemExit('quarantine sha differs')
        quar = {json.loads(l)['id'] for l in open(os.path.join(DW, os.environ['QUAR'])) if l.strip()}
    ins = json.load(open(os.path.join(DW, intake_rel, 'summary.json')))
    if not ins.get('delivery') or not ins['annot'].startswith('annot_s2_rep'): raise SystemExit('not a reviewed repair delivery')
    ok = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(DW, intake_rel, 'captions_ok.jsonl'))}
    ann = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(R, 'caption_io', batch, ins['annot'], 'annotations.jsonl'))}
    tj = json.load(open(os.path.join(R, text_rel).replace('emb_', 'text_').replace('.npz', '.json')))
    if not tj.get('ok'): raise SystemExit('text controls failed')
    tz = np.load(os.path.join(R, text_rel), allow_pickle=False); tix = {str(x): j for j, x in enumerate(tz['ids'])}; tsha = sha(os.path.join(R, text_rel))
    at = time.strftime('%Y-%m-%dT%H:%M:%S%z'); txr, rsr, skip = [], [], {}
    with open(L, 'a+') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.seek(0)
        led = {json.loads(l)['id']: json.loads(l) for l in fh if l.strip()}
        exr = {json.loads(l)['id']: json.loads(l) for l in open(EX)} if os.path.exists(EX) else {}
        done = {json.loads(l)['id'] for l in open(RS)} if os.path.exists(RS) else set()
        old_tx = {}
        if os.path.exists(TX):
            for l in open(TX): x = json.loads(l); old_tx[x['id']] = x
        for i, row in ok.items():
            why = None
            if i in done: why = 'already_restored'
            elif i not in led or led[i]['batch'] != batch: why = 'not_ledgered_in_batch'
            elif i not in exr: why = 'not_excluded'
            elif not uncertain_only(exr[i]['reason']): why = 'excluded_for_other_reason'
            elif i in bad_rows: why = 'blind_review_clear_error'
            elif i not in tix: why = 'not_encoded'
            elif i in quar: why = 'quarantined'
            elif not (ann[i].get('repair') or {}).get('independent'): why = 'not_an_independent_rewrite'
            elif (rev.get(i) or {}).get('verdict') != 'pass': why = 'row_review_not_pass'
            elif rev[i].get('prompt_sha256') != str(tz['prompt_sha256'][tix[i]]): why = 'row_review_prompt_sha_differs'
            if why: skip[why] = skip.get(why, 0) + 1; continue
            rep = ann[i].get('repair') or {}
            txr.append(dict(id=i, text_ref='%s#%d' % (text_rel, tix[i]), text_sha256=tsha, prompt_sha256=str(tz['prompt_sha256'][tix[i]]), n_text_tokens=int(tz['n_tokens'][tix[i]]),
                            caption_delivery=ins['annot'], caption_row_sha256=row['caption_row_sha256'], at=at))
            rsr.append(dict(id=i, batch=batch, restored_exclusion=exr[i], repair_delivery=ins['annot'], repair_decision=rep.get('decision'), original_row_sha256=rep.get('original_row_sha256'),
                            evidence_sha256=hashlib.sha256(json.dumps(rep.get('evidence'), sort_keys=True).encode()).hexdigest(),
                            old_prompt_sha256=(old_tx.get(i) or led[i]).get('prompt_sha256'), new_prompt_sha256=txr[-1]['prompt_sha256'], verdict_sha256=vsha, row_review_sha256=sha(RV), row_review=rev[i], at=at))
        for p, xs in ((TX, txr), (RS, rsr)):                                                        # text first: a restore row always has its new text
            if xs:
                with open(p, 'a') as f:
                    for x in xs: f.write(json.dumps(x) + '\n')
                    f.flush(); os.fsync(f.fileno())
    print('RESTORE %s %s: restored %d skipped %s' % (batch, ins['annot'], len(rsr), json.dumps(skip)), flush=True); return 0



def void_sets(ledger_dir):
    """LEDGER_VOID_v1.jsonl (append-only): ledger effects of voided applications. Returns (text npz refs, whitelist dirs): ledger / text rows whose
    text_ref npz is listed and exclusion rows whose evidence_file is a listed whitelist dir AND written before that void record ('at') are ignored
    everywhere (a later re-application from the same whitelist dir counts) (user: void a handoff that ran
    while its code was rewritten or before the required tests; the original records stay on disk)."""
    p = os.path.join(ledger_dir, 'LEDGER_VOID_v1.jsonl'); npz, wl = set(), {}
    if os.path.exists(p):
        for l in open(p):
            if l.strip():
                x = json.loads(l); npz |= set(x.get('text_npz', []))
                for d in x.get('whitelist_dirs', []): wl[d] = max(wl.get(d, ''), x['at'])
    return npz, wl


def is_void_row(r, npz):
    return str(r.get('text_ref') or '').split('#')[0] in npz


def is_void_ex(x, wl):
    d = x.get('evidence_file'); return d in wl and str(x.get('at') or '') < wl[d]

if __name__ == '__main__': sys.exit(main(*sys.argv[1:4]))
