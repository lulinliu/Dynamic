#!/usr/bin/env python3
"""mix21_z13/z_collect.py -- session 13: completeness gate of one generated stage of a Z arm before anything is scored (stdlib only, CPU job).
z_collect.py <eval_dir> <w1|w2> <summary.json>: exit 0 only when the 198 views (sids 1..198, 66 scenarios) each have their record and protocol file
(sha equal to the record), one checkpoint sha, one encoder identity, one flag set, every required pairing with 1723994 true, PIQ reads limited to the
view's own conditioning clip, and (w2) window 1 regenerated equal to the 3 s stage."""
import os, sys, json, glob, hashlib

REQ = ('name', 'cond_sha256', 'frames17_w1', 'noise_w1', 'context_rows_equal_prefix', 'sampler_eps')
REQ2 = ('noise_w2', 'context_rows_equal_prefix_w2', 'w2_prefix_is_own_tail', 'sampler_eps_w2')
REGEN = ('out_rows', 'frames90_106', 'proto_frames_1_48')                       # window 1 regenerated in the 5 s stage == the 3 s stage (each key must exist and be True)
DIGESTS = ('seed', 'key', 'noise_sha256', 'plan_eps_sha256', 'rows_sha256', 'out_rows_sha256', 'frames17_sha256')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


def main(ev, stage, out):
    recn, pdir = ('rec_w1.json', 'proto_w1') if stage == 'w1' else ('rec.json', 'proto'); probs, sids, ck, enc, flags, scen = [], [], set(), set(), set(), set()
    for d in sorted(glob.glob(os.path.join(ev, 'items', '[0-9][0-9][0-9][0-9]'))):
        rp = os.path.join(d, recn)
        if not os.path.exists(rp): probs.append('no %s in %s' % (recn, os.path.basename(d))); continue
        r = json.load(open(rp)); sid = int(r['sid']); sids.append(sid); scen.add(r['scenario'])
        ck.add(r['model']['ckpt_sha256']); enc.add(r['model']['encoder_identity_sha256']); flags.add(json.dumps(r['w1']['flags'], sort_keys=True))
        pr = r.get('pair_1723994') or {}; bad = [k for k in REQ + (REQ2 if stage == 'w2' else ()) if pr.get(k) is not True]
        if bad: probs.append('%04d pairing %s' % (sid, bad))
        for wk in (('w1',) if stage == 'w1' else ('w1', 'w2')):
            miss = [k for k in DIGESTS if not (r.get(wk) or {}).get(k)]
            if miss: probs.append('%04d %s digests missing %s' % (sid, wk, miss))
        if not r.get('proto_frames_1_48_sha256'): probs.append('%04d no pre-encoding protocol frames 1..48 digest' % sid)
        if stage == 'w2':
            rg = r.get('w1_regenerated_equal') or {}; badg = [k for k in REGEN if rg.get(k) is not True]
            if badg: probs.append('%04d window 1 regenerated equal: missing / false %s' % (sid, badg))
        pn = os.path.join(ev, pdir, r['name'])
        if not os.path.exists(pn) or sha_file(pn) != r['proto_sha256']: probs.append('%04d protocol file missing / sha differs' % sid)
        other = [x for x in r.get('guard_physiq_reads', []) if '/conditioning/' not in x]
        if other: probs.append('%04d PIQ reads outside conditioning: %s' % (sid, other[:2]))
    if sorted(sids) != list(range(1, 199)): probs.append('views %d, not sids 1..198' % len(sids))
    if len(scen) != 66: probs.append('%d scenarios' % len(scen))
    for nm, s_ in (('checkpoint', ck), ('encoder identity', enc), ('flags', flags)):
        if len(s_) != 1: probs.append('%d different %s values' % (len(s_), nm))
    S = dict(eval_dir=ev, stage=stage, n_views=len(sids), n_scenarios=len(scen), ckpt_sha256=sorted(ck), encoder_identity_sha256=sorted(enc), flags=sorted(flags), problems=probs[:50], n_problems=len(probs), ok=not probs)
    json.dump(S, open(out, 'w'), indent=1); print('Z_COLLECT_%s %s %s: %d views, %d problems' % ('OK' if not probs else 'FAIL', os.path.basename(ev), stage, len(sids), len(probs)), flush=True)
    return 0 if not probs else 3


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:4]))
