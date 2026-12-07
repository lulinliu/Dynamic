#!/usr/bin/env python3
"""probe_report_local.py -- h3-motion-adaptive/viz/probe_report.py with local paths only: reads runs/<job>/probe/metrics_r*.jsonl (written by the
probe job on this cluster) instead of syncing from S3, writes runs/<job>/probe_report.json. The summary code below is the original, unchanged.
Usage: python3 probe_prep/scripts/probe_report_local.py --job mt3sub-probe-dis-s0 [--from CALL]

Original doc:
probe_report.py [--job mt3-probe-s0] [--from CALL] -- MOTION-DISC DISC-1 / 2 / 3 report from the held-out metrics of train/h3_tia_probe.py
(s3 runs/<job>/cdiag/mt3/runs/<job>/probe/metrics_r*.jsonl; every record = the sums of `flush_every` held-out NVIDIA samples of one rank).
Records with call >= --from (the probe call counter of that rank; default 0) are summed. Per head (block, task, readout):
  rec     per moving speed class (1: 0-.125, 2: .125-.25, 3: .25-.5, 4: .5-1, 5: 1-2, 6: > 2 tokens per context step) sum|vector| / sum|v|
  srec    the same for the speed head (a scalar not derived from the vector)
  cos     mean cos of the vector (cosv) and of the direction head (cosd), moving tokens with |v| > 0.1
  recall  per true speed class, the share classified into it (the confusion diagonal); 'slow' = share of the classes 5-6 tokens put in 1-3
  aupr    mask AUPRC from the 20-bin histograms of sigmoid(mask) on moving / static tokens; prec = mean top-|M| precision; base = moving share
Tasks: obs (prev -> ref, already happened), fut (first future step from the context), futf (from the noisy future latent, per sigma bin),
cv_fut (the GT context motion carried forward). Writes /mnt/localssd/tmp/probe_report_<job>.json."""
import json, subprocess, sys, os, glob
import numpy as np
argv = sys.argv[1:]; JOB = argv[argv.index('--job') + 1] if '--job' in argv else 'mt3sub-probe-dis-s0'
FROM = int(argv[argv.index('--from') + 1]) if '--from' in argv else 0
RUNS = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/runs'; loc = '%s/%s/probe' % (RUNS, JOB)   # local run dir (no S3)
tot = {}
for f in sorted(glob.glob(loc + '/metrics_r*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r['call'] < FROM: continue
        for key, bys in r['acc'].items():
            for sb, a in bys.items():
                t = tot.setdefault(key, {}).setdefault(sb, None)
                if t is None: tot[key][sb] = json.loads(json.dumps(a)); continue
                for k, v in a.items():
                    if isinstance(v, list) and v and isinstance(v[0], list): t[k] = (np.array(t[k]) + np.array(v)).tolist()
                    elif isinstance(v, list): t[k] = (np.array(t[k]) + np.array(v)).tolist()
                    else: t[k] += v


def summ(a):
    cnt = np.array(a['cnt'], float); rec = np.array(a['vec']) / np.maximum(np.array(a['gt']), 1e-9); srec = np.array(a['spd']) / np.maximum(np.array(a['gt']), 1e-9)
    C = np.array(a['conf'], float); recall = np.diag(C) / np.maximum(C.sum(1), 1)
    fast = C[5:].sum(); slow = float(C[5:, 1:4].sum() / fast) if fast else None
    hm, hs = np.array(a['hm'], float), np.array(a['hs'], float)
    tp = np.cumsum(hm[::-1]); fp = np.cumsum(hs[::-1]); prec = tp / np.maximum(tp + fp, 1); rcl = tp / max(hm.sum(), 1)
    aupr = float(np.sum(np.diff(np.concatenate([[0], rcl])) * prec))
    r3 = lambda x: [round(float(y), 3) if c > 0 else None for y, c in zip(x, cnt)]
    return dict(n=a['n'], rec=r3(rec)[1:], srec=r3(srec)[1:], cnt=cnt.astype(int).tolist()[1:],
                rec_all=round(float(sum(a['vec']) / max(sum(a['gt']), 1e-9)), 3), srec_all=round(float(sum(a['spd']) / max(sum(a['gt']), 1e-9)), 3),
                cosv=round(a['cosv'] / max(a['ncos'], 1), 3), cosd=round(a['cosd'] / max(a['ncos'], 1), 3),
                recall=[round(float(x), 3) for x in recall], fast_as_slow=None if slow is None else round(slow, 3),
                aupr=round(aupr, 3), prec=round(a['prec'] / max(a['nprec'], 1), 3), base=round(float(hm.sum() / max(hm.sum() + hs.sum(), 1)), 3))


def merge(bys):
    out = None
    for a in bys.values():
        if out is None: out = json.loads(json.dumps(a)); continue
        for k, v in a.items():
            out[k] = (np.array(out[k]) + np.array(v)).tolist() if isinstance(v, list) else out[k] + v
    return out


rep = {k: dict(all=summ(merge(b)), **{'sig%s' % s: summ(a) for s, a in sorted(b.items())}) for k, b in sorted(tot.items())}
json.dump(rep, open('%s/%s/probe_report.json' % (RUNS, JOB), 'w'), indent=1)
print('records from call %d; heads %d; held-out samples (b19 obs c9) %s' % (FROM, len(rep), rep.get('b19_obs_c9', {}).get('all', {}).get('n')))
print('%-16s %5s | %-41s | %-41s | %5s %5s | %5s %5s %5s | %s' % ('head', 'n', 'vector recovery by speed class 1..6', 'speed-head recovery 1..6', 'cosv', 'cosd',
                                                                    'aupr', 'prec', 'base', 'fast->slow'))
fmt = lambda xs: ' '.join('%5s' % ('-' if x is None else '%.2f' % x) for x in xs)
for k, r in rep.items():
    a = r['all']
    print('%-16s %5d | %s | %s | %5.2f %5.2f | %5.2f %5.2f %5.2f | %s' % (k, a['n'], fmt(a['rec']), fmt(a['srec']), a['cosv'], a['cosd'], a['aupr'], a['prec'], a['base'], a['fast_as_slow']))
print('\nfutf per sigma bin (0: sigma < .25 .. 3: > .75): vector recovery all / cosv / aupr')
for k, r in rep.items():
    if '_futf_' in k or k == 'cv_fut': print('%-16s ' % k + ' | '.join('s%s %.2f %.2f %.2f' % (s[3:], r[s]['rec_all'], r[s]['cosv'], r[s]['aupr']) for s in sorted(r) if s.startswith('sig')))
