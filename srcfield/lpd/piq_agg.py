#!/usr/bin/env python3
"""piq_agg.py [--base RUN] RUN[:ARM] ... -- the Physics-IQ scores of piq_eval.py runs (standard library only, a few hundred json lines).
RUN = a directory under runs/lpd-piq; a sampling run is the union of its rec.s<i>of<n>.jsonl, a reference run names one arm (RUN:real2,
RUN:vae, RUN:static -> rec.<arm>.jsonl). Per run: the Verified-formula score x 100 (mean over the views; each of the four parts clipped to
[0, 1]), the four parts, the raw IoUs / MSE and the physical variance, per category, PSNR -> <run dir>/scores[.<arm>].json and a table.
--base RUN: paired difference of every other run to it on the views both have (mean, views better / worse, 95 % bootstrap interval over
the 66 scenarios, 2000 resamples, seed 0)."""
import os, sys, json, glob, random
OUT = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))) + '/runs/lpd-piq'; KEYS = ('spatial', 'weighted_spatial', 'spatiotemporal', 'mse')
mean = lambda v: sum(v) / len(v) if v else None


def load(spec):
    run, arm = (spec.split(':', 1) + [None])[:2]; fs = [OUT + '/%s/rec.%s.jsonl' % (run, arm)] if arm else sorted(glob.glob(OUT + '/%s/rec.s*of*.jsonl' % run)); assert fs and all(os.path.exists(f) for f in fs), ('no records', spec)
    R = {}
    for f in fs:
        for l in open(f):
            o = json.loads(l); assert o['sid'] not in R, ('duplicate view', spec, o['sid']); R[o['sid']] = o
    return run, arm, R


def summary(R):
    v = list(R.values()); nf = sorted({o['n_frames'] for o in v}); assert len(nf) == 1, nf
    s = dict(n=len(v), n_frames=nf[0], score=100 * mean([o['score'] for o in v]), parts={k: 100 * mean([o['score_' + k] for o in v]) for k in KEYS},
             raw={k: mean([o[k + '_v1'] for o in v]) for k in KEYS}, variance={k: mean([o['var_' + k] for o in v]) for k in KEYS},
             mask=dict(gen=mean([o['mask_gen'] for o in v]), real1=mean([o['mask_real1'] for o in v])), psnr=mean([o['psnr'] for o in v if 'psnr' in o]),
             by_category={c: dict(n=len(x), score=100 * mean(x)) for c, x in sorted({c: [o['score'] for o in v if o['cat'] == c] for c in {o['cat'] for o in v}}.items())})
    return s


def paired(A, B):
    """B - A on the common views; bootstrap over scenarios"""
    com = sorted(set(A) & set(B)); d = {s: 100 * (B[s]['score'] - A[s]['score']) for s in com}; sc = {}
    for s in com: sc.setdefault(A[s]['scen'], []).append(d[s])
    names = sorted(sc); rnd = random.Random(0); bs = []
    for _ in range(2000):
        x = [v for nm in (rnd.choice(names) for _ in names) for v in sc[nm]]; bs.append(mean(x))
    bs.sort(); return dict(n=len(com), scenarios=len(names), diff=mean(list(d.values())), better=sum(v > 0.5 for v in d.values()), worse=sum(v < -0.5 for v in d.values()), ci95=[bs[49], bs[1949]])


def main():
    args = sys.argv[1:]; base = None
    if args and args[0] == '--base': base = args[1]; args = args[2:]
    specs = ([base] if base and base not in args else []) + args; L = {s: load(s) for s in specs}; S = {}
    print('| run | views | protocol frames | score | spatial | weighted | spatiotemporal | mse | PSNR | moving share gen / real |\n|---|---|---|---|---|---|---|---|---|---|')
    for s in specs:
        run, arm, R = L[s]; S[s] = summary(R); x = S[s]; json.dump(x, open(OUT + '/%s/scores%s.json' % (run, '.' + arm if arm else ''), 'w'), indent=1)
        print('| %s | %d | %d | %.2f | %.1f | %.1f | %.1f | %.1f | %s | %.4f / %.4f |' % (s, x['n'], x['n_frames'], x['score'], x['parts']['spatial'], x['parts']['weighted_spatial'], x['parts']['spatiotemporal'], x['parts']['mse'],
                                                                                        '%.2f' % x['psnr'] if x['psnr'] is not None else '--', x['mask']['gen'], x['mask']['real1']))
    cats = sorted({c for x in S.values() for c in x['by_category']}); print('\n| run | ' + ' | '.join(cats) + ' |\n|---|' + '---|' * len(cats))
    for s in specs: print('| %s | ' % s + ' | '.join('%.1f (%d)' % (S[s]['by_category'][c]['score'], S[s]['by_category'][c]['n']) if c in S[s]['by_category'] else '--' for c in cats) + ' |')
    if base:
        print('\npaired to %s (other - base, score points):' % base)
        for s in specs:
            if s == base: continue
            p = paired(L[base][2], L[s][2]); print('  %s: %+.2f on %d views (%d scenarios), better %d / worse %d, 95 %% interval [%+.2f, %+.2f]' % (s, p['diff'], p['n'], p['scenarios'], p['better'], p['worse'], p['ci95'][0], p['ci95'][1]))


if __name__ == '__main__': main()
