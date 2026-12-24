#!/usr/bin/env python3
"""render_report.py [runs_dir] -- table of the finished R1 arms (<runs_dir>/*/result.json) -> stdout and <runs_dir>/report.md. Reads files only.
Per arm and sigma: the held-out flow-matching error (mean over the 73 test clips) on all / moving / other future tokens, and PAIRED differences
(same clips, same noise) on the moving tokens: arm - base and arm - ctrl, as mean +- standard error over clips, in % of the base error.
shuf = the same arm fed the state of another clip. Negative difference = lower error than the reference."""
import os
import sys, json, glob
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))) + '/runs/lpd-r1'
R = {}
for f in sorted(glob.glob(D + '/*/result.json')):
    r = json.load(open(f)); R[r['name']] = r
base = next((r for r in R.values() if r['args']['arm'] == 'base'), None); ctrl = next((r for r in R.values() if r['args']['arm'] == 'ctrl'), None)


def paired(r, ref, j, c, key='test_clip'):
    if ref is None or key not in r or r['clips_test'] != ref['clips_test']: return 'n/a'
    x = np.array(r[key], float)[:, j, c]; y = np.array(ref['test_clip'], float)[:, j, c]; k = np.isfinite(x) & np.isfinite(y)
    if k.sum() < 2: return 'n/a'
    d = (x - y)[k]; b = y[k].mean(); return '%+.2f +- %.2f' % (100 * d.mean() / b, 100 * d.std(ddof=1) / np.sqrt(k.sum()) / b)


H = ['arm', 'run', 'sigma', 'all', 'moving', 'rest', 'moving vs base %', 'moving vs ctrl %', 'rest vs base %', 'shuf moving vs base %', 'steps']
L = ['| ' + ' | '.join(H) + ' |', '|' + ' --- |' * len(H)]
for name in sorted(R, key=lambda k: (R[k]['args']['arm'] != 'base', R[k]['args']['arm'], k)):
    r = R[name]
    for j, sg in enumerate(r['sigmas']):
        t = r['test']['s%.2f' % sg]
        L.append('| ' + ' | '.join([r['args']['arm'], name, '%.2f' % sg, '%.5f' % t['all'], '%.5f' % t['mov'], '%.5f' % t['rest'], paired(r, base, j, 1) if r is not base else '0',
                                    paired(r, ctrl, j, 1) if r is not ctrl else '0', paired(r, base, j, 2) if r is not base else '0', paired(r, base, j, 1, 'test_shuf_clip'),
                                    str(r['args']['steps'] if r['args']['arm'] != 'base' else 0)]) + ' |')
L += ['', '| run | state ade68_c before | after | triggered before | after | zero | zero triggered |', '| --- | --- | --- | --- | --- | --- | --- |']
for name, r in sorted(R.items()):
    b, a_ = r.get('state_test_before'), r.get('state_test_after')
    if b and a_: L.append('| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |' % (name, b['model']['ade68_c'], a_['model']['ade68_c'], b['triggered']['ade68_c'], a_['triggered']['ade68_c'],
                                                                              b['zero']['ade68_c'], b['zero_triggered']['ade68_c']))
txt = '\n'.join(L) + '\n\nError = mean squared error of the predicted velocity on the future rows (the flow-matching loss), 73 held-out clips, fixed noise.\n' \
      'moving = tokens covered by a moving object at this or the previous latent (simulator labels). +- = standard error over clips.\n' \
      'State table: E0 track error (tokens, mean per clip) of the arm\'s Extract + Evolve before and after the joint training.\n'
print(txt); open(D + '/report.md', 'w').write(txt)
