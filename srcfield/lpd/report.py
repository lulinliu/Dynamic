#!/usr/bin/env python3
"""report.py [runs_dir] -- table of all finished E0 runs (<runs_dir>/*/result.json) -> stdout and <runs_dir>/report.md. Reads files only.
Runs that differ only in the seed are one row: mean +- standard deviation over the seeds (n = the 'seeds' column; +- is 0 for one seed).
If the results carry the per-clip metrics (train_dyn.py --norm clip), the table uses them (suffix _c: mean per clip then over clips; _s: mean
per clip, per scene, then over scenes); otherwise the pooled-over-bodies numbers of the first E0 runs."""
import os
import sys, json, glob, math, collections
D = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))) + '/runs/lpd-e0'
groups = collections.defaultdict(list); new = False
for f in sorted(glob.glob(D + '/*/result.json')):
    r = json.load(open(f)); a = r['args']
    for k in ('test_id', 'test_ood'):
        t = r.get(k)
        if not t: continue
        new = new or 'ade68_c' in t['model']['dyn']
        key = (a['split'], k, a['source'] + (':' + a['layers'] if a['source'].startswith('h3') else ''), a['variant'], a.get('norm', 'body'))
        groups[key].append((t, r['best_step']))
S = '_c' if new else ''
COLS = [('ade68' + S, 'model', 'dyn', 'ade68' + S), ('zero', 'zero', 'dyn', 'ade68' + S), ('cv', 'cv', 'dyn', 'ade68' + S),
        ('trig', 'model', 'triggered', 'ade68' + S), ('zero_trig', 'zero', 'triggered', 'ade68' + S),
        ('ade88x' + S, 'model', 'dyn', 'ade88x' + S), ('zero88x', 'zero', 'dyn', 'ade88x' + S)]
if new: COLS += [('ade68_s', 'model', 'dyn', 'ade68_s'), ('zero_s', 'zero', 'dyn', 'ade68_s'), ('trig_s', 'model', 'triggered', 'ade68_s'), ('zero_trig_s', 'zero', 'triggered', 'ade68_s')]
COLS += [('cos20', 'model', 'dyn', 'cos20'), ('cv_cos20', 'cv', 'dyn', 'cos20'), ('spd68', 'model', 'dyn', 'spd68'), ('static_mag', 'model', 'static', 'mag68')]
REF = ('zero', 'cv')                                                    # parameter-free references: the same for every seed


def ms(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v: return 'nan'
    m = sum(v) / len(v); sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
    return '%.3f' % m, '%.3f' % sd


H = ['split', 'set', 'source', 'var', 'norm', 'seeds', 'clips'] + [c[0] for c in COLS] + ['best']
L = ['| ' + ' | '.join(H) + ' |', '|' + ' --- |' * len(H)]
for key in sorted(groups):
    rs = groups[key]; row = list(key) + [len(rs), rs[0][0]['clips']]
    for name, who, cls, k in COLS:
        x = ms([t[who].get(cls, {}).get(k) for t, _ in rs])
        row.append(x if isinstance(x, str) else (x[0] if who in REF or len(rs) == 1 else '%s +- %s' % x))
    row.append('/'.join(str(b) for _, b in rs)); L.append('| ' + ' | '.join(str(x) for x in row) + ' |')
txt = '\n'.join(L) + '\n\nUnits: tokens (32 px at 672 x 384). ade68: frames 4..68 (trained horizon), dynamic bodies; ade88x: frames 72..88 (never trained).\n' \
      'cv = constant velocity from the last 4 context frames, zero = no motion, on the same bodies. trig = bodies at rest at frame 16 that move later.\n' \
      '+- = standard deviation over the seeds. best = the step of the chosen checkpoint, per seed.\n' + \
      ('_c = mean per clip, then over clips; _s = mean per clip, per scene, then over scenes (every scene counts the same).\n' if new else '')
print(txt); open(D + '/report.md', 'w').write(txt)
