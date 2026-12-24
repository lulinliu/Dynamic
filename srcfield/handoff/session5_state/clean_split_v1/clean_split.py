#!/usr/bin/env python3
"""clean_split.py -- session 5, clean training step 1 (PLAN_clean_training_evolving_h.md + _ADD1.md): the auditable RUN-level split and the first
smoke input list, from METADATA ONLY. Standard library only. Reads exactly four files -- the two manifests and the two definition lists -- and an
open() guard refuses any other read (no image, trajectory, label, feature, cache or old weight); only the fields in FIELDS are taken from a row.
  key        the simulation run: manifest field 'run' = '<scene>_<hash8>_<index>' with stem = 'nv_' + run. All rows of one run (any camera, either
             data set) form ONE run. ID conflicts are refused with evidence: a stem under two runs / scenes, a run under two scenes, stem != 'nv_' + run,
             a run not prefixed by its scene, a row missing a key field, a duplicated list line, a list entry absent from its manifest
  excluded   test = the runs of mt3sub30/lists/heldout_sub_nv.txt (expected 73); ho1 = the runs of nvx/lists/md5_heldout_nv.txt (expected 284; checked
             to equal nvx30 md5 bucket 0, else refused); dev-val = mt3sub30 runs in md5 bucket 1 that are not test (lpd/train_dyn.splits' rule; expected
             83); same-source = rows that belong to an excluded run but are not themselves listed (another camera / the other data set): the whole run
             is excluded and these rows are counted apart
  train      every other run. The expected counts (train 2937, test 73, ho1 284, val 83) are REVIEW numbers only: compared and reported, never used to
             select, fill or drop anything
  smoke      64 train runs and 8 dev-val runs: strata = data set(s) x scene (metadata only); per stratum the runs ordered by sha256(SEED_TAG + '|' +
             run), counts by largest-remainder proportional allocation (ties by stratum key); independent of row and line order; no label field read
  output     <out>/split.json (inputs + sha256, rules, per-run assignment with reasons, sorted run lists per split with content sha256, counts per data
             set x scene, same-source rows, checks: mutual exclusivity, coverage, conflicts; review numbers; content_sha256 over everything that does
             not depend on file bytes), smoke_inputs.json (the 72 runs' metadata rows), train/val/test/ho1 run lists (.txt). A refusal writes
             <out>/FAIL.json (reason, stage, evidence) and exits 7; an existing <out> exits 2 untouched
  python3 clean_split.py --out <new folder> [--dw <project root>]
Exit 0 OK / 7 refused (FAIL.json) / 2 output exists."""
import os, sys, json, hashlib, argparse, builtins, collections

VERSION = 'clean_split_v1'
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))
INPUTS = collections.OrderedDict([('manifest_mt3sub30', 'data/nvsynth/mt3sub30/manifest.jsonl'), ('manifest_nvx30', 'data/nvsynth/nvx30/manifest.jsonl'),
                                  ('test_list', 'data/nvsynth/mt3sub30/lists/heldout_sub_nv.txt'), ('ho1_list', 'data/nvsynth/nvx/lists/md5_heldout_nv.txt')])
SETS = (('mt3sub30', 'manifest_mt3sub30'), ('nvx30', 'manifest_nvx30'))
KEY_FIELDS = ('stem', 'scene', 'run', 'camera')
FIELDS = KEY_FIELDS + ('src_set', 'mp4', 'shard', 'in_mt3')          # the only manifest fields ever taken (no motion / label statistics)
EXPECT = dict(train=2937, test=73, ho1=284, val=83)                  # review only
SEED_TAG = 'clean_split_v1_smoke'
N_SMOKE = dict(train=64, val=8)
LABELS = ('test', 'ho1', 'val', 'train')                             # priority when a run carries several reasons


class Refused(Exception):
    def __init__(self, msg, stage=None, evidence=None): super().__init__(msg); self.stage, self.evidence = stage, evidence


def bucket(stem): return int(hashlib.md5(stem.encode()).hexdigest()[:8], 16) % 10


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def jsha(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class OpenGuard:
    """replaces builtins.open: reads only of the declared inputs, writes only under the output folder; every opened path is logged"""
    def __init__(self, reads, out): self.reads, self.out, self.log, self._orig = {os.path.realpath(p) for p in reads}, os.path.realpath(out), [], None

    def __enter__(self):
        self._orig = builtins.open
        def guarded(file, mode='r', *a, **k):
            p = os.path.realpath(os.fspath(file)); w = any(c in mode for c in 'wax+')
            ok = (p == self.out or p.startswith(self.out + os.sep)) if w else (p in self.reads)
            self.log.append((('write ' if w else 'read ') + p))
            if not ok: raise Refused('undeclared %s refused: %s' % ('write' if w else 'read', p), 'guard', [p])
            return self._orig(file, mode, *a, **k)
        builtins.open = guarded; return self

    def __exit__(self, *e): builtins.open = self._orig


def read_manifest(path, ds):
    rows = []
    for i, line in enumerate(open(path)):
        if not line.strip(): continue
        r = json.loads(line); miss = [f for f in KEY_FIELDS if not isinstance(r.get(f), str) or not r.get(f)]
        if miss: raise Refused('%s manifest line %d lacks %s' % (ds, i + 1, miss), 'manifest', [dict(dataset=ds, line=i + 1, missing=miss)])
        rows.append(dict({f: r[f] for f in FIELDS if f in r}, dataset=ds, line=i + 1))
    return rows


def read_list(path, name):
    st = [l.strip() for l in open(path) if l.strip()]; dup = sorted(s for s, n in collections.Counter(st).items() if n > 1)
    if dup: raise Refused('%s has duplicated lines %s' % (name, dup[:5]), 'list', dup)
    return set(st)


def conflicts(rows):
    """ID conflicts (refused): a stem under two (run, scene) pairs; a run under two scenes; stem != 'nv_' + run; a run not prefixed by its scene"""
    by_stem, by_run, bad = collections.defaultdict(set), collections.defaultdict(set), []
    for r in rows:
        by_stem[r['stem']].add((r['run'], r['scene'])); by_run[r['run']].add(r['scene'])
        if r['stem'] != 'nv_' + r['run']: bad.append(dict(kind='stem_is_not_nv_run', dataset=r['dataset'], stem=r['stem'], run=r['run']))
        if not r['run'].startswith(r['scene'] + '_'): bad.append(dict(kind='run_not_prefixed_by_scene', dataset=r['dataset'], run=r['run'], scene=r['scene']))
    bad += [dict(kind='stem_under_two_runs_or_scenes', stem=s, pairs=sorted(v)) for s, v in sorted(by_stem.items()) if len(v) > 1]
    bad += [dict(kind='run_under_two_scenes', run=k, scenes=sorted(v)) for k, v in sorted(by_run.items()) if len(v) > 1]
    return bad


def allocate(sizes, n):
    """largest-remainder proportional allocation of n over the strata sizes {key: size}; ties by fractional part, then stratum key"""
    tot = sum(sizes.values())
    if n > tot: raise Refused('cannot draw %d from %d runs' % (n, tot), 'smoke', [sizes])
    q = {k: n * v / tot for k, v in sizes.items()}; base = {k: int(x) for k, x in q.items()}; left = n - sum(base.values())
    for k in sorted(q, key=lambda k: (-(q[k] - base[k]), k))[:left]: base[k] += 1
    return base


def draw(runs, strata_of, n, tag=SEED_TAG):
    """stratified, order-independent draw: per stratum the runs sorted by sha256(tag + '|' + run), the allocated count taken"""
    groups = collections.defaultdict(list)
    for r in runs: groups[strata_of[r]].append(r)
    alloc = allocate({k: len(v) for k, v in groups.items()}, n); pick = []
    for k in sorted(groups): pick += sorted(groups[k], key=lambda r: hashlib.sha256((tag + '|' + r).encode()).hexdigest())[:alloc[k]]
    return sorted(pick), {('/'.join(k) if isinstance(k, tuple) else k): v for k, v in sorted(alloc.items())}


def build(rows, test_st, ho1_st, tag=SEED_TAG, n_smoke=N_SMOKE):
    bad = conflicts(rows)
    if bad: raise Refused('ID conflicts: %d' % len(bad), 'conflicts', bad)
    stem_ds = collections.defaultdict(set)
    for r in rows: stem_ds[r['stem']].add(r['dataset'])
    miss = [dict(list='test', stem=s) for s in sorted(test_st) if 'mt3sub30' not in stem_ds.get(s, ())] + [dict(list='ho1', stem=s) for s in sorted(ho1_st) if 'nvx30' not in stem_ds.get(s, ())]
    if miss: raise Refused('list entries missing from their manifest: %d' % len(miss), 'lists', miss)
    nv_b0 = {r['stem'] for r in rows if r['dataset'] == 'nvx30' and bucket(r['stem']) == 0}
    if nv_b0 != ho1_st: raise Refused('ho1 list differs from nvx30 md5 bucket 0 (%d listed, %d in the bucket)' % (len(ho1_st), len(nv_b0)), 'ho1_rule', sorted(nv_b0 ^ ho1_st)[:20])
    run_of = {r['stem']: r['run'] for r in rows}; runs = collections.OrderedDict()
    for r in sorted(rows, key=lambda r: (r['run'], r['dataset'], r['camera'], r['stem'], r['line'])): runs.setdefault(r['run'], []).append(r)
    test_r = {run_of[s] for s in test_st}; ho1_r = {run_of[s] for s in ho1_st}
    val_r = {r['run'] for r in rows if r['dataset'] == 'mt3sub30' and bucket(r['stem']) == 1} - test_r
    reasons, assign, same_source = {}, {}, []
    for run, rr in runs.items():
        why = [x for x, S in (('test', test_r), ('ho1', ho1_r), ('val', val_r)) if run in S]; reasons[run] = why or ['train']
        assign[run] = next(l for l in LABELS if l in reasons[run])
        if assign[run] != 'train':
            listed = {'test': test_st, 'ho1': ho1_st}.get(assign[run])
            same_source += [dict(run=run, dataset=r['dataset'], stem=r['stem'], camera=r['camera'], label=assign[run]) for r in rr
                            if (listed is not None and (r['stem'] not in listed or (assign[run] == 'test' and r['dataset'] != 'mt3sub30') or (assign[run] == 'ho1' and r['dataset'] != 'nvx30')))
                            or (listed is None and not (r['dataset'] == 'mt3sub30' and bucket(r['stem']) == 1))]
    ds_of = {run: '+'.join(sorted({r['dataset'] for r in rr})) for run, rr in runs.items()}; sc_of = {run: rr[0]['scene'] for run, rr in runs.items()}
    split = {l: sorted(r for r, a in assign.items() if a == l) for l in LABELS}
    overlap = {'%s&%s' % (a, b): sorted(S & T) for (a, S), (b, T) in [(('test', test_r), ('ho1', ho1_r)), (('test', test_r), ('val', val_r)), (('ho1', ho1_r), ('val', val_r))] if S & T}
    checks = dict(mutually_exclusive=sum(len(v) for v in split.values()) == len(runs) and len(set().union(*split.values())) == len(runs),
                  coverage_runs=len(runs), coverage_rows=sum(len(v) for v in runs.values()) == len(rows), definition_overlaps=overlap,
                  train_disjoint_from_excluded=not (set(split['train']) & (test_r | ho1_r | val_r)), multi_camera_runs=sum(1 for v in runs.values() if len({(r['dataset'], r['camera']) for r in v}) > 1),
                  cross_set_runs=sum(1 for v in ds_of.values() if '+' in v))
    counts = {l: dict(sorted(collections.Counter('%s/%s' % (ds_of[r], sc_of[r]) for r in split[l]).items())) for l in LABELS}
    review = {l: dict(expected=EXPECT[l], observed=len(split[l]), equal=EXPECT[l] == len(split[l])) for l in LABELS}
    sm_tr, al_tr = draw(split['train'], {r: (ds_of[r], sc_of[r]) for r in split['train']}, n_smoke['train'], tag)
    sm_va, al_va = draw(split['val'], {r: (ds_of[r], sc_of[r]) for r in split['val']}, n_smoke['val'], tag)
    content = dict(version=VERSION, key='run (= <scene>_<hash8>_<index>, stem = nv_ + run)', splits=split, split_sha256={l: jsha(v) for l, v in split.items()},
                   assignment_sha256=jsha(sorted(assign.items())), reasons={r: reasons[r] for r in runs if len(reasons[r]) > 1}, same_source_rows=same_source,
                   counts_by_set_scene=counts, checks=checks, smoke=dict(seed_tag=tag, train=sm_tr, val=sm_va, allocation_train=al_tr, allocation_val=al_va,
                                                                              train_sha256=jsha(sm_tr), val_sha256=jsha(sm_va)))
    content['content_sha256'] = jsha(content)
    inputs = [dict(run=r, label=('train' if r in sm_tr else 'val'), rows=[{k: v for k, v in x.items() if k != 'line'} for x in runs[r]]) for r in sm_tr + sm_va]
    return content, review, inputs, dict(in_mt3_rows=sum(1 for r in rows if r.get('in_mt3') is True), rows_per_set=dict(collections.Counter(r['dataset'] for r in rows)))


def atomic_write(path, text):
    if os.path.lexists(path): raise Refused('exists (never overwritten): %s' % path, 'write', [path])
    tmp = path + '.tmp%d' % os.getpid()
    with open(tmp, 'w') as f: f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def run(dw, out):
    paths = {k: os.path.join(dw, v) for k, v in INPUTS.items()}
    with OpenGuard(paths.values(), out) as g:
        sha = {k: sha256_file(p) for k, p in paths.items()}
        rows = [r for ds, k in SETS for r in read_manifest(paths[k], ds)]
        content, review, inputs, info = build(rows, read_list(paths['test_list'], 'test list'), read_list(paths['ho1_list'], 'ho1 list'))
        res = dict(content, status='OK', inputs={k: dict(path=INPUTS[k], sha256=sha[k]) for k in INPUTS}, review_only=review, metadata_info=info,
                   rules=dict(test='runs of %s' % INPUTS['test_list'], ho1='runs of %s, checked = nvx30 md5 bucket 0' % INPUTS['ho1_list'],
                              val='mt3sub30 runs with md5(stem)[:8] %% 10 == 1, minus test (lpd/train_dyn.splits)', same_source='other rows of an excluded run',
                              train='all other runs', smoke='strata = data set(s) x scene; sha256(seed tag | run) order; largest-remainder allocation'),
                   note='metadata only; in_mt3 has no counterpart key in these manifests, so it cannot define same-source links (reported, not used)')
        os.makedirs(out)
        atomic_write(os.path.join(out, 'split.json'), json.dumps(res, indent=1, sort_keys=True))
        atomic_write(os.path.join(out, 'smoke_inputs.json'), json.dumps(dict(version=VERSION, content_sha256=content['content_sha256'], runs=inputs), indent=1, sort_keys=True))
        for l in LABELS: atomic_write(os.path.join(out, '%s_runs.txt' % l), ''.join(r + '\n' for r in content['splits'][l]))
        opened = list(g.log)
    return res, opened


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--dw', default=DW); a = ap.parse_args(argv)
    if os.path.lexists(a.out): print('CLEAN_SPLIT output exists (never overwritten):', a.out, flush=True); return 2
    try: res, opened = run(a.dw, a.out)
    except Refused as e:
        os.makedirs(a.out, exist_ok=True); p = os.path.join(a.out, 'FAIL.json')
        if not os.path.lexists(p):
            with open(p, 'w') as f: json.dump(dict(version=VERSION, status='REFUSED', reason=str(e), stage=e.stage, evidence=e.evidence), f, indent=1, sort_keys=True)
        print('CLEAN_SPLIT_REFUSED stage=%s %s' % (e.stage, e), flush=True); return 7
    for l in LABELS: print('CLEAN_SPLIT_COUNT %s %d (review %d, equal %s)' % (l, len(res['splits'][l]), res['review_only'][l]['expected'], res['review_only'][l]['equal']), flush=True)
    print('CLEAN_SPLIT_DONE OK runs=%d content_sha256=%s split_sha256=%s' % (res['checks']['coverage_runs'], res['content_sha256'], sha256_file(os.path.join(a.out, 'split.json'))), flush=True)
    return 0


if __name__ == '__main__': sys.exit(main())
