#!/usr/bin/env python3
"""clean_geometry.py -- session 2, clean_geometry_v1 (CONTRACT_clean_geometry_v1.md): the CPU geometry and supervision interface of the clean
training (session 5's PLAN_clean_training_evolving_h + _ADD1, step 2). No image, no training, no H3, no old table. Two SEPARATE interfaces:

(1) INFERENCE, prefix only -- prefix_clip(com16, rec17, declared17, cam):
    session 5's verified prefix_state_core_v2.prefix_inputs (fixture36 1533041) on the 17 prefix source frames only: prefix grouping
    (gt_tracks.bodies_of, 1 mm), J0 (static camera JSON), B0 carrier (centre token), q / hist / v0 / qm (train_dyn.load_gt's formulas on frames
    0..16); rows = every valid body in prefix-body order (= pst_core.select_bodies with cap 0); kin_raw = pst_data.kin_raw's formula
    [hist / 2, q / (21, 12)]. kin_stats(list of TRAINING kin_raw) = pst_data.kin_stats (mean, unbiased std; float32). Only an (n, 17, 3) COM is
    accepted (prefix_inputs checks the shape); extract_prefix(com150, src17) is the only place that slices a full track.
(2) SUPERVISION, loss and scoring only -- supervise(com150, src107, prefix):
    truth bodies = gt_tracks.bodies_of on all 150 source frames; a prefix row is paired with a truth body only when their member sets of physics
    rows are equal (prefix_state_core_v2.match_truth); the truth track is projected with the SAME J0; train_dyn.load_gt's rules give d / val over
    the 90 future frames and cls (TTR 68, 0.25 token, v0 0.015; computed with torch as load_gt does); depth = gt_tracks.main_depth's definition
    (-z of the representative row's COM in the camera frame, metres) at clip frames 16..106, zeroed where load_gt zeroes it (frame 16 by qm, the
    future by val); D = train_dyn.held_d; still = prefix v0 <= 0.015 (pst_data.targets). TARGETS EXIST ONLY FOR MATCHED ROWS:
    loss_targets(sup) returns pst_data.targets' keys (D, val, dep, still, q) for the matched rows, and loss_index(sup) their positions among the
    prefix rows. pst_core.clip_loss averages its Huber term Lt over EVERY row it is given (all 90 frames), so an unmatched row must never reach it:
    marking it val = False or giving it zero targets would train it as a 'static' body. assert_loss_rows() refuses any other row count.
    Unmatched rows stay as prefix context. Counted apart: grouping change (prefix row whose member set is no truth body), truth bodies without a
    prefix partner, matched rows without a valid scored frame <= 68 / leaving before 68; pixel occlusion is NOT determinable here (no masks).
(0) SPLIT BINDING -- bind_smoke(split_json, smoke_json, pins): clean_split_v1's ACCEPTED split.json and smoke_inputs.json, each by its file
    sha256 (bound by session 1) AND by clean_split's own content_sha256 (recomputed from the content keys); recorded input hashes of the manifests
    and the ho1 list against SNAPSHOT_v2_ho1; ONLY 64 train + 8 dev-val runs; every run in its split list and never in test / ho1 / the other
    part; exactly one row per run; every row equal to its manifest row (stem, scene, run, camera and the other recorded fields; stem = 'nv_' + run;
    run prefixed by its scene); frame order: manifest src_frames == the set's time.json mapping (107 frames). Anything else is refused with
    evidence; nothing is replaced (no refill).
READ GUARD: ReadGuard() refuses, on open / np.load, the forbidden paths of prefix_video_stage1_r3 (old gt tables, masks, labels, held-out data).
A failure raises Refused(msg, stage, evidence); the caller stops and records it (fail_record). CPU; numpy, torch for v0 / cls / statistics."""
import os, sys, re, json, hashlib, builtins, collections
import numpy as np
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; A2 = DW + '/srcfield/handoff/session2_A'
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, S5)
import gt_tracks as GT                 # bodies_of, project_tok (frozen); no thread or file side effect at import
import prefix_state_core_v2 as PS2     # prefix_inputs, match_truth, Refused (session 5, verified)
NT = GT.NT
VERSION = 'clean_geometry_v1'
REF, NF, NFUT, TTR, V_SLOW, NSRC = 16, 107, 90, 68, 0.015, 150
GW, GH = GT.GW, GT.GH
EVF = list(range(4, 89, 4))
ALLOW = dict(train=64, val=8)                                                    # the only smoke size allowed for now
SETS = {'mt3sub30': (DW + '/data/nvsynth/mt3sub30', DW + '/data/nvsynth/meta'), 'nvx30': (DW + '/data/nvsynth/nvx30', DW + '/data/nvsynth/nvx/meta')}
FORBIDDEN = (r'/lpd/gt[^/]*\.npz$', r'mask16|maskseq|own16|simgt|labels_', r'lat_full', r'heldout', r'/samples/', r'extract_v3_val', r'extract_v3_train/B_', r'denominators\.json$')   # = prefix_video_stage1_r3.FORBIDDEN (checked in the self-test)
CONTENT_KEYS = ('version', 'key', 'splits', 'split_sha256', 'assignment_sha256', 'reasons', 'same_source_rows', 'counts_by_set_scene', 'checks', 'smoke')   # clean_split.build's content
INPUT_KEYS = dict(manifest_mt3sub30='data/nvsynth/mt3sub30/manifest.jsonl', manifest_nvx30='data/nvsynth/nvx30/manifest.jsonl', ho1_list='data/nvsynth/nvx/lists/md5_heldout_nv.txt',
                  test_list='data/nvsynth/mt3sub30/lists/heldout_sub_nv.txt')
ROW_FIELDS = ('stem', 'scene', 'run', 'camera', 'src_set', 'mp4', 'shard', 'in_mt3')   # clean_split.FIELDS


class Refused(Exception):
    def __init__(self, msg, stage=None, evidence=None): super().__init__(msg); self.stage, self.evidence = stage, evidence


def fail_record(e):
    return dict(version=VERSION, status='REFUSED', reason=str(e), stage=getattr(e, 'stage', None), evidence=getattr(e, 'evidence', None))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def jsha(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()   # = clean_split.jsha


def read_pins(path, rels):
    """'<64 hex>  <rel>' lines of a frozen list -> {rel: sha256}; exactly one well-formed line per rel"""
    lines = [l.split() for l in open(path).read().splitlines() if l.strip() and not l.lstrip().startswith('#')]; out = {}
    for rel in rels:
        hit = [t[0] for t in lines if len(t) == 2 and t[1] == rel]
        if len(hit) != 1 or not re.fullmatch(r'[0-9a-f]{64}', hit[0]): raise Refused('%s: %d pin lines in %s' % (rel, len(hit), path), 'pins', [rel])
        out[rel] = hit[0]
    return out


class ReadGuard:
    """while active, open / np.load of a forbidden path raises Refused; every path is logged"""
    def __init__(self, patterns=FORBIDDEN): self.pat, self.log, self.saved = [re.compile(p) for p in patterns], [], None
    def check(self, p):
        if isinstance(p, bytes): p = p.decode(errors='replace')
        if not isinstance(p, (str, os.PathLike)): return
        s = os.path.abspath(os.fspath(p)); self.log.append(s); bad = [x.pattern for x in self.pat if x.search(s)]
        if bad: raise Refused('forbidden read on the clean path: %s (matches %s)' % (s, bad), 'read_guard', [s])
    def __enter__(self):
        self.saved = (builtins.open, np.load); o, nl = self.saved; chk = self.check
        def op(p, *a, **k): chk(p); return o(p, *a, **k)
        def npl(p, *a, **k): chk(p); return nl(p, *a, **k)
        builtins.open, np.load = op, npl; return self
    def __exit__(self, *e): builtins.open, np.load = self.saved; return False


# ============================================================================================================== (0) split binding
def bind_smoke(split_json, smoke_json, pins, sets=None, dw=DW, allow=None):
    """-> list of items (run, label, dataset, stem, scene, camera, src107, declared17, root, meta), 64 train then 8 val, in smoke order.
    pins: dict(split=<sha256 of split.json>, smoke=<sha256 of smoke_inputs.json>, inputs={input key: sha256}) (bound by session 1)."""
    sets = sets or SETS; allow = allow or ALLOW; ev = []
    with ReadGuard():
        for nm, p in (('split', split_json), ('smoke', smoke_json)):
            got = sha256_file(p)
            if got != pins.get(nm): raise Refused('%s file sha256 %s differs from the bound %s' % (nm, got, pins.get(nm)), 'file_hash', [p])
        S, M = json.load(open(split_json)), json.load(open(smoke_json))
        if S.get('status') != 'OK' or S.get('version') != 'clean_split_v1' or M.get('version') != 'clean_split_v1': raise Refused('split.json / smoke_inputs.json status or version', 'version', [S.get('status'), S.get('version'), M.get('version')])
        if any(k not in S for k in CONTENT_KEYS): raise Refused('split.json lacks content keys', 'content', [k for k in CONTENT_KEYS if k not in S])
        c = jsha({k: S[k] for k in CONTENT_KEYS})
        if not (c == S.get('content_sha256') == M.get('content_sha256')): raise Refused('content_sha256: recomputed %s, split %s, smoke %s' % (c, S.get('content_sha256'), M.get('content_sha256')), 'content', None)
        sp, sm = S['splits'], S['smoke']
        bad = [l for l in sp if jsha(sp[l]) != S['split_sha256'].get(l)] + [l for l in ('train', 'val') if jsha(sm[l]) != sm.get(l + '_sha256')]
        if bad: raise Refused('list hashes inside split.json differ: %s' % bad, 'content', bad)
        assign = {r: l for l, rr in sp.items() for r in rr}; ra = jsha(sorted(assign.items()))                 # = clean_split's assignment_sha256
        if sum(len(v) for v in sp.values()) != len(assign): raise Refused('a run is in more than one split list', 'assignment', None)
        if ra != S.get('assignment_sha256') or ('assignment' in pins and pins['assignment'] != ra): raise Refused('assignment_sha256: recomputed %s, recorded %s, pinned %s' % (ra, S.get('assignment_sha256'), pins.get('assignment')), 'assignment', None)
        for k, rel in INPUT_KEYS.items():
            rec = (S.get('inputs') or {}).get(k) or {}
            if rec.get('path') != rel: raise Refused('split.json input %s path %r, expected %r' % (k, rec.get('path'), rel), 'inputs', [k])
            if k in pins.get('inputs', {}) and rec.get('sha256') != pins['inputs'][k]: raise Refused('split.json input %s sha256 differs from the pin' % k, 'inputs', [k])
        if len(sm['train']) != allow['train'] or len(sm['val']) != allow['val']: raise Refused('smoke size %d + %d, only %d + %d allowed' % (len(sm['train']), len(sm['val']), allow['train'], allow['val']), 'smoke_size', None)
        runs = M.get('runs', []); want = [(r, 'train') for r in sm['train']] + [(r, 'val') for r in sm['val']]
        if [(x.get('run'), x.get('label')) for x in runs] != want: raise Refused('smoke_inputs runs / labels / order differ from split.json smoke lists', 'smoke_lists', None)
        test, ho1 = set(sp.get('test', [])), set(sp.get('ho1', [])); other = dict(train=set(sp.get('val', [])), val=set(sp.get('train', [])))
        ss = {x.get('run') for x in S.get('same_source_rows', [])}
        for run, lab in want:
            if run not in set(sp.get(lab, [])) or run in test or run in ho1 or run in other[lab] or run in ss: ev.append(dict(run=run, label=lab, why='not in its split list, or in test / ho1 / the other part / a same-source row'))
        if ev: raise Refused('%d smoke runs outside their split' % len(ev), 'split_membership', ev)
        man, decl = {}, {}
        for ds, (root, _) in sets.items():
            got = sha256_file(root + '/manifest.jsonl'); key = 'manifest_' + ds
            if got != ((S.get('inputs') or {}).get(key) or {}).get('sha256'): raise Refused('%s manifest on disk differs from the one the split was made from' % ds, 'manifest_hash', [ds])
            man[ds] = collections.defaultdict(list)
            for l in open(root + '/manifest.jsonl'):
                if l.strip(): r = json.loads(l); man[ds][r.get('stem')].append(r)
            tj = json.load(open(root + '/time.json')); decl[ds] = tj
        items = []
        for x, (run, lab) in zip(runs, want):
            rows = x.get('rows') or []
            if len(rows) != 1: ev.append(dict(run=run, why='%d rows (exactly one allowed for now)' % len(rows))); continue
            r = rows[0]; ds = r.get('dataset'); mrow = man.get(ds, {}).get(r.get('stem'), [])
            if ds not in sets or len(mrow) != 1: ev.append(dict(run=run, why='dataset %r or manifest rows %d' % (ds, len(mrow)))); continue
            m = mrow[0]; diff = [f for f in ROW_FIELDS if r.get(f) != m.get(f)]
            if diff or r.get('run') != run or r.get('stem') != 'nv_' + run or not run.startswith(str(r.get('scene')) + '_'): ev.append(dict(run=run, why='row differs from the manifest or the run key', fields=diff)); continue
            tj = decl[ds]; src = m.get('src_frames')
            if not (isinstance(src, list) and len(src) >= NF and all(isinstance(t, int) and not isinstance(t, bool) for t in src[:NF])): ev.append(dict(run=run, why='manifest src_frames missing or not >= 107 integers')); continue
            if [int(t) for t in src[:NF]] != [int(t) for t in tj['src']][:NF] or m.get('time_mode') != tj.get('mode') or int(m.get('n_src', -1)) != int(tj.get('n_src', -2)):
                ev.append(dict(run=run, why='frame order: manifest src_frames / time_mode / n_src differ from the set time.json')); continue
            items.append(dict(run=run, label=lab, dataset=ds, stem=r['stem'], scene=r['scene'], camera=r['camera'], src107=[int(t) for t in src[:NF]],
                              declared17=[int(t) for t in tj['src'][:17]], root=sets[ds][0], meta=sets[ds][1]))
        if ev: raise Refused('%d smoke runs fail the manifest / frame checks (nothing is replaced)' % len(ev), 'rows', ev)
    return items


# ============================================================================================================== (1) inference: prefix only
def extract_prefix(com150, src17):
    """the ONLY slice of a full track on the inference side: a float64 copy of the 17 prefix source frames"""
    com150 = np.asarray(com150)
    if com150.ndim != 3 or com150.shape[1] != NSRC or com150.shape[2] != 3: raise Refused('physics COM must be (rows, 150, 3), got %s' % (com150.shape,), 'shape', None)
    return np.array(com150[:, list(src17)], np.float64)


def prefix_clip(com16, rec17, declared17, cam):
    """inference inputs of one clip from the 17 prefix frames only (prefix_state_core_v2.prefix_inputs) + rows (all valid) + kin_raw"""
    pi = PS2.prefix_inputs(np.asarray(rec17, np.int64), list(declared17), np.arange(len(com16)), com16, cam)
    rows = np.nonzero(pi['qm'])[0]                                               # = pst_core.select_bodies(qm, v0, cap=0)
    kin = np.concatenate([pi['hist'][rows].reshape(len(rows), 8) / 2.0, pi['q'][rows] / np.array([GW, GH], np.float32)], 1).astype(np.float32)   # pst_data.kin_raw
    return dict(producer=VERSION, r2b=pi['r2b'], reps=pi['reps'], J0=pi['J0'], P16=pi['P16'], ok16=pi['ok16'], q=pi['q'], hist=pi['hist'], v0=pi['v0'], qm=pi['qm'],
                carrier_b0=pi['carrier_b0'], rows=rows, kin_raw=kin, n_rows_physics=int(len(com16)))


def kin_stats(kins):
    """pst_data.kin_stats over the TRAINING clips' kin_raw (every valid body): mean, unbiased std (float32 torch tensors)"""
    import torch
    X = torch.cat([torch.from_numpy(np.asarray(k, np.float32)) for k in kins], 0).float(); return X.mean(0), X.std(0)


# ============================================================================================================== (2) supervision: loss / scoring only
def load_gt_rules(P, ok):
    """train_dyn.load_gt for one clip (float32 as the stored table; dmax, v0 and cls in torch, as load_gt): qm, val, d (0 off val), hist, v0, cls"""
    import torch
    P = np.asarray(P, np.float32); ok = np.asarray(ok, bool); nb = len(P); p0 = P[:, REF]
    qm = ok[:, REF] & (p0[:, 0] >= 0) & (p0[:, 0] <= GW) & (p0[:, 1] >= 0) & (p0[:, 1] <= GH) & ok[:, :REF + 1].all(1)
    d = np.zeros((nb, NFUT, 2), np.float32); d[:] = P[:, REF + 1:] - p0[:, None]; fut = P[:, REF + 1:]
    near = (fut[..., 0] > -2) & (fut[..., 0] < GW + 2) & (fut[..., 1] > -2) & (fut[..., 1] < GH + 2)
    val = np.logical_and.accumulate(ok[:, REF + 1:] & near, 1) & qm[:, None]
    hist = np.zeros((nb, 4, 2), np.float32); hist[:] = np.stack([P[:, REF - 4 * j] - p0 for j in (1, 2, 3, 4)], 1); d[~val] = 0; hist[~qm] = 0
    dt, vt, ht = torch.from_numpy(d), torch.from_numpy(val), torch.from_numpy(hist)
    dmax = (dt[:, :TTR].norm(dim=-1) * vt[:, :TTR]).amax(-1) if nb else torch.zeros(0); v0 = ht[:, 0].norm(dim=-1) / 4
    cls = torch.where(dmax > 0.25, torch.where(v0 > 0.015, 1, 2), 0).numpy().astype(np.int64)
    return dict(qm=qm, val=val, d=d, hist=hist, v0=v0.numpy(), cls=cls)


def held(d, val):
    """train_dyn.held_d for one clip"""
    nv = val.sum(-1); last = d[np.arange(len(d)), np.maximum(nv - 1, 0)] * (nv > 0)[:, None]
    return np.where(val[..., None], d, last[:, None]).astype(np.float32)


def supervise(com150, src107, prefix):
    """targets of the matched prefix rows only (loss / scoring); counts of what has no target"""
    com = np.asarray(com150, np.float64)
    if com.shape != (prefix['n_rows_physics'], NSRC, 3): raise Refused('supervision COM %s does not cover the prefix rows (%d)' % (com.shape, prefix['n_rows_physics']), 'shape', None)
    if not np.isfinite(com[:, list(src107)]).all(): raise Refused('non-finite COM in the clip frames: no reliable target', 'non_finite', None)
    r2b_t, reps_t = GT.bodies_of(com); c = com[reps_t][:, list(src107)]; P, ok = GT.project_tok(c, prefix['J0']); T = load_gt_rules(P, ok)
    depth = (-c[..., 2]).astype(np.float32); dep91 = depth[:, REF:] * np.concatenate([T['qm'][:, None], T['val']], 1)      # gt_tracks.main_depth, masked as load_gt
    mt = PS2.match_truth(r2b_t, prefix['r2b']); inv = {int(p): int(t) for t, p in mt['pairs'].items()}; rows = prefix['rows']
    matched = np.array([int(b) in inv for b in rows], bool); tix = np.array([inv.get(int(b), -1) for b in rows], np.int64); pos = np.nonzero(matched)[0]
    bad = [int(b) for b, t in zip(rows[pos], tix[pos]) if not (np.array_equal(P[t, :REF + 1], prefix['P16'][b]) and bool(T['qm'][t]))]
    if bad: raise Refused('prefix and truth tracks of matched bodies differ: %s' % bad[:5], 'inconsistent', bad)
    t = tix[pos]; vv = T['val'][t]
    tg = dict(D=held(T['d'][t], vv), val=vv, dep=dep91[t].astype(np.float32), still=(prefix['v0'][rows[pos]] <= V_SLOW), q=prefix['q'][rows[pos]].astype(np.float32))
    sc = dict(cls=T['cls'][t], d=T['d'][t], val=vv)
    cnt = dict(rows_valid=int(len(rows)), rows_matched=int(len(pos)), rows_unmatched_grouping_change=int(len(rows) - len(pos)), prefix_groups_unmatched=len(mt['prefix_unmatched']),
               truth_bodies=int(len(reps_t)), truth_bodies_without_prefix_partner=len(mt['truth_unmatched']),
               matched_rows_no_valid_scored_frame_le68=int((~vv[:, [f - 1 for f in EVF if f <= TTR]].any(1)).sum()) if len(pos) else 0,
               matched_rows_leaving_before_68=int((vv[:, 0] & ~vv[:, TTR - 1]).sum()) if len(pos) else 0,
               pixel_occlusion='not determinable in this interface (no masks, no images)')
    return dict(producer=VERSION, rows=rows, matched=matched, loss_pos=pos, targets=tg, score=sc, counts=cnt)


def loss_index(sup):
    """positions (among the prefix rows) of the rows that have targets: select the model outputs with these before pst_core.clip_loss"""
    import torch
    return torch.from_numpy(np.asarray(sup['loss_pos'], np.int64))


def loss_targets(sup, dev='cpu'):
    """pst_data.targets' keys and dtypes for the matched rows only: D float32 (B, 90, 2), val bool (B, 90), dep float32 (B, 91), still bool (B,), q float32 (B, 2)"""
    import torch
    t = sup['targets']; return dict(D=torch.from_numpy(t['D']).to(dev), val=torch.from_numpy(t['val']).to(dev), dep=torch.from_numpy(t['dep']).to(dev),
                                    still=torch.from_numpy(np.asarray(t['still'], bool)).to(dev), q=torch.from_numpy(t['q']).to(dev))


def assert_loss_rows(n, sup):
    """refuses a loss call that is given any rows other than the matched ones (e.g. all prefix rows)"""
    if int(n) != len(sup['loss_pos']): raise Refused('the loss was given %d rows; only the %d matched rows have targets' % (int(n), len(sup['loss_pos'])), 'loss_rows', None)


# ============================================================================================================== one clip of a bound item
def load_clip(item, cache=None):
    """physics COM and static camera of ONE smoke item under the read guard -> (prefix, supervision). Any read or contract error is raised as
    Refused with the run and the reason: the caller stops (no skip, no refill)."""
    cache = {} if cache is None else cache
    try:
        with ReadGuard():
            pk = (item['meta'], item['scene'])
            if pk not in cache: cache[pk] = (np.load('%s/physics_%s.npz' % (item['meta'], item['scene'])), json.load(open('%s/cameras_%s.json' % (item['meta'], item['scene']))))
            phys, cams = cache[pk]; com = np.asarray(phys['%s|%s|com' % (item['run'], item['camera'])]); cam = cams[item['run']][item['camera']]
        pre = prefix_clip(extract_prefix(com, item['src107'][:17]), item['src107'][:17], item['declared17'], cam)
        return pre, supervise(com, item['src107'], pre)
    except Refused: raise
    except (PS2.Refused, KeyError, ValueError, IndexError, TypeError, OSError) as e:
        raise Refused('%s %s: %s: %s' % (item.get('label'), item.get('run'), type(e).__name__, e), 'read', [dict(run=item.get('run'), stem=item.get('stem'), reason='%s: %s' % (type(e).__name__, e))])
