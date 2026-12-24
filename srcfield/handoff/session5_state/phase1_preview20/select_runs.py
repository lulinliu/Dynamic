#!/usr/bin/env python3
"""phase1_preview20/select_runs.py -- session 5 (2026-12-20, Dynamic World Phase 1): the RUN LIST of the preview-detection experiment, from the
accepted 64 + 8 smoke geometry (clean_geometry_v1 job 1541228, locked by its receipt through clean_geometry_loader.lock) and the frozen ph_ref
(1541599). CPU, numpy only. Labels are read HERE ONLY to choose runs and to attach evaluation labels; the generation job never opens them.

Pool and status of every run (written before any generation):
  train (64)   M141 (1542948) TRAINED on these runs: 'seen' -- exploration / probe-fitting only, never called unseen validation
  val (8)      the old 8 dev runs (already watched in film v2 / zsplit): wiring and exploration only, never in the 24
  test (73) / ho1 (284): never read (names are checked against both lists: any hit refuses)
  every other run: no prefix rows / geometry / ph_ref exist for it -> not available here (session 2 prepares new validation separately)
Per matched body (cls by clean_geometry: TTR 68, 0.25 token, v0 0.015): q = frame-16 position (tokens, x = column 0..21, y = row 0..12),
  track(t) = q + D(t) for offsets t = 1..90 (clip frames 17..106; D held after leaving the view), val(t).
  onset(b) = first offset t <= 68 with |D(t)| > 0.25 (None if never)
COLLISION run: >= 1 cls-2 body (still at the prefix, moves > 0.25 token by offset 68) whose q lies inside the frame (margin MARGIN).
  key body = the in-frame cls-2 body with the earliest onset (ties: lower row index); partner = the moving body (cls 1, or cls 2 with an earlier
  onset) nearest to the key's q at the key's onset (recorded; may be None).
NEAR-MISS run: NO cls-2 body at all, and a pair (still j: cls 0, q in frame; mover i: cls 1) with
  dmin = min over valid offsets 1..68 of |track_i(t) - q_j| <= R_NM and approach = |q_i - q_j| - dmin >= A_MIN.
  key body = the j of the pair with the smallest dmin (ties: lower (j, i)); partner = that i.
  COM distances in image tokens are a proxy: body extents are unknown here (static scenery such as a ramp can be a 'still' body).
OTHER: neither.
PAIRS: within one scene only. Collision and near-miss candidates each ordered by sha256(TAG|run); the n-th collision with the n-th near-miss,
  min(n_c, n_nm) pairs per scene. Pairs are taken round-robin over the scenes (scene names sorted; round r takes each scene's r-th pair) until
  N_PAIRS = 12. Fewer than 12 -> all of them, the shortfall registered; nothing is filled from other scenes, the val runs or other runs.
QUICK set: the first N_QUICK pairs of that order (distinct scenes) for the two-seed quick try.
Outputs (new folder): runlist.json (rules, inputs + sha256, the 72 runs with status and stats, the pairs, the quick set, content sha256),
runlist.csv (one row per run of the 24 + the 8 val, key / partner bodies), candidates.csv (all 72 runs).
Modes: selftest (synthetic; last line SELECT_SELFTEST_OK <n> checks) | run --out <new folder under runs/lpd-s5/phase1_preview20/>."""
import os, sys, json, csv, hashlib, argparse, traceback
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))
VERSION = 'phase1_preview20/select_runs_v1'
TAG = 'dw20p12/select'
GX, GY = 21.0, 12.0
MARGIN, R_NM, A_MIN, TTR, ONSET_D = 0.5, 1.5, 1.0, 68, 0.25
N_PAIRS, N_QUICK = 12, 3
PH_REF_SHA = '654a56e33a4e7e9098ecef9fff2d9bcaff97d3f09a00b2dc380b4ece47969043'
LISTS = dict(test=DW + '/data/nvsynth/mt3sub30/lists/heldout_sub_nv.txt', ho1=DW + '/data/nvsynth/nvx/lists/md5_heldout_nv.txt')
FIELDS = ('rows', 'q_t', 'cls', 'D', 'val', 'loss_pos', 'matched')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def jsha(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def key(run): return hashlib.sha256(('%s|%s' % (TAG, run)).encode()).hexdigest()


def inframe(q, m=MARGIN): return bool(m <= q[0] <= GX - m and m <= q[1] <= GY - m)


def onset(D, val):
    """first offset t (1-based) <= TTR with |D(t)| > ONSET_D on a valid frame, else None"""
    n = np.linalg.norm(D[:TTR].astype(np.float64), axis=-1); ok = (n > ONSET_D) & val[:TTR].astype(bool); i = np.nonzero(ok)[0]
    return int(i[0]) + 1 if len(i) else None


def classify(lab):
    """lab: dict(q (B,2), cls (B,), D (B,90,2), val (B,90)) of ONE run's matched bodies -> dict(status, key, partner, stats)"""
    q, cls, D, val = (np.asarray(lab[k]) for k in ('q', 'cls', 'D', 'val')); B = len(cls)
    ons = [onset(D[b], val[b]) for b in range(B)]
    n2 = int((cls == 2).sum()); c2_in = [b for b in range(B) if cls[b] == 2 and inframe(q[b])]
    st = dict(n_bodies=B, n_cls=[int((cls == c).sum()) for c in (0, 1, 2)], n_cls2_inframe=len(c2_in))
    if c2_in:
        kb = min(c2_in, key=lambda b: (ons[b] if ons[b] is not None else 10 ** 6, b)); t = ons[kb]
        movers = [i for i in range(B) if i != kb and (cls[i] == 1 or (cls[i] == 2 and ons[i] is not None and t is not None and ons[i] < t))]
        part, dpart = None, None
        if t is not None and movers:
            d = [(float(np.linalg.norm(q[i] + D[i, t - 1] - q[kb])), i) for i in movers]; dpart, part = min(d)
        return dict(status='collision', key=dict(body=int(kb), cls=2, onset=t, q=[float(x) for x in q[kb]]),
                    partner=None if part is None else dict(body=int(part), cls=int(cls[part]), dist_at_onset=round(dpart, 4)), stats=st)
    if n2 == 0:
        best = None
        for j in range(B):
            if cls[j] != 0 or not inframe(q[j]): continue
            for i in range(B):
                if cls[i] != 1: continue
                v = val[i, :TTR].astype(bool)
                if not v.any(): continue
                d = np.linalg.norm(q[i][None].astype(np.float64) + D[i, :TTR].astype(np.float64) - q[j][None], axis=-1)[v]
                dmin = float(d.min()); app = float(np.linalg.norm(q[i] - q[j])) - dmin
                if dmin <= R_NM and app >= A_MIN and (best is None or (dmin, j, i) < best[:3]): best = (dmin, j, i, app)
        if best is not None:
            dmin, j, i, app = best
            return dict(status='near_miss', key=dict(body=int(j), cls=0, onset=None, q=[float(x) for x in q[j]]),
                        partner=dict(body=int(i), cls=1, dmin=round(dmin, 4), approach=round(app, 4)), stats=st)
    return dict(status='other', key=None, partner=None, stats=st)


def pair_up(items):
    """items: [dict(run, scene, status)] (train runs only) -> (pairs in round-robin order, per-scene counts)"""
    sc = {}
    for it in items:
        if it['status'] in ('collision', 'near_miss'): sc.setdefault(it['scene'], dict(collision=[], near_miss=[]))[it['status']].append(it['run'])
    per = {}
    for s in sorted(sc):
        c = sorted(sc[s]['collision'], key=key); n = sorted(sc[s]['near_miss'], key=key); per[s] = [dict(scene=s, collision=a, near_miss=b) for a, b in zip(c, n)]
    order = []; r = 0
    while any(len(v) > r for v in per.values()):
        for s in sorted(per):
            if len(per[s]) > r: order.append(per[s][r])
        r += 1
    counts = {s: dict(collision=len(sc[s]['collision']), near_miss=len(sc[s]['near_miss']), pairs=len(per.get(s, []))) for s in sorted(sc)}
    return order, counts


def read_list(p): return set(l.strip() for l in open(p) if l.strip())


def excluded_hit(runs, lists):
    """names of runs found in the test / ho1 lists (by run, 'nv_' + run)"""
    return {nm: sorted(r for r in runs if r in L or ('nv_' + r) in L) for nm, L in lists.items()}


# ---------------------------------------------------------------- synthetic self-test
def selftest():
    ok = []

    def case(n, g, info=''):
        ok.append((n, bool(g))); print('CASE %s %s %s' % (n, 'ok' if g else 'FAIL', info), flush=True)

    def lab(qs, cls, tracks):
        B = len(cls); D = np.zeros((B, 90, 2), np.float32); val = np.ones((B, 90), bool)
        for b, tr in tracks.items(): D[b] = tr
        return dict(q=np.asarray(qs, np.float32), cls=np.asarray(cls), D=D, val=val)
    t = np.linspace(0, 1, 90)[:, None]
    mv = np.concatenate([t * 8, t * 0], 1)                                                       # moves +8 tokens in x
    hit = np.zeros((90, 2)); hit[30:, 0] = 1.0                                                 # struck at offset 31
    L1 = lab([[3, 6], [8, 6], [15, 2]], [1, 2, 0], {0: mv, 1: hit}); r1 = classify(L1)
    case('collision_key_onset_partner', r1['status'] == 'collision' and r1['key']['body'] == 1 and r1['key']['onset'] == 31 and r1['partner']['body'] == 0, str(r1))
    L2 = lab([[3, 6], [8, 7.2], [15, 2]], [1, 0, 0], {0: mv}); r2 = classify(L2)
    case('near_miss_detected', r2['status'] == 'near_miss' and r2['key']['body'] == 1 and r2['partner']['body'] == 0 and abs(r2['partner']['dmin'] - 1.2) < 1e-3, str(r2))
    L3 = lab([[3, 6], [8, 9.5], [15, 2]], [1, 0, 0], {0: mv}); r3 = classify(L3)
    case('far_pass_is_other', r3['status'] == 'other', str(r3))
    L4 = lab([[3, 6], [3.5, 6.5]], [1, 0], {0: np.concatenate([t * 0.3, t * 0], 1)}); r4 = classify(L4)
    case('no_approach_is_other', r4['status'] == 'other', str(r4))
    L5 = lab([[3, 6], [0.2, 6]], [1, 2], {0: mv, 1: hit}); r5 = classify(L5)
    case('cls2_out_of_frame_not_key_and_not_near_miss', r5['status'] == 'other', str(r5))
    L6 = lab([[3, 6], [8, 7.2]], [1, 0], {0: mv}); L6['val'][0, 10:] = False; r6 = classify(L6)
    case('invalid_frames_ignored', r6['status'] == 'other', str(r6))
    items = [dict(run='a%d' % i, scene='s1', status='collision') for i in range(3)] + [dict(run='b%d' % i, scene='s1', status='near_miss') for i in range(2)] + \
            [dict(run='c0', scene='s2', status='collision'), dict(run='d0', scene='s3', status='near_miss')]
    o1, c1 = pair_up(items); o2, _ = pair_up(items[::-1])
    case('pairs_within_scene_order_invariant', o1 == o2 and len(o1) == 2 and all(p['scene'] == 's1' for p in o1) and c1['s2']['pairs'] == 0 and c1['s3']['pairs'] == 0, str(o1))
    it2 = [dict(run='x%s%d' % (s, i), scene=s, status=st) for s in ('s1', 's2') for i in range(2) for st in ('collision', 'near_miss')]
    for x in it2: x['run'] = x['run'] + x['status'][0]
    o3, _ = pair_up(it2)
    case('round_robin_over_scenes', [p['scene'] for p in o3] == ['s1', 's2', 's1', 's2'], str([p['scene'] for p in o3]))
    hits = excluded_hit(['r1', 'r2'], dict(test={'nv_r2'}, ho1=set()))
    case('excluded_list_hit_found', hits == dict(test=['r2'], ho1=[]), str(hits))
    bad = [n for n, g in ok if not g]
    print('SELECT_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- run
def run(out):
    sys.path.insert(0, DW + '/srcfield/handoff/session2_A/clean_geometry_v1'); sys.path.insert(0, DW + '/srcfield/handoff/session2_A/clean_ph_ref_smoke_v1')
    import clean_geometry_loader as GL, clean_ph_ref as PH
    idl, S, npz = GL.lock(); runs = [x['run'] for x in idl]; lab_of = {x['run']: x['label'] for x in idl}
    scene_of = {x['run']: x['scene'] for x in S['per_run']}; ds_of = {x['run']: x['dataset'] for x in S['per_run']}
    lists = {k: read_list(p) for k, p in LISTS.items()}; hits = excluded_hit(runs, lists)
    if any(hits.values()): raise RuntimeError('smoke runs found in excluded lists: %s' % hits)
    ph = PH.open_ph_ref(PH_REF_SHA)
    z = np.load(npz, allow_pickle=False); rec = []; per_run = {}
    for r in runs:
        g = {f: np.asarray(z['%s|%s' % (r, f)]) for f in FIELDS}; pos = g['loss_pos'].astype(np.int64)
        if not g['matched'].all() or not np.array_equal(pos, np.arange(len(g['rows']))): raise RuntimeError('%s: unmatched rows present (not expected on these 72 runs)' % r)
        c = classify(dict(q=g['q_t'], cls=g['cls'], D=g['D'], val=g['val']))
        pa = ph._a[r]
        if not np.array_equal(pa['rows'], g['rows'].astype(np.int64)): raise RuntimeError('%s: ph_ref rows differ from the label rows' % r)
        for role in ('key', 'partner'):
            if c[role] is not None:
                b = c[role]['body']; p_ = pa['ph'][b]; inf = (p_[1:, 0] > 0) & (p_[1:, 0] < GX) & (p_[1:, 1] > 0) & (p_[1:, 1] < GY)
                c[role].update(body_id=int(g['rows'][b]), written_k=int(inf.sum()), ph_ref_disp_k27=[round(float(x), 4) for x in (p_[-1] - p_[0])])
        it = dict(run=r, label=lab_of[r], scene=scene_of[r], dataset=ds_of[r], seen_by_M141=lab_of[r] == 'train', **c); rec.append(it); per_run[r] = it
    z.close()
    pairs, counts = pair_up([x for x in rec if x['label'] == 'train']); sel = pairs[:N_PAIRS]
    for i, p in enumerate(sel): p['pair'] = 'P%02d' % (i + 1); p['quick'] = i < N_QUICK
    chosen = [r for p in sel for r in (p['collision'], p['near_miss'])]
    inputs = dict(geometry_npz=dict(path=os.path.relpath(npz, DW), sha256=sha256_file(npz)), geometry_summary=dict(path=os.path.relpath(os.path.join(os.path.dirname(npz), 'summary.json'), DW), sha256=sha256_file(os.path.join(os.path.dirname(npz), 'summary.json'))),
                  geometry_receipt_sha256=GL.RECEIPT_SHA, identity_sha256=GL.IDENTITY_SHA, ph_ref_sha256=PH_REF_SHA, test_list_sha256=sha256_file(LISTS['test']), ho1_list_sha256=sha256_file(LISTS['ho1']))
    rules = dict(margin=MARGIN, r_nm=R_NM, a_min=A_MIN, ttr=TTR, onset_d=ONSET_D, n_pairs=N_PAIRS, n_quick=N_QUICK, tag=TAG,
                 seeds="TS.u32('dw20p12', 'sample', run, str(i)), i = 0, 1, 2 (train_short.u32: sha256 of json.dumps([...], separators=(',', ':')), first 4 bytes big-endian)",
                 permutation="TS.u32(film.FILM_TAG = 'clean_film/v1', 'perm', run) (film v2 / session 1 Phase 2 convention; fixed across seeds)",
                 state_noise='train_short.mirror_noise(identity) (fixed per run, independent of the sample seed)', prefix='accepted prefix rows (1541731), fixed')
    body = dict(version=VERSION, rules=rules, inputs=inputs, excluded_list_hits=hits, scene_counts_train=counts, n_pairs_available=len(pairs), pairs=sel,
                shortfall=max(0, N_PAIRS - len(sel)), chosen_runs=chosen, quick_runs=[r for p in sel if p['quick'] for r in (p['collision'], p['near_miss'])],
                old_dev_wiring=[r for r in runs if lab_of[r] == 'val'], runs=rec,
                status_note='train runs are seen by M141 (trained on them): exploration / probe fitting only, never unseen validation; val = old 8 dev, wiring only')
    body['content_sha256'] = jsha(body)
    os.makedirs(out)
    with open(os.path.join(out, 'runlist.json'), 'w') as f: json.dump(body, f, indent=1, sort_keys=True)
    cols = ['run', 'role', 'pair', 'quick', 'scene', 'dataset', 'label', 'seen_by_M141', 'status', 'key_body', 'key_body_id', 'key_cls', 'key_onset', 'key_qx', 'key_qy', 'key_written_k',
            'partner_body', 'partner_body_id', 'partner_cls', 'partner_dist', 'n_bodies', 'n_cls0', 'n_cls1', 'n_cls2']
    def row(it, role, pair, quick):
        k, p, s = it['key'] or {}, it['partner'] or {}, it['stats']
        return [it['run'], role, pair, quick, it['scene'], it['dataset'], it['label'], it['seen_by_M141'], it['status'], k.get('body', ''), k.get('body_id', ''), k.get('cls', ''), k.get('onset', ''),
                k.get('q', ['', ''])[0], k.get('q', ['', ''])[1], k.get('written_k', ''), p.get('body', ''), p.get('body_id', ''), p.get('cls', ''), p.get('dist_at_onset', p.get('dmin', '')),
                s['n_bodies']] + s['n_cls']
    with open(os.path.join(out, 'runlist.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols)
        for p in sel:
            w.writerow(row(per_run[p['collision']], 'collision', p['pair'], p['quick'])); w.writerow(row(per_run[p['near_miss']], 'near_miss', p['pair'], p['quick']))
        for r in body['old_dev_wiring']: w.writerow(row(per_run[r], 'old_dev_wiring', '', False))
    with open(os.path.join(out, 'candidates.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols)
        for it in rec: w.writerow(row(it, 'candidate', '', False))
    print('SELECT_DONE OK pairs %d/%d (available %d) shortfall %d quick %s | scenes %s | content %s' % (len(sel), N_PAIRS, len(pairs), body['shortfall'], body['quick_runs'], json.dumps(counts), body['content_sha256'][:16]), flush=True)
    for p in sel: print('PAIR %s %s collision %s near_miss %s quick %s' % (p['pair'], p['scene'], p['collision'], p['near_miss'], p['quick']), flush=True)
    return body


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'run')); ap.add_argument('--out'); a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(DW) + '/runs/lpd-s5/phase1_preview20/') or os.path.lexists(a.out): print('SELECT_REFUSED out must be a new folder under runs/lpd-s5/phase1_preview20/'); return 7
        run(a.out); return 0
    except Exception as e:
        traceback.print_exc(); print('SELECT_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())
