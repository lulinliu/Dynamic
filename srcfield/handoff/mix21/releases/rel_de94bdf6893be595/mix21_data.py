#!/usr/bin/env python3
"""mix21/mix21_data.py -- session 1 (2026-12-20): the common data API of every mix21 arm (DDP_INTERFACE v1 section 2, TRAIN_CONTRACT v1
sections 2-3). Whitelist (a snapshot json from make_snapshot.py, or the formal WHITELIST_<n>.jsonl), GlobalSchedule (per-(step, rank) draws,
independent of the arm and of the id), load_sample (lazy; npy shards memory-mapped, npz shards read per file and cached).
Condition / loss separation: load_sample returns future_rows ONLY inside x['loss'] (a LossSide object); cond_view(x) is what condition
builders (state, extra rows, plan from prefix) may see: prefix rows, text, layout inputs, DIS state, time base, identity -- no future data."""
import os, sys, json, hashlib, collections
import numpy as np, torch
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))
TAG = 'mix21/train_v1'; P_TXT_DROP = 0.10
EMPTY = DW + '/probe_prep/bundle/h3train/empty_space_t2va.pt'
COND_KEYS = ('id', 'domain', 'source_id', 'group_id', 'prefix_rows', 'prm', 'tags', 'state', 'clip_fps', 'stride', 'source_fps', 'draw', 'txt_drop')


def u32(*a): return int.from_bytes(hashlib.sha256(json.dumps(list(a), separators=(',', ':')).encode()).digest()[:4], 'big')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


PAIR_FIELDS = ('event_id', 'pair_role', 'pair_mate', 'parent_key', 'raw_source_sha256', 'start_frame', 'end_frame', 'start_pts', 'end_pts')


def pair_problem(a, b):
    """None if rows a, b are a legal WISA pair (PAIR_CONTRACT_v1 section 2 / 4), else why. Both segments keep the real source_id / group_id."""
    if a.get('domain') != 'wisa' or b.get('domain') != 'wisa': return 'pair outside WISA'
    if {a.get('pair_role'), b.get('pair_role')} != {'first', 'second'}: return 'roles %r / %r' % (a.get('pair_role'), b.get('pair_role'))
    f, s = (a, b) if a['pair_role'] == 'first' else (b, a)
    if f.get('pair_mate') != s['id'] or s.get('pair_mate') != f['id']: return 'pair_mate not mutual'
    for k in ('source_id', 'group_id', 'event_id', 'raw_source_sha256'):
        if not isinstance(f.get(k), str) or not f[k] or f.get(k) != s.get(k): return '%s differs / missing' % k
    for k in ('start_frame', 'end_frame'):
        if type(f.get(k)) is not int or type(s.get(k)) is not int: return '%s not an integer' % k      # bool is not a number
    for k in ('start_pts', 'end_pts'):
        if type(f.get(k)) not in (int, float) or type(s.get(k)) not in (int, float): return '%s not a number' % k
    if f['start_frame'] > f['end_frame'] or s['start_frame'] > s['end_frame']: return 'window reversed'
    for r in (f, s):                                                                                    # user 2026-12-21: complete 107-frame windows, exactly 106 * stride raw frames wide
        if r.get('n_frames') != 107: return 'n_frames %r (107 required)' % r.get('n_frames')
        st = r.get('window_stride', r.get('stride'))
        if type(st) is not int or st not in (1, 2) or r['end_frame'] - r['start_frame'] != 106 * st: return 'window span %r != 106 * stride %r' % (r['end_frame'] - r['start_frame'], st)
        if type(r.get('raw_fps')) not in (int, float) or not r['raw_fps'] > 0: return 'raw_fps missing'
        if r.get('window_clip_sha256', r.get('clip_sha256')) != r.get('clip_sha256') or not r.get('clip_sha256'): return 'window clip sha differs from the row clip sha'
    if not (f['end_frame'] < s['start_frame'] or s['end_frame'] < f['start_frame']): return 'frame windows overlap'
    lo, hi = (f, s) if f['start_pts'] <= s['start_pts'] else (s, f)
    if not (lo['end_pts'] + 1.0 / lo['raw_fps'] <= hi['start_pts'] + 1e-6): return 'pts windows overlap (end + 1/raw_fps > next start)'   # 1 us = six-decimal rounding only (session 5: adjacent windows gave -0.333 us); exact tick proof in data_gate.legal_pair
    if not isinstance(s.get('parent_key'), str) or s['parent_key'] not in (f.get('key'), f.get('parent_key')): return 'second.parent_key is not the first key / its parent'
    if f.get('key') == s.get('key'): return 'same key'
    return None


def check_pairs(items):
    """-> [(first id, second id)]. Every source_id / group_id / event_id value appears at most twice, and twice only as one legal pair."""
    pairs = set()
    for k in ('source_id', 'group_id', 'event_id'):
        g = collections.defaultdict(list)
        for r in items:
            if r.get(k) is not None: g[r[k]].append(r)
        for val, rs in g.items():
            if len(rs) == 1: continue
            if len(rs) > 2: raise ValueError('%s %r has %d rows (at most a pair)' % (k, val, len(rs)))
            why = pair_problem(*rs)
            if why: raise ValueError('%s repeated in the whitelist without a legal pair (%s): %r' % (k, why, val))
            f, s = sorted(rs, key=lambda r: r['pair_role'] != 'first'); pairs.add((f['id'], s['id']))
    for r in items:                                                                                     # a row that claims a pair must be in one
        if r.get('pair_role') in ('first', 'second') and not any(r['id'] in p for p in pairs): raise ValueError('row %s claims a pair without its mate' % r['id'])
    return sorted(pairs)


class Whitelist:
    def __init__(self, path, sha256=None):
        if sha256 and sha_file(path) != sha256: raise ValueError('whitelist sha256 differs')
        self.path, self.sha = path, sha_file(path)
        if path.endswith('.jsonl'): S = dict(root='runs/mix21', items=[json.loads(l) for l in open(path) if l.strip()])
        else: S = json.load(open(path))
        self.root = os.path.join(DW, S.get('root', 'runs/mix21')); self.items = {r['id']: r for r in S['items']}
        self.ids = [(r['id'], r['domain']) for r in S['items']]
        v = [r['id'] for r in S['items']]
        if len(set(v)) != len(v): raise ValueError('id repeated in the whitelist')
        self.pairs = check_pairs(S['items'])                                                         # PAIR_CONTRACT_v1: a repeated source / group / event only as a legal pair
        self._f = {}

    def _open(self, ref):
        p, j = ref.split('#'); j = int(j); f = os.path.join(self.root, p)
        if f not in self._f:
            if f.endswith('.ids.json'):                                                                 # npy shard set from latent_encode (npy format)
                meta = json.load(open(f)); base = f[:-len('.ids.json')]
                self._f[f] = dict(ids=np.array(meta['ids']), prefix_rows=np.load(base + '.prefix.npy', mmap_mode='r'), future_rows=np.load(base + '.future.npy', mmap_mode='r'))
            else: self._f[f] = np.load(f, allow_pickle=False)
        return self._f[f], j


def _conflict_keys(r):
    return {(k, r.get(k)) for k in ('event_id', 'source_id', 'group_id') if r.get(k) is not None}


def repair_blocks(order, h, items, n_used):
    """deterministic: in blocks of h consecutive positions (one step's draws of a domain) inside the first n_used positions, no two rows share an
    event_id / source_id / group_id (pair mates are never in the same step). A conflicting row is swapped with the first later position (cyclic,
    then earlier) whose swap leaves both blocks conflict-free. -> (order, [(p, q), ...])"""
    o = list(order); swaps = []
    blk = lambda p: p // h
    def keys_of(b, skip=None):
        out = set()
        for p in range(b * h, min((b + 1) * h, n_used)):
            if p != skip: out |= _conflict_keys(items[o[p]])
        return out
    for b in range(n_used // h):
        for p in range(b * h, (b + 1) * h):
            others = set()
            for p2 in range(b * h, p): others |= _conflict_keys(items[o[p2]])
            if not (_conflict_keys(items[o[p]]) & others): continue
            cand = [q for q in range((b + 1) * h, len(o))] + [q for q in range(0, b * h)]
            done = False
            for q in cand:
                kq = _conflict_keys(items[o[q]]); kp = _conflict_keys(items[o[p]])
                if kq & keys_of(b, skip=p): continue
                if q < n_used and kp & keys_of(blk(q), skip=q): continue
                o[p], o[q] = o[q], o[p]; swaps.append((p, q)); done = True; break
            if not done: raise ValueError('no conflict-free schedule repair for position %d' % p)
    return o, swaps


class GlobalSchedule:
    """global batch = world samples: ranks 0 .. world/2-1 take NV, the others WISA. PAIR_CONTRACT_v1 section 4 (user 2026-12-21): ONE seeded
    order per domain, identical in every round ("two rounds, same order"); draw (step, rank) -> position half*i + rank%half of its domain order,
    i = step % steps_per_round, epoch = step // steps_per_round (the round). Inside one step no two rows of a domain share an event / source /
    group (pair mates never meet), by a deterministic block repair recorded in the digest. Steps per round = n_per_domain // (world / 2)."""
    def __init__(self, W, seed=0, world=8, epochs=2, steps=2500, subset=None):
        self.W, self.seed, self.world, self.half = W, int(seed), int(world), int(world) // 2
        ids = [x for x in W.ids if subset is None or x[0] in set(subset)]
        self.dom = {d: sorted(i for i, dd in ids if dd == d) for d in ('nv', 'wisa')}
        n = min(len(v) for v in self.dom.values()); self.spe = n // self.half
        if self.spe < 1: raise ValueError('too few samples per domain: %d' % n)
        self.steps = int(steps); self.epochs = -(-self.steps // self.spe)
        if subset is None and self.epochs != int(epochs): raise ValueError('steps %d / steps per epoch %d gives %d epochs, expected %d' % (self.steps, self.spe, self.epochs, epochs))
        self._perm = {}; self.repairs = {}
        for d in ('nv', 'wisa'): self.perm(0, d)
        self.digest = hashlib.sha256(json.dumps([[self.draw(s, r) for s in range(self.steps) for r in range(self.world)], self.repairs], sort_keys=True).encode()).hexdigest()
        self.stream_digest = hashlib.sha256(json.dumps([{k: v for k, v in self.draw(s, r).items() if k not in ('id', 'epoch')} for s in range(self.steps) for r in range(self.world)], sort_keys=True).encode()).hexdigest()

    def perm(self, e, d):
        """the domain's order (the same for every round e)"""
        if d not in self._perm:
            g = torch.Generator().manual_seed(u32(TAG, 'order_v2', self.seed, d)); L = self.dom[d]; o = [L[j] for j in torch.randperm(len(L), generator=g).tolist()]
            o, sw = repair_blocks(o, self.half, self.W.items, self.spe * self.half); self._perm[d] = o; self.repairs[d] = sw
        return self._perm[d]

    def draw(self, step, rank):
        import h3rig as H3
        e, i = divmod(int(step), self.spe); d = 'nv' if rank < self.half else 'wisa'; sid = self.perm(e, d)[self.half * i + rank % self.half]
        g = torch.Generator().manual_seed(u32(TAG, 'step', self.seed, int(step), int(rank))); u = float(torch.rand((), generator=g)); ut = float(torch.rand((), generator=g))
        return dict(step=int(step), rank=int(rank), epoch=e, id=sid, domain=d, sig=float(H3.sig_of_u(min(max(u, 0.02), 0.98), H3.VSHIFT)), txt_drop=bool(ut < P_TXT_DROP),
                    fm_seed=u32(TAG, 'fm', self.seed, step, rank), mirror_seed=u32(TAG, 'mirror', self.seed, step, rank), perm_seed=u32(TAG, 'perm', self.seed, step, rank),
                    aux_seed=u32(TAG, 'aux', self.seed, step, rank), rounds=1 + int(torch.randint(4, (1,), generator=g)))


class LossSide:
    """future rows (FM target) and other future-derived data: loss side only; every access is recorded"""
    def __init__(self, future_rows): self._f = future_rows; self.accessed = []
    def future_rows(self, role):
        if role not in ('fm_target', 'loss'): raise PermissionError('future rows are loss-side only (role %r)' % (role,))
        self.accessed.append(role); return self._f


_EMPTY = None


def empty_prompt():
    global _EMPTY
    if _EMPTY is None:
        e = torch.load(EMPTY, map_location='cpu', weights_only=True); p = e['prompt_embeds']; _EMPTY = ((p[0] if p.dim() == 3 else p).to(torch.bfloat16), e['text_token_tags'].reshape(-1).long())
    return _EMPTY


def load_sample(W, d):
    r = W.items[d['id']]
    z, j = W._open(r['text_ref']); o = z['offsets']
    if str(z['ids'][j]) != r['id'] or str(z['prompt_sha256'][j]) != r['prompt_sha256']: raise ValueError('text row mismatch %s' % r['id'])
    prm = torch.from_numpy(np.ascontiguousarray(z['emb_bf16_as_int16'][o[j]:o[j + 1]])).view(torch.bfloat16); tags = torch.full((len(prm),), int(z['text_tag']), dtype=torch.long)
    if d.get('txt_drop'): prm, tags = empty_prompt()
    z, j = W._open(r['latent_ref'])
    if str(z['ids'][j]) != r['id']: raise ValueError('latent row mismatch %s' % r['id'])
    pre = torch.from_numpy(np.array(z['prefix_rows'][j], dtype=np.float32)); fut = torch.from_numpy(np.array(z['future_rows'][j], dtype=np.float32))
    z, j = W._open(r['state_ref'])
    if str(z['ids'][j]) != r['id']: raise ValueError('state row mismatch %s' % r['id'])
    a, b = int(z['offsets'][j]), int(z['offsets'][j + 1])
    st = dict(q=z['q'][a:b].copy(), kin_raw=z['kin_raw'][a:b].copy(), carrier_b0=z['carrier_b0'][a:b].copy(), ph_ref=z['ph_ref'][a:b].copy(), B=b - a)
    return dict(id=r['id'], domain=r['domain'], source_id=r['source_id'], group_id=r['group_id'], prefix_rows=pre, prm=prm, tags=tags, state=st, clip_fps=float(r['clip_fps']),
                stride=int(r.get('stride', 1)), source_fps=float(r.get('source_fps', r['clip_fps'])), draw=dict(d), txt_drop=bool(d.get('txt_drop')), loss=LossSide(fut))


def cond_view(x):
    """what condition builders may see (no future rows, no loss-side object)"""
    return {k: x[k] for k in COND_KEYS if k in x}


def b_stats(W):
    """B = 0 / B = 1 / B >= 2 coverage per domain and category (bi's DIS-prefix bodies)"""
    out = collections.defaultdict(collections.Counter)
    for r in W.items.values():
        z, j = W._open(r['state_ref']); B = int(z['offsets'][j + 1] - z['offsets'][j]); k = 'B0' if B == 0 else 'B1' if B == 1 else 'B2+'
        out[r['domain']][k] += 1; out['%s/%s' % (r['domain'], r.get('label') or r.get('scene') or '-')][k] += 1
    return {a: dict(b) for a, b in out.items()}


def selftest():
    ok = []
    def case(n, g, info=''): ok.append((n, bool(g))); print('%s %s %s' % ('ok' if g else 'FAIL', n, info), flush=True)
    class FW: pass
    W = FW(); W.ids = [('n%03d' % i, 'nv') for i in range(40)] + [('w%03d' % i, 'wisa') for i in range(40)]
    S = GlobalSchedule(W, world=8, epochs=2, steps=20)
    ids = [S.draw(s, r)['id'] for s in range(10) for r in range(8)]
    case('epoch0_no_repeat_all_ids', len(set(ids)) == 80 and len(ids) == 80)
    case('ranks_0_3_nv_4_7_wisa', all(S.draw(3, r)['domain'] == ('nv' if r < 4 else 'wisa') for r in range(8)))
    e1 = [S.draw(s, r)['id'] for s in range(10, 20) for r in range(8)]; case('epoch1_permutation_differs', sorted(e1) == sorted(ids) and e1 != ids)
    W2 = FW(); W2.ids = [('x%03d' % i, 'nv') for i in range(40)] + [('y%03d' % i, 'wisa') for i in range(40)]
    S2 = GlobalSchedule(W2, world=8, epochs=2, steps=20); case('streams_independent_of_ids', S.stream_digest == S2.stream_digest and S.digest != S2.digest)
    sub = [i for i, _ in W.ids[:8]] + [i for i, _ in W.ids[40:48]]; S3 = GlobalSchedule(W, world=8, steps=20, subset=sub)
    case('subset_20_steps_epochs', S3.spe == 2 and S3.epochs == 10 and S3.stream_digest == S.stream_digest)
    x = dict(id='a', domain='nv', prefix_rows=1, prm=2, tags=3, state=4, loss=LossSide('F'), draw={}); cv = cond_view(x)
    case('cond_view_has_no_future', 'loss' not in cv and 'future_rows' not in cv)
    try: x['loss'].future_rows('condition'); case('loss_side_refuses_condition_role', False)
    except PermissionError: case('loss_side_refuses_condition_role', True)
    case('txt_drop_rate_close', abs(sum(S.draw(s, r)['txt_drop'] for s in range(20) for r in range(8)) / 160 - 0.1) < 0.08)
    bad = [n for n, g in ok if not g]; print('MIX21DATA_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


if __name__ == '__main__':
    sys.path.insert(0, DW + '/srcfield/lpd'); sys.exit(0 if selftest() else 3)
