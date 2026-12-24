#!/usr/bin/env python3
"""mix21/mix21_sched_v3.py -- session 1 (2026-12-21): GlobalScheduleV3, the sampler for user rule 2026-12-21 16:49 PST: if WISA stays below
5,000 after the closed supplement screen, train on ALL qualified WISA + 5,000 NV, 4 + 4 per step, 2,500 steps, repeats reported. The old
GlobalSchedule (mix21_data.py, kept unchanged) took n = min(len per domain) and steps_per_round = n // 4: it would truncate NV / WISA tails.

V3: per domain an INDEPENDENT deterministic sequence of T = steps * world/2 draws (10,000 for 2,500 steps x 4):
  base = a seeded permutation of the domain's N rows (seed u32(TAG, 'order_v3', seed, domain, subset tag)); the same base order in every cycle
  ("two rounds, same order"); seq = (base repeated ceil(T / N) times)[:T]  -> every row appears floor(T/N) or ceil(T/N) times (exactly T/N when
  N divides T: NV 5,000 -> 2 each; fm1k 500 -> 20 each);
  spec agreed with session 11: the base order is repaired as a RING (repair_ring): no two positions at cyclic distance < world/2 share an event
  / source / group. A step's world/2 draws of a domain are always world/2 cyclically consecutive ring positions (p = half*step + k, j = p mod N),
  so no step has a conflict, also across a cycle boundary when N is not a multiple of 4; every cycle is the identical repaired order; the
  count of order position j is T // N + (j < T % N). Repairs are deterministic swaps recorded in the digest; impossible -> ValueError.
draw(step, rank): p = half*step + rank % half, (epoch, pos) = divmod(p, N), id = order_d[pos] (rank < half -> NV, else WISA), plus the
per-(step, rank) noise of mix21_data.GlobalSchedule (identical formula and seed, so the six big arms share order and noise and fm1k's noise is
aligned too); (epoch, id) is unique. Resume is exact: a draw depends only on (seed, step, rank). stats() reports per-row and per-event
counts, repeats, the count distribution, the step-conflict check and the seeds actually used."""
import os, sys, json, hashlib, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_r = HERE
while _r != '/' and not os.path.isdir(os.path.join(_r, 'srcfield', 'lpd')): _r = os.path.dirname(_r)
if os.path.isdir(os.path.join(_r, 'srcfield', 'lpd')) and os.path.join(_r, 'srcfield', 'lpd') not in sys.path: sys.path.append(os.path.join(_r, 'srcfield', 'lpd'))   # h3rig (sig_of_u), as the trainer has it
import mix21_data as MD


def repair_ring(order, h, items):
    """deterministic: on the ring of len(order) positions no two positions at cyclic distance < h share an event / source / group key.
    A violating position j is swapped with the first later position q (then earlier, cyclic) after which both j and q are clean.
    -> (order, [(j, q), ...]); ValueError if impossible"""
    o = list(order); n = len(o); K = [MD._conflict_keys(items[x]) for x in o]; swaps = []
    def clean(j):
        for t in range(1, h):
            for q in ((j + t) % n, (j - t) % n):
                if q != j and K[q] & K[j]: return False
        return True
    for j in range(n):
        if clean(j): continue
        for q in list(range(j + 1, n)) + list(range(0, j)):
            o[j], o[q] = o[q], o[j]; K[j], K[q] = K[q], K[j]
            if clean(j) and clean(q): swaps.append((j, q)); break
            o[j], o[q] = o[q], o[j]; K[j], K[q] = K[q], K[j]
        else: raise ValueError('no conflict-free ring repair for position %d' % j)
    bad = [j for j in range(n) if not clean(j)]
    if bad: raise ValueError('ring repair left %d conflicting positions' % len(bad))
    return o, swaps


class GlobalScheduleV3:
    def __init__(self, W, seed=0, world=8, steps=2500, subset=None, subset_tag=None):
        self.W, self.seed, self.world, self.half, self.steps = W, int(seed), int(world), int(world) // 2, int(steps)
        if self.world % 2 or self.half < 1 or self.steps < 1: raise ValueError('world %d / steps %d' % (self.world, self.steps))
        if subset is not None and not subset_tag: raise ValueError('a subset needs an explicit subset_tag (fm1k: subset_tag="fm1k")')   # user 2026-12-21
        sub = None if subset is None else set(subset); self.subset_tag = subset_tag or 'full'
        ids = [x for x in W.ids if sub is None or x[0] in sub]
        self.dom = {d: sorted(i for i, dd in ids if dd == d) for d in ('nv', 'wisa')}
        self.T = self.steps * self.half
        self.seeds, self.order, self.seq, self.repairs, self.n = {}, {}, {}, {}, {}
        for d in ('nv', 'wisa'):
            L = self.dom[d]; N = len(L)
            if N < self.half: raise ValueError('domain %s has %d rows < %d per step' % (d, N, self.half))
            s = MD.u32(MD.TAG, 'order_v3', self.seed, d, self.subset_tag); self.seeds['order_' + d] = s
            import torch
            g = torch.Generator().manual_seed(s); base = [L[j] for j in torch.randperm(N, generator=g).tolist()]
            o, sw = repair_ring(base, self.half, W.items)
            self.order[d], self.repairs[d], self.n[d] = o, sw, N
            self.seq[d] = [o[p % N] for p in range(self.T)]
        self.seeds['step_noise'] = self.seed
        self.digest = hashlib.sha256(json.dumps([self.order, self.repairs, self.seeds, self.steps, self.world], sort_keys=True).encode()).hexdigest()
        self._sd = None

    @property
    def stream_digest(self):
        if self._sd is None:
            self._sd = hashlib.sha256(json.dumps([{k: v for k, v in self.draw(s, r).items() if k not in ('id', 'epoch', 'pos')} for s in range(self.steps) for r in range(self.world)], sort_keys=True).encode()).hexdigest()
        return self._sd

    def draw(self, step, rank):
        import torch, h3rig as H3
        step, rank = int(step), int(rank)
        if not (0 <= step < self.steps and 0 <= rank < self.world): raise IndexError('step %d rank %d' % (step, rank))
        d = 'nv' if rank < self.half else 'wisa'; p = self.half * step + rank % self.half; ep, pos = divmod(p, self.n[d]); sid = self.order[d][pos]
        g = torch.Generator().manual_seed(MD.u32(MD.TAG, 'step', self.seed, step, rank)); u = float(torch.rand((), generator=g)); ut = float(torch.rand((), generator=g))
        return dict(step=step, rank=rank, epoch=ep, pos=pos, id=sid, domain=d, sig=float(H3.sig_of_u(min(max(u, 0.02), 0.98), H3.VSHIFT)), txt_drop=bool(ut < MD.P_TXT_DROP),
                    fm_seed=MD.u32(MD.TAG, 'fm', self.seed, step, rank), mirror_seed=MD.u32(MD.TAG, 'mirror', self.seed, step, rank), perm_seed=MD.u32(MD.TAG, 'perm', self.seed, step, rank),
                    aux_seed=MD.u32(MD.TAG, 'aux', self.seed, step, rank), rounds=1 + int(torch.randint(4, (1,), generator=g)))

    def step_conflicts(self):
        """number of steps (per domain) with two draws sharing an event / source / group -- must be 0"""
        out = {}
        for d in ('nv', 'wisa'):
            n = 0; s = self.seq[d]
            for b in range(self.steps):
                seen = set(); bad = False
                for x in s[b * self.half:(b + 1) * self.half]:
                    k = MD._conflict_keys(self.W.items[x])
                    if k & seen: bad = True
                    seen |= k
                n += bad
            out[d] = n
        return out

    def stats(self):
        S = dict(version='GlobalScheduleV3', steps=self.steps, world=self.world, per_step_per_domain=self.half, draws_per_domain=self.T, seeds=self.seeds,
                 subset_tag=self.subset_tag, digest=self.digest, step_conflicts=self.step_conflicts(), domains={})
        for d in ('nv', 'wisa'):
            N = len(self.dom[d]); c = collections.Counter(self.seq[d]); lo, hi = self.T // N, -(-self.T // N)
            ev = collections.Counter()
            for x, k in c.items():
                r = self.W.items[x]; ev[r.get('event_id') or r.get('source_id') or x] += k
            S['domains'][d] = dict(rows=N, draws=sum(c.values()), rows_drawn=len(c), floor=lo, ceil=hi, count_distribution={str(k): v for k, v in sorted(collections.Counter(c.values()).items())},
                                   all_floor_or_ceil=all(v in (lo, hi) for v in c.values()) and len(c) == N, repeats_total=sum(v - 1 for v in c.values()),
                                   repairs=len(self.repairs[d]), cycles=-(-self.T // N), events=len(ev), event_count_distribution={str(k): v for k, v in sorted(collections.Counter(ev.values()).items())},
                                   max_event_draws=max(ev.values()) if ev else 0)
        return S

    def per_row_counts(self):
        return {d: dict(collections.Counter(self.seq[d])) for d in ('nv', 'wisa')}
