#!/usr/bin/env python3
"""clean_geometry_loader.py -- session 2, ADD2 to clean_geometry_v1 (NOTE_clean_geometry_loader_ADD2.md): the minimal loading adapter of the
ACCEPTED smoke products (job 1541228, runs/lpd-a/clean_geometry_v1_smoke) for session 5's real training. The delivered files and ADD1 are
unchanged. Two SEPARATE interfaces over the one geometry_labels.npz, each with its own handle and an explicit member whitelist:

  open_prefix(...) -> PrefixData (inference only)
      opens ONLY the members '<run>|rows', '|q', '|kin_raw', '|carrier_b0', one by one; never the whole archive, never a label member.
      Per run: rows (the ordered prefix body ids = the model's row order), q[rows], kin_raw (one per row), carrier_b0[rows].
      kin_mu, kin_sd = pst_data.kin_stats' rule on the TRAIN runs' prefix kin_raw only (this refit is what is used); it must agree with
      summary.json's record within a relative 1e-5 (the float summation order may differ by CPU type or thread count).
      The trainer sets SPath.kin_mu / kin_sd and passes kin_raw unnormalised, as pst_data does.
      Not exposed: the npz, the match mask, any truth selection, cls, val, D, dep, still, loss rows.
  open_loss(...) -> LossData (loss and scoring only)
      opens ONLY the members '|rows', '|loss_pos', '|matched', '|D', '|val', '|dep', '|still', '|q_t', '|cls'.
      Per run it builds a record that clean_geometry_idcheck.identify stamps with the run and the ordered body ids.
      object_loss / select go through the identity-checked wrapper (run, the model output's ordered body ids, the four prediction tensors).
      A run without a matched body gives None: the object terms have no denominator; the prefix / video terms are the trainer's.

IDENTITY is locked by the production code and its receipt:
  - receipts/HASH_clean_geometry_v1_1541228.sha256 has its pinned sha256; the sha256 of summary.json and geometry_labels.npz are read from it;
  - summary.json's identity list must hash (jsha) to its identity_sha256 and to the pinned value, with unique runs, 64 train + 8 val, smoke order;
  - the npz member names must be exactly '<run>|<field>' for those runs x the 17 fields smoke_geometry_cpu writes (names only; nothing read).
DERIVED, not stored: the scoring array d = D where val else 0. D is held_d, which equals supervise's d on valid frames, and that d is 0 off val.
Nothing else is derived or invented: a missing member refuses.
A failure raises clean_geometry.Refused (stage 'loader', with evidence). CPU; numpy, torch for the statistics."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import clean_geometry as CG
import clean_geometry_idcheck as ID
PRODUCT = CG.DW + '/runs/lpd-a/clean_geometry_v1_smoke'
RECEIPT = CG.DW + '/srcfield/handoff/receipts/HASH_clean_geometry_v1_1541228.sha256'
RECEIPT_SHA = '4a12f8e3b6ec8e6c6184b88537229b2530d68fd894b0e0d39b3d429b65f2e7e9'       # checked by command 2026-12-13
IDENTITY_SHA = 'a40564162a3dd11d8e026704ce2ee66483b8f6a3519d085cecddff2e232d6f3e'      # recomputed from summary.json by command 2026-12-13
ALL_FIELDS = ('J0', 'q', 'hist', 'v0', 'qm', 'carrier_b0', 'rows', 'kin_raw', 'r2b', 'loss_pos', 'matched', 'D', 'val', 'dep', 'still', 'q_t', 'cls')   # smoke_geometry_cpu
PREFIX_FIELDS = ('rows', 'q', 'kin_raw', 'carrier_b0')
LOSS_FIELDS = ('rows', 'loss_pos', 'matched', 'D', 'val', 'dep', 'still', 'q_t', 'cls')
ALLOW = dict(train=64, val=8)
KIN_TOL = 1e-5        # consistency of the refit with summary.json: the summation order may differ by CPU type / threads; the refit is what is used


def _refuse(msg, ev=None): raise CG.Refused(msg, 'loader', ev)


def _int1d(a, what):
    a = np.asarray(a)
    if a.ndim != 1 or a.dtype == np.bool_ or (len(a) and not np.issubdtype(a.dtype, np.integer)): _refuse('%s must be a 1-D integer array (got %s %s)' % (what, a.dtype, a.shape))
    return a.astype(np.int64)


class _Members:
    """a private, whitelisted member reader of one npz (names are listed without reading; each allowed member is read on request only)"""
    def __init__(self, path, allowed):
        self._z = np.load(path, allow_pickle=False); self.allowed, self.read = tuple(allowed), []
    def names(self): return list(self._z.files)
    def get(self, run, field):
        if field not in self.allowed: _refuse('member %s|%s is not on this interface\'s whitelist %s' % (run, field, self.allowed))
        key = '%s|%s' % (run, field)
        if key not in self._z.files: _refuse('missing member %s (not derived, not invented)' % key)
        self.read.append(key); return np.asarray(self._z[key])
    def close(self): self._z.close(); self._z = None


def lock(product=PRODUCT, receipt=RECEIPT, receipt_sha=RECEIPT_SHA, identity_sha=IDENTITY_SHA, allow=None, require_full=True):
    """identity of the accepted products -> (identity list, summary, npz path). require_full=False is for the synthetic 'labels removed' test only
    (then only the prefix members are required, and no receipt is used); refused for the formal product path, which is always checked whole."""
    allow = allow or ALLOW; npz, sj = product + '/geometry_labels.npz', product + '/summary.json'
    if not require_full and os.path.realpath(product) == os.path.realpath(PRODUCT): _refuse('the formal product is always checked as a whole package (receipt and both hashes)')
    if not identity_sha or len(identity_sha) != 64: _refuse('an identity pin of 64 hex is required')
    if require_full:
        if CG.sha256_file(receipt) != receipt_sha: _refuse('the receipt %s differs from its pin' % receipt, [receipt])
        pins = CG.read_pins(receipt, ['summary.json', 'geometry_labels.npz'])
        for nm, p in (('summary.json', sj), ('geometry_labels.npz', npz)):
            if CG.sha256_file(p) != pins[nm]: _refuse('%s differs from the receipt' % nm, [p])
    with open(sj) as f: S = json.load(f)
    idl = S.get('identity') or []
    if CG.jsha(idl) != S.get('identity_sha256') or S.get('identity_sha256') != identity_sha: _refuse('identity hash: recomputed %s, recorded %s, pinned %s' % (CG.jsha(idl), S.get('identity_sha256'), identity_sha))
    runs = [x['run'] for x in idl]; labs = [x['label'] for x in idl]
    if len(set(runs)) != len(runs) or labs != ['train'] * allow['train'] + ['val'] * allow['val']: _refuse('identity list: duplicated runs or not %d train then %d val' % (allow['train'], allow['val']))
    want = {'%s|%s' % (r, f) for r in runs for f in (ALL_FIELDS if require_full else PREFIX_FIELDS)}; m0 = _Members(npz, ()); got = set(m0.names()); m0.close()
    if (got != want) if require_full else not want <= got: _refuse('npz members differ from %d runs x %d fields' % (len(runs), len(ALL_FIELDS) if require_full else len(PREFIX_FIELDS)), dict(missing=sorted(want - got)[:10], extra=sorted(got - want)[:10]))
    return idl, S, npz


class PrefixData:
    """inference inputs only; no label, no npz handle"""
    KEYS = ('rows', 'q', 'kin_raw', 'carrier_b0')
    def __init__(self, per, train_runs, kin_mu, kin_sd, identity, read):
        self._per, self.train_runs, self.kin_mu, self.kin_sd, self.identity, self.members_read = per, tuple(train_runs), kin_mu, kin_sd, tuple(identity), tuple(read)
    def runs(self): return [x['run'] for x in self.identity]
    def __getitem__(self, run):
        d = self._per[run]; return {k: d[k].copy() for k in self.KEYS}


def open_prefix(product=PRODUCT, receipt=RECEIPT, receipt_sha=RECEIPT_SHA, identity_sha=IDENTITY_SHA, allow=None, require_full=True):
    import torch
    idl, S, npz = lock(product, receipt, receipt_sha, identity_sha, allow, require_full)
    with CG.ReadGuard():
        m = _Members(npz, PREFIX_FIELDS); per = {}
        try:
            for x in idl:
                r = x['run']; rows = _int1d(m.get(r, 'rows'), r + '|rows'); q = m.get(r, 'q'); kin = m.get(r, 'kin_raw'); car = m.get(r, 'carrier_b0')
                if (rows.ndim != 1 or len(set(rows.tolist())) != len(rows) or (len(rows) and (rows.min() < 0 or rows.max() >= len(q))) or q.ndim != 2 or q.shape[1] != 2
                        or car.shape != (len(q),) or kin.shape != (len(rows), 10) or not (np.isfinite(kin).all() and np.isfinite(q[rows]).all())):
                    _refuse('prefix arrays of %s are malformed (rows / q / carrier_b0 / kin_raw)' % r)
                per[r] = dict(rows=rows, q=np.asarray(q[rows], np.float32), kin_raw=np.asarray(kin, np.float32), carrier_b0=np.asarray(car[rows], np.int64))
        finally: read = list(m.read); m.close()
    tr = [x['run'] for x in idl if x['label'] == 'train']; mu, sd = CG.kin_stats([per[r]['kin_raw'] for r in tr])
    rec = S.get('kin_stats') or {}; gap = None
    try:
        rm, rs = torch.tensor(rec['mean'], dtype=torch.float32), torch.tensor(rec['sd'], dtype=torch.float32)
        if rm.shape == mu.shape and rs.shape == sd.shape: gap = max(float(((mu - rm).abs() / rm.abs().clamp(min=1)).max()), float(((sd - rs).abs() / rs.abs().clamp(min=1)).max()))
    except (KeyError, TypeError, ValueError): gap = None
    if gap is None or not gap <= KIN_TOL: _refuse('kin statistics of the train prefix differ from summary.json (relative gap %s, tolerance %g)' % (gap, KIN_TOL))
    return PrefixData(per, tr, mu, sd, idl, read)


class LossData:
    """loss / scoring only, through clean_geometry_idcheck; never an input of the model"""
    def __init__(self, idsups, read): self._idsup, self.members_read = idsups, tuple(read)
    def runs(self): return list(self._idsup)
    def n_obj(self, run): return int(len(self._idsup[run]['loss_pos']))
    def select(self, run, body_ids, preds): return ID.select(run, body_ids, preds, self._idsup[run])
    def object_loss(self, run, body_ids, preds, w): return ID.object_loss(run, body_ids, preds, self._idsup[run], w)


def open_loss(product=PRODUCT, receipt=RECEIPT, receipt_sha=RECEIPT_SHA, identity_sha=IDENTITY_SHA, allow=None):
    idl, S, npz = lock(product, receipt, receipt_sha, identity_sha, allow, True); counts = {p['run']: p.get('counts') for p in S.get('per_run', [])}
    with CG.ReadGuard():
        m = _Members(npz, LOSS_FIELDS); idsups = {}
        try:
            for x in idl:
                r = x['run']; rows = _int1d(m.get(r, 'rows'), r + '|rows'); pos = _int1d(m.get(r, 'loss_pos'), r + '|loss_pos'); mt = m.get(r, 'matched')
                D, val, dep, still, qt, cls = (m.get(r, f) for f in ('D', 'val', 'dep', 'still', 'q_t', 'cls'))
                if mt.dtype != np.bool_ or mt.shape != rows.shape or not np.array_equal(np.nonzero(mt)[0], pos): _refuse('%s: matched mask and loss_pos disagree' % r)
                if any(len(a) != len(pos) for a in (D, val, dep, still, qt, cls)): _refuse('%s: targets without one entry per matched row' % r)
                sup = dict(rows=rows, loss_pos=pos, targets=dict(D=np.asarray(D, np.float32), val=np.asarray(val, bool), dep=np.asarray(dep, np.float32), still=np.asarray(still, bool), q=np.asarray(qt, np.float32)),
                           score=dict(cls=np.asarray(cls, np.int64), d=np.where(np.asarray(val, bool)[..., None], D, 0).astype(np.float32), val=np.asarray(val, bool)), counts=counts.get(r))
                idsups[r] = ID.identify(sup, r)
        finally: read = list(m.read); m.close()
    return LossData(idsups, read)
