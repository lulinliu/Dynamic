#!/usr/bin/env python3
"""clean_geometry_idcheck.py -- session 2, ADD1 to clean_geometry_v1 (NOTE_clean_geometry_idcheck_ADD1.md). The delivered clean_geometry files
are unchanged. Identity checks at the TRAINING CALL SITE.

Why: clean_geometry.assert_loss_rows(n, sup) compares a COUNT only. A list of the same length in the wrong order passes, and the documented
call passes the caller's own len(ix), so it cannot show that a target belongs to the body the prediction was made for.

  identify(sup, run)
      stamps a supervision record, once and when the targets are made, with its run and three ordered body-id lists:
      its rows, the bodies of its targets and the bodies of its scores. body id = the prefix body index that
      clean_geometry.prefix_clip lists in 'rows'. The targets and the scores also carry a 'body_id' array.
  select(run, body_ids, preds, idsup)
      the ONE wrapper the trainer calls. It checks, each against the record:
        (1) the run of the actual output;
        (2) the actual ordered body ids: full length, order, no duplicate;
        (3) the first dimension of each of the four prediction tensors (dp, vel, left, ddep) = the number of rows.
      It then indexes the four predictions with the RECORD's loss_pos; no index is accepted from the caller.
      It checks that the selected ids equal the targets' and the scores' body ids, in order.
      -> dict(dp, vel, left, ddep, tg, score, ids, n_obj)
  object_loss(run, body_ids, preds, idsup, w)
      pst_core.clip_loss on the selected rows. With no matched row it returns (None, n_obj 0):
      no empty mean (clip_loss would give NaN), no 'static' stand-in.
      The prefix / video terms belong to the trainer and are not touched.
  aggregate(losses)
      mean of the per-clip object losses over the clips that have object targets only (clip first);
      clips without object targets are not in the denominator; None if no clip has any.

A failed check raises clean_geometry.Refused (stage 'identity', with evidence). CPU; torch is imported lazily."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import clean_geometry as CG
PRED_KEYS = ('dp', 'vel', 'left', 'ddep')


def _refuse(msg, ev=None): raise CG.Refused(msg, 'identity', ev)


def identify(sup, run):
    """stamp a clean_geometry.supervise record with its run and ordered body ids (rows, targets, scores)"""
    rows = np.asarray(sup['rows'], np.int64).copy(); pos = np.asarray(sup['loss_pos'], np.int64).copy()
    if rows.ndim != 1 or len(set(rows.tolist())) != len(rows): _refuse('the record has duplicated or malformed rows', [rows.tolist()])
    if pos.ndim != 1 or (len(pos) and (pos.min() < 0 or pos.max() >= len(rows))) or len(set(pos.tolist())) != len(pos): _refuse('loss_pos out of range or duplicated', [pos.tolist()])
    tid = rows[pos]; t, s = dict(sup['targets']), dict(sup['score'])
    if any(len(t[k]) != len(pos) for k in ('D', 'val', 'dep', 'still', 'q')) or any(len(s[k]) != len(pos) for k in s): _refuse('targets / scores do not have one entry per matched row')
    t['body_id'] = tid.copy(); s['body_id'] = tid.copy()
    return dict(producer=CG.VERSION + '+idcheck_add1', run=str(run), rows=rows, loss_pos=pos, targets=t, score=s, counts=sup.get('counts'))


def _ids(body_ids):
    b = body_ids.detach().cpu().numpy() if hasattr(body_ids, 'detach') else np.asarray(body_ids)
    if b.ndim != 1 or (len(b) and not np.issubdtype(b.dtype, np.integer)) or b.dtype == np.bool_: _refuse('body ids must be a 1-D integer list (got %s %s)' % (b.dtype, b.shape))
    return b.astype(np.int64)


def select(run, body_ids, preds, idsup):
    """identity-checked selection of the matched rows (see the module text). preds: dict with dp / vel / left / ddep, first dimension = rows"""
    import torch
    if str(run) != idsup['run']: _refuse('prediction of run %r, record of run %r (wrong clip)' % (str(run), idsup['run']))
    b, rows = _ids(body_ids), idsup['rows']
    if len(b) != len(rows): _refuse('%d body ids for %d rows (missing or extra bodies)' % (len(b), len(rows)), dict(given=b.tolist(), record=rows.tolist()))
    if len(set(b.tolist())) != len(b): _refuse('duplicated body ids', dict(given=b.tolist()))
    if not np.array_equal(b, rows): _refuse('body ids differ from the record in identity or order', dict(given=b.tolist(), record=rows.tolist()))
    if set(preds) != set(PRED_KEYS): _refuse('predictions must be exactly %s' % (PRED_KEYS,), sorted(preds))
    bad = [k for k in PRED_KEYS if preds[k].shape[0] != len(rows)]
    if bad: _refuse('prediction tensors without one entry per row: %s' % {k: tuple(preds[k].shape) for k in bad})
    pos = idsup['loss_pos']; sel = b[pos]
    if not (np.array_equal(sel, idsup['targets']['body_id']) and np.array_equal(sel, idsup['score']['body_id'])): _refuse('selected ids differ from the targets / scores order', dict(selected=sel.tolist(), targets=idsup['targets']['body_id'].tolist()))
    ix = torch.from_numpy(pos)
    tg = CG.loss_targets(dict(targets={k: v for k, v in idsup['targets'].items() if k != 'body_id'}))
    return dict({k: preds[k][ix.to(preds[k].device)] for k in PRED_KEYS}, tg=tg, score=idsup['score'], ids=sel, n_obj=int(len(pos)))


def object_loss(run, body_ids, preds, idsup, w):
    """pst_core.clip_loss on the identity-checked matched rows; (None, {'n_obj': 0, ...}) when no row is matched (no NaN, no static stand-in)"""
    s = select(run, body_ids, preds, idsup)
    if s['n_obj'] == 0: return None, dict(n_obj=0, note='no matched body: the object terms have no valid denominator; skipped (not zero, not static)')
    import pst_core as PC
    dev = s['dp'].device; tg = {k: v.to(dev) for k, v in s['tg'].items()}
    tot, parts = PC.clip_loss(s['dp'], s['vel'], s['left'], s['ddep'], tg, w); return tot, dict(parts, n_obj=s['n_obj'])


def aggregate(losses):
    """per-clip object losses (a tensor or None) -> (mean over the clips with object targets, n with, n without); (None, 0, n) if none has any"""
    import torch
    v = [x for x in losses if x is not None]; n0 = len(losses) - len(v)
    return (torch.stack([x.reshape(()) for x in v]).mean() if v else None), len(v), n0
