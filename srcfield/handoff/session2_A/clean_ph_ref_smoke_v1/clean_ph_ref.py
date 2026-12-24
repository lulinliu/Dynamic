#!/usr/bin/env python3
"""clean_ph_ref.py -- session 2, clean_ph_ref_smoke_v1 (NOTE_clean_ph_ref_smoke_v1.md): the shared, frozen geometry A (ph_ref) that
clean_arms_v1 (session 5) needs for its write-mode-A STRUCTURE smoke on the 64 + 8 runs of clean_geometry_v1 (job 1541228). A small fixed
position head, NOT a forecasting model: it must not be used to judge architectures; the formal prediction head is decided later.

INPUT only through clean_geometry_loader (ADD2) with its pinned receipt / identity: PrefixData (inference) and LossData (labels of FIT runs
only, through the identity-checked select).
HEAD (fixed before any run): multi-output ridge, closed form, float64.
  features  X = kin_raw[:, :8] = hist / 2: the prefix displacements p(f) - p(16) at clip frames 12, 8, 4, 0 (prefix motion history only;
            no position, no label, no match, no cls)
  labels    Y = D[:, PC.F1[1:] - 1, :] of the MATCHED rows of the fit runs (27 x 2 = 54 outputs; F1[1:] = frames 1..90 after clip frame 16,
            F1[-1] = 90 = the last column of D). D = train_dyn.held_d in tokens: after leaving the view it holds the last valid displacement,
            the same target as pst_core.clip_loss's trajectory term.
  fit       mu, sd of X over the fit rows (ddof 0; sd <= 1e-6 -> 1); Z = (X - mu) / sd; b = mean Y; W = solve(Z'Z + LAM I, Z'(Y - b)), LAM = 1.0
            (intercept not penalised). No random number anywhere; the only fixed 'seed' is the fold salt.
FOLDS: the 64 train runs, key sha256(SALT | run), sorted by (scene, key), fold = position mod 4 -> 16 runs each, stable under input order,
  scenes spread. Train run in fold f: predicted by the fit on the other 48 runs (fit and statistics never see fold f). The 8 val runs: one fit
  on all 64 train runs. Val labels are never fitted.
OUTPUT per run: ph_ref float32 (B, 28, 2) tokens for ALL B = len(pre rows) (unmatched rows included, rows order = PrefixData rows);
  k = 0 is q bitwise; k >= 1 is q + predicted displacement; NOT clipped (positions outside the view are kept). No carrier is written here:
  the carriers stay B0 of q from the loader.
Products (new folder, never overwritten): ph_ref.npz ('<run>|ph_ref', '<run>|rows') and summary.json (identity, folds, every fit's run set
  and parameters, the fixed error description, sha256 of the products). Read with open_ph_ref (narrow interface for session 5).
Exit 0 OK / 5 output exists / 7 refused (FAIL.json)."""
import os, sys, json, hashlib, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); A2 = os.path.dirname(HERE); sys.path.insert(0, A2 + '/clean_geometry_v1')
import clean_geometry as CG
import clean_geometry_loader as LD
import pst_core as PC                                   # session 5's (path set by clean_geometry)
VERSION = 'clean_ph_ref_smoke_v1'
OUT = CG.DW + '/runs/lpd-a/clean_ph_ref_smoke_v1'
SALT = 'clean_ph_ref_smoke_v1/folds'
NFOLD, LAM, SD_FLOOR, NFEAT = 4, 1.0, 1e-6, 8
F1M1 = np.asarray(PC.F1[1:], np.int64) - 1                # label columns of D (frames F1[1:] -> index f - 1)
NOUT = 2 * len(F1M1)


def _refuse(msg, ev=None): raise CG.Refused(msg, 'ph_ref', ev)


def check_frames():
    f = list(PC.F1)
    if not (len(f) == PC.NK == 28 and f[0] == 0 and all(a < b for a, b in zip(f, f[1:])) and f[1] >= 1 and f[-1] == PC.TRO == 90): _refuse('PC.F1 is not 0 < 1..90 over 28 rows: %s' % f)


def scene_of(run):
    p = run.rsplit('_', 2)
    if len(p) != 3 or len(p[1]) != 8 or any(c not in '0123456789abcdef' for c in p[1]) or not p[2].isdigit(): _refuse('run key %r is not <scene>_<hash8>_<index>' % run)
    return p[0]


def assign_folds(train_runs):
    """{run: fold}; 16 per fold for 64 runs; independent of the input order"""
    rs = sorted(set(train_runs))
    if len(rs) != len(train_runs) or len(rs) % NFOLD: _refuse('fold assignment needs distinct runs, a multiple of %d (got %d)' % (NFOLD, len(train_runs)))
    order = sorted(rs, key=lambda r: (scene_of(r), hashlib.sha256((SALT + '|' + r).encode()).hexdigest()))
    return {r: i % NFOLD for i, r in enumerate(order)}


def features(x):
    k = np.asarray(x['kin_raw'])
    if k.ndim != 2 or k.shape[1] != 10: _refuse('kin_raw must be (B, 10)')
    return k[:, :NFEAT].astype(np.float64)


def labels_at(D):
    D = np.asarray(D)
    if D.ndim != 3 or D.shape[1:] != (PC.TRO, 2): _refuse('D must be (n, %d, 2), got %s' % (PC.TRO, D.shape))
    return D[:, F1M1, :].astype(np.float64)                   # (n, 27, 2)


def labels_of(L, P, run):
    """labels of ONE run through the identity-checked select: (positions among the prefix rows, D (n, 90, 2), val (n, 90))"""
    import torch
    x = P[run]; rows = x['rows']; n = len(rows)
    dummy = dict(dp=torch.zeros(n, PC.NK, PC.NSLOT, 2), vel=torch.zeros(n, PC.NK, 2), left=torch.zeros(n, PC.NK), ddep=torch.zeros(n, PC.NK))
    s = L.select(run, rows, dummy); at = {int(b): i for i, b in enumerate(rows)}
    pos = np.array([at[int(b)] for b in s['ids']], np.int64)
    return pos, s['tg']['D'].numpy(), s['tg']['val'].numpy()


def fit(blocks):
    """blocks: [(X (n, 8), Y (n, 27, 2))] of the fit rows -> parameters (float64)"""
    X = np.concatenate([b[0] for b in blocks], 0) if blocks else np.zeros((0, NFEAT)); Y = np.concatenate([b[1].reshape(len(b[1]), NOUT) for b in blocks], 0) if blocks else np.zeros((0, NOUT))
    if len(X) < 2 or not (np.isfinite(X).all() and np.isfinite(Y).all()): _refuse('fit needs >= 2 finite rows (got %d)' % len(X))
    mu = X.mean(0); sd = X.std(0); sd = np.where(sd > SD_FLOOR, sd, 1.0); Z = (X - mu) / sd; b = Y.mean(0)
    W = np.ascontiguousarray(np.linalg.solve(Z.T @ Z + LAM * np.eye(NFEAT), Z.T @ (Y - b)))       # C order, as a reloaded record
    return dict(mu=mu, sd=sd, W=W, b=b, lam=LAM, n_rows=int(len(X)))


def predict(par, X):
    return (((np.asarray(X, np.float64) - par['mu']) / par['sd']) @ par['W'] + par['b']).reshape(len(X), len(F1M1), 2)


def assemble(q, disp):
    """(B, 2) float32 q + (B, 27, 2) displacement -> (B, 28, 2) float32; k = 0 is q bitwise; no clipping"""
    q = np.asarray(q)
    if q.dtype != np.float32 or q.ndim != 2 or q.shape[1] != 2 or disp.shape != (len(q), len(F1M1), 2): _refuse('assemble: q (B, 2) float32 and displacement (B, 27, 2) needed')
    ph = np.empty((len(q), PC.NK, 2), np.float32); ph[:, 0] = q; ph[:, 1:] = (q[:, None, :].astype(np.float64) + disp).astype(np.float32)
    if not (np.isfinite(ph).all() and np.array_equal(ph[:, 0], q)): _refuse('ph_ref is not finite or k = 0 differs from q')
    return ph


def fit_runs(L, P, runs, log):
    """fit on the matched rows of `runs` only; the label reads are recorded in `log`"""
    blocks = []
    for r in runs:
        pos, D, _ = labels_of(L, P, r); log.append(r); blocks.append((features(P[r])[pos], labels_at(D)))
    par = fit(blocks); par['runs'] = sorted(runs); return par


def describe(L, P, ph, runs):
    """the fixed error description (labels read for scoring only, after ph_ref is fixed): Euclidean error (tokens) of the delivered
    displacement ph[:, 1:] - q at the VALID frames F1[1:] of the matched rows; clip-first mean (clips with >= 1 valid point) and pooled mean;
    the same for the static reference (zero displacement)"""
    per, pts = [], [0, 0.0, 0.0]; nrow = 0; nov = 0
    for r in runs:
        pos, D, val = labels_of(L, P, r); q = P[r]['q']; nrow += len(pos)
        d = ph[r][pos, 1:].astype(np.float64) - q[pos][:, None, :].astype(np.float64); y = labels_at(D); m = np.asarray(val)[:, F1M1]
        e = np.linalg.norm(d - y, axis=-1)[m]; e0 = np.linalg.norm(y, axis=-1)[m]
        if len(e): per.append((float(e.mean()), float(e0.mean()))); pts[0] += len(e); pts[1] += float(e.sum()); pts[2] += float(e0.sum())
        else: nov += 1
    return dict(n_clips=len(runs), n_clips_scored=len(per), n_clips_no_valid_point=nov, n_matched_rows=nrow, n_points=pts[0],
                head_clip_mean=(float(np.mean([p[0] for p in per])) if per else None), static_clip_mean=(float(np.mean([p[1] for p in per])) if per else None),
                head_pooled=(pts[1] / pts[0] if pts[0] else None), static_pooled=(pts[2] / pts[0] if pts[0] else None))


def _js(par): return dict(runs=par['runs'], n_rows=par['n_rows'], lam=par['lam'], mu=par['mu'].tolist(), sd=par['sd'].tolist(), W=par['W'].tolist(), b=par['b'].tolist())


def fail(out, stage, msg, ev):
    with open(out + '/FAIL.json', 'w') as f: json.dump(dict(version=VERSION, status='REFUSED', stage=stage, reason=msg, evidence=ev), f, indent=1, default=str)
    print('PHREF_REFUSED stage %s: %s' % (stage, msg), flush=True); return 7


def run(out=OUT, product=LD.PRODUCT, receipt=LD.RECEIPT, receipt_sha=LD.RECEIPT_SHA, identity_sha=LD.IDENTITY_SHA):
    if os.path.exists(out): print('PHREF_REFUSED output exists: %s (not overwritten)' % out, flush=True); return 5
    os.makedirs(out)
    try:
        check_frames()
        P = LD.open_prefix(product, receipt, receipt_sha, identity_sha); L = LD.open_loss(product, receipt, receipt_sha, identity_sha)
        idl = list(P.identity); runs = [x['run'] for x in idl]
        if L.runs() != runs: _refuse('prefix and loss sides list different runs')
        train = [x['run'] for x in idl if x['label'] == 'train']; val = [x['run'] for x in idl if x['label'] == 'val']
        if (len(train), len(val)) != (LD.ALLOW['train'], LD.ALLOW['val']): _refuse('not %d train + %d val' % (LD.ALLOW['train'], LD.ALLOW['val']))
        print('PHREF_BIND_OK %d train + %d val | identity_sha256 %s | geometry receipt %s' % (len(train), len(val), CG.jsha(idl), receipt_sha), flush=True)
        folds = assign_folds(train); pars, reads = {}, {}
        for f in range(NFOLD):
            fr = [r for r in train if folds[r] != f]; reads[f] = []; pars[f] = fit_runs(L, P, fr, reads[f])
        reads['val'] = []; pars['val'] = fit_runs(L, P, list(train), reads['val'])
        for f in range(NFOLD):                                                             # no overlap: the fit never contains what it predicts
            pred_f = {r for r in train if folds[r] == f}
            if set(reads[f]) & pred_f or set(reads[f]) | pred_f != set(train) or set(reads[f]) & set(val) or len(pred_f) != len(train) // NFOLD: _refuse('fold %d: fit and predicted runs overlap or do not cover the train runs' % f)
        if set(reads['val']) != set(train) or set(reads['val']) & set(val): _refuse('the val fit must use exactly the 64 train runs')
        print('PHREF_FIT_OK folds %s | fit rows %s | val fit rows %d' % ('/'.join(str(sum(1 for r in train if folds[r] == f)) for f in range(NFOLD)),
              '/'.join(str(pars[f]['n_rows']) for f in range(NFOLD)), pars['val']['n_rows']), flush=True)
        ph, arrays = {}, {}
        for r in runs:                                                                     # inference: prefix only, every row
            x = P[r]; key = folds[r] if r in folds else 'val'; ph[r] = assemble(x['q'], predict(pars[key], features(x)))
            arrays['%s|ph_ref' % r] = ph[r]; arrays['%s|rows' % r] = np.asarray(x['rows'], np.int64)
        np.savez_compressed(out + '/ph_ref.npz', **arrays); sha = CG.sha256_file(out + '/ph_ref.npz')
        allph = np.concatenate([p[:, 1:].reshape(-1, 2) for p in ph.values()], 0)
        outside = int(((allph[:, 0] < 0) | (allph[:, 0] > PC.GW) | (allph[:, 1] < 0) | (allph[:, 1] > PC.GH)).sum())
        desc = dict(train_out_of_fold=describe(L, P, ph, train), val_fit_on_64=describe(L, P, ph, val))
    except CG.Refused as e: return fail(out, e.stage, str(e), e.evidence)
    summ = dict(version=VERSION, status='OK', identity=idl, identity_sha256=CG.jsha(idl), geometry=dict(receipt=receipt, receipt_sha256=receipt_sha, product=product),
                head=dict(features='kin_raw[:, :8] = hist / 2 (prefix frames 12, 8, 4, 0 relative to 16)', labels='D (train_dyn.held_d, tokens) at PC.F1[1:] of matched fit rows',
                          F1=list(PC.F1), lam=LAM, sd_floor=SD_FLOOR, ddof=0, salt=SALT, nfold=NFOLD),
                folds=folds, folds_sha256=CG.jsha(sorted(folds.items())), fits={str(k): _js(v) for k, v in pars.items()},
                rows={r: int(len(ph[r])) for r in runs}, n_rows=int(sum(len(p) for p in ph.values())), positions_outside_view_k_ge_1=outside,
                error_description=desc, ph_ref_sha256=sha, code_sha256=CG.sha256_file(os.path.abspath(__file__)),
                not_claimed=['a small fixed head for a structure smoke: no architecture comparison', 'val labels are used only by the error description'])
    with open(out + '/summary.json', 'w') as f: json.dump(summ, f, indent=1)
    print('PHREF_OK %d runs | rows %d | outside view (k>=1) %d | ph_ref.npz %s | -> %s' % (len(runs), summ['n_rows'], outside, sha, out), flush=True)
    return 0


class PhRef:
    """narrow reader: get(run, rows, q) -> ph_ref (B, 28, 2) float32 copy after the identity / order / q checks"""
    def __init__(self, arr, identity): self._a, self.identity = arr, tuple(identity)
    def runs(self): return [x['run'] for x in self.identity]
    def get(self, run, rows, q):
        if run not in self._a: _refuse('unknown run %r' % (run,))
        a = self._a[run]; b = rows.detach().cpu().numpy() if hasattr(rows, 'detach') else np.asarray(rows)
        qq = q.detach().cpu().numpy() if hasattr(q, 'detach') else np.asarray(q)
        if b.ndim != 1 or b.dtype == np.bool_ or (len(b) and not np.issubdtype(b.dtype, np.integer)) or not np.array_equal(b.astype(np.int64), a['rows']): _refuse('%s: rows differ from ph_ref rows in identity or order' % run)
        if qq.dtype != np.float32 or qq.shape != (len(a['rows']), 2) or not np.array_equal(qq, a['ph'][:, 0]): _refuse('%s: q differs from ph_ref k = 0 (bitwise)' % run)
        return a['ph'].copy()


def open_ph_ref(sha256, out=OUT, identity_sha=LD.IDENTITY_SHA):
    """the product of one job: the npz sha256 must be given (from session 1's receipt) and equal summary.json's record"""
    if not isinstance(sha256, str) or len(sha256) != 64: _refuse('the ph_ref.npz sha256 (64 hex) is required')
    npz = out + '/ph_ref.npz'
    if CG.sha256_file(npz) != sha256: _refuse('ph_ref.npz differs from its pin')
    with open(out + '/summary.json') as f: S = json.load(f)
    idl = S.get('identity') or []
    if S.get('ph_ref_sha256') != sha256 or CG.jsha(idl) != S.get('identity_sha256') or S.get('identity_sha256') != identity_sha: _refuse('summary.json: sha256 or identity differs')
    runs = [x['run'] for x in idl]
    with np.load(npz, allow_pickle=False) as z:
        if set(z.files) != {'%s|%s' % (r, f) for r in runs for f in ('ph_ref', 'rows')}: _refuse('ph_ref.npz members differ from %d runs x (ph_ref, rows)' % len(runs))
        arr = {r: dict(ph=np.asarray(z['%s|ph_ref' % r]), rows=np.asarray(z['%s|rows' % r])) for r in runs}
    for r, a in arr.items():
        if a['ph'].dtype != np.float32 or a['ph'].shape != (len(a['rows']), PC.NK, 2) or a['rows'].dtype != np.int64 or not np.isfinite(a['ph']).all(): _refuse('%s: malformed ph_ref' % r)
    return PhRef(arr, idl)


if __name__ == '__main__':
    if not __debug__ or sys.flags.optimize: print('PHREF_REFUSED assertions are disabled', flush=True); sys.exit(7)
    import torch
    nt = os.environ.get('SLURM_CPUS_PER_TASK', '')
    if not nt.isdigit(): print('PHREF_REFUSED not inside a Slurm job (SLURM_CPUS_PER_TASK unset)', flush=True); sys.exit(7)
    torch.set_num_threads(int(nt))
    if torch.get_num_threads() != int(nt): print('PHREF_REFUSED torch threads %d, expected %s' % (torch.get_num_threads(), nt), flush=True); sys.exit(7)
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=OUT); sys.exit(run(ap.parse_args().out))
