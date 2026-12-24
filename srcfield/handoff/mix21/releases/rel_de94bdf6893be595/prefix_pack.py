#!/usr/bin/env python3
"""mix21/prefix_pack.py -- session 1 (2026-12-20): CPU job. For a selected list (qc_select.py output) writes one caption batch for session 2
per runs/mix21/CONTRACT.md (v1, sha256 ec7a5355...) and the prefix-only DIS state of every sample:
  <batch>/prefix/shard_<NNN>.npy  uint8 (N, 17, 384, 672, 3): clip frames 0..16, decoded twice (traced reader h_prefix_r2_core.decode_traced at
                                   the stream's own rate + an independent full decode), byte-equal or the sample is dropped with its reason
  <batch>/candidates.jsonl (+ .sha256) rows of the contract (id, domain, shard, row, prefix_sha256, n_frames, height, width, clip_fps,
                                   frame_times_s, visible_meta) -- no source name, label, caption or physics field
  <batch>/private/keys.jsonl       id -> internal key, clip path, clip sha256, decoder read-ahead (session 1 only; not in the contract)
  <batch>/private/state_<NNN>.npz  prefix_dis.state_of per sample: q, kin_raw, carrier_b0, ph_ref, tokens, motion (concatenated + offsets)
Storage guard: before writing, the batch size is estimated (N x 13.16 MB + 5 %) and refused unless the project keeps >= 700 GB free after it
and the mix21 tree stays under its 1e12-byte cap; re-checked every shard (hard stop).
Usage: prefix_pack.py <selected.jsonl> <batch dir (new)> <batch name>"""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, time, hashlib, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))
for _p in (HERE, DW + '/srcfield/handoff/session5_state', DW + '/srcfield/lpd'):
    if _p not in sys.path: sys.path.insert(0, _p)
import prefix_dis as PD
NPRE, H, W, SHARD = 17, 384, 672, 64
CAP = 10 ** 12; KEEP = 700 * 10 ** 9; MIX = DW + '/runs/mix21'
CONTRACT_SHA = 'ec7a53559a463a063d6c91a83bf6d0f090aedb32d842b0a7c6eabdb34fb1e3b5'


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def project_free():
    o = subprocess.run(['lfs', 'quota', '-p', '10016', '/scratch'], capture_output=True, text=True, check=True).stdout.splitlines()[2].split()
    return (int(o[2].rstrip('*')) - int(o[1].rstrip('*'))) * 1024


def tree_bytes(root):
    t = 0
    for dp, dn, fn in os.walk(root):
        for f in fn:
            try: t += os.lstat(os.path.join(dp, f)).st_blocks * 512
            except OSError: pass
    return t


def guard(need):
    free, used = project_free(), tree_bytes(MIX)
    if free - need < KEEP: raise SystemExit('STORAGE_STOP project free %d - need %d < 700 GB' % (free, need))
    if used + need > CAP: raise SystemExit('STORAGE_STOP mix21 %d + need %d > 1e12' % (used, need))
    return dict(project_free=free, mix21_bytes=used, need=need)


def read_prefix(path):
    import av, h_prefix_r2_core as R2
    with av.open(path) as c:
        rate = c.streams.video[0].average_rate; fr, tr = R2.decode_traced(c, NPRE, rate)
    n, fr2 = 0, []
    with av.open(path) as c:
        for f in c.decode(video=0):
            if n < NPRE: fr2.append(f.to_ndarray(format='rgb24'))
            n += 1
    fr2 = np.stack(fr2)
    if fr.shape != (NPRE, H, W, 3) or not np.array_equal(fr, fr2): raise ValueError('the two prefix readers differ or wrong shape %s' % (fr.shape,))
    return fr, dict(rate=str(rate), frames_total=n, max_packet_frame=tr['max_packet_frame'], packets_beyond_prefix=len(tr['packets_beyond_prefix']))


def main(sel_path, out, batch):
    assert os.environ.get('SLURM_JOB_ID'), 'compute node only'
    assert sha_file(MIX + '/CONTRACT.md') == CONTRACT_SHA, 'CONTRACT.md changed'
    sel = [json.loads(l) for l in open(sel_path) if l.strip()]; ids = [s['id'] for s in sel]; assert len(set(ids)) == len(ids), 'duplicate ids'
    if os.path.lexists(out): raise SystemExit('output exists')
    g0 = guard(int(len(sel) * NPRE * H * W * 3 * 1.05)); print('PACK_GUARD', json.dumps(g0), flush=True)
    par, hsha = PD.load_head(sha=os.environ.get('MIX21_PHREF_SUMMARY_SHA') or None)
    os.makedirs(out + '/prefix'); os.makedirs(out + '/private'); rows, keys, drop = [], [], []; t0 = time.time()
    for si in range(0, len(sel), SHARD):
        if si: guard(int((len(sel) - si) * NPRE * H * W * 3 * 1.05))
        part = sel[si:si + SHARD]; arr, st = [], []; k = si // SHARD; name = 'prefix/shard_%03d.npy' % k
        for s in part:
            try: fr, meta = read_prefix(os.path.join(DW, s['clip']))
            except Exception as e: drop.append(dict(id=s['id'], why='%s: %s' % (type(e).__name__, str(e)[:200]))); continue
            b = PD.state_of(fr, par); r = len(arr); arr.append(fr); fps = float(s['clip_fps'])
            rows.append(dict(id=s['id'], domain=s['domain'], shard=name, row=r, prefix_sha256=hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest(), n_frames=NPRE,
                             height=H, width=W, clip_fps=fps, frame_times_s=[round(i / fps, 4) for i in range(NPRE)],
                             visible_meta=({'render': '3D CG', 'camera': 'static'} if s['domain'] == 'nv' else {})))
            keys.append(dict(id=s['id'], key=s['key'], clip=s['clip'], clip_sha256=sha_file(os.path.join(DW, s['clip'])), shard=name, row=r, decode=meta, B=b['B'], hist_valid_share=b['hist_valid_share']))
            st.append(b)
        if not arr: continue
        A = np.stack(arr); tmp = os.path.join(out, name + '.tmp.npy'); np.save(tmp, A); os.replace(tmp, os.path.join(out, name))
        if os.environ.get('MIX21_REVIEW_JPG') == '1':                                                # small review strips (frames 0, 8, 16 at 336 x 192) for the pilot only
            import cv2
            os.makedirs(out + '/private/review', exist_ok=True)
            for rr, fr_ in zip(rows[-len(arr):], arr):
                strip = np.concatenate([cv2.resize(fr_[t], (336, 192), interpolation=cv2.INTER_AREA) for t in (0, 8, 16)], 1)
                cv2.imwrite(out + '/private/review/%s.jpg' % rr['id'], cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        off = np.cumsum([0] + [x['B'] for x in st]).astype(np.int64); cat = lambda key, shp: np.concatenate([x[key] for x in st], 0) if off[-1] else np.zeros(shp, np.float32)
        np.savez(os.path.join(out, 'private/state_%03d.npz' % k), offsets=off, q=cat('q', (0, 2)), kin_raw=cat('kin_raw', (0, 10)), carrier_b0=cat('carrier_b0', (0,)).astype(np.int64),
                 ph_ref=cat('ph_ref', (0, 28, 2)), tokens=cat('tokens', (0,)).astype(np.int64), motion=cat('motion', (0,)), glob_hist=np.stack([x['glob_hist'] for x in st]),
                 ids=np.array([r['id'] for r in rows[-len(st):]]))
        print('PACK shard %d: %d samples  (%.0fs)' % (k, len(arr), time.time() - t0), flush=True)
    with open(out + '/candidates.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    open(out + '/candidates.sha256', 'w').write('%s  candidates.jsonl\n' % sha_file(out + '/candidates.jsonl'))
    with open(out + '/private/keys.jsonl', 'w') as f:
        for r in keys: f.write(json.dumps(r) + '\n')
    rec = dict(batch=batch, n=len(rows), dropped=drop, by_domain={d: sum(1 for r in rows if r['domain'] == d) for d in ('nv', 'wisa')},
               zero_body={d: sum(1 for r, kk in zip(rows, keys) if r['domain'] == d and kk['B'] == 0) for d in ('nv', 'wisa')}, phref_summary_sha256=hsha,
               contract_sha256=CONTRACT_SHA, bytes=tree_bytes(out), guard_start=g0, sec=round(time.time() - t0, 1), job=os.environ.get('SLURM_JOB_ID'))
    json.dump(rec, open(out + '/private/pack.json', 'w'), indent=1)
    print('PACK_DONE', json.dumps({k: v for k, v in rec.items() if k != 'dropped'}), 'dropped', len(drop), flush=True); return 0 if not drop else 8


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:4]))
