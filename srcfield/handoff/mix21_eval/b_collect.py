#!/usr/bin/env python3
"""b_collect.py GEN_DIR OUT_JSON -- session 4, mix21_eval part B: summary of the generation records written by b_gen.py (standard library + numpy;
reads only rec.json / shard json of GEN_DIR and the 198 names of the descriptions). No video, mask or test-side file is read.
Per sample: present, rec + protocol file, pairing with 1723994 (name, conditioning sha, frames17, noise w1 / w2 required; prefix rows equal or max
|diff|), 150 distinct frames, protocol indices 18..166, flags 'A' in both windows, guard reads only conditioning clips; per shard: done / failed,
checkpoint sha, encoder identity, peak memory. Exit 0 complete and consistent; 1 otherwise."""
import os, sys, json, csv, glob
import numpy as np
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); DESC = DW + '/data/physiq/physics-IQ-benchmark/descriptions/best_practice/descriptions_base.csv'
FLAGS_A = dict(matmul_tf32=False, cudnn_tf32=True, cudnn_deterministic=True, cudnn_benchmark=False)


def main(gdir, out):
    names = {}
    for r in csv.DictReader(open(DESC, newline='')):
        sid = int(r['scenario'][:4])
        if sid <= 198: names[sid] = r['generated_video_name']
    assert len(names) == 198
    shards = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(gdir, 'shard_*.json')))]
    S = dict(gen_dir=os.path.relpath(gdir, DW), shards=[dict(job=s['job'], shard=s['shard'], done=len(s['done']), failed=s['failed'], peak_gib=s['peak_gib'], sec=s['sec'], guard_refused=s['guard_refused']) for s in shards],
             ckpt_sha256=sorted({s['model'].get('ckpt_sha256') or '-' for s in shards}), encoder_identity=sorted({s['encoder_identity_sha256'] for s in shards}),
             self_sha256=sorted({s['self_sha256'] for s in shards}), arm=sorted({s['arm'] for s in shards}))
    per, problems = [], []
    for sid in sorted(names):
        rp = os.path.join(gdir, 'items', '%04d' % sid, 'rec.json'); pp = os.path.join(gdir, 'proto', names[sid])
        if not (os.path.exists(rp) and os.path.exists(pp)): per.append(dict(sid=sid, status='missing')); problems.append('missing %04d' % sid); continue
        r = json.load(open(rp)); p = r['pair_1723994']
        ok = dict(name=r['name'] == names[sid], pair_required=all(p[k] for k in ('name', 'cond_sha256', 'frames17_w1', 'noise_w1', 'noise_w2')), frames_150=r['frames_distinct'] == 150,
                  proto_idx=r['proto_info']['idx_first'] == 18 and r['proto_info']['idx_last'] == 166 and r['proto_info']['n_repeated'] == 0,
                  flags=r['w1']['flags'] == FLAGS_A and r['w2']['flags'] == FLAGS_A, guard=all('/split-videos/conditioning/30FPS/' in x for x in r['guard_physiq_reads']))
        bad = [k for k, v in ok.items() if not v]
        if bad: problems.append('%04d: %s' % (sid, bad))
        per.append(dict(sid=sid, status='ok' if not bad else 'inconsistent', bad=bad, rows_w1_sha_equal=p['rows_w1_sha_equal'], rows_w1_max_abs_diff=p['rows_w1_max_abs_diff'],
                        seam=r['boundary']['seam_mae_w2first_vs_w1last'], median_step=r['boundary']['median_step_gen'], sec=r['sec'], proto_sha256=r['proto_sha256']))
    okp = [x for x in per if x['status'] == 'ok']
    S.update(n_ok=len(okp), n_missing=sum(x['status'] == 'missing' for x in per), n_inconsistent=sum(x['status'] == 'inconsistent' for x in per), problems=problems[:40],
             rows_w1_sha_equal=sum(bool(x['rows_w1_sha_equal']) for x in okp), rows_w1_max_abs_diff_max=max([x['rows_w1_max_abs_diff'] for x in okp], default=None),
             seam_median=float(np.median([x['seam'] for x in okp])) if okp else None, median_gen_step_median=float(np.median([x['median_step'] for x in okp])) if okp else None,
             sec_median=float(np.median([x['sec'] for x in okp])) if okp else None, per_sample=per)
    json.dump(S, open(out, 'w'), indent=1)
    print('B_COLLECT ok %d / 198, missing %d, inconsistent %d; prefix rows sha equal to 1723994 %d, max |diff| %s; seam median %s; ckpt %s; failed shards entries %d'
          % (S['n_ok'], S['n_missing'], S['n_inconsistent'], S['rows_w1_sha_equal'], S['rows_w1_max_abs_diff_max'], S['seam_median'], S['ckpt_sha256'], sum(len(s['failed']) for s in S['shards'])), flush=True)
    return 0 if S['n_ok'] == 198 and len(S['ckpt_sha256']) == 1 and len(S['encoder_identity']) == 1 else 1


if __name__ == '__main__': sys.exit(main(sys.argv[1], sys.argv[2]))
