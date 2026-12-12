#!/bin/bash
# lpd_nv30_clips.sbatch -- cut the clips of an existing NVIDIA set again with the time mapping the destination set declares
# (probe_prep/scripts/nv_reclip.py; nvtime.py --init must have been run for the destination). CPU. Phase 1: 4 clips + a decode check; phase 2: all.
# To run: SRCSET=mt3sub DSTSET=mt3sub30 DIS=1 sbatch --export=ALL --job-name=lpd-nv30-clips-m srcfield/slurm/lpd_nv30_clips.sbatch
#SBATCH --job-name=lpd-nv30-clips
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; N=$DW/data/nvsynth; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${SRCSET:?SRCSET}" "${DSTSET:?DSTSET}"; D=""; [ "${DIS:-0}" = 1 ] && D="--dis"
export PYTHONUNBUFFERED=1
"$PY" -I -B "$DW/probe_prep/scripts/nv_reclip.py" "$N/$SRCSET" "$N/$DSTSET" $D --procs 4 --limit 4
"$PY" -I -B - "$N/$DSTSET" <<'PYEOF'
import sys, json, av
root = sys.argv[1]; rows = [json.loads(l) for l in open(root + '/manifest.jsonl')][:4]; src = json.load(open(root + '/time.json'))['src']
for r in rows:
    c = av.open('%s/%s' % (root, r['mp4'])); s = c.streams.video[0]; w, h, fps = s.width, s.height, float(s.average_rate); n = sum(1 for _ in c.decode(video=0)); c.close()
    assert n == 107 and (w, h) == (672, 384) and abs(fps - r['fps']) < 1e-6 and r['src_frames'] == src, (r['stem'], n, w, h, fps)
    print('smoke clip', r['stem'], r['camera'], 'frames', n, 'fps', fps, 'source frames', r['src_frames'][:3], '...', r['src_frames'][16], '...', r['src_frames'][-1])
print('RECLIP_SMOKE_OK')
PYEOF
"$PY" -I -B "$DW/probe_prep/scripts/nv_reclip.py" "$N/$SRCSET" "$N/$DSTSET" $D --procs 16
ls "$N/$DSTSET/clips" | wc -l; du -sh "$N/$DSTSET/clips"
