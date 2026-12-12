#!/bin/bash
# lpd_nv30_simgt.sbatch -- simulator-GT labels (all 4 cameras) of the runs in RUNSFILE for a set with its own time mapping (simgt_labels.py takes
# the clip frames from the set's time.json), from the LOCAL segmentation tars only (NV_LOCAL_ONLY=1: no network request at all). CPU, 18 processes.
# Phase 1: 2 runs of two scenes into a scratch dir + a check of the content frames; phase 2: everything -> <set>/simgt_allcam/.
# To run: DSTSET=nvx30 META=nvx/meta RUNSFILE=runs_s6.txt LOGD=_log_s6 SEG=/scratch/user/zzh021015_tamu.edu/nvseg sbatch --export=ALL --job-name=lpd-nv30-simgt-x6 srcfield/slurm/lpd_nv30_simgt.sbatch
#SBATCH --job-name=lpd-nv30-simgt
#SBATCH --cpus-per-task=18
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; N=$DW/data/nvsynth; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${DSTSET:?DSTSET}" "${META:?META}" "${RUNSFILE:?RUNSFILE}" "${SEG:?SEG}"; S=$N/$DSTSET
export SEG_LOCAL=$SEG NV_LOCAL_ONLY=1 NV_META=$N/$META NV_SET=$S PYTHONUNBUFFERED=1
SM=$S/_smoke_simgt_$SLURM_JOB_ID; mkdir -p "$SM"
{ grep '^billiards_' "$S/$RUNSFILE" | head -2; grep '^dominoes_' "$S/$RUNSFILE" | head -2; } > "$SM/runs.txt"
NV_RUNS=$SM/runs.txt NV_SIMGT_OUT=$SM/out NV_SIMGT_LOG=_log "$PY" -I -B "$DW/probe_prep/scripts/simgt_labels.py" billiards dominoes
"$PY" -I -B - "$SM" "$S" <<'PYEOF'
import sys, json, glob, numpy as np
sm, root = sys.argv[1], sys.argv[2]; src = json.load(open(root + '/time.json'))['src']; tf = lambda k: 17 * (k // 5) + [0, 4, 8, 12, 16][k % 5]
fs = sorted(glob.glob(sm + '/out/*.npz')); assert len(fs) == 4, fs
for f in fs:
    z = np.load(f); cams = sorted(set(k.split('|')[0] for k in z.files))
    for c in cams: assert [int(x) for x in z[c + '|cf']] == [src[tf(k)] for k in range(32)] and z[c + '|v'].shape == (31, 252, 2), (f, c)
    print('smoke labels', f.split('/')[-1], cams, 'moving tokens', {c: int(z[c + '|m'].sum()) for c in cams})
print('SIMGT_SMOKE_OK')
PYEOF
case "$SM" in "$S"/_smoke_simgt_[0-9]*) rm -rf "$SM";; esac
NV_RUNS=$S/$RUNSFILE NV_SIMGT_OUT=$S/simgt_allcam NV_SIMGT_LOG=${LOGD:-_log} "$PY" -I -B "$DW/probe_prep/scripts/simgt_labels.py"
n=$(wc -l < "$S/$RUNSFILE"); k=0; while read -r r; do [ -e "$S/simgt_allcam/nv_$r.npz" ] && k=$((k + 1)); done < "$S/$RUNSFILE"
echo "NV30_SIMGT $DSTSET $RUNSFILE labelled $k of $n runs"; [ "$k" = "$n" ]
