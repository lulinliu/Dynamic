#!/bin/bash
# lpd_piq_clips.sbatch -- Physics-IQ (take-1 Verified, take-2 original) -> clips in the LPD format, clip frame 16 = the switch frame
# (probe_prep/scripts/piq_clips.py) -> data/physiq/clips/ (396), data/physiq/piq_set.jsonl. TEST-ONLY domain. CPU only.
# Phase 1: 3 pairs into runs/_smoke_piq/j<jobid> (removed on success). Phase 2: all 198 pairs (finished clips are not re-encoded).
# To run: sbatch srcfield/slurm/lpd_piq_clips.sbatch
#SBATCH --job-name=lpd-piq-clips
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; SM=$DW/runs/_smoke_piq/j$SLURM_JOB_ID
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -I -u "$DW/probe_prep/scripts/piq_clips.py" --limit 3 --root "$SM"
[ "$(ls "$SM/clips" | wc -l)" -eq 6 ] && [ "$(wc -l < "$SM/piq_set.jsonl")" -eq 6 ] || { echo "SMOKE FAILED"; exit 1; }
case "$SM" in "$DW"/runs/_smoke_piq/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_piq" 2>/dev/null || true; echo SMOKE_OK
"$PY" -I -u "$DW/probe_prep/scripts/piq_clips.py"
wc -l "$DW/data/physiq/piq_set.jsonl"; ls "$DW/data/physiq/clips" | wc -l; du -sh "$DW/data/physiq/clips"
echo LPD_PIQ_CLIPS_DONE
