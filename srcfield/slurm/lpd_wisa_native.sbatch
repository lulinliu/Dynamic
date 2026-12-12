#!/bin/bash
# lpd_wisa_native.sbatch -- the WISA clips of both selections again WITHOUT frame-rate resampling (probe_prep/scripts/wisa_clips_native.py):
# constant source stride, the clip's own frame rate, frame 16 = the same source frame as before -> data/wisa/nat/{a,b,c}/{clips,wisa_set.jsonl},
# data/wisa/nat/{wisa_set.jsonl,left_out.jsonl}. CPU only (4K decode). Phase 1: a few clips of every kind into runs/_smoke_wnat/j<jobid>.
# To run: sbatch srcfield/slurm/lpd_wisa_native.sbatch
#SBATCH --job-name=lpd-wisa-native
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; SM=$DW/runs/_smoke_wnat/j$SLURM_JOB_ID
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -I -u "$DW/probe_prep/scripts/wisa_clips_native.py" --limit 2 --root "$SM"
[ -s "$SM/wisa_set.jsonl" ] && [ "$(ls "$SM"/a/clips "$SM"/b/clips "$SM"/c/clips | grep -c mp4)" -eq "$(wc -l < "$SM/wisa_set.jsonl")" ] || { echo "SMOKE FAILED"; exit 1; }
case "$SM" in "$DW"/runs/_smoke_wnat/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_wnat" 2>/dev/null || true; echo SMOKE_OK
"$PY" -I -u "$DW/probe_prep/scripts/wisa_clips_native.py"
wc -l "$DW"/data/wisa/nat/*.jsonl "$DW"/data/wisa/nat/?/wisa_set.jsonl; du -sh "$DW/data/wisa/nat"
echo LPD_WISA_NATIVE_DONE
