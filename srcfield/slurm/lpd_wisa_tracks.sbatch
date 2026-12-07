#!/bin/bash
# lpd_wisa_tracks.sbatch -- pseudo ground truth for a set of real-video clips (CPU only): lpd/wisa_tracks.py, chained DIS flow with a
# forward-backward check -> <root>/lpd/tracks.npz (dense Lagrangian displacement per token of frame 16, valid masks, context history,
# global motion) + tracks_qa.json. An existing tracks.npz is kept (delete it to recompute).
# The set: LPD_WISA_ROOT (default data/wisa: the first 157 WISA clips) and LPD_WISA_SET (default wisa_set.jsonl). Others (2026-12-06):
#   data/wisa/x2 (the second WISA set), data/physiq with LPD_WISA_SET=piq_set.jsonl (Physics-IQ, test only).
# Phase 1: --limit 2 into runs/_smoke_wisa/j<jobid> (removed on success). Phase 2: the set.
# To run:  [LPD_WISA_ROOT=... LPD_WISA_SET=...] sbatch --export=ALL srcfield/slurm/lpd_wisa_tracks.sbatch
#SBATCH --job-name=lpd-wisa-tracks
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1; R=${LPD_WISA_ROOT:-$DW/data/wisa}; SM=$DW/runs/_smoke_wisa/j$SLURM_JOB_ID
if [ ! -e "$R/lpd/tracks.npz" ]; then
  "$PY" -I -u "$DW/srcfield/lpd/wisa_tracks.py" --limit 2 --out "$SM"; [ -s "$SM/tracks.npz" ] || { echo "SMOKE FAILED"; exit 1; }
  case "$SM" in "$DW"/runs/_smoke_wisa/j[0-9]*) rm -rf "$SM";; esac; echo SMOKE_OK
fi
"$PY" -I -u "$DW/srcfield/lpd/wisa_tracks.py" ${EXTRA:-}
ls -la "$R/lpd/"
echo LPD_WISA_TRACKS_DONE
