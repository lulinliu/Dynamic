#!/bin/bash
# lpd_wisa_cache.sbatch -- LPD caches for a set of real-video clips, 1 GPU:
#   lpd/cache_wisa.py runs the UNMODIFIED lpd/cache_feats.py ('ctx' mode, layers 19/29/39, t = 0.999, empty prompt) and lpd/cache_lat.py on
#   <root>/clips -> <root>/lpd/{stems.json, feat_h3ctx_l19/29/39.npy (27 MB per clip each, float32), feat_vae.npy, feat_rgb.npy, lat_full.npy, feats.json}
# The set: LPD_WISA_ROOT (default data/wisa: the first 157 WISA clips) and LPD_WISA_SET (default wisa_set.jsonl). Others (2026-12-06):
#   data/wisa/x2 (the second WISA set), data/physiq with LPD_WISA_SET=piq_set.jsonl (Physics-IQ, test only).
# Existing outputs are skipped (resubmit to continue). Speed: the 2,700 NVIDIA clips took 74 min.
# Phase 1 (only when nothing is cached yet): --limit 2 into runs/_smoke_wisa/j<jobid> (removed on success). Phase 2: the set.
# To run:  [LPD_WISA_ROOT=... LPD_WISA_SET=...] sbatch --export=ALL srcfield/slurm/lpd_wisa_cache.sbatch
#SBATCH --job-name=lpd-wisa-cache
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; R=${LPD_WISA_ROOT:-$DW/data/wisa}; SM=$DW/runs/_smoke_wisa/j$SLURM_JOB_ID
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -e "$R/lpd/feats.json" ]; then
  "$PY" -I -u "$SF/lpd/cache_wisa.py" --limit 2 --out "$SM"; [ -s "$SM/feat_h3ctx_l39.npy" ] && [ -s "$SM/lat_full.npy" ] || { echo "SMOKE FAILED"; exit 1; }
  case "$SM" in "$DW"/runs/_smoke_wisa/j[0-9]*) rm -rf "$SM";; esac; echo SMOKE_OK
fi
"$PY" -I -u "$SF/lpd/cache_wisa.py" ${EXTRA:-}
ls -la "$R/lpd/"; tr -d '\n' < "$R/lpd/feats.json" | cut -c1-3000; echo
echo LPD_WISA_CACHE_DONE
