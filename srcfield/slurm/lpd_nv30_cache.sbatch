#!/bin/bash
# lpd_nv30_cache.sbatch -- the GPU caches of a set: cache_feats.py (rgb, vae, H3 context features of layers 19/29/39: 27 MB per clip and layer,
# float32, never clipped) and, with LAT=1, cache_lat.py (lat_full.npy, for sample.py). Phase 1: 2 clips, layer 19, into a scratch dir; phase 2: all.
# To run: DSTSET=mt3sub30 LAT=1 sbatch --export=ALL --job-name=lpd-nv30-cache-m srcfield/slurm/lpd_nv30_cache.sbatch
#SBATCH --job-name=lpd-nv30-cache
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; N=$DW/data/nvsynth; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${DSTSET:?DSTSET}"
export LPD_SUB=$N/$DSTSET PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; O=$LPD_SUB/lpd
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -e "$O/feat_h3ctx_l39.npy" ]; then
  SM=$O/_smoke_$SLURM_JOB_ID; mkdir -p "$SM"; cp "$O/gt.npz" "$SM/"
  "$PY" "$SF/lpd/cache_feats.py" --out "$SM" --layers 19 --layers-fut1 "" --limit 2 > "$SM/log.txt" 2>&1 || { echo "CACHE SMOKE FAILED"; tail -30 "$SM/log.txt"; exit 4; }
  grep -h "wrote" "$SM/log.txt" | cut -c1-200; [ -e "$SM/feat_h3ctx_l19.npy" ] || { echo "CACHE SMOKE: no feature file"; exit 4; }
  case "$SM" in "$O"/_smoke_[0-9]*) rm -rf "$SM";; esac; echo CACHE_SMOKE_OK
fi
"$PY" "$SF/lpd/cache_feats.py" --out "$O" --layers 19,29,39 --layers-fut1 ""
[ "${LAT:-0}" = 1 ] && "$PY" "$SF/lpd/cache_lat.py" --out "$O"
ls -la "$O"; cut -c1-1500 "$O/feats.json"; echo "NV30_CACHE_DONE $DSTSET"
