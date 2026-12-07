#!/bin/bash
# lpd_nvx_cache.sbatch -- the LPD caches of the added NVIDIA set data/nvsynth/nvx (video shards 6-8, 2,700 runs, one camera each):
#   1. lpd/gt_tracks.py            -> nvx/lpd/gt.npz, gt_depth.npz, gt_allcam.npz, gt_allcam_depth.npz   (numpy only)
#   2. lpd/cache_feats.py          -> nvx/lpd/feat_h3ctx_l{19,29,39}.npy (27 MB per clip and layer, float32, never clipped), feat_rgb.npy, feat_vae.npy
# Existing outputs are skipped, so the job can be resubmitted. To run: sbatch srcfield/slurm/lpd_nvx_cache.sbatch
#SBATCH --job-name=lpd-nvx-cache
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
export LPD_SUB=$DW/data/nvsynth/nvx LPD_META=$DW/data/nvsynth/nvx/meta LPD_LIST=all_nv.txt PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=$LPD_SUB/lpd; mkdir -p "$O"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -e "$O/gt.npz" ] || "$PY" "$SF/lpd/gt_tracks.py"
[ -e "$O/gt_depth.npz" ] || "$PY" "$SF/lpd/gt_tracks.py" --depth gt.npz
[ -e "$O/gt_allcam.npz" ] || "$PY" "$SF/lpd/gt_tracks.py" --allcam
[ -e "$O/gt_allcam_depth.npz" ] || "$PY" "$SF/lpd/gt_tracks.py" --depth gt_allcam.npz
"$PY" "$SF/lpd/cache_feats.py" --out "$O" --layers "${LAYERS-19,29,39}" --layers-fut1 "" 
ls -la "$O"; cat "$O/feats.json" | cut -c1-1500
echo LPD_NVX_CACHE_DONE
