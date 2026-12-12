#!/bin/bash
# lpd_nv30_lat.sbatch -- lat_full.npy (clean VAE latents of the WHOLE clip, every clip of gt.npz) of a set: lpd/cache_lat.py with LPD_SUB. GPU.
# Needs feat_vae.npy of the set (cache_feats.py), against which the context rows are checked. An existing file is skipped.
# To run: DSTSET=nvx30 sbatch --export=ALL --job-name=lpd-nv30-lat-x srcfield/slurm/lpd_nv30_lat.sbatch
#SBATCH --job-name=lpd-nv30-lat
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
export LPD_SUB=$DW/data/nvsynth/${DSTSET:?DSTSET} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" "$DW/srcfield/lpd/cache_lat.py" --out "$LPD_SUB/lpd"
ls -la "$LPD_SUB/lpd/lat_full.npy"; echo "NV30_LAT_DONE $DSTSET"
