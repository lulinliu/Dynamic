#!/bin/bash
# lpd_cache2.sbatch -- the two caches added on 2026-12-02 (1 GPU, ~1.5 h):
#   1. V-JEPA 2 ViT-g features of the context (cache_feats.py --vjepa ... --skip-h3 -> feat_vjepa.npy, 3.8 GB) + a 30-step E0 run on them
#   2. whole-clip VAE latents for R1 (cache_lat.py -> lat_full.npy, 2.1 GB)
# To run:  sbatch srcfield/slurm/lpd_cache2.sbatch
#SBATCH --job-name=lpd-cache2
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" "$SF/lpd/cache_feats.py" --vjepa "${VJEPA:-$DW/models/facebook__vjepa2-vitg-fpc64-384}" --skip-h3
[ -e "$DW/data/nvsynth/mt3sub/lpd/feat_vjepa.npy" ] || { echo "feat_vjepa.npy was not written"; exit 1; }
rm -rf "$DW/runs/_smoke_vjepa"; "$PY" "$SF/lpd/train_dyn.py" --name sm-vjepa-v3 --out "$DW/runs/_smoke_vjepa" --source vjepa --variant v3 --steps 30 --val-every 15 --limit 64
"$PY" "$SF/lpd/cache_lat.py"
ls -la "$DW/data/nvsynth/mt3sub/lpd/"; cat "$DW/data/nvsynth/mt3sub/lpd/feats.json" | tr -d '\n' | cut -c1-3000; echo
echo LPD_CACHE2_DONE
