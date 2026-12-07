#!/bin/bash
# lpd_prep.sbatch -- LPD experiment E0, step 1 of 2: ground-truth tracks, frozen context features, then a 30-step smoke run of every variant.
#   1. lpd/gt_tracks.py   -> data/nvsynth/mt3sub/lpd/gt.npz            (numpy only, ~1 min)
#   2. lpd/cache_feats.py -> data/nvsynth/mt3sub/lpd/feat_*.npy        (H3 VAE + H3 transformer on ONE GPU; ~57 GB of features:
#                            h3ctx layers 9/19/29/39 and h3fut1 layers 19/39 at 9.2 GB each, rgb 2.2 GB, vae 0.2 GB)
#   3. lpd/train_dyn.py   30 steps on 64 clips for v1 / v2 / v3 (h3ctx) and for the vae / rgb / oracle sources -> runs/lpd-e0/_smoke/
# Existing outputs are skipped, so the job can be resubmitted. Other layers / context noise:  LAYERS=14,24,34,44 LAYERS_FUT1= sbatch ...
#   or  CTX_T=0.9 TAG=_t090 sbatch ...   V-JEPA 2 (optional, needs the model downloaded first):  VJEPA=/path/to/vjepa2-vitg-fpc64-384 sbatch ...
# To run:  sbatch srcfield/slurm/lpd_prep.sbatch
#SBATCH --job-name=lpd-prep
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -e "$DW/data/nvsynth/mt3sub/lpd/gt.npz" ] || "$PY" "$SF/lpd/gt_tracks.py"
if [ "${RECACHE_H3:-0}" = 1 ]; then rm -fv "$DW"/data/nvsynth/mt3sub/lpd/feat_h3*.npy "$DW"/data/nvsynth/mt3sub/lpd/feat_h3*.npy.tmp; fi   # H3 features only
"$PY" "$SF/lpd/cache_feats.py" --layers "${LAYERS-9,19,29,39}" --layers-fut1 "${LAYERS_FUT1-19,39}" --ctx-t "${CTX_T:-0.999}" --tag "${TAG:-}" --vjepa "${VJEPA:-}"
ls -la "$DW/data/nvsynth/mt3sub/lpd/"; cat "$DW/data/nvsynth/mt3sub/lpd/feats.json"
if [ -z "${TAG:-}" ] && [ "${SMOKE:-1}" = 1 ]; then
  rm -rf "$DW/runs/lpd-e0/_smoke"
  for v in v1 v2 v3; do "$PY" "$SF/lpd/train_dyn.py" --name smoke-h3ctx-$v --out "$DW/runs/lpd-e0/_smoke" --source h3ctx --layers 19,29,39 --variant $v --steps 30 --val-every 15 --limit 64; done
  for s in vae rgb oracle; do "$PY" "$SF/lpd/train_dyn.py" --name smoke-$s-v3 --out "$DW/runs/lpd-e0/_smoke" --source $s --variant v3 --steps 30 --val-every 15 --limit 64; done
  "$PY" "$SF/lpd/train_dyn.py" --name smoke-loso --out "$DW/runs/lpd-e0/_smoke" --source vae --variant v2 --split loso:billiards --steps 30 --val-every 15 --limit 64
  "$PY" "$SF/lpd/report.py" "$DW/runs/lpd-e0/_smoke"
fi
echo LPD_PREP_DONE
