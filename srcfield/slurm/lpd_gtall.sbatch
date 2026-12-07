#!/bin/bash
# lpd_gtall.sbatch -- labels of every camera of the LPD clips (lpd/gt_tracks.py --allcam), CPU only, numpy only -> data/nvsynth/mt3sub/lpd/gt_allcam.npz (one file)
# To run: sbatch srcfield/slurm/lpd_gtall.sbatch      other modes: GTARGS="--depth gt.npz" sbatch --export=ALL ...   another set: LPD_SUB=... LPD_META=...
#SBATCH --job-name=lpd-gtall
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python $DW/srcfield/lpd/gt_tracks.py ${GTARGS:---allcam}
ls -la ${LPD_SUB:-$DW/data/nvsynth/mt3sub}/lpd/
