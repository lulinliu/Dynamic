#!/bin/bash
# lpd_viz.sbatch -- side-by-side videos of sampled arms for a web page (lpd/viz_videos.py): VAE decode on one GPU, a few mp4 files.
# To run: VOUT=_viz1 SCENES=billiards,towers NCLIP=2 ARMS="arm=label,arm=label" sbatch --export=ALL srcfield/slurm/lpd_viz.sbatch
#SBATCH --job-name=lpd-viz
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; : "${VOUT:?VOUT}" "${SCENES:?SCENES}" "${ARMS:?ARMS}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python $DW/srcfield/lpd/viz_videos.py $DW/runs/lpd-s1/$VOUT "$SCENES" ${NCLIP:-2} "$ARMS"
