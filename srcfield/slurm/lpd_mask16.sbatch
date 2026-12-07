#!/bin/bash
# lpd_mask16.sbatch -- per-pixel body map of every clip at clip frame 16 (lpd/mask16.py), CPU only, ONE output file <set>/lpd/mask16.npz.
# SEG_LOCAL = the directory (or several, ':'-separated) that holds segmentation/<scene>/*.tar; LPD_SUB / LPD_META select another set (default mt3sub).
# To run: sbatch --export=ALL,SEG_LOCAL=<dir> srcfield/slurm/lpd_mask16.sbatch
#SBATCH --job-name=lpd-mask16
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python $DW/srcfield/lpd/mask16.py
