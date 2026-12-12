#!/bin/bash
# lpd_montage.sbatch -- stills from the sampling sheets of several arms (lpd/montage.py), CPU only, a few PNGs -> runs/lpd-s1/_montage/
# To run: sbatch --export=ALL,ARMS=a,b,c,CELLS=0,1 srcfield/slurm/lpd_montage.sbatch
#SBATCH --job-name=lpd-montage
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World
export LPD_S1=${LPD_S1:-$DW/runs/lpd-s1}
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python $DW/srcfield/lpd/montage.py $LPD_S1/${MOUT:-_montage} "$ARMS" "$CELLS" ${FRAMES:-16,30,50,70,90,106}
