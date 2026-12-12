#!/bin/bash
# lpd_nv30_qa.sbatch -- lpd/qa_nv30.py: the re-cut set against the legacy one (frames, labels, features). CPU.
# To run: OLDSET=mt3sub NEWSET=mt3sub30 META=meta sbatch --export=ALL --job-name=lpd-nv30-qa-m srcfield/slurm/lpd_nv30_qa.sbatch
#SBATCH --job-name=lpd-nv30-qa
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python -I -B $DW/srcfield/lpd/qa_nv30.py "${OLDSET:?}" "${NEWSET:?}" "${META:?}"
