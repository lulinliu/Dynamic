#!/bin/bash
# corr_selftest.sbatch -- correction experiment (srcfield/corr), no generation needed: corr_eval.py --real-as-gen on the 449 NVIDIA clips.
# The 'generated' field is the REAL clip's DIS field, scored against the simulator. Checks the code end to end and gives the control numbers
# (how much the structured projection changes a real motion field). CPU only. Output: runs/corr-base/report_realgen/.
# To run:  sbatch srcfield/slurm/corr_selftest.sbatch
#SBATCH --job-name=corr-selftest
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
export PYTHONUNBUFFERED=1
"$PY" -I -u "$DW/srcfield/corr/corr_eval.py" --real-as-gen --gen "$DW/runs/corr-base"
echo CORR_SELFTEST_DONE
