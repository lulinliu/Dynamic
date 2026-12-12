#!/bin/bash
# lpd_diag_dstate_pred.sbatch -- CPU: per test clip, the bodies the in-DiT state moves against the truth (lpd/diag_dstate_pred.py; prints only). PRED=<runs/lpd-dstate/<name>/pred_test.npz>
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python /scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/lpd/diag_dstate_pred.py "$PRED"
