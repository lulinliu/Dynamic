#!/bin/bash
# lpd_piq_pred.sbatch -- the PREDICTED state field of the Physics-IQ clips (lpd/piq_pred.py): a real-video state model -> runs/lpd-piq/<OUT>.npz
# To run: CK=<DW>/runs/lpd-obj/id30-obj-h3ctx-hist-wnat-abd-only/ckpt.pt OUTN=pred_nat THRS=0,0.5,1 sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 srcfield/slurm/lpd_piq_pred.sbatch
#SBATCH --job-name=lpd-piq-pred
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; : "${CK:?CK}" "${OUTN:?OUTN}"; mkdir -p "$DW/runs/lpd-piq"
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python -I -u -B "$DW/srcfield/lpd/piq_pred.py" "$CK" "${ROOT:-$DW/data/physiq/nat}" "$DW/runs/lpd-piq/$OUTN.npz" "${THRS:-0}" 2>&1 | grep -v "^WISA\|Warning" ; rc=${PIPESTATUS[0]}
echo "LPD_PIQ_PRED_DONE $OUTN rc=$rc"; exit $rc
