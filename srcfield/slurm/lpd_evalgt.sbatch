#!/bin/bash
# GT-mask evaluation of generated videos (lpd/eval_gt.py; no optical flow). Builds <set>/lpd/maskseq_test.npz first when it is missing (lpd/maskseq.py).
# To run: NAME=s1-main ARMS=base,ctrl,... SEG=<dir with segmentation/> [LPD_SUB=<DW>/data/nvsynth/mt3sub30 LPD_S1=<DW>/runs/lpd-s1-30] sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-evalgt-<NAME> srcfield/slurm/lpd_evalgt.sbatch
#SBATCH --job-name=lpd-evalgt
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${NAME:?NAME}" "${ARMS:?ARMS}"; export LPD_SUB=${LPD_SUB:-$DW/data/nvsynth/mt3sub} LPD_META=${LPD_META:-$DW/data/nvsynth/meta} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
if [ ! -e "$LPD_SUB/lpd/maskseq_test.npz" ]; then
  : "${SEG:?SEG (segmentation shards) is needed to build maskseq_test.npz}"; export SEG_LOCAL=$SEG
  MASKSEQ_LIMIT=3 "$PY" -I -B "$SF/lpd/maskseq.py" | tail -3 || { echo "MASKSEQ SMOKE FAILED"; exit 4; }
  "$PY" -I -B "$SF/lpd/maskseq.py" | tail -12 || { echo "MASKSEQ FAILED"; exit 4; }
fi
[ -e "$LPD_SUB/lpd/maskseq_test.npz" ] || { echo "no maskseq_test.npz"; exit 4; }
nvidia-smi -L
EVALGT_LIMIT=2 "$PY" "$SF/lpd/eval_gt.py" sm "$ARMS" 2>&1 | tail -30 | cut -c1-300; rc=${PIPESTATUS[0]}; [ $rc -ne 0 ] && { echo "SMOKE FAILED rc=$rc"; exit 4; }
echo "SMOKE_OK $NAME"
"$PY" "$SF/lpd/eval_gt.py" "$NAME" "$ARMS" 2>&1 | grep -v "^\[..:..:..\] clip " ; rc=${PIPESTATUS[0]}
echo "LPD_EVALGT_DONE $NAME rc=$rc"; exit $rc
