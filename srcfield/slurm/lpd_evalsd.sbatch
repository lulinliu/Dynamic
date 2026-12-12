#!/bin/bash
# State determinism: eval_gt.py in dump mode on the SAME arm sampled with several noise seeds (per (body, frame): error, match quality and the matched offset per seed).
# No smoke phase (the run ends with eval_gt's own self-check: real 0 / found 1, shift16 0.5). -> runs/lpd-evalgt/_sd30/tasks_<NAME>.npz + one annotated still per scene.
# To run: NAME=sd-base-o0-h0 ARMS=lpd-sd30/k1o0/base,lpd-sd30/k2o0/base,lpd-sd30/k3o0/base,lpd-s1-30/base EVALGT_STRIDE=2 EVALGT_OFF=0 sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-evalsd-<..> srcfield/slurm/lpd_evalsd.sbatch
#SBATCH --job-name=lpd-evalsd
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${NAME:?NAME}" "${ARMS:?ARMS}"; export LPD_SUB=${LPD_SUB:-$DW/data/nvsynth/mt3sub30} LPD_META=${LPD_META:-$DW/data/nvsynth/meta} LPD_S1=${LPD_S1:-$DW/runs} EVALGT_DUMP=${EVALGT_DUMP:-$DW/runs/lpd-evalgt/_sd30/$NAME} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
"$PY" "$SF/lpd/eval_gt.py" "$NAME" "$ARMS" 2>&1 | cut -c1-400; rc=${PIPESTATUS[0]}
echo "LPD_EVALSD_DONE $NAME rc=$rc"; exit $rc
