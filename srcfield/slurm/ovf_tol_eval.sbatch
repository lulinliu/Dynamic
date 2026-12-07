#!/bin/bash
# ovf_tol_eval.sbatch -- injection tolerance curve (test B4, 1 GPU): the trained transport (runs/ovf-inj/tia-1500.pt) driven by the clip's own
# simulator motion with a SET error (RTC_TIA_ORACLE_DEGRADE), on the 18 overfit clips, same seeds as runs/ovf-inj-eval. Answers: how accurate
# must the read-out + correction be for the injection to still help? Steps per arm: gen_base.py -> label_base.py; then ovf_tol_eval.py
# (base / gt from runs/ovf-inj-eval; rerun the scorer on CPU once both exist) -> runs/ovf-tol-eval/report.md
# Arms (ovf_tol_eval.py SPEC): c09 c07 c05 (cos 0.9 / 0.7 / 0.5), s05 s15 (scale 0.5 / 1.5), t07 (cos 0.7, random sign per vector).
# To run:  ARMS="c09 c07 c05" sbatch --dependency=afterok:<ovf-inj job> srcfield/slurm/ovf_tol_eval.sbatch
#SBATCH --job-name=ovf-tol-eval
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
SUB=$DW/data/nvsynth/mt3sub; OV=$DW/srcfield/ovf; CO=$DW/srcfield/corr
CK=${CK:-$DW/runs/ovf-inj/tia-1500.pt}; MOD=$OV/bundle_inj/h3train; EV=${EV:-$DW/runs/ovf-tol-eval}; mkdir -p "$EV"
ARMS=${ARMS:-"c09 c07 c05 s05 s15 t07"}
[ -e "$CK" ] || { echo "no checkpoint $CK"; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
nvidia-smi -L; echo "checkpoint $CK arms $ARMS"
for arm in $ARMS; do
  case $arm in
    c09) D=cos=0.9 ;; c07) D=cos=0.7 ;; c05) D=cos=0.5 ;; s05) D=scale=0.5 ;; s15) D=scale=1.5 ;; t07) D=cos=0.7,mode=tok ;;
    *) echo "unknown arm $arm"; exit 2 ;;
  esac
  (
    unset RTC_TIA_ORACLE_SHUFFLE RTC_TIA_DIAG_LABELS RTC_TIA_PRED_GAIN RTC_TIA_ORACLE_MASK
    export RTC_TIA_ORACLE_LABELS=$SUB/labels_simgt RTC_TIA_ORACLE_DEGRADE=$D
    echo "== arm $arm ($D)"
    "$PY" -I -u "$CO/gen_base.py" --suites nv --stems "$OV/ovf18.txt" --out "$EV/$arm" --cond-dir "$EV/_cond_${SLURM_JOB_ID}" --tia "$CK" --tia-module "$MOD"
    rm -f "$EV/$arm/labels/nv_gen.npz"
    "$PY" -I -u "$CO/label_base.py" --gen "$EV/$arm" --suites nv
  )
done
EV=$EV "$PY" -I -u "$OV/ovf_tol_eval.py"
echo OVF_TOL_EVAL_DONE
