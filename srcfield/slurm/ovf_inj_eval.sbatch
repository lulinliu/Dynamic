#!/bin/bash
# ovf_inj_eval.sbatch -- injection test, evaluation (1 GPU): sample the 18 overfit clips with the trained transport (runs/ovf-inj/tia-<step>.pt)
# in four arms, same seeds: base (no plugin), gt (own simulator motion drives), shuf (another clip's motion drives), zero (zero motion drives);
# then the DIS field of every video (srcfield/corr/label_base.py) and srcfield/ovf/ovf_inj_eval.py -> runs/ovf-inj-eval/report.md.
# To run (after ovf_train ARM=inj):  sbatch srcfield/slurm/ovf_inj_eval.sbatch      (CK=/path/tia-500.pt EV=... for another checkpoint)
#SBATCH --job-name=ovf-inj-eval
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
CK=${CK:-$DW/runs/ovf-inj/tia-1500.pt}; MOD=$OV/bundle_inj/h3train; EV=${EV:-$DW/runs/ovf-inj-eval}; mkdir -p "$EV"
ARMS=${ARMS:-"base gt shuf zero"}; COND=${COND:-$EV/_cond}   # loss arms: ARMS="gt shuf zero" (base = the frozen H3, same seeds: linked from runs/ovf-inj-eval)
[ -e "$CK" ] || { echo "no checkpoint $CK"; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
nvidia-smi -L; echo "checkpoint $CK"
for arm in $ARMS; do
  (
    unset RTC_TIA_ORACLE_LABELS RTC_TIA_ORACLE_SHUFFLE RTC_TIA_ORACLE_DEGRADE
    TIA=(--tia "$CK" --tia-module "$MOD")
    case $arm in
      base) TIA=() ;;
      gt)   export RTC_TIA_ORACLE_LABELS=$SUB/labels_simgt ;;
      shuf) export RTC_TIA_ORACLE_LABELS=$SUB/labels_simgt RTC_TIA_ORACLE_SHUFFLE=1 ;;
      zero) export RTC_TIA_ORACLE_LABELS=$SUB/labels_simgt RTC_TIA_ORACLE_DEGRADE=scale=0 ;;
    esac
    echo "== arm $arm"
    "$PY" -I -u "$CO/gen_base.py" --suites nv --stems "$OV/ovf18.txt" --out "$EV/$arm" --cond-dir "$COND" "${TIA[@]}"
    rm -f "$EV/$arm/labels/nv_gen.npz"
    "$PY" -I -u "$CO/label_base.py" --gen "$EV/$arm" --suites nv
  )
done
[ -e "$EV/base" ] || ln -s "$DW/runs/ovf-inj-eval/base" "$EV/base"
EV=$EV "$PY" -I -u "$OV/ovf_inj_eval.py"
echo OVF_INJ_EVAL_DONE
