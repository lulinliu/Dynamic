#!/bin/bash
# ovf_loop_eval.sbatch -- closed-loop test D (1 GPU) on the 18 overfit clips: inside the sampler, every armed forward reads the motion field
# of the forming video (test C head), optionally corrects it (experiment A operator), and lets it drive the trained transport (test B).
# Needs runs/ovf-inj/tia-1500.pt and runs/ovf-src/tia-1500.pt; base / gt come from runs/ovf-inj-eval (run ovf_inj_eval.sbatch first:
# same clips, seeds and conditioning cache). Steps: make_loop_bundle.py (bundle + arm checkpoints) -> per arm gen_base.py with
# RTC_LOOP_DUMP (per-forward read / driving fields) -> label_base.py (DIS field of every video) -> ovf_loop_eval.py -> runs/ovf-loop-eval/report.md
# To run:  READ=b19_c9 VARIANT=cv0.3 sbatch srcfield/slurm/ovf_loop_eval.sbatch     (ARMS="raw:b19_c9:raw:1 corr:b19_c9:cv0.3:1" to set all)
#SBATCH --job-name=ovf-loop-eval
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
OV=$DW/srcfield/ovf; CO=$DW/srcfield/corr; EV=${EV:-$DW/runs/ovf-loop-eval}; mkdir -p "$EV"
READ=${READ:-b19_c9}; VARIANT=${VARIANT:-cv0.3}; ARMS=${ARMS:-"raw:$READ:raw:1 corr:$READ:$VARIANT:1"}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
unset RTC_TIA_ORACLE_LABELS RTC_TIA_ORACLE_SHUFFLE RTC_TIA_ORACLE_DEGRADE RTC_TIA_DIAG_LABELS RTC_TIA_PRED_GAIN RTC_TIA_ORACLE_MASK
nvidia-smi -L; echo "arms $ARMS"
AA=(); for s in $ARMS; do AA+=(--arm "$s"); done
"$PY" -I -u "$OV/make_loop_bundle.py" "${AA[@]}" --out "$EV/ckpt"
for s in $ARMS; do
  arm=${s%%:*}; echo "== arm $arm ($s)"
  RTC_LOOP_DUMP=$EV/$arm/dump "$PY" -I -u "$CO/gen_base.py" --suites nv --stems "$OV/ovf18.txt" --out "$EV/$arm" --cond-dir "$DW/runs/ovf-inj-eval/_cond" \
    --tia "$EV/ckpt/$arm.pt" --tia-module "$OV/bundle_loop/h3train"
  rm -f "$EV/$arm/labels/nv_gen.npz"
  "$PY" -I -u "$CO/label_base.py" --gen "$EV/$arm" --suites nv
done
EV=$EV "$PY" -I -u "$OV/ovf_loop_eval.py"
echo OVF_LOOP_EVAL_DONE
