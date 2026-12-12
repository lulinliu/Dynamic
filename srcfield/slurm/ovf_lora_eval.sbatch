#!/bin/bash
# ovf_lora_eval.sbatch -- B8 (srcfield/ovf/make_ovf_lora.py), evaluation of one LoRA arm (1 GPU): sample the 18 overfit clips with the trained
# LoRA (runs/ovf-<ARM>/lora-<step>/, raw weights, no plugin), the same seeds / conditioning / sampler as the injection eval (srcfield/corr/gen_base.py
# --lora), then the DIS field of every video (srcfield/corr/label_base.py). The comparison with base and the plugin arms is type_eval.py (CPU job).
# To run (after ovf_train ARM=lora_plain|lora_typtd):  ARM=lora_plain sbatch srcfield/slurm/ovf_lora_eval.sbatch   -> runs/ovf-<ARM>-eval/lora/
#SBATCH --job-name=ovf-lora-eval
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
OV=$DW/srcfield/ovf; CO=$DW/srcfield/corr; ARM=${ARM:?ARM=lora_plain|lora_typtd}
CK=${CK:-$DW/runs/ovf-$ARM/lora-1500}; EV=${EV:-$DW/runs/ovf-$ARM-eval}; COND=${COND:-$DW/runs/ovf-inj-eval/_cond}   # conditioning = the injection eval's (no LoRA in it)
[ -e "$CK/pytorch_lora_weights.safetensors" ] || { echo "no LoRA $CK"; exit 2; }
[ -e "$COND/nv_r0.pt" ] || { echo "no conditioning cache $COND"; exit 2; }
mkdir -p "$EV"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
unset RTC_TIA_ORACLE_LABELS RTC_TIA_ORACLE_SHUFFLE RTC_TIA_ORACLE_DEGRADE
nvidia-smi -L; echo "arm $ARM lora $CK out $EV/lora cond $COND"
"$PY" -I -u "$CO/gen_base.py" --suites nv --stems "$OV/ovf18.txt" --out "$EV/lora" --cond-dir "$COND" --lora "$CK"
rm -f "$EV/lora/labels/nv_gen.npz"
"$PY" -I -u "$CO/label_base.py" --gen "$EV/lora" --suites nv
echo OVF_LORA_EVAL_DONE "$ARM"
