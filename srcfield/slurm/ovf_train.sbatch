#!/bin/bash
# ovf_train.sbatch -- srcfield overfit component test on the 18 clips (1 GPU): the mt3 trainer (srcfield/ovf/kcut/h3_train_k.py = the original
# + the sigma_uniform patch) with a TIA plugin bundle, frozen base H3 (no_lora: only the plugin trains), as the original node runner
# (cdiag/speed2/comb_node.py: same flags and env) but torchrun on 1 GPU. Needs ovf_cache.sbatch first. Resumes from runs/ovf-<arm>/resume-*.pt.
#   ARM=inj  injection: the GT motion drives the transport (h3_tia_dyn.py, dyn_mode oracle)       -> runs/ovf-inj/ (tia-<step>.pt)
#   ARM=src  read-out: motion of the forming future from the hidden states (h3_tia_src.py)          -> runs/ovf-src/ (src/src_metrics_r0.jsonl)
# To run:  ARM=inj sbatch srcfield/slurm/ovf_train.sbatch      (STEPS=1500 default)
#SBATCH --job-name=ovf-train
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
ARM=${ARM:-inj}; STEPS=${STEPS:-1500}; BUN=${BUN:-$ARM}; KC=${KC:-kcut}   # loss arms: ARM=inj_sep11 BUN=inj KC=kcut_loss (make_ovf_loss.py)
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; OV=$DW/srcfield/ovf; ENV=${ENV:-/scratch/user/zzh021015_tamu.edu/envs/h3probe}
R=$DW/mt3-motion-inference-20261124/deps/rtc_20261017; RUN=$DW/runs/ovf-$ARM; CFG=$OV/cfg_ovf_$ARM.json; mkdir -p "$RUN" "$DW/runs/_empty_cache"
[ -e "$CFG" ] || { echo "no config $CFG (ARM=inj|src)"; exit 2; }
for s in $(cat "$OV/ovf18.txt"); do [ -e "$DW/data/nvsynth/mt3sub/cache/$s.pt" ] || { echo "not cached: $s (run ovf_cache.sbatch)"; exit 2; }; done
export PYTHONPATH=$OV/bundle_$BUN/h3train:$R/cdiag/kcut:$R/cdiag/speed2:$R/cdiag/otrun:$R/cdiag/lamsched
export S2_SP=1 FF_GN=0 CDL_TBUDGET=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 SPEED_NOCKPT=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
RES=$(ls -t "$RUN"/resume-*.pt 2>/dev/null | head -1 || true); RESUME=(); [ -n "$RES" ] && RESUME=(--resume "$RES") && echo "resume from $RES"
nvidia-smi -L; echo "arm $ARM steps $STEPS config $CFG bundle $BUN trainer $KC"
cd "$R/cdiag/kcut"
"$ENV/bin/torchrun" --standalone --nproc_per_node 1 "$OV/$KC/h3_train_k.py" --model "$DW/models/MiniMaxAI__MiniMax-H3" --variant fl2va --strategy ddp \
  --trainable lora --lr 0.0002 --max-steps "$STEPS" --ckpt-every 100000 --cache "$DW/runs/_empty_cache" --output "$RUN" --config "$CFG" "${RESUME[@]}" \
  2>&1 | tee -a "$RUN/train.log"
echo OVF_TRAIN_DONE "$ARM"
