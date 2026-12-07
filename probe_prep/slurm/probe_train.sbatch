#!/bin/bash
# probe_train.sbatch -- MOTION-DISC frozen-feature probe (= mt3-probe-s0) on the mt3 subset. Same command as the original node runner
# (cdiag/speed2/comb_node.py line 196): torchrun 8 GPUs, h3_train_k.py --variant fl2va --strategy ddp --trainable lora (the config's no_lora wins:
# H3 stays the frozen base model, only the probe heads train), lr 2e-4, cosine horizon 15000 in the config, stopped at 2000 steps (the original
# steps_cap; --max-steps 2000 keeps the long schedule, see h3_train_k.py line 1001). Held-out clips (md5 rule, 73 here) never train the heads;
# their metrics go to runs/<job>/probe/metrics_r<rank>.jsonl (summarise with h3-motion-adaptive/viz/probe_report.py).
# Resumes from the newest runs/<job>/resume-*.pt (written every 50 steps).
# NOT SUBMITTED. Needs the cache (cache_h3.sbatch) first. To run:
#   sbatch --export=ALL,LABELS=dis   probe_prep/slurm/probe_train.sbatch
#   sbatch --export=ALL,LABELS=simgt probe_prep/slurm/probe_train.sbatch
#SBATCH --job-name=mt3sub-probe
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=800G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/probe_prep/logs/slurm-%x-%j.out
set -euo pipefail
LABELS=${LABELS:-dis}; STEPS=${STEPS:-2000}
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PP=$DW/probe_prep
ENV=${ENV:-/scratch/user/zzh021015_tamu.edu/envs/h3probe}
R=$DW/mt3-motion-inference-20261124/deps/rtc_20261017; SUB=$DW/data/nvsynth/mt3sub
JOB=mt3sub-probe-$LABELS-s0; RUN=$DW/runs/$JOB; mkdir -p "$RUN/probe" "$DW/runs/_empty_cache"
CFG=$PP/configs/cfg_probe_$LABELS.json; [ -e "$CFG" ] || { echo "no config $CFG (LABELS=dis|simgt)"; exit 2; }
# training list = the subset stems that have a cache item (H3ListCache asserts that every listed stem is cached)
for s in $(cat "$SUB/lists/train_sub_nv.txt"); do [ -e "$SUB/cache/$s.pt" ] && echo "$s"; done > "$RUN/train_cached.txt"
echo "job $JOB labels $LABELS steps $STEPS clips $(wc -l < "$RUN/train_cached.txt") of $(wc -l < "$SUB/lists/train_sub_nv.txt")"
[ -s "$RUN/train_cached.txt" ] || { echo "no cached clips: run cache_h3.sbatch first"; exit 2; }
export PYTHONPATH=$PP/bundle/h3train:$R/cdiag/kcut:$R/cdiag/speed2:$R/cdiag/otrun:$R/cdiag/lamsched
export S2_SP=1 FF_GN=0 CDL_TBUDGET=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 SPEED_NOCKPT=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
RES=$(ls -t "$RUN"/resume-*.pt 2>/dev/null | head -1 || true); RESUME=(); [ -n "$RES" ] && RESUME=(--resume "$RES") && echo "resume from $RES"
nvidia-smi -L
cd "$R/cdiag/kcut"
"$ENV/bin/torchrun" --standalone --nproc_per_node 8 h3_train_k.py --model "$DW/models/MiniMaxAI__MiniMax-H3" --variant fl2va --strategy ddp \
  --trainable lora --lr 0.0002 --max-steps "$STEPS" --ckpt-every 100000 --cache "$DW/runs/_empty_cache" --output "$RUN" --config "$CFG" "${RESUME[@]}" \
  2>&1 | tee -a "$RUN/train.log"
echo PROBE_JOB_DONE
