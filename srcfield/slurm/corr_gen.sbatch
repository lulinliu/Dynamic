#!/bin/bash
# corr_gen.sbatch -- correction experiment, step 1: base-H3 V2V generations on 8 GPUs (gen_base.py, rank g of 8 per GPU).
#   nv 449 (384 x 672, 107 frames), piq 198 (512 x 896, 141 frames, protocol), wisa (if data/wisa/wisa_set.jsonl exists).
#   Each rank: text encoder for its items (cached in runs/corr-base/_cond), then the transformer. Finished items are skipped (resubmit to continue).
# Output: runs/corr-base/<suite>/{videos, lat, meta_r*.jsonl}, piq/videos_pro. Then corr_post.sbatch (labels + evaluation).
# To run:  sbatch srcfield/slurm/corr_gen.sbatch        second sample:  OUT=$DW/runs/corr-base-s1 EXTRA="--seed-add 1" sbatch ...
# Smaller pieces: NG = GPUs of this job, WORLD = total ranks, RANK0 = first rank of this job, STEMS = a stem list (corr_subset.py), e.g.
#   NG=1 WORLD=2 RANK0=1 STEMS=$DW/runs/corr-base/subset_stems.txt sbatch --gres=gpu:H200:1 --cpus-per-task=4 --mem=200G srcfield/slurm/corr_gen.sbatch
#SBATCH --job-name=corr-gen
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=900G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield/corr; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
OUT=${OUT:-$DW/runs/corr-base}; SUITES=${SUITES:-nv,piq,wisa}; LOG=$DW/srcfield/logs/corr_gen_$SLURM_JOB_ID; mkdir -p "$LOG" "$OUT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
nvidia-smi -L
NG=${NG:-8}; WORLD=${WORLD:-$NG}; RANK0=${RANK0:-0}; ST=(); [ -n "${STEMS:-}" ] && ST=(--stems "$STEMS")
pids=()
for g in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$g "$PY" -I -u "$SF/gen_base.py" --suites "$SUITES" --out "$OUT" --rank $((RANK0 + g)) --world $WORLD "${ST[@]}" ${EXTRA:-} > "$LOG/rank$((RANK0 + g)).log" 2>&1 &
  pids+=($!)
done
rc=0; for i in "${!pids[@]}"; do wait ${pids[$i]} || { echo "rank $i FAILED (see $LOG/rank$i.log)"; rc=1; }; done
grep -h "GEN_DONE\|FAILED" "$LOG"/rank*.log || true
for s in nv piq wisa; do [ -d "$OUT/$s/videos" ] && echo "$s videos: $(ls "$OUT/$s/videos" | grep -c '\.mp4$')"; done
exit $rc
