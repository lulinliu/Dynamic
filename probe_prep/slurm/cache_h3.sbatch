#!/bin/bash
# cache_h3.sbatch -- H3 training cache ('h3arms' format) of the mt3 subset clips, as the original: VAE pass (h3c_cache_nv_vae.py: video latents +
# keyframe cond) then text pass (nv_text_encode.py: the 4 prompt embeddings t2v / i2v / t2v_setup / i2v_setup through the official fl2va
# before_encode + text_encoder blocks, Qwen3-VL-32B H3-Encoder in bf16). 8 shards per pass, one per GPU. Resumable (existing .pt are skipped).
# Inputs: data/nvsynth/mt3sub/{clips, captions/} (prep_nv_clips.py, build_captions.py). Output: data/nvsynth/mt3sub/cache/<stem>.pt.
# NOT SUBMITTED. To run:  sbatch probe_prep/slurm/cache_h3.sbatch
#SBATCH --job-name=mt3sub-cache
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/probe_prep/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
MODEL=$DW/models/MiniMaxAI__MiniMax-H3
SUB=$DW/data/nvsynth/mt3sub; CAP=$SUB/captions
CC=$DW/mt3-motion-inference-20261124/deps/rtc_20261017/cdiag/nvsynth/cachecode
LOG=$DW/probe_prep/logs/cache_$SLURM_JOB_ID; mkdir -p "$LOG" "$SUB/cache_vae" "$SUB/cache"
export PYTHONUNBUFFERED=1 H3_CACHE_READERS=3 OMP_NUM_THREADS=4
nvidia-smi -L
NG=8
# ---- 1. VAE pass (107 frames, 672 x 384: the clips are already the canvas, so decode_window / cover are the identity) ----
for k in $(seq 0 $((NG - 1))); do
  awk -v k=$k -v n=$NG '(NR - 1) % n == k' "$CAP/entries.tsv" > "$LOG/entries_$k.tsv"
  CUDA_VISIBLE_DEVICES=$k "$PY" "$CC/h3c_cache_nv_vae.py" --entries "$LOG/entries_$k.tsv" --videos "$SUB/clips" \
    --captions "$CAP/cap_t2v.json" --captions_i2v "$CAP/cap_i2v.json" --captions_t2v_setup "$CAP/cap_t2v_setup.json" \
    --captions_i2v_setup "$CAP/cap_i2v_setup.json" --setup_ok "$CAP/setup_ok.json" \
    --out "$SUB/cache_vae" --model "$MODEL" --name "vae_$k" --frames 107 --height 384 --width 672 > "$LOG/vae_$k.log" 2>&1 &
done
wait
grep -h CACHE_SHARD_DONE "$LOG"/vae_*.log || true
ls "$SUB/cache_vae" | grep -c '\.pt$' || true
# ---- 2. text pass (stems with a VAE item only) ----
for s in $(cat "$CAP/stems.txt"); do [ -e "$SUB/cache_vae/$s.pt" ] && echo "$s"; done > "$LOG/stems_vae_ok.txt"
for k in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$k "$PY" "$CC/nv_text_encode.py" --old "$SUB/cache_vae" --new "$SUB/cache" --jsonl "$CAP/captions_h3_hf.jsonl" \
    --stems "$LOG/stems_vae_ok.txt" --videos "$SUB/clips" --name "text_$k" --shard "$k/$NG" --model "$MODEL" > "$LOG/text_$k.log" 2>&1 &
done
wait
grep -h TEXT_DONE "$LOG"/text_*.log || true
echo "CACHE_JOB_DONE final items: $(ls "$SUB/cache" | grep -c '\.pt$') of $(wc -l < "$CAP/stems.txt")"
# the VAE-only items are an intermediate (the text pass copies every key); remove them once the final cache is complete:
#   rm -r "$SUB/cache_vae"
