#!/bin/bash
# ovf_cache.sbatch -- srcfield overfit tests, step 0 (1 GPU): pick the 18 clips (srcfield/ovf/select_ovf.py) and build their H3 training cache
# ('h3arms' format, the original builders unchanged, as probe_prep/slurm/cache_h3.sbatch but for these 18 only): VAE pass (h3c_cache_nv_vae.py:
# video latents + keyframe cond) then text pass (nv_text_encode.py: the 4 prompt embeddings, Qwen3-VL-32B in bf16).
# Output: data/nvsynth/mt3sub/cache/<stem>.pt (existing items are skipped). To run:  sbatch srcfield/slurm/ovf_cache.sbatch
#SBATCH --job-name=ovf-cache
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
MODEL=$DW/models/MiniMaxAI__MiniMax-H3; SUB=$DW/data/nvsynth/mt3sub; CAP=$SUB/captions; OV=$DW/srcfield/ovf
CC=$DW/mt3-motion-inference-20261124/deps/rtc_20261017/cdiag/nvsynth/cachecode
LOG=$DW/srcfield/logs/ovf_cache_$SLURM_JOB_ID; mkdir -p "$LOG" "$SUB/cache_vae" "$SUB/cache"
export PYTHONUNBUFFERED=1 H3_CACHE_READERS=3 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
nvidia-smi -L
"$PY" -I -u "$OV/select_ovf.py"
"$PY" "$CC/h3c_cache_nv_vae.py" --entries "$OV/entries_ovf18.tsv" --videos "$SUB/clips" \
  --captions "$CAP/cap_t2v.json" --captions_i2v "$CAP/cap_i2v.json" --captions_t2v_setup "$CAP/cap_t2v_setup.json" \
  --captions_i2v_setup "$CAP/cap_i2v_setup.json" --setup_ok "$CAP/setup_ok.json" \
  --out "$SUB/cache_vae" --model "$MODEL" --name vae_ovf --frames 107 --height 384 --width 672 2>&1 | tee "$LOG/vae.log"
for s in $(cat "$OV/ovf18.txt"); do [ -e "$SUB/cache_vae/$s.pt" ] && echo "$s"; done > "$LOG/stems_vae_ok.txt"
"$PY" "$CC/nv_text_encode.py" --old "$SUB/cache_vae" --new "$SUB/cache" --jsonl "$CAP/captions_h3_hf.jsonl" \
  --stems "$LOG/stems_vae_ok.txt" --videos "$SUB/clips" --name text_ovf --shard 0/1 --model "$MODEL" 2>&1 | tee "$LOG/text.log"
n=0; for s in $(cat "$OV/ovf18.txt"); do [ -e "$SUB/cache/$s.pt" ] && n=$((n + 1)); done
echo "OVF_CACHE_DONE $n of $(wc -l < "$OV/ovf18.txt") cached"
[ "$n" -eq "$(wc -l < "$OV/ovf18.txt")" ]
