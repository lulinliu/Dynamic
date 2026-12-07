#!/usr/bin/env bash
# dl_nv_rgb.sh SHARD [SCENE ...] -- stream videos-<scene>-<SHARD>.tar from the public HF dataset
# nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes and keep only the plain RGB camera mp4s
# (<run>/<Camera>.mp4; the *_per_clip.mp4 physics-colourised videos are skipped). Nothing else is stored: no tar on disk.
# Output: $DATA/nvsynth/raw_rgb/<scene>/<run>/<Camera>.mp4 ; a marker $DATA/nvsynth/raw_rgb/_done/<scene>-<SHARD> on success.
# The 9 scenes of the mt3 NVIDIA pool (ball_mixer is not used: RULES_nvwisa 2.4). Video shard 00005 = the start of the mt3 pool
# (videos-billiards-00005.tar begins with run billiards_452790ee_1448 = the first stem of train_mt3_nv.txt).
set -uo pipefail
SHARD=${1:?shard index, e.g. 5}; shift
SCENES=${*:-billiards bowling dominoes objects_falling obstruction rolling_ramp_objects rolling_ramp_obstruct towers wrecking_ball}
DATA=${DATA:-/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/data}
OUT=$DATA/nvsynth/raw_rgb; mkdir -p "$OUT/_done" "$OUT/_log"
BASE=https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes/resolve/main/videos
S=$(printf '%05d' "$SHARD")
for sc in $SCENES; do
  tag=$sc-$S
  if [ -e "$OUT/_done/$tag" ]; then echo "skip $tag"; continue; fi
  for try in 1 2 3; do
    echo "$(date -u +%FT%TZ) start $tag try $try"
    mkdir -p "$OUT/$sc"
    curl -sSfL --retry 5 --retry-delay 10 "$BASE/$sc/videos-$sc-$S.tar" \
      | tar -x -C "$OUT/$sc" --wildcards --no-anchored '*.mp4' --exclude='*_per_clip.mp4'
    rc=("${PIPESTATUS[@]}")
    if [ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ]; then
      n=$(find "$OUT/$sc" -name '*.mp4' | wc -l); du=$(du -sh "$OUT/$sc" | cut -f1)
      echo "$(date -u +%FT%TZ) done $tag mp4=$n size=$du" | tee "$OUT/_done/$tag"; break
    fi
    echo "$(date -u +%FT%TZ) FAIL $tag rc=${rc[*]}"; sleep 30
  done
done
echo ALL_DONE
