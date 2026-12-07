#!/usr/bin/env bash
# dl_seg_shards.sh DEST [SHARD] -- download the segmentation tars (one per scene) to DEST/segmentation/<scene>/ so simgt_labels.py reads them
# locally (SEG_LOCAL=DEST): streaming them from HF while labelling is slow enough that the connection drops repeatedly ("unexpected end of
# data") and every retry restarts the shard. Resumable (curl -C -); temporary: delete DEST after simgt_labels.py has finished.
set -uo pipefail
DEST=${1:?destination dir}; SHARD=$(printf '%05d' "${2:-5}")
BASE=https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes/resolve/main/segmentation
for sc in billiards bowling dominoes objects_falling obstruction rolling_ramp_objects rolling_ramp_obstruct towers wrecking_ball; do
  (
    mkdir -p "$DEST/segmentation/$sc"; f="$DEST/segmentation/$sc/segmentation-$sc-$SHARD.tar"
    for try in 1 2 3 4 5 6; do
      curl -sSfL -C - --retry 5 --retry-delay 10 -o "$f.part" "$BASE/$sc/segmentation-$sc-$SHARD.tar" && mv "$f.part" "$f" && { echo "done $sc $(du -h "$f" | cut -f1)"; break; }
      echo "retry $sc $try"; sleep 15
    done
  ) &
done
wait; echo SEG_DL_DONE
