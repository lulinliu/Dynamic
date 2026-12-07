#!/bin/bash
# lpd_nvx_dl.sbatch -- data/nvsynth/nvx (HF video shards 6-8 of the NVIDIA simulation set, all runs): downloads only, network + tar, no decoding.
#   MODE=rgb SHARD=6 : stream videos-<scene>-0000N.tar of the 9 scenes (in parallel), keep the plain camera mp4s -> data/nvsynth/raw_rgb/<scene>/<run>/<Cam>.mp4
#                      (as probe_prep/scripts/dl_nv_rgb.sh; same _done markers) and write the shard's run list -> data/nvsynth/nvx/shard_runs/<scene>-0000N.txt
#   MODE=seg SHARD=6 : download segmentation-<scene>-0000N.tar -> $SEG/segmentation/<scene>/ (user scratch; resumable, size-checked against hf_sizes.tsv)
# Public dataset, anonymous requests (no token). A finished scene is skipped, so the job can be resubmitted.
# To run: MODE=rgb SHARD=6 sbatch --export=ALL --job-name=lpd-nvx-rgb6 srcfield/slurm/lpd_nvx_dl.sbatch
#SBATCH --job-name=lpd-nvx-dl
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; NVX=$DW/data/nvsynth/nvx; RAW=$DW/data/nvsynth/raw_rgb
SEG=${SEG:-/scratch/user/zzh021015_tamu.edu/nvseg}
: "${MODE:?MODE}" "${SHARD:?SHARD}"; S=$(printf '%05d' "$SHARD")
SCENES="billiards bowling dominoes objects_falling obstruction rolling_ramp_objects rolling_ramp_obstruct towers wrecking_ball"
BASE=https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes/resolve/main
mkdir -p "$NVX/shard_runs" "$RAW/_done" "$RAW/_log"
rgb_one() {
  sc=$1; tag=$sc-$S; lst=$NVX/shard_runs/$tag.txt
  if [ -e "$RAW/_done/$tag" ] && [ -s "$lst" ]; then echo "skip $tag"; return 0; fi
  for try in 1 2 3 4 5 6; do
    echo "$(date -u +%FT%TZ) start $tag try $try"; mkdir -p "$RAW/$sc"
    curl -sSfL -A curl --retry 5 --retry-delay 10 "$BASE/videos/$sc/videos-$sc-$S.tar" \
      | tar -xv -C "$RAW/$sc" --wildcards --no-anchored '*.mp4' --exclude='*_per_clip.mp4' > "$lst.members"
    rc=("${PIPESTATUS[@]}")
    if [ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ]; then
      grep '\.mp4$' "$lst.members" | cut -d/ -f1 | sort -u > "$lst.tmp"; bad=0
      while read -r r; do n=$(ls "$RAW/$sc/$r"/*.mp4 2>/dev/null | wc -l); [ "$n" = 4 ] || { echo "CAMERAS $tag $r has $n mp4"; bad=$((bad + 1)); }; done < "$lst.tmp"
      mv "$lst.tmp" "$lst"; rm -f "$lst.members"
      echo "$(date -u +%FT%TZ) done $tag runs=$(wc -l < "$lst") mp4=$(grep -c . "$lst" | awk '{print $1*4}') runs_without_4_cameras=$bad" | tee "$RAW/_done/$tag"; return 0
    fi
    echo "$(date -u +%FT%TZ) FAIL $tag rc=${rc[*]}"; sleep 30
  done
  echo "GAVE_UP $tag"; return 1
}
seg_one() {
  sc=$1; p=segmentation/$sc/segmentation-$sc-$S.tar; f=$SEG/$p; mkdir -p "$(dirname "$f")"
  want=$(awk -F'\t' -v p="$p" '$5 == p {print $4}' "$NVX/hf_sizes.tsv"); [ -n "$want" ] || { echo "no expected size for $p"; return 1; }
  if [ -e "$f" ] && [ "$(stat -c %s "$f")" = "$want" ]; then echo "skip $p"; return 0; fi
  for try in $(seq 1 12); do
    curl -sSfL -A curl -C - --retry 5 --retry-delay 10 -o "$f.part" "$BASE/$p"; rc=$?
    have=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
    if [ "$have" = "$want" ]; then mv "$f.part" "$f"; echo "$(date -u +%FT%TZ) done $p bytes=$want"; return 0; fi
    echo "$(date -u +%FT%TZ) retry $p try $try rc=$rc have=$have want=$want"; [ "$have" -gt "$want" ] && rm -f "$f.part"; sleep 20
  done
  echo "GAVE_UP $p"; return 1
}
pids=(); for sc in $SCENES; do ( ${MODE}_one "$sc" ) & pids+=($!); done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "NVX_DL $MODE $S failed_scenes=$fail"; [ "$fail" = 0 ]
