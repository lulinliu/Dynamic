#!/bin/bash
# lpd_nvx_meta.sbatch -- data/nvsynth/nvx: run lists from the downloaded video shards, then the per-scene meta packs (physics COM, object properties,
# cameras, captions; all 4 cameras) streamed from HF by probe_prep/scripts/dl_nv_meta.py -> data/nvsynth/nvx/meta/ (4 files per scene). Anonymous requests.
# Needs the three lpd-nvx-rgb jobs. A finished scene is skipped.  To run: sbatch srcfield/slurm/lpd_nvx_meta.sbatch
#SBATCH --job-name=lpd-nvx-meta
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; NVX=$DW/data/nvsynth/nvx; RAW=$DW/data/nvsynth/raw_rgb
PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python; SHARDS=${SHARDS:-6 7 8}
SCENES="billiards bowling dominoes objects_falling obstruction rolling_ramp_objects rolling_ramp_obstruct towers wrecking_ball"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME=$NVX/_nohf; mkdir -p "$HF_HOME"       # an empty HF home: hfnv.py then sends no token (public dataset)
: > "$NVX/runs.tmp"
for s in $SHARDS; do
  S=$(printf '%05d' "$s"); : > "$NVX/runs_s$s.tmp"
  for sc in $SCENES; do
    f=$NVX/shard_runs/$sc-$S.txt; [ -s "$f" ] && [ -e "$RAW/_done/$sc-$S" ] || { echo "MISSING shard list $f"; exit 3; }
    while read -r r; do
      n=$(ls "$RAW/$sc/$r"/*.mp4 | wc -l); [ "$n" = 4 ] || echo "NOTE $r has $n camera mp4s"
      echo "$r" >> "$NVX/runs_s$s.tmp"
    done < "$f"
    echo "shard $s $sc runs $(wc -l < "$f")"
  done
  sort -u "$NVX/runs_s$s.tmp" > "$NVX/runs_s$s.txt"; rm "$NVX/runs_s$s.tmp"; cat "$NVX/runs_s$s.txt" >> "$NVX/runs.tmp"; echo "shard $s runs $(wc -l < "$NVX/runs_s$s.txt")"
done
sort "$NVX/runs.tmp" > "$NVX/runs.txt"; rm "$NVX/runs.tmp"
[ "$(sort -u "$NVX/runs.txt" | wc -l)" = "$(wc -l < "$NVX/runs.txt")" ] || { echo "a run is in two shards"; exit 3; }
if grep -q -x -F -f "$DW/data/nvsynth/mt3sub/runs.txt" "$NVX/runs.txt"; then echo "a run of mt3sub is in the new shards"; exit 3; fi
echo "runs total $(wc -l < "$NVX/runs.txt")"
NV_META=$NVX/meta NV_RUNS=$NVX/runs.txt "$PY" -I "$DW/probe_prep/scripts/dl_nv_meta.py"
ls -la "$NVX/meta"; rmdir "$HF_HOME" 2>/dev/null || true
echo NVX_META_DONE
