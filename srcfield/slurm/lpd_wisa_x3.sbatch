#!/bin/bash
# lpd_wisa_x3.sbatch -- a third WISA selection (data/wisa/x3) and its native-rate block data/wisa/nat/d, same rules as before:
#   1 select   wisa_select.py, WISA_SKIP=224 (the candidates of the first two selections per label), the next $NCAND per label
#   2 fetch    wisa_remote.py (HTTP range reads from the HF zips, anonymous) -> x3/raw
#   3 checks   wisa_clips.py (camera / cut / motion on the 24 fps window, the first $PER_LABEL passing per label) -> x3/wisa_set.jsonl, x3/clip_checks.jsonl
#              then the raw files of the candidates that were not kept are deleted
#   4 native   wisa_clips_native.py with WISA_NAT_BLOCK=d: constant source stride, the clip's own rate, frame 16 = the checked window's frame 16
#              -> data/wisa/nat/d/{clips,wisa_set.jsonl,left_out.jsonl}; then the 24 fps clips of step 3 (x3/clips) are deleted (superseded)
# Stops (dependents do not start) if more than $MAXKEEP clips are kept (81 MB of features per clip). CPU only. Steps skip what is done.
# To run: sbatch --exclude=dgx003,dgx013 srcfield/slurm/lpd_wisa_x3.sbatch
#SBATCH --job-name=lpd-wisa-x3
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; X=$DW/data/wisa/x3; S=$DW/probe_prep/scripts; N=$DW/data/wisa/nat
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WISA_OUT=$X WISA_RAW=$X/raw WISA_ROOT=$X WISA_SKIP=224 WISA_NCAND=${NCAND:-600} WISA_PER_LABEL=${PER_LABEL:-300}
export WISA_NAT_BLOCK=d WISA_NAT_SRC=$X; MAXKEEP=${MAXKEEP:-3700}; mkdir -p "$X"
if [ ! -s "$N/d/wisa_set.jsonl" ]; then
  if [ ! -s "$X/wisa_set.jsonl" ]; then
    if [ ! -s "$X/candidates.jsonl" ]; then "$PY" -I -u "$S/wisa_select.py"; fi
    wc -l "$X/candidates.txt"
    head -3 "$X/candidates.txt" > "$X/.smoke_list.txt"; "$PY" -I -u "$S/wisa_remote.py" fetch "$X/.smoke_list.txt"
    for f in $(cat "$X/.smoke_list.txt"); do [ -s "$X/raw/$f" ] || { echo "SMOKE FETCH FAILED: $f"; exit 1; }; done; rm -f "$X/.smoke_list.txt"; echo SMOKE_FETCH_OK
    "$PY" -I -u "$S/wisa_remote.py" fetch "$X/candidates.txt"
    n=$(ls "$X/raw" | wc -l); c=$(wc -l < "$X/candidates.txt"); echo "raw files $n candidates $c"; [ "$n" -eq "$c" ] || { echo "FETCH INCOMPLETE"; exit 1; }
    du -sh "$X/raw"
    "$PY" -I -u "$S/wisa_clips.py"
  fi
  k=$(wc -l < "$X/wisa_set.jsonl"); echo "kept by the checks: $k"
  [ "$k" -le "$MAXKEEP" ] || { echo "TOO MANY CLIPS ($k > $MAXKEEP): stop before any feature is cached"; exit 1; }
  "$PY" -I - "$X" <<'PYEOF'
import os, sys, json
X = sys.argv[1]; keep = {json.loads(l)['video_name'] for l in open(X + '/wisa_set.jsonl')}; n = 0
for f in os.listdir(X + '/raw'):
    if f not in keep: os.remove(X + '/raw/' + f); n += 1
print('raw files of rejected candidates deleted:', n, 'kept:', len(os.listdir(X + '/raw')))
PYEOF
  SM=$DW/runs/_smoke_wnat/j$SLURM_JOB_ID
  "$PY" -I -u "$S/wisa_clips_native.py" --limit 2 --root "$SM"
  [ -s "$SM/d/wisa_set.jsonl" ] && [ "$(ls "$SM/d/clips" | wc -l)" -eq "$(wc -l < "$SM/d/wisa_set.jsonl")" ] || { echo "SMOKE FAILED"; exit 1; }
  case "$SM" in "$DW"/runs/_smoke_wnat/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_wnat" 2>/dev/null || true; echo SMOKE_OK
  "$PY" -I -u "$S/wisa_clips_native.py"
fi
[ "$(ls "$N/d/clips" | wc -l)" -eq "$(wc -l < "$N/d/wisa_set.jsonl")" ] || { echo "BLOCK d INCOMPLETE"; exit 1; }
rm -rf "$X/clips"   # the 24 fps clips of the checks: superseded by data/wisa/nat/d/clips
wc -l "$N/d/wisa_set.jsonl" "$N/d/left_out.jsonl"; du -sh "$X" "$N/d"
echo LPD_WISA_X3_DONE
