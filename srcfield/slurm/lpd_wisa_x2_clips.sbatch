#!/bin/bash
# lpd_wisa_x2_clips.sbatch -- a second, larger and disjoint WISA set (data/wisa/x2), same rules as the first (data/wisa, 157 clips):
#   1 select   probe_prep/scripts/wisa_select.py with WISA_SKIP=24 (the first set's candidates per label) WISA_NCAND=$NCAND -> x2/candidates.{txt,jsonl}
#   2 fetch    probe_prep/scripts/wisa_remote.py fetch (HTTP range reads from the HF zips, anonymous) -> x2/raw/   (3 files first, then all)
#   3 clips    probe_prep/scripts/wisa_clips.py (camera / cut / motion checks, the first $PER_LABEL passing per label) -> x2/clips/, x2/wisa_set.jsonl, x2/clip_checks.jsonl
# CPU only (4K decode + H.264 encode). Every step skips what is done: resubmit to continue. The first set (data/wisa/{raw,clips,lpd,wisa_set.jsonl}) is not touched.
# To run: sbatch srcfield/slurm/lpd_wisa_x2_clips.sbatch
#SBATCH --job-name=lpd-wisa-x2-clips
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; X=$DW/data/wisa/x2; S=$DW/probe_prep/scripts
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WISA_OUT=$X WISA_RAW=$X/raw WISA_ROOT=$X WISA_SKIP=24 WISA_NCAND=${NCAND:-200} WISA_PER_LABEL=${PER_LABEL:-100}
mkdir -p "$X"; md5sum "$DW/data/wisa/wisa_set.jsonl" "$DW/data/wisa/candidates.jsonl" > "$X/first_set.md5.before"
if [ ! -s "$X/candidates.jsonl" ]; then "$PY" -I -u "$S/wisa_select.py"; fi
wc -l "$X/candidates.txt"
head -3 "$X/candidates.txt" > "$X/.smoke_list.txt"; "$PY" -I -u "$S/wisa_remote.py" fetch "$X/.smoke_list.txt"
for f in $(cat "$X/.smoke_list.txt"); do [ -s "$X/raw/$f" ] || { echo "SMOKE FETCH FAILED: $f"; exit 1; }; done; rm -f "$X/.smoke_list.txt"; echo SMOKE_FETCH_OK
"$PY" -I -u "$S/wisa_remote.py" fetch "$X/candidates.txt"
n=$(ls "$X/raw" | wc -l); c=$(wc -l < "$X/candidates.txt"); echo "raw files $n candidates $c"; [ "$n" -eq "$c" ] || { echo "FETCH INCOMPLETE"; exit 1; }
du -sh "$X/raw"
"$PY" -I -u "$S/wisa_clips.py"
wc -l "$X/wisa_set.jsonl"; ls "$X/clips" | wc -l; du -sh "$X/clips"
md5sum "$DW/data/wisa/wisa_set.jsonl" "$DW/data/wisa/candidates.jsonl" | diff - "$X/first_set.md5.before" && echo "FIRST_SET_UNCHANGED" && rm -f "$X/first_set.md5.before"
echo LPD_WISA_X2_CLIPS_DONE
