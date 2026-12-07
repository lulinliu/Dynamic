#!/bin/bash
# piq_take2_dl.sbatch -- the Physics-IQ Verified take-2 full videos are broken after frame 89 (h264 'missing picture'; the local copies match
# the HF sha256, so the dataset itself is broken). The ORIGINAL Physics-IQ take-2 (public bucket gs://physics-iq-benchmark) decodes to all 240
# frames and its frame 89 equals Verified's (grey MAE 0.00). Download those 198 files (same names) to
# data/physiq/physics-IQ-benchmark-orig-take2/full-videos/take-2/30FPS/ (a new folder; the Verified files are not touched). 1 CPU, network only.
#SBATCH --job-name=piq-take2-dl
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; V=$DW/data/physiq/physics-IQ-benchmark-verified/full-videos/take-2/30FPS
O=$DW/data/physiq/physics-IQ-benchmark-orig-take2/full-videos/take-2/30FPS; mkdir -p "$O"
n=0; bad=0
for f in $(ls "$V"); do
  [ -s "$O/$f" ] && { n=$((n + 1)); continue; }
  code=$(curl -sS -m 300 -o "$O/$f.part" -w "%{http_code}" "https://storage.googleapis.com/physics-iq-benchmark/full-videos/take-2/30FPS/$f")
  if [ "$code" = 200 ] && [ -s "$O/$f.part" ]; then mv "$O/$f.part" "$O/$f"; n=$((n + 1)); else echo "FAILED $f http $code"; rm -f "$O/$f.part"; bad=$((bad + 1)); fi
done
echo "TAKE2_DL done $n failed $bad of $(ls "$V" | wc -l)"; du -sh "$O"
[ "$bad" -eq 0 ]
