#!/bin/bash
# CoTracker3 (user approved 2026-12-08): code archive (facebookresearch/co-tracker, main) -> <DW>/third_party/co-tracker/, weights (HF facebook/cotracker3) -> <DW>/models/facebook__cotracker3/.
# Downloads only (curl, no token, nothing is executed); untrusted until read: load the weights with torch.load(weights_only=True).
#SBATCH --job-name=lpd-cotracker-dl
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; M=$DW/models/facebook__cotracker3; C=$DW/third_party/co-tracker; mkdir -p "$M" "$C"; bad=0
curl -sS -m 60 -o "$M/hf_model_info.json" -w "api http %{http_code}\n" "https://huggingface.co/api/models/facebook/cotracker3" || true
for f in scaled_offline.pth scaled_online.pth; do
  [ -s "$M/$f" ] && { echo "have $f"; continue; }
  code=$(curl -sS -L -m 900 -o "$M/$f.part" -w "%{http_code}" "https://huggingface.co/facebook/cotracker3/resolve/main/$f")
  if [ "$code" = 200 ] && [ -s "$M/$f.part" ]; then mv "$M/$f.part" "$M/$f"; else echo "FAILED $f http $code"; rm -f "$M/$f.part"; bad=$((bad + 1)); fi
done
if [ ! -s "$C/main.tar.gz" ]; then
  code=$(curl -sS -L -m 600 -o "$C/main.tar.gz.part" -w "%{http_code}" "https://github.com/facebookresearch/co-tracker/archive/refs/heads/main.tar.gz")
  if [ "$code" = 200 ] && [ -s "$C/main.tar.gz.part" ]; then mv "$C/main.tar.gz.part" "$C/main.tar.gz"; else echo "FAILED code archive http $code"; rm -f "$C/main.tar.gz.part"; bad=$((bad + 1)); fi
fi
[ -s "$C/main.tar.gz" ] && [ ! -d "$C/src" ] && mkdir -p "$C/src" && tar -xzf "$C/main.tar.gz" -C "$C/src" --strip-components=1 --no-same-owner
ls -la "$M" "$C" | cut -c1-200; sha256sum "$M"/*.pth "$C/main.tar.gz" 2>/dev/null; ls "$C/src" 2>/dev/null | head -30; du -sh "$M" "$C"
echo "COTRACKER_DL done failed=$bad"; [ "$bad" -eq 0 ]
