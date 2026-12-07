#!/bin/bash
# corr_gen_smoke.sbatch -- correction experiment smoke test on ONE GPU: the whole chain on the first 2 NVIDIA and 2 Physics-IQ items
#   gen_base.py (conditioning + base-H3 V2V) -> label_base.py (DIS fields of generated and real videos) -> corr_eval.py
# Output: runs/corr-base/_smoke/ (look at the videos and at report/corr_report.md before submitting corr_gen.sbatch).
# To run:  sbatch srcfield/slurm/corr_gen_smoke.sbatch
#SBATCH --job-name=corr-smoke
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
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield/corr; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
OUT=$DW/runs/corr-base/_smoke
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
"$PY" -I -u "$SF/gen_base.py" --suites nv,piq --limit 2 --out "$OUT" --rank 0 --world 1
"$PY" -I -u "$SF/label_base.py" --gen "$OUT" --suites nv,piq
"$PY" -I -u "$SF/corr_eval.py" --gen "$OUT" --suites nv,piq
ls -la "$OUT"/*/videos "$OUT"/labels; cat "$OUT"/*/meta_r0.jsonl | cut -c1-400
echo CORR_SMOKE_DONE
