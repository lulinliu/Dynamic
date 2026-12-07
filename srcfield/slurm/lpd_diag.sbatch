#!/bin/bash
# lpd_diag.sbatch -- LPD milestone M3: lpd/diagnose.py (why does the deterministic Evolve move too little?). Evaluation only, on the E0
# checkpoints of runs/lpd-e0. CPU only (no GPU): the models have 6 - 10 M parameters; the three H3 feature files (18 GB each) are read into RAM.
# One job per split (v1 / v2 / v3 of a split must be in the same job: test T6 compares them), then a merge job:
#   P=$DW/runs/lpd-m3/_part; S=$SF/slurm/lpd_diag.sbatch
#   a=$(RUNS=id-h3ctx-v2,id-h3ctx-v3,id-vae-v2,id-oracle-v3,id-h3ctx-v1                OUT=${P}_id sbatch --parsable $S)
#   b=$(RUNS=lo-bl-h3ctx-v2,lo-bl-h3ctx-v3,lo-bl-vae-v2,lo-bl-oracle-v3,lo-bl-h3ctx-v1 OUT=${P}_bl sbatch --parsable $S)
#   c=$(RUNS=lo-wb-h3ctx-v2,lo-wb-h3ctx-v3,sp-h3ctx-v2,sp-h3ctx-v3,lo-wb-h3ctx-v1      OUT=${P}_wb sbatch --parsable $S)
#   MERGE=${P}_id,${P}_bl,${P}_wb sbatch --dependency=afterany:$a:$b:$c --mem=8G --cpus-per-task=2 --time=00:10:00 --job-name=lpd-m3-merge $S
# Output: runs/lpd-m3/diag.json and diag.md (each part rewrites its own files after every run; the merge joins what is there).
#SBATCH --job-name=lpd-m3-diag
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PY" -u "$DW/srcfield/lpd/diagnose.py" --out "${OUT:-$DW/runs/lpd-m3}" ${RUNS:+--runs "$RUNS"} ${MERGE:+--merge "$MERGE"} ${EXTRA:-}
echo LPD_DIAG_DONE
