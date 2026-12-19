#!/usr/bin/bash
#SBATCH -p gen
#SBATCH --job-name="snippets_np1"
#SBATCH --cpus-per-task=48
#SBATCH --ntasks=1
#SBATCH --time=23:59:59
#SBATCH -o /mnt/home/owinter/Documents/sdsc-slurms/2026-12_snippet-corpus/_log_.%x_%j.out
#SBATCH -e /mnt/home/owinter/Documents/sdsc-slurms/2026-12_snippet-corpus/_log_.%x_%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=olivier.winter@internationalbrainlab.org

# Raw AP + LF snippets of the 1,049 NP1 paper insertions (5,221 x 5 s) -> $OUTPUT_ROOT/<pid>.h5
# Single-threaded workers: each pid is I/O + gzip bound (~1.4 s gzip per 5 s AP snippet).
# Resubmitting skips the pids whose .h5 exists.
PYTHON_EXEC=/mnt/home/owinter/Documents/snippet-corpus/.venv/bin/python
PYTHON_SCRIPT=~/Documents/sdsc-slurms/2026-12_snippet-corpus/extract.py

# own venv (uv, Python 3.12, ibleatools 1.1.1 from git, CPU torch): the shared one has ibleatools 0.6.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

$PYTHON_EXEC -u $PYTHON_SCRIPT --workers 24 "$@"
