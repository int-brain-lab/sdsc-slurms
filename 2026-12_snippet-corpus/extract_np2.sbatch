#!/usr/bin/bash
#SBATCH -p gen
#SBATCH --job-name="snippets_np2"
#SBATCH --cpus-per-task=48
#SBATCH --ntasks=1
#SBATCH --time=23:59:59
#SBATCH -o /mnt/home/owinter/Documents/sdsc-slurms/2026-12_snippet-corpus/_log_.%x_%j.out
#SBATCH -e /mnt/home/owinter/Documents/sdsc-slurms/2026-12_snippet-corpus/_log_.%x_%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=olivier.winter@internationalbrainlab.org

# Raw AP + derived LF snippets of the multi-area insertions (2,467 with raw data, 12,240 x 5 s), with histology provenance
# Single-threaded workers: each pid is I/O + gzip bound (~1.4 s gzip per 5 s AP snippet).
# Resubmitting skips the pids whose .h5 exists.
PYTHON_EXEC=/mnt/home/owinter/Documents/snippet-corpus/.venv/bin/python
PYTHON_SCRIPT=~/Documents/sdsc-slurms/2026-12_snippet-corpus/extract.py

# own venv (uv, Python 3.12, ibleatools 1.1.1 from git, CPU torch): the shared one has ibleatools 0.6.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

$PYTHON_EXEC -u $PYTHON_SCRIPT --corpus corpus_np2_multiarea.csv --output /mnt/home/owinter/ceph/ea/snippets/np2_multiarea --histology --workers 24 "$@"
