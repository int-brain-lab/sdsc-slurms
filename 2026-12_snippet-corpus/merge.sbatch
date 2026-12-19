#!/usr/bin/bash
#SBATCH -p genx
#SBATCH --job-name="snippets_merge"
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH --time=23:59:59
#SBATCH -o /mnt/home/owinter/Documents/sdsc-slurms/2026-12_snippet-corpus/_log_.%x_%j.out
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=olivier.winter@internationalbrainlab.org

# Sequential, I/O bound copy of the per-insertion files into one ~240 GB file: one core is enough.
# Resubmitting resumes; pass --input / --output to override the defaults.
PYTHON_EXEC=/mnt/home/owinter/Documents/snippet-corpus/.venv/bin/python
PYTHON_SCRIPT=~/Documents/sdsc-slurms/2026-12_snippet-corpus/merge.py

$PYTHON_EXEC -u $PYTHON_SCRIPT "$@"
