#!/usr/bin/bash
#SBATCH -p genx
#SBATCH --job-name="sync_lag_stage"
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH -o /mnt/home/owinter/Documents/sdsc-slurms/2026-11_probe-sync-lag/_log_.%x_%j.out
#SBATCH -e /mnt/home/owinter/Documents/sdsc-slurms/2026-11_probe-sync-lag/_log_.%x_%j.err

PYTHON_EXEC=/mnt/home/owinter/Documents/sync-lag/.venv/bin/python
PYTHON_SCRIPT=~/Documents/sdsc-slurms/2026-11_probe-sync-lag/register.py

module load python/3.11

$PYTHON_EXEC -u $PYTHON_SCRIPT --step stage $@  # [--pids ...]
