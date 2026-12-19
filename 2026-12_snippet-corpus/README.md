# Snippet corpus — raw AP + LF snippets with the ibleatools extractor

Stage 1: the NP1 corpus of the paper (2026_W50 features): 1,049 insertions, 5,221 snippets
of 5 s at the exact W50 start times (300, 600, …, 1500 s; 14 insertions have 2–4).
Raw int16 only, no histology, no pre-processing (NP1/NP2 harmonisation comes later, as a
separate versioned product). Stage 2, the multi-area NP2 corpus, is not set up yet.

- `make_corpus.py` (local) → `corpus_np1_2026_W50.csv`: pid, eid, pname, `;`-separated t_starts.
- `extract.py` → `$OUTPUT_ROOT/<pid>.h5` (default `~/ceph/ea/snippets/np1_2026_W50`), one
  recording group `recordings/<pid>`; `<pid>.error` holds the traceback of a failure.
- `merge.py` / `merge.sbatch` → one file `~/ceph/ea/snippets/snippets_np1_2026_W50.h5` with every
  `recordings/<pid>` group (HDF5 object copy: compressed chunks copied as is, ~160 MB/s, resumable).
  The per-insertion files are kept until the merged file is checked.
- Raw files on SDSC carry dataset uuids in their names; `extract.py` links them under plain
  SpikeGLX names in `$OUTPUT_ROOT/.staging/<pid>/`, using the Alyx-registered datasets only (some
  folders hold stale metas or duplicated data files).
- Venv `~/Documents/snippet-corpus/.venv` (uv, Python 3.12, CPU torch): ibleatools 1.1.1 from git + iblscripts a61338d for `deploy`. The shared ephys-atlas venv has ibleatools 0.6.0 (Python 3.11, too old).

Expected size: 652 GB uncompressed → ~240 GB (gzip 4 + shuffle measured 2.7× on an NP1 AP band),
~230 MB per insertion.
Measured (job 2544739): 2.5–3.0× compression, ~221 MB per insertion, ~20 s per insertion, ~30 insertions/min with 24 workers.
First run: 1,044 / 1,049 in 34 min (224 GB); the 5 failures were folder lookups (stale or duplicated files, loader returning no reader), fixed by taking the files from the Alyx dataset list.

## Commands

```bash
cd ~/Documents/sdsc-slurms/2026-12_snippet-corpus
PY=/mnt/home/owinter/Documents/snippet-corpus/.venv/bin/python
$PY -c "import importlib.metadata as m; print(m.version('ibleatools'))"   # >= 0.17.0

# Validation (login/interactive node): 3B, 3B _C, 3A, and an insertion with 2–4 snippets
OUTPUT_ROOT=~/ceph/ea/snippets/validation $PY -u extract.py --workers 4 --pids \
  00a96dee-1e8b-44cc-9cc3-aca704d2b594 0106dd46-8489-4346-880a-83b779d18aaf \
  00a824c0-e060-495f-9ebc-79c82fef4c67 0e2c1e20-5b81-4104-b1ee-325bb0e1a781

# Full run (resubmit to redo failures: existing .h5 are skipped), then merge
sbatch extract.sbatch
sbatch merge.sbatch

# Progress / errors
ls ~/ceph/ea/snippets/np1_2026_W50/*.h5 | wc -l
ls ~/ceph/ea/snippets/np1_2026_W50/*.error 2>/dev/null
du -sh ~/ceph/ea/snippets/np1_2026_W50
```
