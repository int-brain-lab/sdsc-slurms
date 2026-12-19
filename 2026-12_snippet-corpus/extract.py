"""Extract the raw AP + LF snippets of the NP1 paper corpus with the ibleatools snippet extractor.

One HDF5 file per insertion, ``$OUTPUT_ROOT/<pid>.h5``, holding the recording group
``recordings/<pid>`` (layout: ``ephysatlas.snippet_extractor``). Raw int16 samples only: no
histology, no pre-processing. The snippet times are the exact W50 ones
(``corpus_np1_2026_W50.csv``, built by ``make_corpus.py``).

The extractor writes a ``.partial`` file and renames it on success, so an existing ``<pid>.h5``
is complete: a resubmitted job skips it. A failure leaves ``<pid>.error`` with the traceback.
The raw files registered in Alyx are linked under plain SpikeGLX names in
``$OUTPUT_ROOT/.staging/<pid>/`` (SDSC names carry dataset uuids, and some folders hold
unregistered copies); ``source_ap_file`` in the output still resolves to the real SDSC path.

Usage on Popeye (see README.md)::

    python -u extract.py --pids <pid> [<pid> ...]   # validation
    python -u extract.py --workers 24                # full corpus, sliced across array tasks
"""

import argparse
import importlib.metadata
import logging
import os
import shutil
import time
import traceback
from pathlib import Path

import joblib
import pandas as pd
from deploy.iblsdsc import OneSdsc as ONE
from packaging.version import Version

FILE_CORPUS = Path(__file__).parent.joinpath("corpus_np1_2026_W50.csv")
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "/mnt/home/owinter/ceph/ea/snippets/np1_2026_W50"))
MIN_IBLEATOOLS = Version("0.17.0")  # 3A / NHP / quad-base support and histology fill-in of the extractor
N_ONE_TRIES = 5  # Alyx sometimes answers 500 when many workers instantiate ONE at once


def registered_raw_files(eid: str, pname: str) -> dict[str, Path]:
    """Paths of the AP and LF raw files of an insertion, as registered in Alyx.

    On SDSC every file name carries its Alyx dataset id (``x.imec.ap.<uuid>.cbin``). Some probe
    folders hold more than one copy of a file (stale metas of another SpikeGLX run, duplicated
    data files): only the registered datasets are used. Retries on transient Alyx errors.

    Parameters
    ----------
    eid, pname : str
        Session id and probe name.

    Returns
    -------
    dict[str, Path]
        Paths keyed by plain SpikeGLX name, e.g. ``_spikeglx_ephysData_g0_t0.imec0.ap.cbin``.
    """
    collection = f"raw_ephys_data/{pname}"
    for i in range(N_ONE_TRIES):
        try:
            one = ONE()
            dsets = one.list_datasets(eid, collection=collection, details=True)
            session_path = one.eid2path(eid)
            break
        except Exception:
            if i == N_ONE_TRIES - 1:
                raise
            time.sleep(10 * (i + 1))
    files = {}
    for band in ("ap", "lf"):
        for ext in ("cbin", "meta", "ch"):
            rows = dsets[dsets["rel_path"].str.match(rf".*/_spikeglx_ephysData_.*\.{band}\.{ext}$")]
            assert len(rows) == 1, f"{len(rows)} registered {band}.{ext} datasets in {eid} {collection}"
            rel_path, uuid = Path(rows["rel_path"].iloc[0]), rows.index[0]
            path = session_path.joinpath(rel_path.parent, f"{rel_path.stem}.{uuid}{rel_path.suffix}")
            assert path.exists(), f"{path} not on disk"
            files[rel_path.name] = path
    return files


def stage_raw_files(files: dict[str, Path], staging: Path) -> Path:
    """Link the raw files under their plain SpikeGLX names, as the extractor expects them.

    Parameters
    ----------
    files : dict[str, Path]
        Output of :func:`registered_raw_files`.
    staging : Path
        Folder in which to create the links.

    Returns
    -------
    Path
        The linked AP ``.cbin`` file.
    """
    staging.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        staging.joinpath(name).symlink_to(path)
    return next(staging.glob("*.ap.cbin"))


def extract_pid(pid: str, eid: str, pname: str, t_starts: str, duration: float, overwrite: bool = False) -> str:
    """Extract the snippets of one insertion into ``OUTPUT_ROOT/<pid>.h5``.

    Parameters
    ----------
    pid : str
        Probe insertion id, also the recording name inside the file.
    eid, pname : str
        Session id and probe name, to find the raw files without an Alyx lookup by pid.
    t_starts : str
        Snippet start times in seconds, ``;``-separated.
    duration : float
        Snippet length in seconds.
    overwrite : bool
        Delete and redo an existing output file.

    Returns
    -------
    str
        ``"done"``, ``"skipped"`` or ``"error"``.
    """
    from ephysatlas.snippet_extractor import extract_snippets  # imported in the worker

    # The extractor logs the size and compression ratio of each recording.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    file_out = OUTPUT_ROOT.joinpath(f"{pid}.h5")
    file_error = OUTPUT_ROOT.joinpath(f"{pid}.error")
    if file_out.exists():
        if not overwrite:
            return "skipped"
        file_out.unlink()
    file_error.unlink(missing_ok=True)
    staging = OUTPUT_ROOT.joinpath(".staging", pid)
    shutil.rmtree(staging, ignore_errors=True)
    tic = time.perf_counter()
    try:
        ap_file = stage_raw_files(registered_raw_files(eid, pname), staging)
        extract_snippets(
            ap_file,
            file_out,
            name=pid,
            t_starts=[float(t) for t in t_starts.split(";")],
            duration=duration,
        )
    except Exception:  # noqa: BLE001 - any failure is logged per pid, the sweep goes on
        file_error.write_text(traceback.format_exc())
        print(f"{pid} ERROR, see {file_error}", flush=True)
        return "error"
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"{pid} done in {time.perf_counter() - tic:.0f} s, {file_out.stat().st_size / 1e6:.0f} MB", flush=True)
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pids", nargs="*", default=None, help="explicit pid list (validation runs)")
    parser.add_argument("--limit", type=int, default=None, help="at most N pids after array slicing")
    parser.add_argument("--workers", type=int, default=1, help="pids extracted in parallel")
    parser.add_argument("--overwrite", action="store_true", help="redo pids whose file exists")
    args = parser.parse_args()

    version = Version(importlib.metadata.version("ibleatools"))
    assert version >= MIN_IBLEATOOLS, f"ibleatools {version} < {MIN_IBLEATOOLS}: update the venv"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    df_corpus = pd.read_csv(FILE_CORPUS)
    if args.pids:
        df_corpus = df_corpus[df_corpus["pid"].isin(args.pids)]
        assert len(df_corpus) == len(set(args.pids)), "some pids are not in the corpus"
    task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
    df_corpus = df_corpus.iloc[task_id::n_tasks]
    if args.limit is not None:
        df_corpus = df_corpus.iloc[: args.limit]
    print(
        f"ibleatools {version}, task {task_id}/{n_tasks}: {len(df_corpus)} pids, "
        f"{args.workers} workers -> {OUTPUT_ROOT}",
        flush=True,
    )

    jobs = [
        joblib.delayed(extract_pid)(
            pid=r.pid, eid=r.eid, pname=r.pname, t_starts=r.t_starts, duration=r.duration, overwrite=args.overwrite
        )
        for r in df_corpus.itertuples()
    ]
    status = joblib.Parallel(n_jobs=args.workers, backend="loky")(jobs)
    print(pd.Series(status).value_counts().to_string(), flush=True)


if __name__ == "__main__":
    main()
