"""Extract raw AP + LF snippets of a corpus of IBL insertions with the ibleatools snippet extractor.

One HDF5 file per insertion, ``<output>/<pid>.h5``, holding the recording group ``recordings/<pid>``
(layout: ``ephysatlas.snippet_extractor``), raw int16 samples, no pre-processing. Corpora:

- NP1 paper corpus (default): ``corpus_np1_2026_W50.csv`` (``make_corpus.py``), the exact W50 times;
- multi-area corpus: ``corpus_np2_multiarea.csv`` (``make_corpus_np2.py``), with ``--histology``.

With ``--histology`` each recording also gets its channel locations and their provenance:

- ``recordings/<pid>`` attrs ``histology_source`` (resolved, aligned, traced or none), ``pid``,
  ``eid``, ``pname``, ``subject``, ``session_date``;
- ``recordings/<pid>/histology/channels`` (x, y, z, atlas_id, acronym, one per data row) and
  ``histology/xyz_picks``, in the extractor's ``Histology`` layout, when the insertion is traced;
- ``recordings/<pid>/histology`` attrs ``source``, ``alignment_count``, ``alignment_resolved``,
  ``alignment_stored``, ``tracing_exists``, ``loader``, ``ibllib_version``.

The locations are those of ``brainbox.io.one.SpikeSortingLoader.load_channels``: resolved, else
the latest alignment, else the traced track. Select ``histology_source`` in (resolved, aligned) for
training; every recording can be used for inference.

Each file is written in the staging folder and moved into ``<output>`` once complete, so an
existing ``<pid>.h5`` is complete: a resubmitted job skips it. A failure leaves ``<pid>.error`` with the traceback.
The raw files registered in Alyx are linked under plain SpikeGLX names in
``<output>/.staging/<pid>/`` (SDSC names carry dataset uuids, and some folders hold
unregistered copies); ``source_ap_file`` in the output still resolves to the real SDSC path.
The LF files are only linked for NP1-family probes: NP2 LF is derived from AP by the extractor.

Usage on Popeye (see README.md)::

    python -u extract.py --pids <pid> [<pid> ...]   # validation
    python -u extract.py --workers 24                # NP1 corpus, sliced across array tasks
    python -u extract.py --corpus corpus_np2_multiarea.csv --output <folder> --histology --workers 24
"""

import argparse
import importlib.metadata
import logging
import os
import shutil
import time
import traceback
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import spikeglx
from deploy.iblsdsc import OneSdsc as ONE
from packaging.version import Version

FILE_CORPUS = Path(__file__).parent.joinpath("corpus_np1_2026_W50.csv")
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "/mnt/home/owinter/ceph/ea/snippets/np1_2026_W50"))
NP1_FAMILY = (1, "NHPlong")  # spikeglx major versions recording LF in a file of their own
MIN_IBLEATOOLS = Version("0.17.0")  # 3A / NHP / quad-base support and histology fill-in of the extractor
N_ONE_TRIES = 5  # Alyx sometimes answers 500 when many workers instantiate ONE at once


def retry(fun, *args, **kwargs):
    """Call ``fun``, retrying on transient Alyx errors."""
    for i in range(N_ONE_TRIES):
        try:
            return fun(*args, **kwargs)
        except Exception:
            if i == N_ONE_TRIES - 1:
                raise
            time.sleep(10 * (i + 1))


def registered_raw_files(eid: str, pname: str) -> dict[str, Path]:
    """Paths of the AP and, for NP1-family probes, LF raw files of an insertion, as registered in Alyx.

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
    one = retry(ONE)
    dsets = retry(one.list_datasets, eid, collection=collection, details=True)
    session_path = one.eid2path(eid)
    files = {}
    for band in ("ap", "lf"):
        if band == "lf":
            md = spikeglx.read_meta_data(next(p for n, p in files.items() if n.endswith(".ap.meta")))
            if spikeglx._get_neuropixel_major_version_from_meta(md) not in NP1_FAMILY:
                break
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


def histology_from_alyx_source(one: ONE, ins: dict) -> str:
    """Histology source of an insertion from its best Alyx trajectory, for insertions without spike sorting.

    Parameters
    ----------
    one : ONE
        Connected ONE instance.
    ins : dict
        Alyx insertion record.

    Returns
    -------
    str
        resolved, aligned, traced or none.
    """
    eq = (ins.get("json") or {}).get("extended_qc") or {}
    provenances = {t["provenance"] for t in retry(one.alyx.rest, "trajectories", "list", probe_insertion=ins["id"])}
    if not (ins.get("json") or {}).get("xyz_picks"):
        return "none"
    if "Ephys aligned histology track" in provenances and eq.get("alignment_stored"):
        return "resolved" if eq.get("alignment_resolved") else "aligned"
    return "traced" if "Histology track" in provenances else "none"


def channels_from_alyx(one: ONE, ins: dict, y: np.ndarray) -> dict:
    """Channel locations along the Alyx track (aligned if available) at the recorded site depths.

    Parameters
    ----------
    one : ONE
        Connected ONE instance.
    ins : dict
        Alyx insertion record.
    y : np.ndarray
        Axial position of each data row, in um.

    Returns
    -------
    dict
        x, y, z (m), atlas_id, acronym and axial_um, one entry per data row.
    """
    from brainbox.io.one import load_channels_from_insertion
    from iblatlas.atlas import AllenAtlas

    ba = AllenAtlas()
    xyz = retry(load_channels_from_insertion, ins, depths=y, one=one, ba=ba)
    atlas_id = ba.get_labels(xyz, mapping="Allen")
    acronym = ba.regions.id2acronym(atlas_id)
    return {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "atlas_id": atlas_id, "acronym": acronym, "axial_um": y}


def write_histology(file_h5: Path, pid: str) -> str:
    """Add the channel locations of an insertion and their provenance to its snippet file.

    Parameters
    ----------
    file_h5 : Path
        Snippet file holding ``recordings/<pid>``.
    pid : str
        Probe insertion id.

    Returns
    -------
    str
        The histology source: resolved, aligned, traced or none.
    """
    from brainbox.io.one import SpikeSortingLoader
    from ephysatlas._snippet_histology import ChannelLocations, Histology, _write_model

    one = retry(ONE)
    ins = retry(one.alyx.rest, "insertions", "read", id=pid)
    eq = (ins.get("json") or {}).get("extended_qc") or {}
    provenance = {
        "alignment_count": int(eq.get("alignment_count") or 0),
        "alignment_resolved": bool(eq.get("alignment_resolved", False)),
        "alignment_stored": str(eq.get("alignment_stored") or ""),
        "tracing_exists": bool(eq.get("tracing_exists", False)),
        "loader": "brainbox.io.one.SpikeSortingLoader.load_channels",
        "ibllib_version": importlib.metadata.version("ibllib"),
    }
    session = ins["session_info"]
    ssl = SpikeSortingLoader(one=one, pid=pid)
    try:
        channels = retry(ssl.load_channels)
        # "alf": resolved locations on file; "" or None: no histology
        source = {"alf": "resolved", "": "none", None: "none"}.get(ssl.histology, ssl.histology)
    except KeyError:  # no spike sorting: locations are computed from Alyx along the extractor's geometry
        channels, source = None, histology_from_alyx_source(one, ins)
    with h5py.File(file_h5, "a") as f:
        rec = f[f"recordings/{pid}"]
        rec.attrs.update(
            histology_source=source,
            pid=pid,
            eid=ins["session"],
            pname=ins["name"],
            subject=session["subject"],
            session_date=session["start_time"][:10],
        )
        if source == "none":
            return source
        y = rec["geometry/y"][()]
        if channels is None:
            channels = channels_from_alyx(one, ins, y)
            rows = np.arange(y.size)
            provenance["loader"] = "brainbox.io.one.load_channels_from_insertion"
        else:
            # Locations are in the order of the spike sorter's channels: map them onto the data rows.
            raw_ind = channels.get("rawInd")
            if raw_ind is None:
                raw_ind = retry(one.load_dataset, ssl.eid, "channels.rawInd.npy", collection=ssl.collection)
            row_of = {int(r): i for i, r in enumerate(raw_ind)}
            ind = rec["geometry/ind"][()].astype(int)
            missing = [i for i in ind if i not in row_of]
            assert not missing, f"{len(missing)} data channels have no location, e.g. {missing[:5]}"
            rows = np.array([row_of[i] for i in ind])
        # The sorter's probe coordinates must match the extractor's geometry up to a constant offset: older
        # sorter outputs put the first NP2 site at 0 um, ibl-neuropixel puts it at 20 um.
        offset = np.asarray(channels["axial_um"], dtype=float)[rows] - y
        assert np.ptp(offset) < 0.5, f"sorter and recording site depths differ beyond an offset: {offset[:6]}"
        provenance["axial_offset_um"] = float(np.median(offset))
        picks = (ins.get("json") or {}).get("xyz_picks")
        histology = Histology(
            channels=ChannelLocations(
                x=np.asarray(channels["x"], dtype=float)[rows].tolist(),
                y=np.asarray(channels["y"], dtype=float)[rows].tolist(),
                z=np.asarray(channels["z"], dtype=float)[rows].tolist(),
                atlas_id=np.asarray(channels["atlas_id"], dtype=int)[rows].tolist(),
                acronym=np.asarray(channels["acronym"])[rows].tolist(),
            ),
            xyz_picks=(np.asarray(picks, dtype=float) / 1e6).tolist() if picks else None,  # um -> m
        )
        group = rec.create_group("histology")
        _write_model(group, histology)
        group.attrs.update(source=source, **provenance)
    return source


def extract_pid(
    pid: str,
    eid: str,
    pname: str,
    t_starts: str,
    duration: float,
    output: Path = OUTPUT_ROOT,
    histology: bool = False,
    overwrite: bool = False,
) -> str:
    """Extract the snippets of one insertion into ``<output>/<pid>.h5``.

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
    output : Path
        Output folder.
    histology : bool
        Add the channel locations and their provenance (:func:`write_histology`).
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

    file_out = output.joinpath(f"{pid}.h5")
    file_error = output.joinpath(f"{pid}.error")
    if file_out.exists():
        if not overwrite:
            return "skipped"
        file_out.unlink()
    file_error.unlink(missing_ok=True)
    staging = output.joinpath(".staging", pid)
    shutil.rmtree(staging, ignore_errors=True)
    tic = time.perf_counter()
    source = ""
    try:
        ap_file = stage_raw_files(registered_raw_files(eid, pname), staging)
        file_tmp = staging.joinpath(f"{pid}.h5")
        extract_snippets(
            ap_file,
            file_tmp,
            name=pid,
            t_starts=[float(t) for t in t_starts.split(";")],
            duration=duration,
        )
        if histology:
            source = f", histology {write_histology(file_tmp, pid)}"
        shutil.move(file_tmp, file_out)
    except Exception:  # noqa: BLE001 - any failure is logged per pid, the sweep goes on
        file_error.write_text(traceback.format_exc())
        print(f"{pid} ERROR, see {file_error}", flush=True)
        return "error"
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(
        f"{pid} done in {time.perf_counter() - tic:.0f} s, {file_out.stat().st_size / 1e6:.0f} MB{source}", flush=True
    )
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, default=FILE_CORPUS, help="corpus CSV (default: NP1 W50)")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT, help="output folder (default: $OUTPUT_ROOT)")
    parser.add_argument("--histology", action="store_true", help="add channel locations and their provenance")
    parser.add_argument("--pids", nargs="*", default=None, help="explicit pid list (validation runs)")
    parser.add_argument("--limit", type=int, default=None, help="at most N pids after array slicing")
    parser.add_argument("--workers", type=int, default=1, help="pids extracted in parallel")
    parser.add_argument("--overwrite", action="store_true", help="redo pids whose file exists")
    args = parser.parse_args()

    version = Version(importlib.metadata.version("ibleatools"))
    assert version >= MIN_IBLEATOOLS, f"ibleatools {version} < {MIN_IBLEATOOLS}: update the venv"
    args.output.mkdir(parents=True, exist_ok=True)

    df_corpus = pd.read_csv(Path(__file__).parent.joinpath(args.corpus))
    df_corpus = df_corpus[df_corpus["n_snippets"] > 0]  # insertions without raw data on SDSC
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
        f"{args.workers} workers -> {args.output}",
        flush=True,
    )

    jobs = [
        joblib.delayed(extract_pid)(
            pid=r.pid,
            eid=r.eid,
            pname=r.pname,
            t_starts=r.t_starts,
            duration=r.duration,
            output=args.output,
            histology=args.histology,
            overwrite=args.overwrite,
        )
        for r in df_corpus.itertuples()
    ]
    status = joblib.Parallel(n_jobs=args.workers, backend="loky")(jobs)
    print(pd.Series(status).value_counts().to_string(), flush=True)


if __name__ == "__main__":
    main()
