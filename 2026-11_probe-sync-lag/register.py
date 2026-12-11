"""Register the re-extracted probe sync and spike times on Alyx as a new default revision, and copy them to Flatiron.

For each pid of `pids.csv` with an `extract.json`, the files written by `sync_lag.py --step extract` are:

- `raw_ephys_data/<probe>/*.sync.npy`, `*.timestamps.npy`: corrected probe sync;
- `alf/<pname>/<sorter>/spikes.times.npy`: re-extracted spike times, one per spike sorting collection.

They are checked, then copied into an ALF session tree under `STAGE_PATH`, in a `#REVISION#` folder, and registered
with `SDSCPatcher`, which also copies them to the Flatiron mount. The older revisions are protected by release tags,
so the registration is forced into the new revision and leaves them untouched. The new datasets become the default.

Checks per pid, failures skip the whole session:
- `qc_fit` of the last-edge pairing passed;
- per collection, the median shift of the spike times is -k * 0.5 s, within 10 ms;
- per collection, the default `spikes.times` and `spikes.samples` on Alyx are in the same revision, so the new times
  supersede times computed from the same samples;
- every file to register is already registered on Alyx under the same collection and name.

Writes `OUTPUT_PATH/register.pqt`, one row per registered dataset (pid, eid, collection, name, dataset_id, revision),
and skips sessions already in it. Dry by default: `--commit` registers and copies.

Must run on popeye as a user that can write to the Flatiron mount `/mnt/ibl` (datauser), see
`2025-05_trials-extraction/04-register-trials-sdsc.py`.

    python register.py --pids c893c0a3-5597-49cf-baa1-60efdfdef542            # dry run, one pid
    python register.py --pids c893c0a3-5597-49cf-baa1-60efdfdef542 --commit   # register one session
    python register.py --commit                                                # all the others
"""

import argparse
import logging
import re
import shutil
from pathlib import Path

import pandas as pd

from deploy.iblsdsc import CACHE_DIR_FI, OneSdsc
from ibllib import __version__ as IBLLIB_VERSION
from ibllib.oneibl.patcher import SDSCPatcher

REVISION = "2026-12-14"
OUTPUT_PATH = Path("/mnt/home/owinter/ceph/sync_lag")
STAGE_PATH = Path("/mnt/home/owinter/ceph/sync_lag_patch")
PIDS = pd.read_csv(Path(__file__).parent.joinpath("pids.csv"))
H = 0.5  # half-period of the imec sync (s)
TOL_SHIFT = 0.01  # tolerance on the median spike time shift (s)

_logger = logging.getLogger("ibllib")


def default_dataset(one, eid, collection, name):
    """Default Alyx dataset record of a session, collection and name, None if absent."""
    dsets = one.alyx.rest("datasets", "list", session=eid, collection=collection, name=name, default_dataset=True, no_cache=True)
    assert len(dsets) <= 1, f"{len(dsets)} default datasets {eid} {collection}/{name}"
    return dsets[0] if dsets else None


def check_pid(one, rec):
    """
    Check the extraction outputs of one pid against its Alyx datasets.

    Parameters
    ----------
    one : one.api.OneAlyx
        Remote ONE instance.
    rec : namedtuple
        Row of `pids.csv`.

    Returns
    -------
    list of tuple
        (collection, local file) of every file to register, collection without revision.
    """
    out_dir = OUTPUT_PATH.joinpath(rec.pid)
    extract = pd.read_json(out_dir.joinpath("extract.json"), typ="series")
    assert extract["qc_fit"], f"{rec.pid}: last-edge sync fit failed QC"
    files = []
    for f in sorted(out_dir.glob("raw_ephys_data/*/*.npy")) + sorted(out_dir.glob("alf/**/spikes.times.npy")):
        collection = f.parent.relative_to(out_dir).as_posix()
        assert default_dataset(one, rec.eid, collection, f.name), f"{rec.pid}: {collection}/{f.name} not on Alyx"
        files.append((collection, f))
    raw = [f for c, f in files if c.startswith("raw_ephys_data")]
    assert {f.name.split(".")[-2] for f in raw} == {"sync", "timestamps"}, f"{rec.pid}: raw sync files {raw}"
    collections = [c for c, f in files if f.name == "spikes.times.npy"]
    assert collections, f"{rec.pid}: no spikes.times"
    for collection in collections:
        shift = extract[f"shift_s.{collection}"]
        assert abs(shift + rec.k * H) < TOL_SHIFT, f"{rec.pid} {collection}: shift {shift} s, k = {rec.k}"
        times = default_dataset(one, rec.eid, collection, "spikes.times.npy")
        samples = default_dataset(one, rec.eid, collection, "spikes.samples.npy")
        if times is not None:  # a collection never synced has no spikes.times
            assert times["revision"] == samples["revision"], (
                f"{rec.pid} {collection}: spikes.times revision {times['revision']}, "
                f"spikes.samples revision {samples['revision']}"
            )
    return files


def stage(rec, files):
    """Copy the files into `STAGE_PATH/<lab>/Subjects/<subject>/<date>/<number>/<collection>/#REVISION#/`."""
    session_path = STAGE_PATH.joinpath(rec.lab, "Subjects", rec.subject, rec.date, f"{rec.number:03d}")
    staged = []
    for collection, f in files:
        dest = session_path.joinpath(collection, f"#{REVISION}#", f.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        staged.append(dest)
    return staged


def main(pids=None, commit=False):
    one = OneSdsc(cache_rest=None, mode="remote", cache_dir=CACHE_DIR_FI)
    patcher = SDSCPatcher(one)
    file_register = OUTPUT_PATH.joinpath("register.pqt")
    done = pd.read_parquet(file_register) if file_register.exists() else pd.DataFrame(columns=["pid", "eid"])
    todo = PIDS if not pids else PIDS[PIDS.pid.isin(pids)]
    todo = todo[[OUTPUT_PATH.joinpath(p, "extract.json").exists() for p in todo.pid]]
    print(f"{len(todo)} pids with an extraction, {todo.eid.isin(done.eid).sum()} already registered")
    # All the probes of a session are registered in one call
    for eid, df_session in todo[~todo.eid.isin(done.eid)].groupby("eid"):
        try:
            files = {rec.pid: check_pid(one, rec) for rec in df_session.itertuples()}
        except AssertionError as e:
            _logger.error(f"{eid} skipped: {e}")
            continue
        staged = {rec.pid: stage(rec, files[rec.pid]) for rec in df_session.itertuples()}
        file_list = [f for ff in staged.values() for f in ff]
        if not commit:
            # dry registration returns the POST data, one per session
            payload = patcher.register_dataset(file_list, dry=True, force=True, versions=IBLLIB_VERSION)[0]
            print(eid, *payload["filenames"], sep="\n  ")
            continue
        response = patcher.patch_dataset(file_list, dry=False, force=True, default=True, versions=IBLLIB_VERSION)
        pid_of = {f: pid for pid, ff in staged.items() for f in ff}
        rows = [
            {"pid": pid_of[f], "eid": eid, "collection": re.sub(r"/#[^/]+#$", "", d["collection"]), "name": d["name"],
             "dataset_id": d["id"], "revision": d["revision"], "default": d["default"]}
            for f, d in zip(file_list, response)
        ]
        assert all(r["revision"] == REVISION for r in rows), f"{eid}: unexpected revision {rows}"
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_parquet(file_register)
        print(f"{eid}: {len(rows)} datasets registered")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pids", nargs="*", help="subset of pids, default all of pids.csv")
    parser.add_argument("--commit", action="store_true", help="register and copy, otherwise dry run")
    args = parser.parse_args()
    main(pids=args.pids, commit=args.commit)
