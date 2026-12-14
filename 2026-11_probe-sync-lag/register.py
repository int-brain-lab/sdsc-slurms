"""Register the re-extracted probe sync and spike times on Alyx as a new default revision, and copy them to Flatiron.

For each pid of `pids.csv` with an `extract.json`, the files written by `sync_lag.py --step extract` are:

- `raw_ephys_data/<probe>/*.sync.npy`, `*.timestamps.npy`: corrected probe sync;
- `alf/<pname>/<sorter>/spikes.times.npy`: re-extracted spike times, one per spike sorting collection (none for the
  insertions that were never spike sorted).

The Flatiron data is owned by `ibl` and written as datauser from the SDSC host, where popeye's
`/mnt/sdceph/users/ibl/data` is mounted as `/mnt/ibl`. Hence two steps:

- `--step stage`, on popeye (genx, see `register.sbatch`): checks each pid, copies its files into the ALF session
  tree `STAGE/<lab>/Subjects/<subject>/<date>/<number>/<collection>/#REVISION#/` in quarantine, and lists them in
  `STAGE/staged.pqt`. Pids that fail a check are listed in `STAGE/excluded.pqt` and not staged.
- `--step register`, on the SDSC host as datauser: registers the staged files of each session with `SDSCPatcher`,
  which also copies them to Flatiron, and logs the datasets to `REGISTER_FILE`, next
  to this script (the quarantine folder belongs to the popeye user and is read-only for datauser). The older revisions are
  protected by release tags, so the registration is forced into the new revision and leaves them untouched. The new
  datasets become the default. Dry by default, `--commit` registers and copies.

Checks per pid, a failure excludes the pid (and the whole session at registration):
- the last-edge sync fit passed QC, or the released first-edge fit fails it too (old 3B probes with a fit residual
  above tolerance whatever the pairing: the correction is then no worse than the release);
- per collection, the median shift of the spike times is -k * 0.5 s, within 10 ms;
- per collection, the default `spikes.times` and `spikes.samples` on Alyx are in the same revision, so the new times
  supersede times computed from the same samples.
Files without an Alyx record (probes never synced) are registered as new datasets, flagged `new` in `staged.pqt`.

    python register.py --step stage --pids c893c0a3-5597-49cf-baa1-60efdfdef542       # popeye
    python register.py --step register --pids c893c0a3-5597-49cf-baa1-60efdfdef542    # SDSC host, dry run
    python register.py --step register --pids c893c0a3-5597-49cf-baa1-60efdfdef542 --commit --created-by olivier
"""

import argparse
import logging
import re
import shutil
from pathlib import Path

import pandas as pd

REVISION = "2026-12-14"
OUTPUT_PATH = Path("/mnt/home/owinter/ceph/sync_lag")
# the same quarantine folder, seen from popeye and from the SDSC host
STAGE_ROOTS = [Path("/mnt/sdceph/users/ibl/data/quarantine"), Path("/mnt/ibl/quarantine")]
STAGE_PATH = next((p for p in STAGE_ROOTS if p.exists()), STAGE_ROOTS[0]).joinpath(f"{REVISION}_probe-sync-lag")
PIDS = pd.read_csv(Path(__file__).parent.joinpath("pids.csv"))
REGISTER_FILE = Path(__file__).parent.joinpath(f"{REVISION}_register.pqt")
H = 0.5  # half-period of the imec sync (s)
TOL_SHIFT = 0.01  # tolerance on the median spike time shift (s)

_logger = logging.getLogger("ibllib")


def get_one():
    """Remote ONE instance on the SDSC file system."""
    from deploy.iblsdsc import CACHE_DIR_FI, OneSdsc

    return OneSdsc(cache_rest=None, mode="remote", cache_dir=CACHE_DIR_FI)


def default_dataset(one, eid, collection, name):
    """Default Alyx dataset record of a session, collection and name, None if absent."""
    dsets = one.alyx.rest(
        "datasets", "list", session=eid, collection=collection, name=name, default_dataset=True, no_cache=True
    )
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
    list of dict
        One per file to register: `collection` (without revision), `name`, `file` (extraction output) and `new`
        (no Alyx record yet).
    """
    out_dir = OUTPUT_PATH.joinpath(rec.pid)
    extract = pd.read_json(out_dir.joinpath("extract.json"), typ="series")
    assert extract["qc_fit"] or not extract["qc_fit_first_edge"], (
        f"{rec.pid}: last-edge sync fit fails QC while the released first-edge fit passes"
    )
    raw = sorted(out_dir.glob("raw_ephys_data/*/*.npy"))
    assert sorted(f.name.split(".")[-2] for f in raw) == ["sync", "timestamps"], f"{rec.pid}: raw sync files {raw}"
    files = []
    for f in raw + sorted(out_dir.glob("alf/**/spikes.times.npy")):
        collection = f.parent.relative_to(out_dir).as_posix()
        dset = default_dataset(one, rec.eid, collection, f.name)
        files.append({"collection": collection, "name": f.name, "file": str(f), "new": dset is None})
        if f.name != "spikes.times.npy":
            continue
        shift = extract[f"shift_s.{collection}"]
        assert abs(shift + rec.k * H) < TOL_SHIFT, f"{rec.pid} {collection}: shift {shift} s, k = {rec.k}"
        samples = default_dataset(one, rec.eid, collection, "spikes.samples.npy")
        if dset is not None:  # a collection never synced has no spikes.times
            assert dset["revision"] == samples["revision"], (
                f"{rec.pid} {collection}: spikes.times revision {dset['revision']}, "
                f"spikes.samples revision {samples['revision']}"
            )
    return files


def session_path(rec):
    """Staged ALF session path of a row of `pids.csv` or `staged.pqt`."""
    return STAGE_PATH.joinpath(rec.lab, "Subjects", rec.subject, str(rec.date), f"{int(rec.number):03d}")


def stage(pids=None):
    """Check and copy the extraction outputs to quarantine, update `staged.pqt` and `excluded.pqt`."""
    one = get_one()
    file_staged, file_excluded = STAGE_PATH.joinpath("staged.pqt"), STAGE_PATH.joinpath("excluded.pqt")
    staged = pd.read_parquet(file_staged) if file_staged.exists() else pd.DataFrame(columns=["pid"])
    todo = PIDS if not pids else PIDS[PIDS.pid.isin(pids)]
    todo = todo[[OUTPUT_PATH.joinpath(p, "extract.json").exists() for p in todo.pid]]
    todo = todo[~todo.pid.isin(staged.pid)]
    rows, excluded = [], []
    for rec in todo.itertuples():
        try:
            files = check_pid(one, rec)
        except AssertionError as e:
            _logger.error(f"{rec.pid} excluded: {e}")
            excluded.append({"pid": rec.pid, "reason": str(e)})
            continue
        for f in files:
            dest = session_path(rec).joinpath(f["collection"], f"#{REVISION}#", f["name"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f["file"], dest)
            dest.chmod(0o644)
            rows.append({k: getattr(rec, k) for k in ["pid", "eid", "lab", "subject", "date", "number", "k", "bwm"]}
                        | {"collection": f["collection"], "name": f["name"], "new": f["new"]})
        print(f"{rec.pid} staged: {len(files)} files, {sum(f['new'] for f in files)} new")
    STAGE_PATH.mkdir(parents=True, exist_ok=True)
    if rows:
        staged = pd.concat([staged, pd.DataFrame(rows)], ignore_index=True)
        staged.to_parquet(file_staged)
    if excluded:
        old = pd.read_parquet(file_excluded) if file_excluded.exists() else pd.DataFrame(columns=["pid"])
        pd.concat([old[~old.pid.isin([e["pid"] for e in excluded])], pd.DataFrame(excluded)]).to_parquet(file_excluded)
    print(f"{staged.pid.nunique()} pids staged, {len(excluded)} excluded in this run")


def register(pids=None, commit=False, created_by=None):
    """Register and copy to Flatiron the staged files, one call per session, update `register.pqt`.

    `created_by` is the Alyx user the datasets are attributed to, default the user of the ONE token.
    """
    from ibllib import __version__ as ibllib_version
    from ibllib.oneibl.patcher import SDSCPatcher

    patcher = SDSCPatcher(get_one())
    staged = pd.read_parquet(STAGE_PATH.joinpath("staged.pqt"))
    file_register = REGISTER_FILE
    done = pd.read_parquet(file_register) if file_register.exists() else pd.DataFrame(columns=["pid", "eid"])
    todo = staged if not pids else staged[staged.pid.isin(pids)]
    # all the probes of a session are registered together: a session with an excluded or unstaged pid waits
    complete = PIDS.groupby("eid").pid.apply(set).to_dict()
    for eid, df_session in todo[~todo.eid.isin(done.eid)].groupby("eid"):
        if set(df_session.pid) != complete[eid]:
            _logger.warning(f"{eid}: pids not all staged {complete[eid] - set(df_session.pid)}, skipped")
            continue
        file_list = [session_path(r).joinpath(r.collection, f"#{REVISION}#", r.name) for r in df_session.itertuples()]
        assert all(f.exists() for f in file_list), f"{eid}: missing staged files"
        if not commit:
            # dry registration returns the POST data, one per session
            payload = patcher.register_dataset(file_list, dry=True, force=True, versions=ibllib_version, created_by=created_by)[0]
            print(eid, *payload["filenames"], sep="\n  ")
            continue
        response = patcher.patch_dataset(
            file_list, dry=False, force=True, default=True, versions=ibllib_version, created_by=created_by
        )
        rows = [
            {"pid": r.pid, "eid": eid, "collection": re.sub(r"/#[^/]+#$", "", d["collection"]), "name": d["name"],
             "dataset_id": d["id"], "revision": d["revision"], "default": d["default"]}
            for r, d in zip(df_session.itertuples(), response)
        ]
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_parquet(file_register)
        assert all(r["revision"] == REVISION for r in rows), f"{eid}: unexpected revision {rows}"
        print(f"{eid}: {len(rows)} datasets registered")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--step", choices=["stage", "register"], required=True)
    parser.add_argument("--pids", nargs="*", help="subset of pids, default all of pids.csv")
    parser.add_argument("--commit", action="store_true", help="register: register and copy, otherwise dry run")
    parser.add_argument("--created-by", help="register: Alyx user the datasets are attributed to")
    args = parser.parse_args()
    if args.step == "stage":
        stage(pids=args.pids)
    else:
        register(pids=args.pids, commit=args.commit, created_by=args.created_by)
