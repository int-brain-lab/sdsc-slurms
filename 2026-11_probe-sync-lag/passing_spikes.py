"""Register corrected `passingSpikes.table.pqt` in revision `REVISION`, from the corrected spike times.

The probe sync lag patch (`register.py`, 2026-12-14) recomputed `spikes.times` but not `passingSpikes.table.pqt`, the
spikes of the good units that `SpikeSortingLoader.load_spike_sorting(good_units=True)` loads, and so the BWM loader
`brainwidemap.bwm_loading.load_good_units`: its `times` column is still shifted by k * 0.5 s.

The table is `spikes[mask]` with mask = the spikes of its clusters, its columns being the spikes attributes. For each
pid of `pids.csv` and each collection holding a default `passingSpikes.table.pqt` (revision R), this script:
- loads `spikes.times`, `spikes.samples` and `spikes.clusters` of revision R, and `spikes.times` of `REVISION`;
- checks that the table `times`, `samples` and `clusters` equal the R spikes masked by the table's clusters, bit for
  bit, and that the masked corrected times are shifted by -k * 0.5 s. For the collections corrected in place by
  `overwrite.py` (`OVERWRITTEN`), R `spikes.times` are already corrected: the table `times` must be them shifted by
  k * 0.5 s, up to the drift;
- writes the table with the corrected `times` into `OUT_PATH/<lab>/Subjects/.../<collection>/#REVISION#/`.
With `--commit` it registers them with `SDSCPatcher`, forced into the new revision as the older ones are protected, one
call per session, and logs the datasets to `LOG_FILE`. The new datasets become the default.

Runs on the SDSC host as datauser (`/mnt/ibl`), see README.md for the environment. Dry by default.

    python passing_spikes.py                                  # dry run: checks, tables written to quarantine, payloads
    python passing_spikes.py --pids c893c0a3-5597-49cf-baa1-60efdfdef542
    python passing_spikes.py --commit --created-by olivier
"""

import argparse
import re

import numpy as np
import pandas as pd

from register import PIDS, REVISION, STAGE_PATH, TOL_SHIFT, H, get_one

NAME = "passingSpikes.table.pqt"
OUT_PATH = STAGE_PATH.parent.joinpath(f"{REVISION}_probe-sync-lag_passingSpikes")
LOG_FILE = OUT_PATH.joinpath("register.pqt")
EXCLUDED_PIDS = ["7b00f29f-f67f-4fa9-b4c9-e844c44b7b6b"]  # SH011 2020-02-06 probe01, not patched (register.py)
# MM012 2023-09-01: re-sorted on 2026-12-14 with the identity placeholder sync (times and table consistent, both wrong),
# not public, waits for its own patch round (overwrite.py, iblalyx scripts/2026-12-17_probe_sync_lag_restore_defaults.py)
EXCLUDED_EIDS = ["cd12492b-4d28-437e-93ed-485665483cc8"]
# collections whose spikes.times were corrected in place by overwrite.py (same dataset, no new revision): their table
# holds the shifted times of the spikes that are now corrected
OVERWRITTEN = {(r.eid, r.collection) for f in STAGE_PATH.parent.glob(f"{REVISION}_probe-sync-lag_overwrite*.pqt")
               for r in pd.read_parquet(f).itertuples()}
TOL_SPREAD = 1e-3  # s, spread of the shift of the overwritten collections (clock drift)


def find_tables(one, rec):
    """Default `passingSpikes.table.pqt` datasets of the collections of an insertion."""
    dsets = one.alyx.rest("datasets", "list", session=rec.eid, name=NAME, default_dataset=True,
                          django=f"collection__startswith,alf/{rec.pname}", no_cache=True)
    return [d for d in dsets if re.match(rf"^alf/{rec.pname}(/[^/]+)?$", d["collection"])]


def correct_table(one, rec, dset):
    """
    Corrected table of one `passingSpikes.table.pqt` dataset.

    Parameters
    ----------
    one : one.api.OneAlyx
        ONE instance on the SDSC file system.
    rec : namedtuple
        Row of `pids.csv`.
    dset : dict
        Alyx record of the table.

    Returns
    -------
    pandas.DataFrame
        The table with the corrected `times`.
    float
        Median shift of the corrected times (s).
    """
    collection, revision = dset["collection"], dset["revision"]
    assert revision != REVISION, f"{rec.pid} {collection}: already corrected"

    def load(name, rev):
        # ONE returns the last revision up to `rev`, and the default one for None: '0' sorts right after the
        # no-revision datasets (''), whereas the default spikes.times is now `REVISION`
        return one.load_dataset(rec.eid, name, collection=collection, revision=rev or "0")

    table = load(NAME, revision)
    times, samples, clusters = (load(f"spikes.{a}.npy", revision) for a in ("times", "samples", "clusters"))
    new_times = load("spikes.times.npy", REVISION)
    assert new_times.size == times.size == samples.size, f"{rec.pid} {collection}: spikes sizes differ"
    mask = np.isin(clusters, np.unique(table["clusters"]))
    assert mask.sum() == len(table), f"{rec.pid} {collection}: {mask.sum()} masked spikes, {len(table)} in the table"
    overwritten = (rec.eid, collection) in OVERWRITTEN
    for col, ref in (("samples", samples), ("clusters", clusters)) + (() if overwritten else (("times", times),)):
        assert np.array_equal(table[col].to_numpy(), ref[mask]), f"{rec.pid} {collection}: table {col} != spikes[mask]"
    d = new_times[mask] - table["times"].to_numpy()
    if d.size == 0:  # no good unit: the empty table is registered unchanged, so that every table is superseded
        return table, np.nan
    shift = float(np.median(d))
    assert abs(shift + rec.k * H) < TOL_SHIFT, f"{rec.pid} {collection}: shift {shift} s, k = {rec.k}"
    if overwritten:  # the times went through the shifted sync: shift constant up to the drift
        assert np.ptp(d) < TOL_SPREAD, f"{rec.pid} {collection}: shift spread {np.ptp(d)} s"
    table = table.copy()
    table["times"] = new_times[mask]
    return table, shift


def main(pids=None, commit=False, created_by=None):
    one = get_one()
    todo = PIDS[~PIDS.pid.isin(EXCLUDED_PIDS) & ~PIDS.eid.isin(EXCLUDED_EIDS)]
    todo = todo if not pids else todo[todo.pid.isin(pids)]
    rows = []
    for rec in todo.itertuples():
        for dset in find_tables(one, rec):
            if dset["revision"] == REVISION:
                print(f"{rec.pid} {dset['collection']}: already in {REVISION}, skipped")
                continue
            table, shift = correct_table(one, rec, dset)
            session = OUT_PATH.joinpath(rec.lab, "Subjects", rec.subject, str(rec.date), f"{int(rec.number):03d}")
            file = session.joinpath(dset["collection"], f"#{REVISION}#", NAME)
            file.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(file)
            rows.append({"pid": rec.pid, "eid": rec.eid, "collection": dset["collection"], "old_id": dset["url"][-36:],
                         "old_revision": dset["revision"], "n_spikes": len(table), "shift_s": shift, "file": str(file)})
            print(f"{rec.pid} {dset['collection']} (revision {dset['revision']}): {len(table)} spikes, shift {shift:+.4f} s")
    df = pd.DataFrame(rows)
    print(f"{len(df)} tables, {df.pid.nunique() if len(df) else 0} pids, {df.eid.nunique() if len(df) else 0} sessions")
    if df.empty:
        return

    from ibllib import __version__ as ibllib_version
    from ibllib.oneibl.patcher import SDSCPatcher

    patcher = SDSCPatcher(one)
    done = pd.read_parquet(LOG_FILE) if LOG_FILE.exists() else pd.DataFrame(columns=["old_id"])
    for eid, df_session in df[~df.old_id.isin(done.old_id)].groupby("eid"):
        file_list = list(df_session.file)
        if not commit:
            payload = patcher.register_dataset(file_list, dry=True, force=True, versions=ibllib_version, created_by=created_by)[0]
            print(eid, *payload["filenames"], sep="\n  ")
            continue
        response = patcher.patch_dataset(file_list, dry=False, force=True, default=True, versions=ibllib_version,
                                         created_by=created_by)
        reg = df_session.assign(dataset_id=[d["id"] for d in response], revision=[d["revision"] for d in response],
                                default=[d["default"] for d in response])
        done = pd.concat([done, reg], ignore_index=True)
        done.to_parquet(LOG_FILE)
        assert (reg.revision == REVISION).all() and reg.default.all(), f"{eid}: {reg[['revision', 'default']]}"
        print(f"{eid}: {len(reg)} datasets registered")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pids", nargs="*", help="subset of pids, default all of pids.csv")
    parser.add_argument("--commit", action="store_true", help="register and copy, otherwise dry run")
    parser.add_argument("--created-by", help="Alyx user the datasets are attributed to")
    args = parser.parse_args()
    main(pids=args.pids, commit=args.commit, created_by=args.created_by)
