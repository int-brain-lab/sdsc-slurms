"""Overwrite the spike times of spike sortings registered after the probe sync patch, from the corrected sync.

On 2026-12-11, 10 MM012 sessions (30 insertions) got a new `iblsorter` spike sorting. It was registered after the
extraction of `sync_lag.py`, and its `spikes.times` come from the released first-edge probe sync, so they are shifted
by k * 0.5 s. For each pid of `pids.csv`, this script finds every spike sorting collection whose default
`spikes.times` is not in revision `REVISION`, and recomputes it from `spikes.samples` through the corrected probe sync
(revision `REVISION`).

Each collection's current spike times are classified before anything is written (`classify`):
- `corrected`: equal to the recomputed times, already overwritten (the 30 collections of 2026-12-14), skipped;
- `shifted`: computed with the released first-edge sync, the median shift is -k * 0.5 s;
- `placeholder`: computed with the identity sync `[[0, 0], [1, 1]]` that a spike sorting re-run registers when it does
  not find the probe sync, so equal to `spikes.samples / fs` (MM012 2023-09-01, sorted on 2026-12-14/15). Restore the
  corrected sync as default first: iblalyx `scripts/2026-12-17_probe_sync_lag_restore_defaults.py`.
Anything else raises.

These datasets are not protected, so they are overwritten in place: same dataset, same revision. The registration is
not forced, so Alyx refuses any protected dataset. Runs on the SDSC host as datauser. The files are written to
`OUT_PATH` in quarantine, registered with `SDSCPatcher`, which copies them to Flatiron, and logged to `LOG_FILE`
(dated by the run, on commit only). Dry by default, `--commit` registers and copies.

    python overwrite.py                                   # dry run: checks, and the registration payloads
    python overwrite.py --eid cd12492b-4d28-437e-93ed-485665483cc8
    python overwrite.py --commit --created-by olivier
"""

import argparse
import datetime
import re

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from register import PIDS, REVISION, STAGE_PATH, TOL_SHIFT, H, default_dataset, get_one

OUT_PATH = STAGE_PATH.parent.joinpath(f"{REVISION}_probe-sync-lag_overwrite")
# The first run (2026-12-14) logged to `{REVISION}_probe-sync-lag_overwrite.pqt`; later runs are dated
LOG_FILE = STAGE_PATH.parent.joinpath(f"{REVISION}_probe-sync-lag_overwrite_{datetime.date.today()}.pqt")
TOL_PLACEHOLDER = 1e-5  # tolerance between spike times and spikes.samples / fs for the identity sync (s)


def apply_sync(sync_points, t):
    """Probe time to session time, as `ibllib.ephys.sync_probes.apply_sync` (importing sync_lag needs popeye)."""
    return interp1d(sync_points[:, 0], sync_points[:, 1], fill_value="extrapolate")(t)


def find_collections(one, rec):
    """Default `spikes.times` datasets of an insertion that are not in revision `REVISION`."""
    dsets = one.alyx.rest("datasets", "list", session=rec.eid, name="spikes.times.npy", default_dataset=True,
                          django=f"collection__startswith,alf/{rec.pname}", no_cache=True)
    return [d for d in dsets if re.match(rf"^alf/{rec.pname}(/[^/]+)?$", d["collection"]) and d["revision"] != REVISION]


def classify(old, new, samples_s, k):
    """
    How the current spike times of a collection were computed.

    Parameters
    ----------
    old : numpy.ndarray
        Current default spike times (s).
    new : numpy.ndarray
        Spike times recomputed with the corrected sync (s).
    samples_s : numpy.ndarray
        Spike samples divided by the probe sampling rate (s).
    k : int
        Number of missing sync edges at the start of the probe file.

    Returns
    -------
    str
        'corrected', 'shifted' or 'placeholder'.
    """
    if np.max(np.abs(new - old)) < TOL_PLACEHOLDER:
        return "corrected"
    if np.max(np.abs(old - samples_s)) < TOL_PLACEHOLDER:  # exact test first: the shifts can be close to k * H
        return "placeholder"
    if abs(np.median(new - old) + k * H) < TOL_SHIFT:
        return "shifted"
    raise ValueError(f"unexpected spike times: median shift {np.median(new - old):+.4f} s, k = {k}")


def recompute(one, rec, dset):
    """
    Corrected spike times of one collection, and how the current ones were computed.

    Returns
    -------
    numpy.ndarray
        Spike times (s).
    float
        Median shift, new - old spike times (s).
    str
        Kind of the current spike times, see `classify`.
    """
    collection, raw = dset["collection"], f"raw_ephys_data/{re.sub(r'[a-d]$', '', rec.pname)}"
    assert not dset["protected"], f"{rec.pid} {collection}: protected"
    samples = default_dataset(one, rec.eid, collection, "spikes.samples.npy")
    assert samples["revision"] == dset["revision"], f"{rec.pid} {collection}: spikes.samples revision differs"
    sync = one.load_dataset(rec.eid, "_spikeglx_*.sync.npy", collection=raw, revision=REVISION)
    timestamps = one.load_dataset(rec.eid, "_spikeglx_*.timestamps.npy", collection=raw, revision=REVISION)
    fs = timestamps[-1, 0] / sync[-1, 0]  # timestamps are the sync points in probe samples
    samples_s = one.load_dataset(rec.eid, "spikes.samples.npy", collection=collection) / fs
    new = apply_sync(sync, samples_s)
    old = one.load_dataset(rec.eid, "spikes.times.npy", collection=collection)
    kind = classify(old, new, samples_s, rec.k)
    return new, float(np.median(new - old)), kind


def main(commit=False, created_by=None, eids=None):
    from ibllib import __version__ as ibllib_version
    from ibllib.oneibl.patcher import SDSCPatcher

    one = get_one()
    patcher = SDSCPatcher(one)
    rows = []
    pids = PIDS[PIDS["eid"].isin(eids)] if eids else PIDS
    for eid, df_session in pids.groupby("eid"):
        file_list = []
        for rec in df_session.itertuples():
            for dset in find_collections(one, rec):
                new, shift, kind = recompute(one, rec, dset)
                print(f"{rec.pid} {dset['collection']}: {kind}, shift {shift:+.4f} s, k = {rec.k}")
                if kind == "corrected":
                    continue
                session = OUT_PATH.joinpath(rec.lab, "Subjects", rec.subject, str(rec.date), f"{int(rec.number):03d}")
                file = session.joinpath(dset["collection"], "spikes.times.npy")
                file.parent.mkdir(parents=True, exist_ok=True)
                np.save(file, new)
                file_list.append(file)
                rows.append({"pid": rec.pid, "eid": eid, "collection": dset["collection"], "dataset_id": dset["url"][-36:],
                             "shift_s": shift, "kind": kind})
        if not file_list:
            continue
        if not commit:
            payload = patcher.register_dataset(file_list, dry=True, versions=ibllib_version, created_by=created_by)[0]
            print(eid, *payload["filenames"], sep="\n  ")
            continue
        response = patcher.patch_dataset(file_list, dry=False, default=True, versions=ibllib_version,
                                         created_by=created_by)
        ids = {r["dataset_id"] for r in rows if r["eid"] == eid}
        assert {d["id"] for d in response} == ids, f"{eid}: datasets not overwritten in place {response}"
        print(f"{eid}: {len(response)} datasets overwritten")
    print(f"{len(rows)} collections to overwrite, {pd.DataFrame(rows).eid.nunique() if rows else 0} sessions")
    if commit and rows:
        pd.DataFrame(rows).to_parquet(LOG_FILE)
        print(f"log: {LOG_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--commit", action="store_true", help="register and copy, otherwise dry run")
    parser.add_argument("--created-by", help="Alyx user the datasets are attributed to")
    parser.add_argument("--eid", nargs="+", help="restrict to these sessions")
    args = parser.parse_args()
    main(commit=args.commit, created_by=args.created_by, eids=args.eid)
