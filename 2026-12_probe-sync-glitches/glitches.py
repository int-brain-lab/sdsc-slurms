"""Register the corrected probe sync and spike times of the 11 insertions with a probe sync glitch (lfpack#8).

A glitch during the recording (dropped edges, duplicate burst on the probe or the nidq, single edge glitch, irregular
3A reference) breaks the pairing of the probe and nidq sync edges from its onset on. The corrected sync of each probe
is `reissue/<pid[:8]>_<probe>_sync.timestamps.npy`, `[sample, time]` as ibllib `_save_timestamps_npy` writes it,
computed by `oliche-quarto/analyses/2026-08-lfpack-sync-issues/reissue_sync.py`. Insertions in `pids.csv`.

Steps, on the SDSC host as datauser (`/mnt/ibl`, see ../2026-11_probe-sync-lag/README.md for the environment):

- `--step stage`: per pid, writes into `STAGE_PATH/<lab>/Subjects/<subject>/<date>/<number>/<collection>/#REVISION#/`
  - `raw_ephys_data/<probe>/*.sync.npy` (`[probe time, time]`) and `*.timestamps.npy`, named as the released ones;
  - `spikes.times.npy` for every collection holding a default `spikes.samples`: the samples through the new sync;
  - `passingSpikes.table.pqt` for every collection holding one: the table with the new times of its spikes.
  and lists them in `STAGE_PATH/staged.pqt`, the checks in `STAGE_PATH/checks.pqt`:
  - the sampling rate of the released sync (timestamps / sync) is the one of the new timestamps' conversion;
  - glitch onset: first time where the new and released syncs differ by more than `TOL_ONSET`; before it, the new
    spike times equal the released ones within `TOL_ONSET`;
  - the released spike times are the samples through the released sync (`old_consistent`, reported);
  - the table `times`, `samples` and `clusters` equal the released spikes masked by its clusters, bit for bit;
  - wheel: cross-correlation of the population rate with the wheel speed on the span of the spikes whose time
    changes by more than `TOL_WHEEL`, released and new spike times (`offset_s`, expected ~0 for the new times, see
    ../2026-11_probe-sync-lag/sync_lag.py).
- `--step register`: registers the staged files with `SDSCPatcher`, one call per session, forced into the new
  revision as the older ones are protected; the new datasets become the default. Logs to `STAGE_PATH/register.pqt`.
  Dry by default, `--commit` registers and copies to Flatiron.

    python glitches.py --step stage [--pids ...]
    python glitches.py --step register                          # dry run, registration payloads
    python glitches.py --step register --commit --created-by olivier
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import correlate

REVISION = "2026-12-21"
HERE = Path(__file__).parent
PIDS = pd.read_csv(HERE.joinpath("pids.csv"))
STAGE_PATH = Path("/mnt/ibl/quarantine").joinpath(f"{REVISION}_probe-sync-glitches")
TOL_ONSET = 1e-3  # s, new vs released sync before the glitch onset
TOL_WHEEL = 0.05  # s, spikes whose time changes by more than this make the span of the wheel check
DT, SMOOTH, WHEEL_BASELINE = 0.01, 0.05, -0.08  # wheel cross-correlation, as sync_lag.py


def get_one():
    """Remote ONE instance on the SDSC file system."""
    from deploy.iblsdsc import CACHE_DIR_FI, OneSdsc

    return OneSdsc(cache_rest=None, mode="remote", cache_dir=CACHE_DIR_FI)


def apply_sync(sync_points, t):
    """Probe time to session time, as `ibllib.ephys.sync_probes.apply_sync`: linear interpolation, extrapolated."""
    return interp1d(sync_points[:, 0], sync_points[:, 1], fill_value="extrapolate")(t)


def default_datasets(one, eid, name, collection_regex):
    """Default dataset records of a session matching a name (any if None) and a collection regex."""
    kwargs = {"name": name} if name else {}
    dsets = one.alyx.rest("datasets", "list", session=eid, default_dataset=True, no_cache=True, **kwargs)
    return [d for d in dsets if re.match(collection_regex, d["collection"])]


def wheel_offset(spike_times, wheel, max_lag):
    """Peak lag (s) of the cross-correlation of the population rate with the wheel speed, minus the baseline."""
    edges = np.arange(max(wheel.timestamps[0], spike_times[0]), min(wheel.timestamps[-1], spike_times[-1]), DT)
    rate = np.histogram(spike_times, edges)[0].astype(float)
    pos = np.interp(edges, wheel.timestamps, wheel.position)
    speed = np.abs(np.convolve(np.diff(pos), np.ones(int(SMOOTH / DT)) / (SMOOTH / DT), mode="same"))
    nlag = min(int(max_lag / DT), rate.size - 1)
    full = correlate((rate - rate.mean()) / rate.std(), (speed - speed.mean()) / speed.std(), mode="full", method="fft")
    xc = full[rate.size - 1 - nlag : rate.size + nlag]
    return float((np.argmax(xc) - nlag) * DT - WHEEL_BASELINE)


def stage_pid(one, rec):
    """Check and write the corrected files of one pid, return (files, checks)."""
    raw = f"raw_ephys_data/{rec.pname}"
    load = lambda d: one.load_dataset(rec.eid, d["name"], collection=d["collection"], revision=d["revision"] or "0")
    ds_sync = default_datasets(one, rec.eid, None, rf"^{raw}$")
    ds_sync = {k: [d for d in ds_sync if re.match(rf"^_spikeglx_.*\.{k}\.npy$", d["name"])] for k in ("sync", "timestamps")}
    assert all(len(v) == 1 for v in ds_sync.values()), f"{rec.pid}: released sync {ds_sync}"
    sync_old, ts_old = load(ds_sync["sync"][0]), load(ds_sync["timestamps"][0])
    nz = sync_old[:, 0] != 0
    sr = float(np.median(ts_old[nz, 0] / sync_old[nz, 0]))
    assert np.allclose(ts_old[nz, 0] / sync_old[nz, 0], sr, rtol=1e-9), f"{rec.pid}: inconsistent released sampling rate"
    ts_new = np.load(HERE.joinpath("reissue", f"{rec.pid[:8]}_{rec.pname}_sync.timestamps.npy"))
    sync_new = ts_new / np.array([sr, 1.0])
    # glitch onset: both syncs are piecewise linear, so their difference is extreme at the union of their knots. The
    # onset is the knot before the first one where they differ by more than TOL_ONSET: before it they agree within it
    t = np.unique(np.r_[sync_old[:, 0], sync_new[:, 0]])
    d = np.abs(apply_sync(sync_new, t) - apply_sync(sync_old, t))
    onset = float(t[max(np.argmax(d > TOL_ONSET) - 1, 0)]) if (d > TOL_ONSET).any() else np.nan
    checks = {"pid": rec.pid, "sr": sr, "onset_probe_s": onset, "max_sync_diff_s": float(d.max())}
    files = {f"{raw}/{d_['name']}": a for d_, a in ((ds_sync["sync"][0], sync_new), (ds_sync["timestamps"][0], ts_new))}

    w = one.load_object(rec.eid, "wheel", collection="alf")
    collections = rf"^alf/{rec.pname}(/[^/]+)?$"
    for ds_samples in default_datasets(one, rec.eid, "spikes.samples.npy", collections):
        coll = ds_samples["collection"]
        samples = load(ds_samples)
        ds_times = default_datasets(one, rec.eid, "spikes.times.npy", rf"^{coll}$")[0]
        assert ds_times["revision"] == ds_samples["revision"], f"{rec.pid} {coll}: times and samples revisions differ"
        times_old = load(ds_times)
        times_new = apply_sync(sync_new, samples / sr)
        pre = samples / sr < (onset if np.isfinite(onset) else np.inf)
        c = {f"{coll}.old_consistent_s": float(np.abs(times_old - apply_sync(sync_old, samples / sr)).max()),
             f"{coll}.pre_onset_diff_s": float(np.abs(times_new - times_old)[pre].max()) if pre.any() else np.nan,
             f"{coll}.post_onset_max_diff_s": float(np.abs(times_new - times_old)[~pre].max()) if (~pre).any() else 0.0}
        assert not pre.any() or c[f"{coll}.pre_onset_diff_s"] < TOL_ONSET, f"{rec.pid} {coll}: differs before onset {c}"
        # wheel check on the span of the spikes whose time changes by more than TOL_WHEEL
        changed = np.abs(times_new - times_old) > TOL_WHEEL
        c[f"{coll}.changed_span_s"] = float(np.ptp(times_new[changed])) if changed.sum() > 1 else 0.0
        if changed.sum() > 1000 and c[f"{coll}.changed_span_s"] > 60:
            span = (times_new >= times_new[changed].min()) & (times_new <= times_new[changed].max())
            max_lag = c[f"{coll}.post_onset_max_diff_s"] + 2
            sel = np.sort(times_old[span]), np.sort(times_new[span])
            c[f"{coll}.wheel_offset_old_s"], c[f"{coll}.wheel_offset_new_s"] = (wheel_offset(x, w, max_lag) for x in sel)
        files[f"{coll}/spikes.times.npy"] = times_new
        for ds_table in default_datasets(one, rec.eid, "passingSpikes.table.pqt", rf"^{coll}$"):
            table = load(ds_table)
            clusters = load(default_datasets(one, rec.eid, "spikes.clusters.npy", rf"^{coll}$")[0])
            mask = np.isin(clusters, np.unique(table["clusters"]))
            for col, ref in (("times", times_old), ("samples", samples), ("clusters", clusters)):
                assert np.array_equal(table[col].to_numpy(), ref[mask]), f"{rec.pid} {coll}: table {col} != spikes[mask]"
            files[f"{coll}/passingSpikes.table.pqt"] = table.assign(times=times_new[mask])
        checks |= c
    return files, checks


def session_path(rec):
    return STAGE_PATH.joinpath(rec.lab, "Subjects", rec.subject, str(rec.date), f"{int(rec.number):03d}")


def stage(pids=None):
    one = get_one()
    todo = PIDS if not pids else PIDS[PIDS.pid.isin(pids)]
    rows, checks = [], []
    for rec in todo.itertuples():
        files, c = stage_pid(one, rec)
        for rel, data in files.items():
            coll, name = rel.rsplit("/", 1)
            dest = session_path(rec).joinpath(coll, f"#{REVISION}#", name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            data.to_parquet(dest) if isinstance(data, pd.DataFrame) else np.save(dest, data)
            rows.append({"pid": rec.pid, "eid": rec.eid, "collection": coll, "name": name, "file": str(dest)})
        checks.append(c)
        print(f"{rec.pid} {rec.subject} {rec.pname}: {len(files)} files, onset {c['onset_probe_s']:.0f} s, "
              f"max sync diff {c['max_sync_diff_s']:.3f} s")
    df, df_checks = pd.DataFrame(rows), pd.DataFrame(checks)
    file_staged, file_checks = STAGE_PATH.joinpath("staged.pqt"), STAGE_PATH.joinpath("checks.pqt")
    if file_staged.exists():  # keep the pids staged by an earlier run
        old, old_checks = pd.read_parquet(file_staged), pd.read_parquet(file_checks)
        df = pd.concat([old[~old.pid.isin(df.pid)], df], ignore_index=True)
        df_checks = pd.concat([old_checks[~old_checks.pid.isin(df_checks.pid)], df_checks], ignore_index=True)
    df.to_parquet(file_staged)
    df_checks.to_parquet(file_checks)
    with pd.option_context("display.width", 250, "display.max_columns", 100):
        print(df_checks.T.to_string())
    print(f"{df.pid.nunique()} pids staged, {len(df)} files")


def register(pids=None, commit=False, created_by=None):
    from ibllib import __version__ as ibllib_version
    from ibllib.oneibl.patcher import SDSCPatcher

    patcher = SDSCPatcher(get_one())
    staged = pd.read_parquet(STAGE_PATH.joinpath("staged.pqt"))
    file_register = STAGE_PATH.joinpath("register.pqt")
    done = pd.read_parquet(file_register) if file_register.exists() else pd.DataFrame(columns=["eid"])
    todo = staged if not pids else staged[staged.pid.isin(pids)]
    complete = PIDS.groupby("eid").pid.apply(set).to_dict()
    for eid, df_session in todo[~todo.eid.isin(done.eid)].groupby("eid"):
        assert set(df_session.pid) == complete[eid], f"{eid}: pids not all staged"
        file_list = [Path(f) for f in df_session.file]
        if not commit:
            payload = patcher.register_dataset(file_list, dry=True, force=True, versions=ibllib_version, created_by=created_by)[0]
            print(eid, *payload["filenames"], sep="\n  ")
            continue
        response = patcher.patch_dataset(file_list, dry=False, force=True, default=True, versions=ibllib_version,
                                         created_by=created_by)
        reg = df_session.assign(dataset_id=[d["id"] for d in response], revision=[d["revision"] for d in response],
                                default=[d["default"] for d in response])
        done = pd.concat([done, reg], ignore_index=True)
        done.to_parquet(file_register)
        assert (reg.revision == REVISION).all() and reg.default.all(), f"{eid}: {reg[['revision', 'default']]}"
        print(f"{eid}: {len(reg)} datasets registered")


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
