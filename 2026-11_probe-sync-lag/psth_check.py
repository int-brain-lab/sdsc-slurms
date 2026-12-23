"""PSTH check of the corrected spike times: where do the task-locked responses sit, on a window wide enough to see a
residual whole multiple of 0.5 s?

For each pid, the corrected spike times are the staged `spikes.times.npy` (quarantine, revision 2026-12-14) and the
released ones are the corrected minus the correction (released = corrected + k * 0.5 s, exact to 1 µs). Good units
(`clusters.metrics.label == 1`, all units if none) are binned at 10 ms around stimulus onset, first movement, and
correct / error feedback, -3 to +3 s. Two read-outs per event:

- the population PSTH, z-scored on the pre-event baseline (-3 to -2 s);
- the lag of the per-unit response: for each candidate offset in -2..+2 s by 0.5 s, the number of units whose mean
  rate in [offset, offset + 0.2 s] departs from their baseline by more than 3 SEM. The correct alignment puts the
  maximum at 0 s, an error of one half-period at +-0.5 s.

    python psth_check.py --pids 06b677d6-... 7a620688-... --out <dir>
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from deploy.iblsdsc import OneSdsc

STAGE = Path("/mnt/sdceph/users/ibl/data/quarantine/2026-12-14_probe-sync-lag")
PIDS = pd.read_csv(Path(__file__).parent.joinpath("pids.csv")).set_index("pid")
BIN, T0, T1 = 0.01, -3.0, 3.0
BASELINE = (-3.0, -2.0)
OFFSETS = np.arange(-2, 2.01, 0.5)
WIN = 0.2  # response window after each candidate offset (s)

one = OneSdsc(mode="local")


def load(pid):
    """Corrected spike times, clusters, good unit ids and trials of a pid."""
    rec = PIDS.loc[pid]
    staged = pd.read_parquet(STAGE.joinpath("staged.pqt"))
    st = staged[(staged.pid == pid) & (staged.name == "spikes.times.npy")]
    collection = sorted(st.collection, key=lambda c: ("pykilosort" not in c, c))[0]
    ses = STAGE.joinpath(rec.lab, "Subjects", rec.subject, rec.date, f"{int(rec.number):03d}")
    times = np.load(ses.joinpath(collection, "#2026-12-14#", "spikes.times.npy"))
    clusters = one.load_dataset(rec.eid, "spikes.clusters.npy", collection=collection)
    try:
        metrics = one.load_dataset(rec.eid, "clusters.metrics.pqt", collection=collection)
        good = np.flatnonzero(metrics["label"].values == 1)
    except Exception:  # noqa: BLE001
        good = np.unique(clusters)
    trials = one.load_object(rec.eid, "trials", collection="alf")
    return rec, collection, times, clusters, good, trials


def events(trials):
    """Event times by name, NaNs dropped."""
    fb = trials["feedback_times"]
    ev = {
        "stimOn": trials["stimOn_times"],
        "firstMovement": trials["firstMovement_times"],
        "feedback correct": fb[trials["feedbackType"] == 1],
        "feedback error": fb[trials["feedbackType"] == -1],
    }
    return {k: v[~np.isnan(v)] for k, v in ev.items()}


def raster(times, clusters, units, ev):
    """Spike counts, (unit, event, bin), and bin centres."""
    edges = np.arange(T0, T1 + BIN / 2, BIN)
    sel = np.isin(clusters, units)
    t, c = times[sel], np.searchsorted(units, clusters[sel])
    out = np.zeros((units.size, ev.size, edges.size - 1), dtype=np.float32)
    for i, e in enumerate(ev):
        i0, i1 = np.searchsorted(t, [e + T0, e + T1])
        h = np.histogram2d(c[i0:i1], t[i0:i1] - e, bins=[np.arange(units.size + 1), edges])[0]
        out[:, i, :] = h
    return out / BIN, edges[:-1] + BIN / 2


def readout(r, tc):
    """Population z-scored PSTH and, per candidate offset, the number of responsive units."""
    base = (tc >= BASELINE[0]) & (tc < BASELINE[1])
    pop = r.mean(axis=(0, 1))
    zpop = (pop - pop[base].mean()) / (pop[base].std() + 1e-9)
    per_trial_base = r[:, :, base].mean(axis=2)  # unit, event
    n_resp = []
    for o in OFFSETS:
        w = (tc >= o) & (tc < o + WIN)
        d = r[:, :, w].mean(axis=2) - per_trial_base
        sem = d.std(axis=1) / np.sqrt(d.shape[1]) + 1e-9
        n_resp.append(int((np.abs(d.mean(axis=1)) > 3 * sem).sum()))
    return zpop, np.array(n_resp)


def main(pids, out):
    sns.set_theme(context="notebook")
    out.mkdir(parents=True, exist_ok=True)
    names = ["stimOn", "firstMovement", "feedback correct", "feedback error"]
    fig, axs = plt.subplots(len(pids), len(names), figsize=(4 * len(names), 2.6 * len(pids)), sharex=True, squeeze=False)
    rows = []
    for ip, pid in enumerate(pids):
        rec, collection, times, clusters, good, trials = load(pid)
        ev = events(trials)
        label = f"{rec.subject} {rec.date} {rec.pname}, k={rec.k:+.0f} ({rec.k * 0.5:+.1f} s)"
        for ie, name in enumerate(names):
            ax = axs[ip, ie]
            for version, shift in [("corrected", 0.0), ("released", rec.k * 0.5)]:
                r, tc = raster(times + shift, clusters, good, ev[name])
                zpop, n_resp = readout(r, tc)
                ax.plot(tc, zpop, lw=1, label=version, color="C0" if version == "corrected" else "C3",
                        alpha=1 if version == "corrected" else 0.6)
                rows.append({"pid": pid, "subject": rec.subject, "date": rec.date, "k": rec.k, "event": name,
                             "version": version, "n_units": good.size, "n_events": ev[name].size,
                             "best_offset_s": float(OFFSETS[np.argmax(n_resp)])}
                            | {f"n_resp@{o:+.1f}": int(n) for o, n in zip(OFFSETS, n_resp)})
            for x in np.arange(-2.5, 2.6, 0.5):
                ax.axvline(x, color="0.85", lw=0.5, zorder=0)
            ax.axvline(0, color="k", lw=0.8)
            ax.set_title(name if ip == 0 else "", fontsize=10)
            if ie == 0:
                ax.set_ylabel(f"{label}\nz-scored rate", fontsize=8)
        axs[ip, -1].legend(fontsize=7, loc="upper right")
    for ax in axs[-1]:
        ax.set_xlabel("time from event (s)")
    fig.tight_layout()
    fig.savefig(out.joinpath("psth_check.png"), dpi=110)
    df = pd.DataFrame(rows)
    df.to_csv(out.joinpath("psth_check.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["pid"]).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pids", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("/mnt/home/owinter/ceph/sync_lag/review"))
    args = parser.parse_args()
    main(args.pids, args.out)
