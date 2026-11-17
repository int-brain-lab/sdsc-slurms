"""
One-off: recompute bad-channel labels with a probe-relative noisy threshold.

``detect_bad_channels`` flags a channel as noisy when its PSD above 0.8 Nyquist exceeds a fixed
``psd_hf_threshold`` (1.4 uV^2/Hz for LF).  Probes whose whole noise floor sits above it (the 3A
probe 641251515 of 4037a618 and 46630957: ~2-6 uV^2/Hz on every channel) get every channel
labelled noisy, which leaves Cadzow without a good channel.  Here the threshold of each batch is
``max(1.4, K_REL * median(psd_hf))``: channels are noisy only if they stand out from the probe.
The other criteria (dead, outside) are unchanged.  The previous labels are kept as
``channel_labels_absolute.npy``; then run ``compress.py --pids ... --overwrite``.
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import scipy.stats
from ibldsp.voltage import detect_bad_channels

OUTPUT_ROOT = Path(
    os.environ.get("OUTPUT_ROOT", "/mnt/home/owinter/ceph/ea/denoised_lfp")
)
PSD_HF_THRESHOLD = 1.4  # ibldsp LF default [uV^2/Hz]
K_REL = 10.0  # noisy if psd_hf > K_REL x the probe median


def detect_bad_channels_relative(sr, n_batches=10, k_rel=K_REL):
    """Bad-channel labels as ``detect_bad_channels_cbin`` with a probe-relative psd_hf threshold.

    Parameters
    ----------
    sr : spikeglx.Reader
        LF band reader.
    n_batches : int
        Number of batches spread over the recording, labels are the mode across batches.
    k_rel : float
        Noisy threshold as a multiple of the median psd_hf of each batch (never below the default).

    Returns
    -------
    np.ndarray
        int8 (nc,) labels: 0 good, 1 dead, 2 noisy, 3 outside.
    """
    batch_duration = 1e4 / sr.fs  # 4 s for LF, as detect_bad_channels_cbin
    nc = sr.nc - sr.nsync
    labels = np.zeros((nc, n_batches))
    for i, t0 in enumerate(np.linspace(0, sr.rl - batch_duration, n_batches)):
        raw = sr[int(t0 * sr.fs) : int((t0 + batch_duration) * sr.fs), :nc].T
        _, xfeats = detect_bad_channels(raw, fs=sr.fs)
        threshold = max(PSD_HF_THRESHOLD, k_rel * np.median(xfeats["psd_hf"]))
        labels[:, i], _ = detect_bad_channels(raw, fs=sr.fs, psd_hf_threshold=threshold)
    return scipy.stats.mode(labels, axis=1).mode.astype(np.int8)


if __name__ == "__main__":
    from brainbox.io.one import SpikeSortingLoader
    from deploy.iblsdsc import OneSdsc as ONE

    parser = argparse.ArgumentParser(
        description="Relabel PIDs with a probe-relative noisy threshold."
    )
    parser.add_argument("--pids", nargs="+", required=True)
    args = parser.parse_args()
    one = ONE()
    for pid in args.pids:
        out_dir = OUTPUT_ROOT.joinpath(pid)
        labels_file = out_dir.joinpath("channel_labels.npy")
        if (
            labels_file.exists()
            and not out_dir.joinpath("channel_labels_absolute.npy").exists()
        ):
            shutil.copy2(labels_file, out_dir.joinpath("channel_labels_absolute.npy"))
        sr = SpikeSortingLoader(one=one, pid=pid).raw_electrophysiology(
            band="lf", stream=False
        )
        labels = detect_bad_channels_relative(sr)
        tmp = out_dir.joinpath("channel_labels.tmp.npy")
        np.save(tmp, labels)
        tmp.rename(labels_file)
        print(
            f"{pid[:8]}: {dict(zip(*np.unique(labels, return_counts=True)))}",
            flush=True,
        )
