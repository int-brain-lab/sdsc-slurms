"""Merge the per-insertion snippet files into a single HDF5 file.

``extract.py`` writes one file per insertion so that the extraction runs in parallel; this
copies every ``recordings/<pid>`` group into one file with the same layout
(``ephysatlas.snippet_extractor``), so it reads like any multi-recording snippet file.

HDF5 object copy moves the compressed chunks as they are (no decompression), so this is a
sequential copy of ~240 GB. The merge is resumable: each copied group gets a ``merged``
attribute last; a group without it (interrupted copy) is deleted and copied again.
The per-insertion files are kept: delete them by hand once the merged file is checked.

Usage on Popeye::

    python -u merge.py [--input <folder>] [--output <file.h5>]
"""

import argparse
import datetime
from pathlib import Path

import h5py
import numpy as np

INPUT_FOLDER = Path("/mnt/home/owinter/ceph/ea/snippets/np1_2026_W50")
OUTPUT_FILE = Path("/mnt/home/owinter/ceph/ea/snippets/snippets_np1_2026_W50.h5")


def check_recording(src: h5py.Group, dst: h5py.Group) -> None:
    """Check a copied recording: same datasets, attributes, and the same first AP / LF chunk.

    Parameters
    ----------
    src, dst : h5py.Group
        The recording group in the per-insertion file and in the merged file.
    """
    names = []
    src.visit(names.append)
    for name in names:
        if isinstance(src[name], h5py.Dataset):
            assert src[name].shape == dst[name].shape, f"{dst.name}/{name} shape"
            if src[name].size < 1e6:
                assert np.array_equal(src[name][()], dst[name][()]), f"{dst.name}/{name} values"
    for band in ("ap", "lf"):
        sl = (0, slice(None), slice(0, src[f"{band}/data"].chunks[2]))
        assert np.array_equal(src[f"{band}/data"][sl], dst[f"{band}/data"][sl]), f"{dst.name}/{band} chunk"
    for key, value in src.attrs.items():
        assert np.array_equal(dst.attrs[key], value), f"{dst.name} attribute {key}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=INPUT_FOLDER, help="folder of <pid>.h5 files")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="merged .h5 file")
    args = parser.parse_args()

    files = sorted(args.input.glob("*.h5"))
    print(f"{len(files)} files in {args.input} -> {args.output}", flush=True)
    with h5py.File(args.output, "a") as dst:
        dst.attrs.setdefault("created", datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"))
        recordings = dst.require_group("recordings")
        for i, file in enumerate(files):
            name = file.stem
            if name in recordings:
                if recordings[name].attrs.get("merged", False):
                    continue
                del recordings[name]  # interrupted copy
            with h5py.File(file) as src:
                src.copy(src[f"recordings/{name}"], recordings, name)
                check_recording(src[f"recordings/{name}"], recordings[name])
            recordings[name].attrs["merged"] = True
            dst.flush()
            if i % 50 == 0:
                print(f"{i + 1}/{len(files)} {name}, {args.output.stat().st_size / 1e9:.0f} GB", flush=True)
        n = sum(bool(recordings[k].attrs.get("merged", False)) for k in recordings)
    print(f"{n} recordings in {args.output}, {args.output.stat().st_size / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
