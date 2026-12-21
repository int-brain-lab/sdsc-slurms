"""
Recompute the 9 raw ephys QC datasets of the ElectRA release (tag 2026_Q4_IBL_et_al_ElectRA) whose files are
missing on Flatiron (create_public_links, 2026-12-18):

- KS014 2019-12-06 probe00 and probe01: `_iblqc_ephysTimeRmsLF.timestamps.npy`, registered in 2019 without a file;
- NYU-21 2020-08-10 probe01: the LF spectral density and RMS, the AP spectral density and the channel labels,
  registered in 2022 (ibllib 2.13.4) with a size and md5, but missing on Flatiron and AWS.

Run on SDSC as datauser with the iblenv python, one probe per call:

    python recompute.py <probe_folder>

Nothing is written under /mnt/ibl. The raw AP and LF files are linked without their dataset uuid into
`OUT_ROOT/<subject>/<date>/<number>/<pname>/raw`, where ibllib globs them, and `EphysQC.run` writes all QC files
of the probe to `.../qc`. Each output is then compared to the file on Flatiron when there is one (values), and to
the size and md5 registered on Alyx for the missing ones. The report is `.../qc/report.csv`.
"""

import hashlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ibllib.ephys.ephysqc import EphysQC

_logger = logging.getLogger('ibllib')
_logger.setLevel(logging.INFO)
logging.basicConfig()

OUT_ROOT = Path.home().joinpath('Documents', 'PYTHON', 'sdsc-slurms', '2026-12-18_electra-missing-rawqc', 'out')
# the 9 datasets with no file on Flatiron: dataset id, size and md5 registered on Alyx (None if never uploaded)
MISSING = pd.DataFrame([
    ('c9efa777-c5fc-45c7-83c5-da5b8937d225', 'KS014/2019-12-06/001', 'probe01', '_iblqc_ephysTimeRmsLF.timestamps.npy', None, None),
    ('43c74c76-a321-42ac-b1b6-8b65b02607cf', 'KS014/2019-12-06/001', 'probe00', '_iblqc_ephysTimeRmsLF.timestamps.npy', None, None),
    ('2c7ce313-b254-4412-babb-1625b65ad2fc', 'NYU-21/2020-08-10/002', 'probe01', '_iblqc_ephysSpectralDensityLF.freqs.npy', 2180, 'f3ffe62ed24d19c0979861b4308a9d00'),
    ('0a7ac12a-f494-4dcd-9df0-1373554491a1', 'NYU-21/2020-08-10/002', 'probe01', '_iblqc_ephysSpectralDensityLF.power.npy', 790148, '7897c23f1496dedebb8f66e8eb42a95a'),
    ('a95625f5-a1a6-49e8-99b2-869180364958', 'NYU-21/2020-08-10/002', 'probe01', '_iblqc_ephysTimeRmsLF.timestamps.npy', 7280, '218b559774c88a8e729e3123e6bd6b01'),
    ('928920b8-b7cb-4386-887b-9fdd0140635e', 'NYU-21/2020-08-10/002', 'probe01', '_iblqc_ephysTimeRmsLF.rms.npy', 2753648, '709b24487fb98d3715847c0c92d48109'),
    ('e3d98998-f7bb-487f-83d5-ff8567a73b82', 'NYU-21/2020-08-10/002', 'probe01', '_iblqc_ephysSpectralDensityAP.power.npy', 1576064, '738fec14a59e0701ee455af5f97bd895'),
    ('8fd14cbe-d598-404a-9587-2cdc52b3300c', 'NYU-21/2020-08-10/002', 'probe01', '_iblqc_ephysSpectralDensityAP.freqs.npy', 4232, '662b6f0c005851ebe124513286d80326'),
    ('2abc41b6-50a3-44d1-adee-dd4a07702f4f', 'NYU-21/2020-08-10/002', 'probe01', '_iblqc_ephysChannels.labels.npy', 3200, '4d92df1aa6816e4b8690c3d6eb35b1ae'),
], columns=['dataset_id', 'session', 'pname', 'name', 'alyx_size', 'alyx_md5'])


def md5(file):
    return hashlib.md5(Path(file).read_bytes()).hexdigest()


def compare(new, old):
    """Compare a recomputed array with the one on Flatiron: shape, max relative difference and correlation."""
    a, b = np.load(new).astype(float), np.load(old).astype(float)
    if a.shape != b.shape:
        return dict(old_shape=b.shape, max_rel_diff=np.nan, corr=np.nan)
    scale = np.nanmax(np.abs(b)) or 1
    corr = np.corrcoef(a.ravel(), b.ravel())[0, 1] if a.size > 1 and np.std(b) > 0 else np.nan
    return dict(old_shape=b.shape, max_rel_diff=np.nanmax(np.abs(a - b)) / scale, corr=corr)


def recompute(probe_folder):
    probe_folder = Path(probe_folder)
    session_path = probe_folder.parents[1]
    session = '/'.join(session_path.parts[-3:])
    out_raw = OUT_ROOT.joinpath(session, probe_folder.name, 'raw')
    out_qc = OUT_ROOT.joinpath(session, probe_folder.name, 'qc')
    out_raw.mkdir(parents=True, exist_ok=True)
    out_qc.mkdir(parents=True, exist_ok=True)
    # link the raw files without their dataset uuid: ibllib globs '*ap.meta', '*ap.*bin'
    for band in ('ap', 'lf'):
        for ext in ('cbin', 'ch', 'meta'):
            source = next(probe_folder.glob(f'_spikeglx_ephysData*.{band}.*.{ext}'))
            stem = source.name.split(f'.{band}.')[0]
            link = out_raw.joinpath(f'{stem}.{band}.{ext}')
            if not link.is_symlink():
                link.symlink_to(source)
    # AP QC on samples of the AP band, then the RMS and spectral density of the whole LF band
    qc = EphysQC(None, use_alyx=False, stream=False)
    qc.probe_path = out_raw
    files = qc.run(update=False, overwrite=True, out_path=out_qc)

    report = []
    for file in sorted(map(Path, files)):
        rec = dict(session=session, pname=probe_folder.name, name=file.name, shape=np.load(file).shape,
                   size=file.stat().st_size, md5=md5(file))
        old = list(probe_folder.glob(f'{file.stem}.*{file.suffix}'))
        if old:
            rec.update(on_flatiron=old[0].name, **compare(file, old[0]))
        report.append(rec)
    df = pd.DataFrame(report).merge(MISSING, on=['session', 'pname', 'name'], how='left')
    df['md5_match'] = df['md5'] == df['alyx_md5']
    df['size_match'] = df['size'] == df['alyx_size']
    df.to_csv(out_qc.joinpath('report.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        print(df.drop(columns=['session', 'md5', 'alyx_md5']).to_string(index=False))


if __name__ == '__main__':
    recompute(sys.argv[1])
