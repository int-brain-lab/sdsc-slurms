"""
Put the 9 recomputed raw ephys QC files of the ElectRA release on Flatiron and update their Alyx records
(see recompute.py and out/*/qc/report.csv).

Run on SDSC as datauser, from the alyx install (its 'default' database is production, 'public' is openalyx):

    cd ~/Documents/PYTHON/alyx/alyx && source ../alyxvenv/bin/activate
    python manage.py shell < ~/Documents/PYTHON/sdsc-slurms/2026-12-18_electra-missing-rawqc/register.py

With DRY_RUN = True (default) it only prints what it would do. With DRY_RUN = False, for each dataset:
- copies the recomputed file to its Flatiron path, with the dataset uuid in the name (never over an existing file);
- sets file_size, hash (md5) and version on production and on openalyx;
- sets the Flatiron file record to exists=True (the two KS014 files were registered in 2019 without a file).

Then, on the SDSC host:
- `manage.py update_aws --session c660af59-5803-4846-b36e-ab61afebe081 61e11a11-ab65-48fb-ae08-3cb80662e5d6`
  (dry run first with --dryrun), to copy them to the private bucket and set the AWS file records;
- `manage.py create_public_links --tags 2026_Q4_IBL_et_al_ElectRA`, then sync the 2 session folders of
  /mnt/ibl/public to the public bucket.

The NYU-21 LF files have 384 channels, as ibllib writes them now: the 2022 files had a 385th column, the sync
channel, so their size changes. The KS014 LF RMS map recomputed here equals the 2019 one on the 384 channels.
"""

import hashlib
import shutil
from pathlib import Path

import pandas as pd
from django.db import transaction

from data.models import Dataset, FileRecord

DRY_RUN = True

VERSION = '4.0.1'  # ibllib version of the iblenv used by recompute.py
OUT_ROOT = Path.home().joinpath('Documents', 'PYTHON', 'sdsc-slurms', '2026-12-18_electra-missing-rawqc', 'out')
DATASET_IDS = [
    'c9efa777-c5fc-45c7-83c5-da5b8937d225', '43c74c76-a321-42ac-b1b6-8b65b02607cf',
    '2c7ce313-b254-4412-babb-1625b65ad2fc', '0a7ac12a-f494-4dcd-9df0-1373554491a1',
    'a95625f5-a1a6-49e8-99b2-869180364958', '928920b8-b7cb-4386-887b-9fdd0140635e',
    'e3d98998-f7bb-487f-83d5-ff8567a73b82', '8fd14cbe-d598-404a-9587-2cdc52b3300c',
    '2abc41b6-50a3-44d1-adee-dd4a07702f4f',
]

records = []
for did in DATASET_IDS:
    d = Dataset.objects.get(id=did)
    fr = FileRecord.objects.get(dataset=d, data_repository__name__startswith='flatiron')
    session = '/'.join(Path(fr.relative_path).parts[:3])
    source = OUT_ROOT.joinpath(session, d.collection.split('/')[-1], 'qc', d.name)
    rel = Path(fr.relative_path)  # Flatiron path without the uuid, from the lab folder on /mnt/ibl
    target = Path('/mnt/ibl').joinpath(fr.data_repository.globus_path.strip('/'), rel.parent,
                                       f'{rel.stem}.{did}{rel.suffix}')
    assert source.exists(), source
    assert target.name.startswith(Path(d.name).stem) and did in target.name, target
    md5 = hashlib.md5(source.read_bytes()).hexdigest()
    # never overwrite a file: an existing target must be this very file
    assert not target.exists() or hashlib.md5(target.read_bytes()).hexdigest() == md5, f'{target} exists and differs'
    records.append(dict(dataset_id=did, name=d.name, target=target, source=source, old_size=d.file_size,
                        size=source.stat().st_size, old_md5=d.hash, md5=md5, fr_exists=fr.exists,
                        target_exists=target.exists()))
df = pd.DataFrame(records)
with pd.option_context('display.width', 250, 'display.max_colwidth', 120):
    print(df[['name', 'old_size', 'size', 'old_md5', 'md5', 'fr_exists', 'target_exists']].to_string(index=False))
    print(df['target'].astype(str).to_string(index=False))

if DRY_RUN:
    print(f'DRY RUN: would copy {(~df.target_exists).sum()} files and update {len(df)} datasets on production and openalyx')
else:
    for rec in df.itertuples():
        if not rec.target_exists:
            shutil.copy(rec.source, rec.target)
        assert hashlib.md5(rec.target.read_bytes()).hexdigest() == rec.md5
    for db in ('default', 'public'):
        with transaction.atomic(using=db):
            for rec in df.itertuples():
                # alyx's queryset update() returns None (it also sets auto_datetime): check the values instead
                Dataset.objects.using(db).filter(id=rec.dataset_id).update(
                    file_size=rec.size, hash=rec.md5, version=VERSION)
                d = Dataset.objects.using(db).get(id=rec.dataset_id)
                assert (d.file_size, d.hash, d.version) == (rec.size, rec.md5, VERSION), (db, rec.dataset_id)
                FileRecord.objects.using(db).filter(
                    dataset_id=rec.dataset_id, data_repository__name__startswith='flatiron').update(exists=True)
        print(f'{db}: {len(df)} datasets updated')
