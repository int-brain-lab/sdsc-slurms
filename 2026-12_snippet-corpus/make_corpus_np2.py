"""Build the snippet corpus table of the multi-area project (``u19_proj1_multiareacom``, mostly NP2.4).

Run on Popeye (needs Alyx and the SDSC raw data). One row per insertion (one per shank for multi-shank
probes): Alyx histology status, AP raw file shape, and the snippet start times. Writes
``corpus_np2_multiarea.csv`` next to this script, read by ``extract.py --corpus``.

Snippet times follow the NP1 corpus: 5 s at 300, 600, ..., 1500 s, keeping those that end 300 s
before the end of the recording.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import spikeglx
from deploy.iblsdsc import OneSdsc as ONE

PROJECT = "u19_proj1_multiareacom"
FILE_CORPUS = Path(__file__).parent.joinpath("corpus_np2_multiarea.csv")
T_GRID = np.arange(300.0, 1501.0, 300.0)  # s, the NP1 W50 grid
DURATION, MARGIN = 5.0, 300.0  # s

one = ONE()
insertions = one.alyx.rest("insertions", "list", django=f"session__projects__name,{PROJECT}")
rows = []
for i, ins in enumerate(insertions):
    eq = (ins.get("json") or {}).get("extended_qc") or {}
    row = {
        "pid": ins["id"],
        "eid": ins["session"],
        "pname": ins["name"],
        "model": ins.get("model"),
        "subject": ins["session_info"]["subject"],
        "session_date": ins["session_info"]["start_time"][:10],
        "alignment_count": int(eq.get("alignment_count") or 0),
        "alignment_resolved": bool(eq.get("alignment_resolved", False)),
        "tracing_exists": bool(eq.get("tracing_exists", False)),
    }
    # the status SpikeSortingLoader.load_channels would report, without loading anything
    row["histology_status"] = (
        "resolved"
        if row["alignment_resolved"]
        else "aligned"
        if row["alignment_count"] > 0
        else "traced"
        if row["tracing_exists"]
        else "none"
    )
    folder = one.eid2path(row["eid"]).joinpath("raw_ephys_data", row["pname"])
    metas = list(folder.glob("*.ap.*.meta"))
    if len(metas) == 1:
        md = spikeglx.read_meta_data(metas[0])
        row["n_channels"] = int(md["nSavedChans"]) - 1
        row["record_length"] = float(md["fileTimeSecs"])
        row["neuropixel"] = spikeglx._get_neuropixel_version_from_meta(md)
        t = T_GRID[T_GRID + DURATION <= row["record_length"] - MARGIN]
        row["t_starts"] = ";".join(f"{x:g}" for x in t)
        row["n_snippets"] = len(t)
    else:
        row["n_snippets"] = 0
        row["raw_issue"] = f"{len(metas)} ap.meta in {folder}"
    rows.append(row)
    if i % 200 == 0:
        print(f"{i}/{len(insertions)}", flush=True)

df = pd.DataFrame(rows)
df["duration"] = DURATION
df.to_csv(FILE_CORPUS, index=False)
ok = df["n_snippets"] > 0
print(f"{len(df)} insertions, {ok.sum()} with raw data and snippets, {df.loc[ok, 'n_snippets'].sum()} snippets")
print(pd.crosstab(df["neuropixel"].fillna("no raw"), df["histology_status"], margins=True))
print(df.loc[ok].groupby("n_channels")["n_snippets"].agg(["size", "sum"]))
