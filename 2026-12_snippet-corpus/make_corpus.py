"""Build the NP1 snippet corpus table of the paper (2026_W50 feature release).

Run locally. One row per insertion: the exact snippet start times used for the W50 features
(``snippets_df.pqt``), plus eid / pname from ``df_probe_details.pqt``. The output CSV is
committed next to this script and read by ``extract.py`` on Popeye.
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path.home().joinpath("Documents", "datadisk", "ephys-atlas-data")
FILE_SNIPPETS = DATA_PATH.joinpath("features", "ea_active", "2026_W50", "agg_full", "snippets_df.pqt")
FILE_PROBES = DATA_PATH.joinpath("s3", "df_probe_details.pqt")
FILE_CORPUS = Path(__file__).parent.joinpath("corpus_np1_2026_W50.csv")
DURATION = 5.0  # s, the snippet length of the W50 features (duration_ap == duration_lf)

df_snippets = pd.read_parquet(FILE_SNIPPETS)
assert (df_snippets["duration_ap"] == DURATION).all() and (df_snippets["duration_lf"] == DURATION).all()
assert (df_snippets["neuropixel_version"] == 1).all()

df_corpus = (
    df_snippets.sort_values("t_start")
    .groupby("pid")["t_start"]
    .agg(t_starts=lambda t: ";".join(f"{x:g}" for x in t), n_snippets="size")
    .reset_index()
)
df_probes = pd.read_parquet(FILE_PROBES).drop_duplicates("pid").set_index("pid")
df_corpus = df_corpus.join(df_probes[["eid", "pname", "record_length"]], on="pid")
assert df_corpus["eid"].notna().all(), "insertions missing from df_probe_details.pqt"
df_corpus["duration"] = DURATION
df_corpus.to_csv(FILE_CORPUS, index=False)
print(f"{len(df_corpus)} insertions, {df_corpus['n_snippets'].sum()} snippets -> {FILE_CORPUS}")
