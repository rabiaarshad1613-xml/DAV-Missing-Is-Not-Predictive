"""Step 4 - Second dataset: PhysioNet/CinC Challenge 2012 (ICU mortality).

Parses the three record sets (A, B, C; 4,000 ICU stays each) and their outcome
files, runs the same kind of forensic audit as Step 1, and builds two feature
tables for every stay from the first 48 hours:

  * decoded  - '-1' sentinels and physiologically impossible values set to
               missing; never-measured variables kept as missing (our protocol)
  * naive    - values taken at face value, '-1' included (common practice)

Put the files from https://physionet.org/content/challenge-2012/1.0.0/ in
data/physionet2012/ :  set-a.tar.gz  set-b.tar.gz  set-c.tar.gz
                       Outcomes-a.txt Outcomes-b.txt Outcomes-c.txt
(already-extracted folders set-a/, set-b/, set-c/ also work.)

Outputs
  results/icu_audit_summary.csv     counts, prevalence, sentinel counts
  results/icu_missingness.csv       never-measured share, -1 and implausible counts
  results/icu_measured_by_unit.csv  share of stays with each variable measured, by ICU type
  results/icu_cleaning_log.csv
  results/icu_clean.pkl             feature tables used by Steps 5-6
  figures/fig7_icu_audit.pdf
"""
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import C, IEEE_FULL, DATA_DIR, RES_DIR, set_style, savefig

set_style()
ICU_DIR = DATA_DIR / "physionet2012"
SETS = ("a", "b", "c")
DESCRIPTORS = ["RecordID", "Age", "Gender", "Height", "ICUType", "Weight"]
TS_VARS = ["Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN", "Cholesterol",
           "Creatinine", "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT",
           "HR", "K", "Lactate", "Mg", "MAP", "MechVent", "Na", "NIDiasABP",
           "NIMAP", "NISysABP", "PaCO2", "PaO2", "pH", "Platelets",
           "RespRate", "SaO2", "SysABP", "Temp", "TropI", "TropT", "Urine",
           "WBC", "Weight"]
# The data files spell two variables differently from the documentation
ALIASES = {"TroponinI": "TropI", "TroponinT": "TropT"}
UNKNOWN = {}   # parameter names found in the files that are not in TS_VARS
ICU_NAMES = {1: "Coronary care", 2: "Cardiac surgery", 3: "Medical", 4: "Surgical"}

# Physiologically plausible ranges (inclusive). Values outside are treated as
# recording errors in the decoded table. '-1' is the documented missing code.
VALID = {
    "Age": (15, 110), "Height": (100, 250), "Weight": (20, 300),
    "HR": (1, 300), "Temp": (25, 45), "pH": (6.5, 8.0), "RespRate": (1, 80),
    "DiasABP": (1, 300), "SysABP": (1, 300), "MAP": (1, 300),
    "NIDiasABP": (1, 300), "NISysABP": (1, 300), "NIMAP": (1, 300),
    "SaO2": (1, 100), "FiO2": (0.21, 1.0), "GCS": (3, 15),
}


# ------------------------------------------------------------------ parsing
def _iter_files(set_name):
    tgz = ICU_DIR / f"set-{set_name}.tar.gz"
    folder = ICU_DIR / f"set-{set_name}"
    if folder.is_dir():
        for p in sorted(folder.glob("*.txt")):
            yield p.read_text()
    elif tgz.exists():
        with tarfile.open(tgz, "r:gz") as tar:
            for m in tar:
                if m.isfile() and m.name.endswith(".txt"):
                    yield tar.extractfile(m).read().decode("utf-8")
    else:
        raise FileNotFoundError(
            f"Neither {tgz} nor {folder} found. Download the PhysioNet 2012 "
            "files into data/physionet2012/ (see the docstring).")


def parse_set(set_name):
    """Descriptors: first value of RecordID/Age/Gender/Height/ICUType anywhere in
    the file (these never appear as time series), and Weight only while still in
    the opening block of 00:00 descriptor rows. Everything else is time series."""
    desc_rows, ts_rows = [], []
    for text in _iter_files(set_name):
        lines = text.strip().splitlines()[1:]          # skip 'Time,Parameter,Value'
        desc, in_block = {}, True
        for line in lines:
            t, p, v = line.split(",")
            if p in DESCRIPTORS and p != "Weight":
                if p not in desc and v != "":
                    desc[p] = float(v)
                continue
            if p == "Weight" and in_block and t == "00:00" and "Weight" not in desc:
                desc["Weight"] = float(v)
                continue
            in_block = False
            p = ALIASES.get(p, p)
            if p not in TS_VARS or v == "":
                if v != "":
                    UNKNOWN[p] = UNKNOWN.get(p, 0) + 1
                continue
            hh, mm = t.split(":")
            ts_rows.append((desc.get("RecordID"), int(hh) * 60 + int(mm), p, float(v)))
        desc["set"] = set_name
        desc_rows.append(desc)
    desc = pd.DataFrame(desc_rows)
    ts = pd.DataFrame(ts_rows, columns=["RecordID", "minute", "param", "value"])
    return desc, ts


def load_outcomes(set_name):
    o = pd.read_csv(ICU_DIR / f"Outcomes-{set_name}.txt")
    o.columns = [c.strip() for c in o.columns]
    return o


if __name__ == "__main__":
    descs, tss, outs = [], [], []
    for s in SETS:
        d, t = parse_set(s)
        descs.append(d)
        tss.append(t)
        outs.append(load_outcomes(s))
        print(f"set {s}: {len(d):,} stays, {len(t):,} time-series rows")
    print("Unrecognised parameter names (ignored):", UNKNOWN or "none")
    print("Stays with no ICUType descriptor:", int(sum(d["ICUType"].isna().sum() for d in descs)))
    desc = pd.concat(descs, ignore_index=True)
    ts = pd.concat(tss, ignore_index=True)
    out = pd.concat(outs, ignore_index=True)
    for c in ("RecordID",):
        desc[c] = desc[c].astype(int)
        ts[c] = ts[c].astype(int)
        out[c] = out[c].astype(int)
    df = desc.merge(out, on="RecordID", how="left", validate="one_to_one")
    y_col = "In-hospital_death"

    # ------------------------------------------------------------- cleaning
    log = [{"step": "0. All records (sets A+B+C)", "stays": len(df),
            "deaths": int((df[y_col] == 1).sum())}]
    df = df.drop_duplicates("RecordID")
    log.append({"step": "1. Drop duplicate RecordID", "stays": len(df),
                "deaths": int((df[y_col] == 1).sum())})
    df = df[df[y_col].isin([0, 1])]
    log.append({"step": "2. Drop records without a valid outcome", "stays": len(df),
                "deaths": int((df[y_col] == 1).sum())})
    log = pd.DataFrame(log)
    log["removed"] = log["stays"].shift(1) - log["stays"]
    log.to_csv(RES_DIR / "icu_cleaning_log.csv", index=False)
    print(log.to_string(index=False))
    ts = ts[ts["RecordID"].isin(df["RecordID"])]

    # ------------------------------------------------------- forensic audit
    ts["is_sentinel"] = ts["value"] == -1
    lo = ts["param"].map(lambda p: VALID.get(p, (-np.inf, np.inf))[0])
    hi = ts["param"].map(lambda p: VALID.get(p, (-np.inf, np.inf))[1])
    ts["is_implausible"] = (~ts["is_sentinel"]) & ((ts["value"] < lo) | (ts["value"] > hi))
    ts["is_valid"] = ~(ts["is_sentinel"] | ts["is_implausible"])

    n = len(df)
    measured = (ts[ts["is_valid"]].groupby("param")["RecordID"].nunique()
                .reindex(TS_VARS).fillna(0))
    miss = pd.DataFrame({
        "never_measured_share": 1 - measured / n,
        "sentinel_values": ts.groupby("param")["is_sentinel"].sum().reindex(TS_VARS).fillna(0).astype(int),
        "implausible_values": ts.groupby("param")["is_implausible"].sum().reindex(TS_VARS).fillna(0).astype(int),
        "total_values": ts.groupby("param").size().reindex(TS_VARS).fillna(0).astype(int),
    })
    for c in ("Age", "Gender", "Height", "Weight", "ICUType"):
        miss.loc[f"[descriptor] {c}", "sentinel_values"] = int((df[c] == -1).sum())
        lo_, hi_ = VALID.get(c, (-np.inf, np.inf))
        miss.loc[f"[descriptor] {c}", "implausible_values"] = int(
            ((df[c] != -1) & ((df[c] < lo_) | (df[c] > hi_))).sum())
    miss = miss.sort_values("never_measured_share", ascending=False)
    miss.to_csv(RES_DIR / "icu_missingness.csv")
    print("\nMissingness / sentinel audit\n", miss.round(3).to_string())

    summary = {
        "stays": n, "deaths": int(df[y_col].sum()), "prevalence": float(df[y_col].mean()),
        "duplicate_RecordID": int(log.loc[1, "removed"]),
        "SAPS-I_sentinel": int((df["SAPS-I"] == -1).sum()),
        "SOFA_sentinel": int((df["SOFA"] == -1).sum()),
        "time_series_rows": len(ts),
        "sentinel_values_total": int(ts["is_sentinel"].sum()),
        "implausible_values_total": int(ts["is_implausible"].sum()),
        "MechVent_values_0": int(((ts["param"] == "MechVent") & (ts["value"] == 0)).sum()),
        "MechVent_values_1": int(((ts["param"] == "MechVent") & (ts["value"] == 1)).sum()),
    }
    for s in SETS:
        m = df["set"] == s
        summary[f"set_{s}_stays"] = int(m.sum())
        summary[f"set_{s}_prevalence"] = float(df.loc[m, y_col].mean())
    for k, name in ICU_NAMES.items():
        m = df["ICUType"] == k
        summary[f"unit_{k}_{name}_stays"] = int(m.sum())
        summary[f"unit_{k}_{name}_prevalence"] = float(df.loc[m, y_col].mean())
    pd.Series(summary).to_csv(RES_DIR / "icu_audit_summary.csv", header=["value"])
    print("\n", pd.Series(summary).to_string())

    # measured share by ICU type
    vt = ts[ts["is_valid"]].merge(df[["RecordID", "ICUType"]], on="RecordID")
    by_unit = (vt.groupby(["ICUType", "param"])["RecordID"].nunique().unstack()
               .reindex(columns=TS_VARS).fillna(0))
    by_unit = by_unit.div(df["ICUType"].value_counts().sort_index(), axis=0)
    by_unit.index = [ICU_NAMES.get(int(i), str(i)) for i in by_unit.index]
    by_unit.to_csv(RES_DIR / "icu_measured_by_unit.csv")

    # ------------------------------------------------------- feature tables
    def aggregate(t, with_count):
        t = t.sort_values(["RecordID", "minute"])
        g = t.groupby(["RecordID", "param"])["value"]
        parts = {"mean": g.mean(), "min": g.min(), "max": g.max(), "last": g.last()}
        if with_count:
            parts["count"] = g.size()
        wide = []
        for stat, s in parts.items():
            w = s.unstack()
            w.columns = [f"{c}_{stat}" for c in w.columns]
            wide.append(w)
        return pd.concat(wide, axis=1)

    # decoded: only valid values; never-measured stays missing
    dec = aggregate(ts[ts["is_valid"]], with_count=True)
    # naive: every recorded value at face value (incl. -1 and impossible values)
    nai = aggregate(ts, with_count=False)
    ids = df["RecordID"].to_numpy()
    dec = dec.reindex(ids)
    nai = nai.reindex(ids)
    count_cols = [c for c in dec.columns if c.endswith("_count")]
    dec[count_cols] = dec[count_cols].fillna(0)
    # MechVent is only ever recorded as 1, so no record means "not ventilated", not missing
    mv = [c for c in dec.columns if c.startswith("MechVent_") and not c.endswith("_count")]
    dec[mv] = dec[mv].fillna(0)

    meta = df[["RecordID", "set", "ICUType", "Gender", "Age", "Height", "Weight",
               "SAPS-I", "SOFA", y_col]].set_index("RecordID")
    desc_dec = meta[["Age", "Gender", "Height", "Weight"]].copy()
    for c in desc_dec.columns:
        lo_, hi_ = VALID.get(c, (-np.inf, np.inf))
        bad = (desc_dec[c] == -1) | (desc_dec[c] < lo_) | (desc_dec[c] > hi_)
        if c == "Gender":
            bad = ~desc_dec[c].isin([0, 1])
        desc_dec.loc[bad, c] = np.nan
    desc_dec.columns = [f"desc_{c}" for c in desc_dec.columns]
    desc_nai = meta[["Age", "Gender", "Height", "Weight"]].add_prefix("desc_")

    pd.to_pickle({
        "meta": meta,
        "decoded": pd.concat([desc_dec, dec], axis=1),
        "naive": pd.concat([desc_nai, nai], axis=1),
        "ts_vars": TS_VARS,
        "icu_names": ICU_NAMES,
    }, RES_DIR / "icu_clean.pkl")

    # =============================================================== FIG 7
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL, 2.6),
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    mm = miss.loc[[v for v in TS_VARS]].sort_values("never_measured_share", ascending=False)
    xx = np.arange(len(mm))
    ax1.bar(xx, mm["never_measured_share"] * 100, color=C["green"], width=0.75)
    ax1.set_xticks(xx)
    ax1.set_xticklabels(mm.index, rotation=90, fontsize=5)
    ax1.set_xlim(-0.7, len(mm) - 0.3)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Stays with no valid value (%)")
    ax1.set_xlabel(f"Time-series variable (first 48 h)   N = {n:,} stays")
    ax1.grid(axis="x", visible=False)
    ax1.set_title("(a) Never-measured share per variable", loc="left")

    lab = by_unit.loc[:, (by_unit.max() - by_unit.min()).sort_values(ascending=False).index[:12]]
    im = ax2.imshow(lab.values * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(range(lab.shape[1]))
    ax2.set_xticklabels(lab.columns, rotation=40, ha="right")
    counts = df["ICUType"].value_counts()
    ax2.set_yticks(range(lab.shape[0]))
    ax2.set_yticklabels([f"{u} (N={counts.get(k, 0):,})" for k, u in ICU_NAMES.items()])
    for i in range(lab.shape[0]):
        for j in range(lab.shape[1]):
            v = lab.values[i, j] * 100
            ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5,
                     color="white" if v > 60 else "#222222")
    ax2.grid(False)
    cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    cb.set_label("% of stays measured")
    ax2.set_title("(b) Measurement rate by ICU type (12 most variable)", loc="left")
    fig.tight_layout()
    savefig(fig, "fig7_icu_audit")
    print("Step 4 done.")