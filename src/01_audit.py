"""Step 1 - Data provenance & forensic quality audit + cleaning log.

Outputs
  results/audit_summary.csv        key forensic facts (duplicates, repeats, ...)
  results/missingness_table.csv    explicit '?', hidden-code and 'not measured' rates
  results/missing_by_race.csv      recording rate of each field by race
  results/cleaning_log.csv         row/patient counts before and after every filter
  results/clean.pkl                cleaned encounter table used by later steps
  figures/fig1_audit.pdf           Fig. 1 (missingness audit)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (C, IEEE_FULL, HIDDEN_MISSING, EXCLUDE_DISCHARGE,
                    INDICATOR_LABELS, RES_DIR, load_raw, load_id_mapping,
                    build_features, set_style, savefig)

set_style()
df = load_raw()
id_map = load_id_mapping()
print(f"Loaded {len(df):,} encounters x {df.shape[1]} columns")

# ------------------------------------------------------------ forensic facts
enc_per_patient = df.groupby("patient_nbr").size()
facts = {
    "raw_encounters": len(df),
    "raw_columns": df.shape[1],
    "unique_patients": df["patient_nbr"].nunique(),
    "duplicate_encounter_ids": int(df["encounter_id"].duplicated().sum()),
    "fully_duplicated_rows": int(df.duplicated().sum()),
    "patients_with_repeat_encounters": int((enc_per_patient > 1).sum()),
    "encounters_from_repeat_patients": int(enc_per_patient[enc_per_patient > 1].sum()),
    "max_encounters_one_patient": int(enc_per_patient.max()),
    "gender_unknown_invalid": int((df["gender"] == "Unknown/Invalid").sum()),
    "readmit_lt30_rate_raw": float((df["readmitted"] == "<30").mean()),
    "a1c_tested_rate_raw": float((df["A1Cresult"] != "None").mean()),
}
# value-range checks (clipping / saturation)
for c in ["time_in_hospital", "num_lab_procedures", "num_medications",
          "number_diagnoses", "number_inpatient"]:
    facts[f"{c}_min"] = int(df[c].min())
    facts[f"{c}_max"] = int(df[c].max())
    facts[f"{c}_share_at_max"] = float((df[c] == df[c].max()).mean())
pd.Series(facts).to_csv(RES_DIR / "audit_summary.csv", header=["value"])
print(pd.Series(facts).to_string())

# ------------------------------------------------------ missingness table
rows = []
for c in df.columns:
    r = df[c].isna().mean()
    if r > 0:
        rows.append((c, "explicit '?'", r))
for c, codes in HIDDEN_MISSING.items():
    rows.append((c, "hidden ID code", df[c].isin(codes).mean()))
rows.append(("A1Cresult", "test not done ('None')", (df["A1Cresult"] == "None").mean()))
rows.append(("max_glu_serum", "test not done ('None')", (df["max_glu_serum"] == "None").mean()))
miss = (pd.DataFrame(rows, columns=["column", "type", "rate"])
        .query("rate > 0").sort_values("rate"))
miss.to_csv(RES_DIR / "missingness_table.csv", index=False)

# ------------------------------------------------------------ cleaning log
log = []


def record(step, d):
    log.append({"step": step, "encounters": len(d),
                "patients": d["patient_nbr"].nunique(),
                "readmit_lt30": int((d["readmitted"] == "<30").sum())})


record("0. Raw UCI file", df)
d = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISCHARGE)]
record("1. Drop expired/hospice discharges (target undefined)", d)
d = d[d["gender"] != "Unknown/Invalid"]
record("2. Drop gender = Unknown/Invalid", d)
d = d.drop_duplicates(subset="encounter_id")
record("3. Drop duplicate encounter_id", d)
log = pd.DataFrame(log)
log["removed"] = log["encounters"].shift(1) - log["encounters"]
log.to_csv(RES_DIR / "cleaning_log.csv", index=False)
print("\nCleaning log\n", log.to_string(index=False))

# Removal by race: make sure no subgroup is silently erased
race_before = df["race"].fillna("Missing").value_counts()
race_after = d["race"].fillna("Missing").value_counts()
pd.DataFrame({"before": race_before, "after": race_after,
              "kept_share": race_after / race_before}).to_csv(
    RES_DIR / "cleaning_by_race.csv")

d = d.reset_index(drop=True)
d.to_pickle(RES_DIR / "clean.pkl")

# ---------------------------------------------- recording rate by race
X, _ = build_features(d, id_map)
race = d["race"].fillna("Missing")
ind = list(INDICATOR_LABELS)
ind_no_race = [c for c in ind if c != "race_recorded"]
by_race = X[ind_no_race].groupby(race).mean()
by_race["N"] = race.value_counts()
by_race = by_race.sort_values("N", ascending=False)
by_race.to_csv(RES_DIR / "missing_by_race.csv")

# =================================================================== FIG 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL, 2.45),
                               gridspec_kw={"width_ratios": [1.05, 1]})
type_color = {"explicit '?'": C["blue"],
              "hidden ID code": C["orange"],
              "test not done ('None')": C["green"]}
y = np.arange(len(miss))
ax1.barh(y, miss["rate"] * 100, color=[type_color[t] for t in miss["type"]],
         height=0.7)
ax1.set_yticks(y)
ax1.set_yticklabels(miss["column"])
ax1.set_xlim(0, 100)
ax1.set_xlabel(f"Share of encounters (%)   N = {len(df):,}")
for yi, r in zip(y, miss["rate"]):
    ax1.text(r * 100 + 1, yi, f"{r*100:.1f}", va="center", fontsize=6)
handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in type_color.values()]
ax1.legend(handles, type_color.keys(), loc="lower right", frameon=True,
           framealpha=1, edgecolor="none", handlelength=1)
ax1.set_title("(a) Three kinds of missingness (raw file)", loc="left")
ax1.grid(axis="y", visible=False)

show = by_race.drop(columns="N")
show.columns = [INDICATOR_LABELS[c].replace(" recorded", "").replace(" tested", " tested")
                for c in show.columns]
im = ax2.imshow(show.values * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax2.set_xticks(range(show.shape[1]))
ax2.set_xticklabels(show.columns, rotation=40, ha="right")
ax2.set_yticks(range(show.shape[0]))
ax2.set_yticklabels([f"{r} (N={n:,})" for r, n in by_race["N"].items()])
for i in range(show.shape[0]):
    for j in range(show.shape[1]):
        v = show.values[i, j] * 100
        ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5,
                 color="white" if v > 60 else "#222222")
ax2.grid(False)
cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
cb.set_label("% recorded / tested")
ax2.set_title("(b) Recording rate by race (cleaned cohort)", loc="left")
fig.tight_layout()
savefig(fig, "fig1_audit")
print("Step 1 done.")
