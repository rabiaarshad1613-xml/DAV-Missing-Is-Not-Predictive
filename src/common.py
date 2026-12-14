"""Shared paths, constants, loading, feature engineering and plotting helpers.

Every script imports from here so that paths, seeds and definitions are
identical across the whole pipeline.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no GUI needed; figures are written to disk
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- paths/seed
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

# Decision-cost assumption: missing a 30-day readmission (FN) is treated as
# COST_FN times as costly as one unnecessary follow-up (FP). The paper reports
# a sensitivity analysis over a range of ratios, so this is not a hidden choice.
COST_FN = 5.0
COST_FP = 1.0
N_BOOT = int(os.environ.get("N_BOOT", 1000))  # bootstrap resamples

# ------------------------------------------------------------- data dictionary
MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
NUM_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]
# ID codes that mean "missing" even though the cell is filled in
# (labels: NULL / Not Available / Not Mapped / Unknown-Invalid in IDS_mapping.csv)
HIDDEN_MISSING = {
    "admission_type_id": {5, 6, 8},
    "discharge_disposition_id": {18, 25, 26},
    "admission_source_id": {9, 15, 17, 20, 21},
}
# Discharges after which a readmission is impossible or not meaningful
# (expired = 11, 19, 20, 21; hospice = 13, 14). Target is undefined -> excluded.
EXCLUDE_DISCHARGE = {11, 13, 14, 19, 20, 21}

INDICATOR_LABELS = {
    "a1c_tested": "HbA1c tested",
    "glucose_tested": "Glucose serum tested",
    "weight_recorded": "Weight recorded",
    "specialty_recorded": "Specialty recorded",
    "payer_recorded": "Payer recorded",
    "race_recorded": "Race recorded",
    "adm_type_recorded": "Admission type recorded",
    "adm_source_recorded": "Admission source recorded",
    "discharge_recorded": "Discharge disp. recorded",
}

# ------------------------------------------------------------------- palette
# Okabe-Ito colour-blind-safe palette (validated for CVD separation)
C = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "red": "#D55E00", "sky": "#56B4E9", "pink": "#CC79A7",
    "grey": "#8C8C8C", "black": "#222222",
}
IEEE_COL = 3.5     # inches, single column
IEEE_FULL = 7.16   # inches, full text width


def set_style():
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "axes.edgecolor": "#555555",
        "savefig.dpi": 300, "figure.dpi": 110, "pdf.fonttype": 42,
        "lines.linewidth": 1.5,
    })


def savefig(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figures/{name}.pdf (+ .png)")


def wilson_ci(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n (vectorised)."""
    k = np.asarray(k, float)
    n = np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, centre - half, centre + half


# ------------------------------------------------------------------- loading
def find_file(name):
    for p in (DATA_DIR / name, DATA_DIR / "raw" / name):
        if p.exists():
            return p
    raise FileNotFoundError(
        f"{name} not found. Download the zip from "
        "https://archive.ics.uci.edu/dataset/296 and put it in data/")


def load_raw():
    """Load diabetic_data.csv keeping the literal string 'None'.

    pandas would silently turn 'None' (= lab test not performed) into NaN,
    so default NA parsing is switched off and only '?' is treated as missing.
    """
    df = pd.read_csv(find_file("diabetic_data.csv"), na_values=["?"],
                     keep_default_na=False, low_memory=False)
    for c in ("max_glu_serum", "A1Cresult"):
        df[c] = df[c].replace({"": "None"}).fillna("None")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].replace({"": np.nan})
    return df


def load_id_mapping():
    """Parse IDS_mapping.csv (three stacked tables) into {column: {id: label}}."""
    maps, current = {}, None
    try:
        with open(find_file("IDS_mapping.csv"), encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line.replace(",", ""):
                    current = None
                    continue
                key, _, desc = line.partition(",")
                key = key.strip()
                if key.endswith("_id"):
                    current = key
                    maps[current] = {}
                elif current and key.isdigit():
                    maps[current][int(key)] = desc.strip().strip('"')
    except FileNotFoundError:
        pass
    return maps


# ------------------------------------------------------- feature engineering
def icd9_group(code):
    """ICD-9 chapter grouping used by Strack et al. (2014)."""
    if pd.isna(code):
        return np.nan
    s = str(code)
    if s.startswith(("V", "E")):
        return "Other"
    try:
        v = float(s)
    except ValueError:
        return "Other"
    iv = int(v)
    if iv == 250:
        return "Diabetes"
    if 390 <= v <= 459 or iv == 785:
        return "Circulatory"
    if 460 <= v <= 519 or iv == 786:
        return "Respiratory"
    if 520 <= v <= 579 or iv == 787:
        return "Digestive"
    if 580 <= v <= 629 or iv == 788:
        return "Genitourinary"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def age_band(a):
    lo = int(str(a).strip("[").split("-")[0])
    if lo < 50:
        return "<50"
    if lo < 70:
        return "50-69"
    return "70+"


def build_features(df, id_map=None, top_specialties=None):
    """Return (features DataFrame, column groups dict)."""
    id_map = id_map or {}
    X = pd.DataFrame(index=df.index)

    # --- recording / missingness indicators (the "care-process" signal)
    X["a1c_tested"] = (df["A1Cresult"] != "None").astype(int)
    X["glucose_tested"] = (df["max_glu_serum"] != "None").astype(int)
    X["weight_recorded"] = df["weight"].notna().astype(int)
    X["specialty_recorded"] = df["medical_specialty"].notna().astype(int)
    X["payer_recorded"] = df["payer_code"].notna().astype(int)
    X["race_recorded"] = df["race"].notna().astype(int)
    X["adm_type_recorded"] = (~df["admission_type_id"].isin(
        HIDDEN_MISSING["admission_type_id"])).astype(int)
    X["adm_source_recorded"] = (~df["admission_source_id"].isin(
        HIDDEN_MISSING["admission_source_id"])).astype(int)
    X["discharge_recorded"] = (~df["discharge_disposition_id"].isin(
        HIDDEN_MISSING["discharge_disposition_id"])).astype(int)
    ind_cols = list(INDICATOR_LABELS)

    # --- numeric clinical/utilisation
    for c in NUM_COLS:
        X[c] = df[c].astype(float)
    meds = df[MED_COLS]
    X["n_meds_active"] = (meds != "No").sum(axis=1).astype(float)
    X["n_meds_changed"] = meds.isin(["Up", "Down"]).sum(axis=1).astype(float)
    num_cols = NUM_COLS + ["n_meds_active", "n_meds_changed"]

    # --- categorical clinical (NaN = missing; handled per feature set)
    def mapped(col):
        lab = df[col].map(id_map.get(col, {})).fillna("id_" + df[col].astype(str))
        return lab.where(~df[col].isin(HIDDEN_MISSING[col]), np.nan)

    X["race"] = df["race"]
    X["gender"] = df["gender"]
    X["age"] = df["age"]
    X["admission_type"] = mapped("admission_type_id")
    X["admission_source"] = mapped("admission_source_id")
    X["discharge"] = mapped("discharge_disposition_id")
    for i in (1, 2, 3):
        X[f"diag_{i}_grp"] = df[f"diag_{i}"].map(icd9_group)
    if top_specialties is None:
        top_specialties = df["medical_specialty"].value_counts().index[:15]
    spec = df["medical_specialty"]
    X["specialty"] = spec.where(spec.isin(top_specialties) | spec.isna(), "Other")
    X["payer"] = df["payer_code"]
    X["insulin"] = df["insulin"]
    X["metformin"] = df["metformin"]
    X["change"] = df["change"]
    X["diabetesMed"] = df["diabetesMed"]
    cat_cols = ["race", "gender", "age", "admission_type", "admission_source",
                "discharge", "diag_1_grp", "diag_2_grp", "diag_3_grp",
                "specialty", "payer", "insulin", "metformin", "change",
                "diabetesMed"]
    for c in cat_cols:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)

    # --- lab results (only meaningful when measured)
    X["A1Cresult"] = df["A1Cresult"].astype(object)
    X["max_glu_serum"] = df["max_glu_serum"].astype(object)
    lab_cols = ["A1Cresult", "max_glu_serum"]

    groups = {"indicators": ind_cols, "numeric": num_cols,
              "categorical": cat_cols, "labs": lab_cols}
    return X, groups
