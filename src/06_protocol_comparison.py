"""Step 6 - Does the protocol actually work? Naive pipeline vs. our protocol
on two datasets, evaluated on the SAME held-out test set.

The protocol is added one step at a time (a "ladder"), with the same model
(histogram gradient boosting, same hyper-parameters) at every step:

  P0  Naive          default parsing (pandas reads 'None' as NaN; '-1' and
                     hidden ID codes taken at face value), drop columns with
                     >30% missing, impute the rest (median / most frequent,
                     no indicators), random row split, threshold 0.5
  P1  + Forensics    decode every missing form, keep all fields, encode
                     missingness explicitly (the "Full" feature set)
  P2  + Leakage-safe split   patient-grouped train/validation split
                     (diabetes; the ICU data has one stay per patient, so
                     P2 = P1 there)
  P3  + Cost threshold = our protocol: threshold chosen on validation to
                     minimise expected cost at FN:FP = 5:1

Held-out test sets: diabetes = the paper's patient-grouped test set
(19,773 encounters, patients never seen in development); ICU = PhysioNet
set C (4,000 stays, never used in development).

For each step we report what the pipeline would *claim* (its own internal
AUPRC/accuracy) and what it *achieves* on the held-out test set.

Outputs: results/protocol_ladder.csv, results/protocol_paired_cost.csv,
         figures/fig9_protocol_ladder.pdf
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (C, COST_FN, IEEE_FULL, RES_DIR, SEED, build_features,
                    find_file, load_id_mapping, set_style, savefig)
from evaluation import (Boot, auprc, auroc, best_threshold, brier, cost_fn, fmt,
                        precision_fn, recall_fn)

set_style()
MISSING_COL_MAX = 0.30          # naive rule: drop columns with more missing than this
STEPS = ["P0 Naive", "P1 +Forensics", "P2 +Grouped split", "P3 +Cost threshold (ours)"]


def hgb(seed=SEED):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=False,
                                          random_state=seed)


def ohe():
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                         sparse_output=False)


def naive_pipe(num, cat):
    parts = []
    if num:
        parts.append(("num", SimpleImputer(strategy="median"), num))
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("ohe", ohe())]), cat))
    return Pipeline([("prep", ColumnTransformer(parts)), ("clf", hgb())])


def evaluate(name, step, y_te, s_te, thr, boot, claimed_auprc, claimed_acc=np.nan):
    pred = (s_te >= thr).astype(int)
    return {"dataset": name, "step": step, "threshold": thr,
            "claimed_AUPRC": claimed_auprc, "claimed_accuracy": claimed_acc,
            "test_AUROC": boot.ci(auroc, y_te, s_te), "test_AUPRC": boot.ci(auprc, y_te, s_te),
            "test_Brier": boot.ci(brier, y_te, s_te),
            "flag_rate": pred.mean(), "recall": boot.ci(recall_fn, y_te, pred),
            "precision": (boot.ci(precision_fn, y_te, pred) if pred.sum() else (np.nan,) * 3),
            "cost_per_1000": boot.ci(cost_fn, y_te, pred), "_pred": pred}


# =================================================================== DIABETES
def diabetes_ladder():
    d = pd.read_pickle(RES_DIR / "clean.pkl")
    y = (d["readmitted"] == "<30").astype(int).to_numpy()
    pid = d["patient_nbr"].to_numpy()
    # identical splits to Step 3
    trval, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED)
                     .split(np.zeros(len(d)), y, pid))
    a, b = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED + 1)
                .split(trval, y[trval], pid[trval]))
    g_tr, g_va = trval[a], trval[b]
    test_pat = set(pid[te])
    yte, boot = y[te], Boot(pid[te])
    rows = []

    # ---- P0 naive: raw file, default parsing, no exclusions known
    raw = pd.read_csv(find_file("diabetic_data.csv"), na_values=["?"], low_memory=False)
    raw_y = (raw["readmitted"] == "<30").astype(int).to_numpy()
    dev_raw = raw[~raw["patient_nbr"].isin(test_pat)]
    feats = [c for c in raw.columns if c not in ("encounter_id", "patient_nbr", "readmitted")]
    miss = dev_raw[feats].isna().mean()
    kept = [c for c in feats if miss[c] <= MISSING_COL_MAX]
    dropped = sorted(set(feats) - set(kept))
    print(f"  naive drops {len(dropped)} columns: {dropped}")
    num = [c for c in kept if pd.api.types.is_numeric_dtype(raw[c])]
    cat = [c for c in kept if c not in num]
    raw[cat] = raw[cat].astype(object)
    dev_idx = np.where(~raw["patient_nbr"].isin(test_pat))[0]
    r_tr, r_te = train_test_split(dev_idx, test_size=0.20, stratify=raw_y[dev_idx],
                                  random_state=SEED)
    p0 = naive_pipe(num, cat).fit(raw.iloc[r_tr][kept], raw_y[r_tr])
    s_int = p0.predict_proba(raw.iloc[r_te][kept])[:, 1]
    claimed = average_precision_score(raw_y[r_te], s_int)
    claimed_acc = accuracy_score(raw_y[r_te], (s_int >= 0.5).astype(int))
    raw_by_enc = raw.set_index("encounter_id")
    X0_te = raw_by_enc.loc[d.iloc[te]["encounter_id"].to_numpy(), kept]
    rows.append(evaluate("Diabetes", STEPS[0], yte, p0.predict_proba(X0_te)[:, 1], 0.5, boot,
                         claimed, claimed_acc))

    # ---- shared decoded features ("Full" set of the paper)
    X, G = build_features(d, load_id_mapping())
    full = G["numeric"] + G["categorical"] + G["indicators"] + G["labs"]

    def full_pipe():
        cat_p = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("ohe", ohe())])
        prep = ColumnTransformer([("num", StandardScaler(), G["numeric"]),
                                  ("cat", cat_p, G["categorical"] + G["labs"]),
                                  ("ind", "passthrough", G["indicators"])])
        return Pipeline([("prep", prep), ("clf", hgb())])

    # ---- P1 + forensics, still a random encounter split inside development
    e_tr, e_va = train_test_split(trval, test_size=0.20, stratify=y[trval], random_state=SEED)
    p1 = full_pipe().fit(X.iloc[e_tr][full], y[e_tr])
    s_va1 = p1.predict_proba(X.iloc[e_va][full])[:, 1]
    rows.append(evaluate("Diabetes", STEPS[1], yte, p1.predict_proba(X.iloc[te][full])[:, 1], 0.5,
                         boot, average_precision_score(y[e_va], s_va1),
                         accuracy_score(y[e_va], (s_va1 >= 0.5).astype(int))))

    # ---- P2 + patient-grouped split; P3 + cost threshold
    p2 = full_pipe().fit(X.iloc[g_tr][full], y[g_tr])
    s_va2 = p2.predict_proba(X.iloc[g_va][full])[:, 1]
    s_te2 = p2.predict_proba(X.iloc[te][full])[:, 1]
    claimed2 = average_precision_score(y[g_va], s_va2)
    rows.append(evaluate("Diabetes", STEPS[2], yte, s_te2, 0.5, boot, claimed2,
                         accuracy_score(y[g_va], (s_va2 >= 0.5).astype(int))))
    t3 = best_threshold(y[g_va], s_va2, COST_FN)
    rows.append(evaluate("Diabetes", STEPS[3], yte, s_te2, t3, boot, claimed2,
                         accuracy_score(y[g_va], (s_va2 >= t3).astype(int))))
    return rows, yte, boot, {"dropped_naive": dropped,
                             "seen_patients_in_P1_val": float(np.isin(pid[e_va], pid[e_tr]).mean())}


# ======================================================================== ICU
def icu_ladder():
    D = pd.read_pickle(RES_DIR / "icu_clean.pkl")
    meta, dec, nai, VARS = D["meta"], D["decoded"].copy(), D["naive"].copy(), D["ts_vars"]
    y = meta["In-hospital_death"].astype(int).to_numpy()
    rid = meta.index.to_numpy()
    dev = np.where(meta["set"].isin(["a", "b"]))[0]
    te = np.where(meta["set"] == "c")[0]
    tr, va = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=SEED)
    yte, boot = y[te], Boot(rid[te])
    unit = meta["ICUType"].astype(object).astype(str).to_numpy()
    rows = []

    # ---- P0 naive: face-value values (incl. -1), drop >30%-missing columns, impute
    nai["ICUType"] = unit
    miss = nai.iloc[dev].isna().mean()
    kept = [c for c in nai.columns if c != "ICUType" and miss[c] <= MISSING_COL_MAX]
    p0 = naive_pipe(kept, ["ICUType"]).fit(nai.iloc[tr][kept + ["ICUType"]], y[tr])
    s_int = p0.predict_proba(nai.iloc[va][kept + ["ICUType"]])[:, 1]
    rows.append(evaluate("ICU", STEPS[0], yte,
                         p0.predict_proba(nai.iloc[te][kept + ["ICUType"]])[:, 1], 0.5, boot,
                         average_precision_score(y[va], s_int),
                         accuracy_score(y[va], (s_int >= 0.5).astype(int))))
    n_dropped = int(sum(1 for c in nai.columns if c != "ICUType") - len(kept))

    # ---- P1 = P2 (one stay per record: no grouping needed); P3 cost threshold
    dec["ICUType"] = unit
    vals = [c for c in dec.columns if c != "ICUType"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True,
                                                keep_empty_features=True)),
                          ("sc", StandardScaler())]), vals),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["ICUType"])])
    p1 = Pipeline([("prep", prep), ("clf", hgb())]).fit(dec.iloc[tr][vals + ["ICUType"]], y[tr])
    s_va = p1.predict_proba(dec.iloc[va][vals + ["ICUType"]])[:, 1]
    s_te = p1.predict_proba(dec.iloc[te][vals + ["ICUType"]])[:, 1]
    cl, acc = average_precision_score(y[va], s_va), accuracy_score(y[va], (s_va >= 0.5).astype(int))
    r1 = evaluate("ICU", STEPS[1], yte, s_te, 0.5, boot, cl, acc)
    rows.append(r1)
    r2 = dict(r1, step=STEPS[2])
    rows.append(r2)
    t3 = best_threshold(y[va], s_va, COST_FN)
    rows.append(evaluate("ICU", STEPS[3], yte, s_te, t3, boot, cl,
                         accuracy_score(y[va], (s_va >= t3).astype(int))))
    return rows, yte, boot, {"naive_dropped_columns": n_dropped}


if __name__ == "__main__":
    all_rows, paired, notes = [], [], {}
    for name, fn in (("Diabetes", diabetes_ladder), ("ICU", icu_ladder)):
        print(f"\n=== {name} ===")
        rows, yte, boot, note = fn()
        notes[name] = note
        # paired bootstrap: cost(P3) - cost(P0) on identical resamples
        p_naive, p_ours = rows[0]["_pred"], rows[3]["_pred"]
        diff = boot.ci(lambda yy, a, b, w: cost_fn(yy, a, w) - cost_fn(yy, b, w),
                       yte, p_ours, p_naive)
        nobody = boot.ci(cost_fn, yte, np.zeros_like(yte))
        paired.append({"dataset": name, "cost_ours_minus_naive": fmt(diff),
                       "cost_flag_nobody": fmt(nobody)})
        for r in rows:
            r.pop("_pred")
        all_rows += rows
    lad = pd.DataFrame(all_rows)
    out = lad.copy()
    for c in ("test_AUROC", "test_AUPRC", "test_Brier", "recall", "precision", "cost_per_1000"):
        out[c] = out[c].map(fmt)
    out.to_csv(RES_DIR / "protocol_ladder.csv", index=False)
    pd.DataFrame(paired).to_csv(RES_DIR / "protocol_paired_cost.csv", index=False)
    pd.Series({k: str(v) for k, v in notes.items()}).to_csv(RES_DIR / "protocol_notes.csv",
                                                             header=["value"])
    pd.set_option("display.width", 250)
    print(out.drop(columns=["test_Brier"]).round(3).to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))

    # ================================================================ FIG 9
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_FULL, 3.1),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    short = ["P0 Naive", "P1 + forensics", "P2 + grouped split", "P3 + cost threshold (ours)"]
    pc = pd.DataFrame(paired).set_index("dataset")
    for k, name in enumerate(("Diabetes", "ICU")):
        sub = lad[lad["dataset"] == name].reset_index(drop=True)
        yy = np.arange(len(sub))[::-1]
        ax = axes[k, 0]
        ref = float(pc.loc[name, "cost_flag_nobody"].split(" ")[0])
        xmax = max(max(r[2] for r in sub["cost_per_1000"]), ref) * 1.32
        for yi, (_, r) in zip(yy, sub.iterrows()):
            t = r["cost_per_1000"]
            col = C["blue"] if "ours" in r["step"] else C["grey"]
            ax.errorbar(t[0], yi, xerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="o", color=col,
                        ms=4, capsize=2, lw=1)
            ax.text(xmax * 0.995, yi, f"recall {r['recall'][0]:.2f}  flag {100 * r['flag_rate']:.1f}%",
                    va="center", ha="right", fontsize=5.5)
        ax.axvline(ref, color="#555", ls="--", lw=0.8)
        ax.text(ref, -0.75, "flag nobody ", fontsize=5.5, color="#555", ha="right")
        ax.set_ylim(-0.9, len(sub) - 0.5)
        ax.set_yticks(yy)
        ax.set_yticklabels(short, fontsize=6)
        ax.set_xlim(0, xmax)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"({'ac'[k]}) {name}: expected cost per 1,000 (held-out test)",
                     loc="left")
        if k == 1:
            ax.set_xlabel("Expected cost per 1,000 cases at FN:FP = 5:1 (lower is better)")

        ax = axes[k, 1]
        for yi, (_, r) in zip(yy, sub.iterrows()):
            c_, t_ = r["claimed_AUPRC"], r["test_AUPRC"][0]
            ax.plot([c_, t_], [yi, yi], color="#BBBBBB", lw=1.2, zorder=1)
            ax.scatter([c_], [yi], marker="s", s=14, color=C["orange"], zorder=2,
                       label="claimed (internal split)" if yi == yy[0] else None)
            ax.scatter([t_], [yi], marker="o", s=14, color=C["blue"], zorder=3,
                       label="achieved (held-out test)" if yi == yy[0] else None)
        ax.set_ylim(-0.9, len(sub) - 0.5)
        ax.set_yticks(yy)
        ax.set_yticklabels([])
        hi = max(max(sub["claimed_AUPRC"]), max(r[0] for r in sub["test_AUPRC"]))
        ax.set_xlim(0, hi * 1.25)
        ax.grid(axis="y", visible=False)
        ax.legend(frameon=False, fontsize=5.5, loc="lower left")
        ax.set_title(f"({'bd'[k]}) {name}: AUPRC claimed vs. achieved", loc="left")
        if k == 1:
            ax.set_xlabel("AUPRC")
    fig.tight_layout()
    savefig(fig, "fig9_protocol_ladder")
    print("Step 6 done.")
