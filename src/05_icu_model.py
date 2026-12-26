"""Step 5 - Replicate the audit protocol on the PhysioNet 2012 ICU data.

Same steps as Step 3 for diabetes, on a second dataset:
  * development = sets A+B (8,000 stays), held-out test = set C (4,000 stays)
  * development split 80/20 into train / validation (validation only picks the
    threshold); every stay is a different admission, so there is no repeat-
    patient structure to group on
  * feature-set ablation C / M / Full (as in the diabetes paper)
  * baselines: no-skill and the SAPS-I severity score
  * cost-tuned threshold (FN:FP = 5:1) with sensitivity 1-10, calibration
  * subgroup audit and a leave-one-ICU-type-out transport check

Outputs: results/icu_*.csv, results/icu_key_numbers.json, figures/fig8_icu_results.pdf
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import C, COST_FN, IEEE_FULL, N_BOOT, RES_DIR, SEED, set_style, savefig
from evaluation import (Boot, auprc, auroc, best_threshold, brier, cost_fn,
                        fmt, fpr_fn, precision_fn, recall_fn)

set_style()
D = pd.read_pickle(RES_DIR / "icu_clean.pkl")
meta, X = D["meta"], D["decoded"].copy()
VARS, UNITS = D["ts_vars"], D["icu_names"]
y = meta["In-hospital_death"].astype(int).to_numpy()
rid = meta.index.to_numpy()
X["ICUType"] = meta["ICUType"].map(UNITS).fillna("Unknown").to_numpy()

desc_cols = [c for c in X.columns if c.startswith("desc_")]
value_cols = [c for c in X.columns if c.split("_")[-1] in ("mean", "min", "max", "last")
              and not c.startswith("desc_")]
count_cols = [c for c in X.columns if c.endswith("_count")]
for v in VARS:
    X[f"{v}_measured"] = (X.get(f"{v}_count", 0) > 0).astype(int)
ind_cols = [f"{v}_measured" for v in VARS]

FEATURE_SETS = {
    "C": {"num": desc_cols + value_cols, "cat": ["ICUType"], "indicator": False},
    "M": {"num": ind_cols, "cat": [], "indicator": False},
    "Full": {"num": desc_cols + value_cols + count_cols, "cat": ["ICUType"], "indicator": True},
}


def make_pipe(kind, fs, seed=SEED):
    spec = FEATURE_SETS[fs]
    num = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=spec["indicator"],
                                          keep_empty_features=True)),
                    ("sc", StandardScaler())])
    parts = [("num", num, spec["num"])]
    if spec["cat"]:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), spec["cat"]))
    prep = ColumnTransformer(parts)
    clf = (LogisticRegression(max_iter=5000, C=1.0) if kind == "LR" else
           HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=False,
                                          random_state=seed))
    return Pipeline([("prep", prep), ("clf", clf)])


def cols(fs):
    s = FEATURE_SETS[fs]
    return s["num"] + s["cat"]


# ------------------------------------------------------------------ splits
dev = np.where(meta["set"].isin(["a", "b"]))[0]
te = np.where(meta["set"] == "c")[0]
tr, va = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=SEED)
# every stay ID is unique, and no stay is shared by sets A, B, C or by the splits
set_ids = {s: set(rid[(meta["set"] == s).to_numpy()]) for s in "abc"}
assert len(set(rid)) == len(rid)
assert not (set_ids["a"] & set_ids["b"]) and not (set_ids["a"] & set_ids["c"])
assert not (set_ids["b"] & set_ids["c"])
assert not (set(rid[tr]) & set(rid[va]))
assert not (set(rid[tr]) & set(rid[te])) and not (set(rid[va]) & set(rid[te]))
split = pd.DataFrame({"split": ["train", "validation", "test (set C)"],
                      "stays": [len(tr), len(va), len(te)],
                      "prevalence": [y[tr].mean(), y[va].mean(), y[te].mean()]})
split.to_csv(RES_DIR / "icu_split_info.csv", index=False)
print(split.to_string(index=False))
yte = y[te]
boot = Boot(rid[te])

# ---------------------------------------------------- ablation + baselines
saps = meta["SAPS-I"].replace(-1, np.nan).to_numpy(float)
saps = np.where(np.isnan(saps), np.nanmedian(saps[tr]), saps)
rows, scores, val_scores, pipes = [], {}, {}, {}
for name, s in [("No-skill", np.full(len(te), y[tr].mean())), ("SAPS-I score", saps[te])]:
    rows.append({"model": name, "features": "-", "AUROC": boot.ci(auroc, yte, s),
                 "AUPRC": boot.ci(auprc, yte, s)})
scores["SAPS-I"], val_scores["SAPS-I"] = saps[te], saps[va]
for kind in ("LR", "HGB"):
    for fs in ("C", "M", "Full"):
        p = make_pipe(kind, fs).fit(X.iloc[tr][cols(fs)], y[tr])
        pipes[(kind, fs)] = p
        s = p.predict_proba(X.iloc[te][cols(fs)])[:, 1]
        scores[(kind, fs)] = s
        val_scores[(kind, fs)] = p.predict_proba(X.iloc[va][cols(fs)])[:, 1]
        rows.append({"model": kind, "features": fs, "AUROC": boot.ci(auroc, yte, s),
                     "AUPRC": boot.ci(auprc, yte, s), "Brier": boot.ci(brier, yte, s)})
        print(f"  {kind:3s} {fs:4s} AUPRC {rows[-1]['AUPRC'][0]:.3f}  AUROC {rows[-1]['AUROC'][0]:.3f}")
abl = pd.DataFrame(rows)
out = abl.copy()
for c in ("AUROC", "AUPRC", "Brier"):
    out[c] = out[c].map(fmt)
out.to_csv(RES_DIR / "icu_ablation_metrics.csv", index=False)

# -------------------------------------------- stability over 5 dev splits
stab = []
for k in range(5):
    a, b = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=100 + k)
    for kind in ("LR", "HGB"):
        s = make_pipe(kind, "Full").fit(X.iloc[a][cols("Full")], y[a]).predict_proba(
            X.iloc[te][cols("Full")])[:, 1]
        stab.append({"seed": 100 + k, "model": kind, "AUPRC": average_precision_score(yte, s),
                     "AUROC": roc_auc_score(yte, s)})
stab = pd.DataFrame(stab)
stab.to_csv(RES_DIR / "icu_split_stability.csv", index=False)
print(stab.groupby("model")[["AUPRC", "AUROC"]].agg(["mean", "std"]).round(4))

# ------------------------------------------------------- decision analysis
policies, thr = {"Flag nobody": np.zeros_like(yte), "Flag everyone": np.ones_like(yte)}, {}
for key, lab in [("SAPS-I", "SAPS-I score"), (("LR", "Full"), "Logistic (Full)"),
                 (("HGB", "Full"), "HGB (Full)")]:
    thr[lab] = best_threshold(y[va], val_scores[key], COST_FN)
    policies[lab] = (scores[key] >= thr[lab]).astype(int)
dec = []
for lab, pred in policies.items():
    tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
    fn = int(((pred == 0) & (yte == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn)
    dec.append({"policy": lab, "threshold": thr.get(lab, np.nan), "flag_rate": pred.mean(),
                "precision": prec, "recall": rec,
                "F1": 2 * prec * rec / (prec + rec) if prec and rec else np.nan,
                "cost_per_1000": fmt(boot.ci(cost_fn, yte, pred))})
dec = pd.DataFrame(dec)
dec.to_csv(RES_DIR / "icu_decision_at_cost_ratio.csv", index=False)
print(dec.round(3).to_string(index=False))

sens = []
for r in range(1, 11):
    row = {"cost_ratio": r, "Flag nobody": cost_fn(yte, np.zeros_like(yte), None, r),
           "Flag everyone": cost_fn(yte, np.ones_like(yte), None, r)}
    for key, lab in [("SAPS-I", "SAPS-I score"), (("LR", "Full"), "Logistic (Full)"),
                     (("HGB", "Full"), "HGB (Full)")]:
        t = best_threshold(y[va], val_scores[key], r)
        row[lab] = cost_fn(yte, (scores[key] >= t).astype(int), None, r)
    sens.append(row)
sens = pd.DataFrame(sens)
sens["best_trivial"] = sens[["Flag nobody", "Flag everyone"]].min(axis=1)
sens.to_csv(RES_DIR / "icu_cost_sensitivity.csv", index=False)

# ---------------------------------------------------------- subgroup audit
pred, s_hgb = policies["HGB (Full)"], scores[("HGB", "Full")]
mte = meta.iloc[te]
age = mte["Age"].where(mte["Age"] >= 0)
facets = {
    "ICU type": mte["ICUType"].map(UNITS).fillna("Unknown"),
    "Age": pd.cut(age, [0, 49.999, 69.999, 200], labels=["<50", "50-69", "70+"]).astype(str),
    "Sex": mte["Gender"].map({0: "Female", 1: "Male"}).fillna("Not recorded"),
    "Lactate": X.iloc[te]["Lactate_measured"].map({1: "Measured", 0: "Not measured"}),
}
sub = []
for facet, key in facets.items():
    key = key.reset_index(drop=True)
    for lev in key.value_counts().index:
        m = (key == lev).to_numpy()
        if m.sum() < 30 or lev == "nan":
            continue
        bb = Boot(rid[te][m], B=max(200, N_BOOT // 2))
        row = {"facet": facet, "group": lev, "n": int(m.sum()), "positives": int(yte[m].sum()),
               "prevalence": yte[m].mean()}
        for name, f, arr in [("recall", recall_fn, pred), ("FPR", fpr_fn, pred),
                             ("precision", precision_fn, pred), ("AUROC", auroc, s_hgb)]:
            try:
                row[name] = bb.ci(f, yte[m], arr[m])
            except ValueError:
                row[name] = (np.nan, np.nan, np.nan)
        sub.append(row)
sub = pd.DataFrame(sub)
o = sub.copy()
for c in ("recall", "FPR", "precision", "AUROC"):
    o[c] = o[c].map(fmt)
o.to_csv(RES_DIR / "icu_subgroup_audit.csv", index=False)
print(o.to_string(index=False))

# -------------------------------------- transport: leave one ICU type out
trans = []
unit_dev = meta["ICUType"].to_numpy()
for k, uname in UNITS.items():
    m_te = te[unit_dev[te] == k]
    if len(m_te) < 50 or y[m_te].sum() < 5:
        continue
    within = scores[("HGB", "Full")][unit_dev[te] == k]
    loo_tr = tr[unit_dev[tr] != k]
    s_loo = make_pipe("HGB", "Full").fit(X.iloc[loo_tr][cols("Full")], y[loo_tr]).predict_proba(
        X.iloc[m_te][cols("Full")])[:, 1]
    trans.append({"held_out_unit": uname, "n_test": len(m_te),
                  "AUROC_seen_unit": roc_auc_score(y[m_te], within),
                  "AUROC_unseen_unit": roc_auc_score(y[m_te], s_loo),
                  "AUPRC_seen_unit": average_precision_score(y[m_te], within),
                  "AUPRC_unseen_unit": average_precision_score(y[m_te], s_loo),
                  "Brier_seen_unit": brier_score_loss(y[m_te], within),
                  "Brier_unseen_unit": brier_score_loss(y[m_te], s_loo)})
trans = pd.DataFrame(trans)
trans.to_csv(RES_DIR / "icu_transport.csv", index=False)
print(trans.round(3).to_string(index=False))

# =================================================================== FIG 8
fig, axes = plt.subplots(1, 3, figsize=(IEEE_FULL, 2.5),
                         gridspec_kw={"width_ratios": [0.9, 1.0, 1.25]})
ax = axes[0]
ab = abl[abl["features"] != "-"]
labels = [f"{m} - {f}" for m, f in zip(ab["model"], ab["features"])]
base = abl[abl["features"] == "-"]
labels = list(base["model"]) + labels
tuples = list(base["AUPRC"]) + list(ab["AUPRC"])
colors = [C["grey"], C["pink"]] + [C["orange"] if m == "LR" else C["blue"] for m in ab["model"]]
yy = np.arange(len(labels))[::-1]
for yi, t, col in zip(yy, tuples, colors):
    ax.errorbar(t[0], yi, xerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="o", color=col, ms=3.5,
                capsize=1.5, lw=0.9)
    ax.text(t[2] + 0.01, yi, f"{t[0]:.3f}", va="center", fontsize=5.5)
ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=6)
ax.set_xlim(0, min(1, max(t[2] for t in tuples) + 0.12))
ax.set_xlabel("AUPRC (95% bootstrap CI)")
ax.grid(axis="y", visible=False)
ax.set_title(f"(a) Ablation, set C (n={len(te):,})", loc="left")

ax = axes[1]
for key, lab, col in [(("LR", "Full"), "Logistic (Full)", C["orange"]),
                      (("HGB", "Full"), "HGB (Full)", C["blue"])]:
    fp_, mp_ = calibration_curve(yte, scores[key], n_bins=10, strategy="quantile")
    ax.plot(mp_, fp_, marker="o", ms=3, color=col,
            label=f"{lab.split(' ')[0]} (Brier {brier_score_loss(yte, scores[key]):.3f})")
lim = float(min(1.0, max(0.5, np.quantile(scores[("HGB", "Full")], 0.995) + 0.05)))
ax.plot([0, lim], [0, lim], color="#555", ls="--", lw=0.8, label="perfect calibration")
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("Mean predicted probability (deciles)")
ax.set_ylabel("Observed in-hospital death")
ax.legend(frameon=False, loc="upper left", fontsize=5.5)
ax.set_title("(b) Calibration, set C", loc="left")

ax = axes[2]
lab_sub = [f"{f}: {g} (n={n})" for f, g, n in zip(sub["facet"], sub["group"], sub["n"])]
yy = np.arange(len(sub))[::-1]
fcol = dict(zip(facets, [C["blue"], C["orange"], C["green"], C["red"]]))
for yi, t, f in zip(yy, sub["recall"], sub["facet"]):
    if not np.isnan(t[0]):
        ax.errorbar(t[0], yi, xerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="o", color=fcol[f],
                    ms=3.2, capsize=1.5, lw=0.9)
ax.axvline(recall_fn(yte, pred, None), color="#555", ls="--", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels(lab_sub, fontsize=5.5)
ax.set_xlim(0, 1)
ax.set_xlabel(f"Recall at FN:FP = {COST_FN:.0f}:1 threshold (HGB)")
ax.grid(axis="y", visible=False)
ax.set_title("(c) Subgroup recall, set C", loc="left")
fig.tight_layout()
savefig(fig, "fig8_icu_results")

with open(RES_DIR / "icu_key_numbers.json", "w") as f:
    json.dump({"n_dev": int(len(dev)), "n_test": int(len(te)),
               "prevalence_test": float(yte.mean()), "thresholds": thr,
               "cost_ratio": COST_FN, "n_boot": N_BOOT, "seed": SEED}, f, indent=2, default=float)
print("Step 5 done.")
