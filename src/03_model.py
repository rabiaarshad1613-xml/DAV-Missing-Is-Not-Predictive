"""Step 3 - Leakage-free modelling, missingness ablation, decision analysis
and subgroup audit (Figs. 3-5).

Design
  * Patient-grouped split (GroupShuffleSplit on patient_nbr):
      train 64% | validation 16% (threshold selection only) | test 20%
  * All imputers / scalers / encoders live inside sklearn Pipelines and are
    therefore fitted on training rows only.
  * Baselines: prevalence (no-skill), clinical rule "any prior inpatient
    visit", logistic regression. Main model: HistGradientBoosting.
  * Feature-set ablation:
      C    = clinical features, missing values imputed with the training mode
             (missingness erased, no indicators, no lab results)
      M    = only the 9 recording / testing indicators
      Full = clinical + "Missing" as its own category + indicators + lab results
  * 95% CIs: patient-level cluster bootstrap on the test set.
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
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (C, COST_FN, COST_FP, IEEE_COL, IEEE_FULL, N_BOOT, RES_DIR,
                    SEED, HIDDEN_MISSING, age_band, build_features,
                    load_id_mapping, set_style, savefig)

set_style()
d = pd.read_pickle(RES_DIR / "clean.pkl")
X, G = build_features(d, load_id_mapping())
y = (d["readmitted"] == "<30").astype(int).to_numpy()
pid = d["patient_nbr"].to_numpy()
print(f"{len(d):,} encounters | prevalence {y.mean():.3%}")

FEATURE_SETS = {
    "C": G["numeric"] + G["categorical"],
    "M": G["indicators"],
    "Full": G["numeric"] + G["categorical"] + G["indicators"] + G["labs"],
}


def ohe():
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                         sparse_output=False)


def preprocessor(fs):
    if fs == "M":
        return ColumnTransformer([("ind", "passthrough", G["indicators"])])
    if fs == "C":
        cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", ohe())])
        return ColumnTransformer([("num", StandardScaler(), G["numeric"]),
                                  ("cat", cat, G["categorical"])])
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("ohe", ohe())])
    return ColumnTransformer([("num", StandardScaler(), G["numeric"]),
                              ("cat", cat, G["categorical"] + G["labs"]),
                              ("ind", "passthrough", G["indicators"])])


def model(kind, seed=SEED):
    if kind == "LR":
        return LogisticRegression(max_iter=3000, C=1.0)
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05,
                                          max_leaf_nodes=31, l2_regularization=1.0,
                                          early_stopping=False, random_state=seed)


def fit(kind, fs, idx, seed=SEED):
    pipe = Pipeline([("prep", preprocessor(fs)), ("clf", model(kind, seed))])
    pipe.fit(X.iloc[idx][FEATURE_SETS[fs]], y[idx])
    return pipe


def predict(pipe, fs, idx):
    return pipe.predict_proba(X.iloc[idx][FEATURE_SETS[fs]])[:, 1]


# ------------------------------------------------------- cluster bootstrap
class Boot:
    """Patient-level bootstrap via integer sample weights (fast, exact)."""

    def __init__(self, groups, B=N_BOOT, seed=SEED):
        self.codes, uniq = pd.factorize(groups)
        self.n, self.B, self.seed = len(uniq), B, seed

    def ci(self, fn, *arrays):
        point = fn(*arrays, None)
        rng = np.random.default_rng(self.seed)
        vals = []
        for _ in range(self.B):
            w = np.bincount(rng.integers(0, self.n, self.n), minlength=self.n)[self.codes]
            try:
                vals.append(fn(*arrays, w))
            except ValueError:
                vals.append(np.nan)
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        return point, lo, hi


def auroc(yt, s, w):
    return roc_auc_score(yt, s, sample_weight=w)


def auprc(yt, s, w):
    return average_precision_score(yt, s, sample_weight=w)


def brier(yt, s, w):
    return brier_score_loss(yt, s, sample_weight=w)


def _w(w, n):
    return np.ones(n) if w is None else w


def recall_fn(yt, pred, w):
    w = _w(w, len(yt))
    den = (w * yt).sum()
    if den == 0:
        raise ValueError
    return (w * yt * pred).sum() / den


def fpr_fn(yt, pred, w):
    w = _w(w, len(yt))
    return (w * (1 - yt) * pred).sum() / (w * (1 - yt)).sum()


def precision_fn(yt, pred, w):
    w = _w(w, len(yt))
    den = (w * pred).sum()
    if den == 0:
        raise ValueError
    return (w * yt * pred).sum() / den


def cost_fn(yt, pred, w, ratio=COST_FN):
    w = _w(w, len(yt))
    fp = (w * (1 - yt) * pred).sum()
    fn = (w * yt * (1 - pred)).sum()
    return 1000 * (COST_FP * fp + ratio * fn) / w.sum()


# ------------------------------------------------------------------ splits
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
trval, te = next(gss.split(X, y, pid))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + 1)
a, b = next(gss2.split(trval, y[trval], pid[trval]))
tr, va = trval[a], trval[b]
assert not (set(pid[tr]) & set(pid[te])) and not (set(pid[va]) & set(pid[te]))
assert not (set(pid[tr]) & set(pid[va]))
split_info = pd.DataFrame({
    "split": ["train", "validation", "test"],
    "encounters": [len(tr), len(va), len(te)],
    "patients": [len(set(pid[tr])), len(set(pid[va])), len(set(pid[te]))],
    "prevalence": [y[tr].mean(), y[va].mean(), y[te].mean()],
})
split_info.to_csv(RES_DIR / "split_info.csv", index=False)
print(split_info.to_string(index=False))
yte = y[te]
boot = Boot(pid[te])

# ------------------------------------------- baselines + ablation (test set)
print("\nFitting ablation models ...")
scores, rows = {}, []
rule_score = X["number_inpatient"].to_numpy()
scores["Rule"] = rule_score[te]
for name, s in [("No-skill (prevalence)", np.full(len(te), y[tr].mean())),
                ("Rule: prior inpatient visits", rule_score[te])]:
    rows.append({"model": name, "features": "-",
                 "AUROC": boot.ci(auroc, yte, s), "AUPRC": boot.ci(auprc, yte, s)})
pipes = {}
for kind in ("LR", "HGB"):
    for fs in ("C", "M", "Full"):
        p = fit(kind, fs, tr)
        pipes[(kind, fs)] = p
        s = predict(p, fs, te)
        scores[(kind, fs)] = s
        rows.append({"model": kind, "features": fs,
                     "AUROC": boot.ci(auroc, yte, s), "AUPRC": boot.ci(auprc, yte, s),
                     "Brier": boot.ci(brier, yte, s)})
        print(f"  {kind:3s} {fs:4s} AUPRC {rows[-1]['AUPRC'][0]:.3f}  AUROC {rows[-1]['AUROC'][0]:.3f}")


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]" if isinstance(t, tuple) else ""


abl = pd.DataFrame(rows)
abl_out = abl.copy()
for c in ("AUROC", "AUPRC", "Brier"):
    abl_out[c] = abl_out[c].map(fmt)
abl_out.to_csv(RES_DIR / "ablation_metrics.csv", index=False)

# logistic-regression coefficients (Full) for interpretation
lr = pipes[("LR", "Full")]
coef = pd.Series(lr.named_steps["clf"].coef_[0],
                 index=lr.named_steps["prep"].get_feature_names_out())
coef.sort_values().to_csv(RES_DIR / "lr_full_coefficients.csv", header=["coef"])

# --------------------------------------------- stability across 5 splits
print("\nSplit-stability check (5 grouped splits) ...")
stab = []
for k in range(5):
    g = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=100 + k)
    t1, t2 = next(g.split(X, y, pid))
    for kind in ("LR", "HGB"):
        s = predict(fit(kind, "Full", t1), "Full", t2)
        stab.append({"split_seed": 100 + k, "model": kind,
                     "AUPRC": average_precision_score(y[t2], s),
                     "AUROC": roc_auc_score(y[t2], s)})
stab = pd.DataFrame(stab)
stab.to_csv(RES_DIR / "split_stability.csv", index=False)
print(stab.groupby("model")[["AUPRC", "AUROC"]].agg(["mean", "std"]).round(4))

# -------------------------------------------- leakage: random vs grouped
print("\nLeakage experiment ...")
rtr, rte = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y,
                            random_state=SEED)
seen = np.isin(pid[rte], pid[rtr])
leak_rows = []
for kind in ("LR", "HGB"):
    s_r = predict(fit(kind, "Full", rtr), "Full", rte)
    s_g = predict(fit(kind, "Full", trval), "Full", te)
    br = Boot(pid[rte])
    for label, yy, ss, bb in [
        ("Grouped split (honest)", yte, s_g, boot),
        ("Random split: all test rows", y[rte], s_r, br),
        ("Random split: patient seen in train", y[rte][seen], s_r[seen], Boot(pid[rte][seen])),
        ("Random split: patient unseen", y[rte][~seen], s_r[~seen], Boot(pid[rte][~seen])),
    ]:
        leak_rows.append({"model": kind, "evaluation": label, "n": len(yy),
                          "prevalence": yy.mean(),
                          "AUROC": bb.ci(auroc, yy, ss), "AUPRC": bb.ci(auprc, yy, ss)})
leak = pd.DataFrame(leak_rows)
leak_out = leak.copy()
for c in ("AUROC", "AUPRC"):
    leak_out[c] = leak_out[c].map(fmt)
leak_out.to_csv(RES_DIR / "leakage_random_vs_grouped.csv", index=False)
print(leak_out.to_string(index=False))
print(f"  random split: {seen.mean():.1%} of test encounters belong to a patient seen in training")

# ---------------------------------------------- decision / threshold analysis
print("\nDecision analysis ...")
val_scores = {k: predict(pipes[k], k[1], va) for k in [("LR", "Full"), ("HGB", "Full")]}


def best_threshold(yv, sv, ratio):
    grid = np.unique(np.quantile(sv, np.linspace(0, 1, 401)))
    costs = [cost_fn(yv, (sv >= t).astype(int), None, ratio) for t in grid]
    return float(grid[int(np.argmin(costs))])


ratios = np.arange(1, 11)
sens = []
for r in ratios:
    row = {"cost_ratio": r,
           "Flag nobody": cost_fn(yte, np.zeros_like(yte), None, r),
           "Flag everyone": cost_fn(yte, np.ones_like(yte), None, r),
           "Rule (>=1 prior inpatient)": cost_fn(yte, (scores["Rule"] >= 1).astype(int), None, r)}
    for k, lab in [(("LR", "Full"), "Logistic (Full)"), (("HGB", "Full"), "HGB (Full)")]:
        t = best_threshold(y[va], val_scores[k], r)
        row[lab] = cost_fn(yte, (scores[k] >= t).astype(int), None, r)
    sens.append(row)
sens = pd.DataFrame(sens)
sens.to_csv(RES_DIR / "cost_sensitivity.csv", index=False)

dec_rows = []
policies = {"Flag nobody": np.zeros_like(yte), "Flag everyone": np.ones_like(yte),
            "Rule (>=1 prior inpatient)": (scores["Rule"] >= 1).astype(int)}
thr = {}
for k, lab in [(("LR", "Full"), "Logistic (Full)"), (("HGB", "Full"), "HGB (Full)")]:
    thr[lab] = best_threshold(y[va], val_scores[k], COST_FN)
    policies[lab] = (scores[k] >= thr[lab]).astype(int)
for lab, pred in policies.items():
    tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
    fn = int(((pred == 0) & (yte == 1)).sum()); tn = int(((pred == 0) & (yte == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn)
    dec_rows.append({"policy": lab, "threshold": thr.get(lab, np.nan),
                     "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "flag_rate": pred.mean(), "precision": prec, "recall": rec,
                     "F1": 2 * prec * rec / (prec + rec) if prec and rec else np.nan,
                     "cost_per_1000": fmt(boot.ci(cost_fn, yte, pred))})
dec = pd.DataFrame(dec_rows)
dec.to_csv(RES_DIR / "decision_at_cost_ratio.csv", index=False)
print(f"Cost ratio FN:FP = {COST_FN:.0f}:1")
print(dec.drop(columns=["TN"]).round(3).to_string(index=False))

# ------------------------------------------------------------ subgroup audit
print("\nSubgroup audit ...")
pred = policies["HGB (Full)"]
sub_rule = f"cost-optimal threshold at FN:FP = {COST_FN:.0f}:1"
if (val_scores[("HGB", "Full")] >= thr["HGB (Full)"]).mean() < 0.02:
    # Safeguard: if the cost-optimal policy flags almost nobody, a subgroup
    # audit of recall is meaningless; fall back to the 50%-recall operating point.
    sv, yv = val_scores[("HGB", "Full")], y[va]
    t50 = float(np.quantile(sv[yv == 1], 0.5))
    pred = (scores[("HGB", "Full")] >= t50).astype(int)
    sub_rule = f"50%-recall threshold on validation (t={t50:.3f}); cost-optimal policy flags <2%"
    print("  WARNING:", sub_rule)
with open(RES_DIR / "subgroup_operating_point.txt", "w") as f:
    f.write(sub_rule + "\n")
s_hgb = scores[("HGB", "Full")]
dte = d.iloc[te].reset_index(drop=True)
Xte = X.iloc[te].reset_index(drop=True)
src = dte["admission_source_id"]
src_grp = np.select([src.isin(HIDDEN_MISSING["admission_source_id"]), src == 7,
                     src.isin([1, 2, 3])],
                    ["Not recorded", "Emergency room", "Referral"], "Other")
facets = {
    "Race": dte["race"].fillna("Missing"),
    "Age": dte["age"].map(age_band),
    "Sex": dte["gender"],
    "HbA1c": Xte["a1c_tested"].map({1: "Tested", 0: "Not tested"}),
    "Adm. source": pd.Series(src_grp),
}
sub_rows = []
for facet, key in facets.items():
    for lev in key.value_counts().index:
        m = (key == lev).to_numpy()
        if m.sum() < 30:
            continue
        bb = Boot(pid[te][m], B=max(200, N_BOOT // 2))
        yy, pp, ss = yte[m], pred[m], s_hgb[m]
        row = {"facet": facet, "group": lev, "n": int(m.sum()),
               "positives": int(yy.sum()), "prevalence": yy.mean()}
        for name, fn_, arr in [("recall", recall_fn, pp), ("FPR", fpr_fn, pp),
                               ("precision", precision_fn, pp), ("AUROC", auroc, ss)]:
            try:
                row[name] = bb.ci(fn_, yy, arr)
            except ValueError:
                row[name] = (np.nan, np.nan, np.nan)
        sub_rows.append(row)
sub = pd.DataFrame(sub_rows)
sub_out = sub.copy()
for c in ("recall", "FPR", "precision", "AUROC"):
    sub_out[c] = sub_out[c].map(fmt)
sub_out.to_csv(RES_DIR / "subgroup_audit.csv", index=False)
print(sub_out.to_string(index=False))

# ============================================================== FIG 3 models
fig, axes = plt.subplots(1, 3, figsize=(IEEE_FULL, 2.45),
                         gridspec_kw={"width_ratios": [1, 1.15, 1.0]})
ax = axes[0]
for k, lab, col in [("Rule", "Rule", C["grey"]),
                    (("LR", "Full"), "Logistic", C["orange"]),
                    (("HGB", "Full"), "HGB", C["blue"])]:
    pr, rc, _ = precision_recall_curve(yte, scores[k])
    ap = average_precision_score(yte, scores[k])
    ax.plot(rc, pr, color=col, lw=1.3, label=f"{lab} (AP {ap:.3f})")
ax.axhline(yte.mean(), color="#555", ls="--", lw=0.8)
ax.text(0.98, yte.mean() - 0.02, f"prevalence {yte.mean():.3f}", ha="right", va="top",
        fontsize=5.5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.legend(frameon=False, loc="upper right", fontsize=6, handlelength=1.2)
ax.set_title(f"(a) PR curves, grouped test (n={len(te):,})", loc="left")


def dotrow(ax, labels, tuples, colors, xlabel):
    yy = np.arange(len(labels))[::-1]
    for yi, t, col in zip(yy, tuples, colors):
        ax.errorbar(t[0], yi, xerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="o",
                    color=col, ms=4, capsize=2, lw=1)
        ax.text(t[2] + 0.004, yi, f"{t[0]:.3f}", va="center", fontsize=5.5)
    ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


lk = leak[leak["model"] == "HGB"]
dotrow(axes[1], [e.replace("Random split: ", "Random: ") for e in lk["evaluation"]],
       list(lk["AUPRC"]), [C["green"], C["red"], C["red"], C["red"]],
       "AUPRC (95% patient-bootstrap CI)")
axes[1].set_xlim(0, None)
axes[1].set_title("(b) Leakage: random vs grouped (HGB)", loc="left")

ab = abl[abl["features"] != "-"]
labels = [f"{m} - {f}" for m, f in zip(ab["model"], ab["features"])]
cols = [C["orange"] if m == "LR" else C["blue"] for m in ab["model"]]
dotrow(axes[2], labels, list(ab["AUPRC"]), cols, "AUPRC (95% CI)")
axes[2].axvline(yte.mean(), color="#555", ls="--", lw=0.8)
axes[2].set_xlim(0, None)
axes[2].set_title("(c) Ablation: C / M / Full", loc="left")
fig.tight_layout()
savefig(fig, "fig3_models")

# ============================================================ FIG 4 decision
fig, axes = plt.subplots(1, 2, figsize=(IEEE_FULL, 2.4))
ax = axes[0]
# reference = the better of the two trivial policies at each cost ratio
ref = np.minimum(sens["Flag nobody"], sens["Flag everyone"])
sens["best_trivial"] = ref
sens.to_csv(RES_DIR / "cost_sensitivity.csv", index=False)
YMAX = 150
for lab, col, ls in [("Rule (>=1 prior inpatient)", C["pink"], "-."),
                     ("Logistic (Full)", C["orange"], "-"),
                     ("HGB (Full)", C["blue"], "-")]:
    rel = 100 * sens[lab] / ref
    ax.plot(sens["cost_ratio"], rel.clip(upper=YMAX), color=col, ls=ls,
            marker="o", ms=3, label=lab)
    off = rel > YMAX
    if off.any():
        r0 = sens["cost_ratio"][off].iloc[0]
        ax.annotate(f"{rel[off].iloc[0]:.0f}% (off scale)", (r0, YMAX), xytext=(r0 + 0.3, YMAX - 12),
                    fontsize=5.5, color=col)
ax.axhline(100, color="#555", lw=0.8, ls="--")
ax.text(10, 92, "best of flag-all / flag-none = 100", fontsize=5.5, color="#555", ha="right", va="top")
ax.axvline(COST_FN, color="#999", lw=0.6)
ax.set_xlabel("Cost ratio  FN : FP  (missed readmission : unneeded follow-up)")
ax.set_ylabel("Expected cost (% of best trivial policy)")
ax.set_ylim(0, YMAX)
ax.legend(frameon=False, fontsize=6, loc="lower left")
ax.set_title("(a) Expected cost vs. FN:FP cost ratio (test)", loc="left")

ax = axes[1]
for k, lab, col in [(("LR", "Full"), "Logistic (Full)", C["orange"]),
                    (("HGB", "Full"), "HGB (Full)", C["blue"])]:
    fp_, mp_ = calibration_curve(yte, scores[k], n_bins=10, strategy="quantile")
    bs = brier_score_loss(yte, scores[k])
    ax.plot(mp_, fp_, marker="o", ms=3, color=col, label=f"{lab} (Brier {bs:.4f})")
lim = max(0.35, float(np.max([scores[("HGB", "Full")].max(), 0.2])))
lim = min(lim, 0.6)
ax.plot([0, lim], [0, lim], color="#555", ls="--", lw=0.8, label="perfect calibration")
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("Mean predicted probability (decile bins)")
ax.set_ylabel("Observed 30-day readmission")
ax.legend(frameon=False, loc="upper left")
ax.set_title(f"(b) Calibration, grouped test (n={len(te):,})", loc="left")
fig.tight_layout()
savefig(fig, "fig4_decision")

# ============================================================ FIG 5 subgroups
fig, axes = plt.subplots(1, 2, figsize=(IEEE_FULL, 2.55), sharey=True)
labels = [f"{f}: {g} (n={n:,})" for f, g, n in zip(sub["facet"], sub["group"], sub["n"])]
yy = np.arange(len(sub))[::-1]
facet_col = {f: c for f, c in zip(facets, [C["blue"], C["orange"], C["green"],
                                            C["red"], C["pink"]])}
overall = {"recall": recall_fn(yte, pred, None), "FPR": fpr_fn(yte, pred, None)}
for ax, metric in zip(axes, ("recall", "FPR")):
    for yi, t, f in zip(yy, sub[metric], sub["facet"]):
        if np.isnan(t[0]):
            continue
        ax.errorbar(t[0], yi, xerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="o",
                    color=facet_col[f], ms=3.5, capsize=1.5, lw=0.9)
    ax.axvline(overall[metric], color="#555", ls="--", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"{'Recall (sensitivity)' if metric == 'recall' else 'False-positive rate'}"
                  f"  - overall {overall[metric]:.2f}")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yy); axes[0].set_yticklabels(labels, fontsize=6)
axes[0].set_title("(a) Recall by subgroup (HGB, " +
                  ("FN:FP = %d:1" % COST_FN if sub_rule.startswith("cost") else "50%-recall point") + ")",
                  loc="left")
axes[1].set_title("(b) False-positive rate, same threshold", loc="left")
fig.tight_layout()
savefig(fig, "fig5_subgroups")

# ------------------------------------------------------------ key numbers
key = {
    "n_encounters_clean": int(len(d)), "n_patients_clean": int(d["patient_nbr"].nunique()),
    "prevalence": float(y.mean()),
    "split": split_info.to_dict("records"),
    "random_split_share_test_seen_patients": float(seen.mean()),
    "threshold_HGB_full": thr["HGB (Full)"], "threshold_LR_full": thr["Logistic (Full)"],
    "cost_ratio_FN_FP": COST_FN, "n_boot": N_BOOT, "seed": SEED,
}
with open(RES_DIR / "key_numbers.json", "w") as f:
    json.dump(key, f, indent=2, default=float)
print("\nStep 3 done. All tables are in results/, all figures in figures/.")
