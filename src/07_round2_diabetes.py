"""Step 7 - Round-2 reviewer experiments on the diabetes data.

Uses exactly the same cohort, split, model settings and seed as Step 3.
Nothing from Steps 1-6 is changed or overwritten: all outputs start with r2_.

  A  Paired patient bootstrap of the ablation differences     (R2-M2)
     and the model without race                               (R1-m2)
  B  Five further grouped splits: cost saving and HbA1c gap   (R2-M1)
  C  Holm-adjusted subgroup contrasts                         (R1-M1)
  D  Subgroup calibration and subgroup thresholds             (R1-M1)

Run Step 1 first (it writes results/clean.pkl), then:
    python src/07_round2_diabetes.py
"""
import time

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (COST_FN, COST_FP, HIDDEN_MISSING, N_BOOT, RES_DIR, SEED,
                    age_band, build_features, load_id_mapping)
from evaluation import best_threshold, cost_fn

T0 = time.time()
BAYES = COST_FP / (COST_FP + COST_FN)          # 1/6 at 5:1
SUMMARY = []


def say(line=""):
    print(line, flush=True)
    SUMMARY.append(line)


# ---------------------------------------------------------------- data, split
d = pd.read_pickle(RES_DIR / "clean.pkl")
X, G = build_features(d, load_id_mapping())
y = (d["readmitted"] == "<30").astype(int).to_numpy()
pid = d["patient_nbr"].to_numpy()

trval, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED).split(X, y, pid))
a, b = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED + 1)
            .split(trval, y[trval], pid[trval]))
tr, va = trval[a], trval[b]
assert not set(pid[tr]) & set(pid[te])
assert not set(pid[va]) & set(pid[te])
assert not set(pid[tr]) & set(pid[va])
yte, yva = y[te], y[va]

# --------------------------------------------------------------- feature sets
# C       clinical features, missing categories filled with the training mode
# C+Ind   C plus ONLY the nine recording indicators
# Full    "Missing" as its own category + indicators + lab results (the paper)
# NoRace  Full without race and without the race_recorded indicator
NUM, CAT, IND, LABS = G["numeric"], G["categorical"], G["indicators"], G["labs"]
SETS = {
    "C": (NUM, CAT, [], "most_frequent"),
    "C+Ind": (NUM, CAT, IND, "most_frequent"),
    "Full": (NUM, CAT + LABS, IND, "constant"),
    "NoRace": (NUM, [c for c in CAT if c != "race"] + LABS,
               [c for c in IND if c != "race_recorded"], "constant"),
}


def fit(kind, fs, idx):
    num, cat, ind, strategy = SETS[fs]
    imputer = (SimpleImputer(strategy="most_frequent") if strategy == "most_frequent"
               else SimpleImputer(strategy="constant", fill_value="Missing"))
    parts = [("num", StandardScaler(), num),
             ("cat", Pipeline([("imp", imputer),
                               ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=50, sparse_output=False))]),
              cat)]
    if ind:
        parts.append(("ind", "passthrough", ind))
    clf = (LogisticRegression(max_iter=3000) if kind == "LR" else
           HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=False,
                                          random_state=SEED))
    pipe = Pipeline([("prep", ColumnTransformer(parts)), ("clf", clf)])
    return pipe.fit(X.iloc[idx][num + cat + ind], y[idx])


def predict(pipe, fs, idx):
    num, cat, ind, _ = SETS[fs]
    return pipe.predict_proba(X.iloc[idx][num + cat + ind])[:, 1]


# ------------------------------------------------- shared patient bootstrap
codes, uniq = pd.factorize(pid[te])
n_pat = len(uniq)
rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)
              for _ in range(N_BOOT)]).astype(np.float32)      # resamples x patients


def patient_sums(*columns):
    """Sum row-level columns within patient -> (patients x columns)."""
    return np.column_stack([np.bincount(codes, weights=np.asarray(c, float), minlength=n_pat)
                            for c in columns])


def ci(v):
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def text(point, v, digits=3):
    lo, hi = ci(v)
    return f"{point:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def cost_boot(pred):
    s = patient_sums((1 - yte) * pred, yte * (1 - pred), np.ones(len(yte)))
    r = W @ s
    return 1000 * (COST_FP * r[:, 0] + COST_FN * r[:, 1]) / r[:, 2]


def recall_boot(mask, pred):
    r = W @ patient_sums(mask * yte * pred, mask * yte)
    return r[:, 0] / np.where(r[:, 1] > 0, r[:, 1], np.nan)


def fpr_boot(mask, pred):
    r = W @ patient_sums(mask * (1 - yte) * pred, mask * (1 - yte))
    return r[:, 0] / np.where(r[:, 1] > 0, r[:, 1], np.nan)


def recall(yy, pp):
    return pp[yy == 1].mean() if (yy == 1).any() else np.nan


def fpr(yy, pp):
    return pp[yy == 0].mean() if (yy == 0).any() else np.nan


# ================================================= A. paired ablation deltas
say("=== A. Ablation, paired patient bootstrap (R2-M2, R1-m2) ===")
S_te, S_va, THR, PRED, AP_B, COST_B = {}, {}, {}, {}, {}, {}
rows = []
for kind in ("LR", "HGB"):
    for fs in SETS:
        k = (kind, fs)
        pipe = fit(kind, fs, tr)
        S_te[k], S_va[k] = predict(pipe, fs, te), predict(pipe, fs, va)
        THR[k] = best_threshold(yva, S_va[k], COST_FN)
        PRED[k] = (S_te[k] >= THR[k]).astype(int)
        AP_B[k] = np.array([average_precision_score(yte, S_te[k], sample_weight=w[codes])
                            for w in W])
        COST_B[k] = cost_boot(PRED[k])
        rows.append({"model": kind, "features": fs, "threshold": THR[k],
                     "AUPRC": average_precision_score(yte, S_te[k]),
                     "cost_per_1000": cost_fn(yte, PRED[k], None),
                     "recall": recall(yte, PRED[k]), "flag_rate": PRED[k].mean()})
        print(f"  fitted {kind} {fs} ({time.time() - T0:.0f}s)", flush=True)
models = pd.DataFrame(rows)
models.to_csv(RES_DIR / "r2_ablation_models.csv", index=False)
say(models.round(4).to_string(index=False))

rows = []
for kind in ("LR", "HGB"):
    for new, old in (("Full", "C"), ("C+Ind", "C"), ("NoRace", "Full")):
        kn, ko = (kind, new), (kind, old)
        dap = average_precision_score(yte, S_te[kn]) - average_precision_score(yte, S_te[ko])
        dc = cost_fn(yte, PRED[kn], None) - cost_fn(yte, PRED[ko], None)
        rows.append({"model": kind, "contrast": f"{new} - {old}",
                     "delta_AUPRC": text(dap, AP_B[kn] - AP_B[ko], 4),
                     "delta_cost_per_1000": text(dc, COST_B[kn] - COST_B[ko], 1)})
deltas = pd.DataFrame(rows)
deltas.to_csv(RES_DIR / "r2_ablation_paired_deltas.csv", index=False)
say(deltas.to_string(index=False))

# ============================================================ B. five splits
say("\n=== B. Five further grouped splits at 5:1 (R2-M1) ===")
tested = X["a1c_tested"].to_numpy()
rows = []
for k in range(5):
    dv, t2 = next(GroupShuffleSplit(1, test_size=0.20, random_state=100 + k).split(X, y, pid))
    i, j = next(GroupShuffleSplit(1, test_size=0.20, random_state=200 + k)
                .split(dv, y[dv], pid[dv]))
    t1, v1 = dv[i], dv[j]
    assert not set(pid[t1]) & set(pid[t2]) and not set(pid[v1]) & set(pid[t2])
    assert not set(pid[t1]) & set(pid[v1])
    nobody = cost_fn(y[t2], np.zeros(len(t2), int), None)
    for kind in ("LR", "HGB"):
        pipe = fit(kind, "Full", t1)
        thr = best_threshold(y[v1], predict(pipe, "Full", v1), COST_FN)
        s = predict(pipe, "Full", t2)
        p = (s >= thr).astype(int)
        c = cost_fn(y[t2], p, None)
        m = tested[t2] == 1
        rt, ru = recall(y[t2][m], p[m]), recall(y[t2][~m], p[~m])
        rows.append({"split_seed": 100 + k, "model": kind, "threshold": thr,
                     "AUPRC": average_precision_score(y[t2], s), "cost_per_1000": c,
                     "saving_per_1000": nobody - c, "saving_pct": 100 * (nobody - c) / nobody,
                     "recall_tested": rt, "recall_untested": ru, "recall_gap": rt - ru})
    print(f"  split {k + 1}/5 done ({time.time() - T0:.0f}s)", flush=True)
stab = pd.DataFrame(rows)
stab.to_csv(RES_DIR / "r2_split_stability_decisions.csv", index=False)
say(stab.round(3).to_string(index=False))
say(stab.groupby("model")[["AUPRC", "saving_per_1000", "saving_pct", "recall_gap"]]
    .agg(["mean", "std", "min", "max"]).round(3).T.to_string())

# ================================================ C. Holm-adjusted subgroups
say("\n=== C. Subgroup contrasts, Holm-adjusted (R1-M1) ===")
dte = d.iloc[te].reset_index(drop=True)
src = dte["admission_source_id"]
FACETS = {
    "Race": dte["race"].astype(object).where(dte["race"].notna(), "Missing"),
    "Age": dte["age"].map(age_band),
    "Sex": dte["gender"],
    "HbA1c": pd.Series(np.where(tested[te] == 1, "Tested", "Not tested")),
    "Adm. source": pd.Series(np.select(
        [src.isin(HIDDEN_MISSING["admission_source_id"]), src == 7, src.isin([1, 2, 3])],
        ["Not recorded", "Emergency room", "Referral"], "Other")),
}
score, pred = S_te[("HGB", "Full")], PRED[("HGB", "Full")]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


rows = []
for facet, key in FACETS.items():
    levels = list(key.value_counts().index)
    # with two levels, "A vs rest" and "B vs rest" are the same test: keep one
    use = [("Tested" if facet == "HbA1c" else levels[0])] if len(levels) == 2 else levels
    for lev in use:
        m = (key == lev).to_numpy().astype(int)
        if m.sum() < 30:
            continue
        for metric, f, fb in (("recall", recall, recall_boot), ("FPR", fpr, fpr_boot)):
            diff = f(yte[m == 1], pred[m == 1]) - f(yte[m == 0], pred[m == 0])
            boot = fb(m, pred) - fb(1 - m, pred)
            lo, hi = ci(boot)
            # the bootstrap SE collapses in tiny groups, so use a plus-four floor
            on = 1 if metric == "recall" else 0
            floor = 0.0
            for side in (1, 0):
                z = pred[(m == side) & (yte == on)]
                q = (z.sum() + 2) / (len(z) + 4)
                floor += q * (1 - q) / (len(z) + 4)
            se = max(np.nanstd(boot, ddof=1), np.sqrt(floor))
            rows.append({"facet": facet, "group_vs_rest": lev, "metric": metric,
                         "n": int(m.sum()), "positives": int(yte[m == 1].sum()),
                         "difference": diff, "lo": lo, "hi": hi, "p_raw": 2 * norm.sf(abs(diff) / se)})
con = pd.DataFrame(rows)
con["p_holm"] = holm(con["p_raw"])             # one family: recall and FPR together
con["significant_after_holm"] = con["p_holm"] < 0.05
con.to_csv(RES_DIR / "r2_subgroup_holm.csv", index=False)
say(f"{len(con)} contrasts in one Holm family (group minus rest of its facet)")
show = con.copy()
for c in ("p_raw", "p_holm"):
    show[c] = show[c].map(lambda v: f"{v:.2g}")
say(show.round(3).to_string(index=False))


# ================================ D. calibration and thresholds by subgroup
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt(s, yy):
    """Unpenalised logistic fit of outcome on logit(score) -> (intercept, slope)."""
    Z = np.column_stack([np.ones(len(s)), logit(s)])
    w = np.array([0.0, 1.0])
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ w))
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + 1e-9 * np.eye(2),
                               Z.T @ (yy - p))
        w = w + step
        if np.abs(step).max() < 1e-9:
            break
    return w


def ece(yy, s, bins=10):
    q = pd.qcut(pd.Series(s).rank(method="first"), min(bins, len(s)), labels=False)
    g = pd.DataFrame({"y": yy, "s": s, "q": q}).groupby("q")
    return float((g.size() / len(s) * (g["y"].mean() - g["s"].mean()).abs()).sum())


say("\n=== D1. Calibration by subgroup (R1-M1) ===")
rows = []
for facet, key in FACETS.items():
    for lev in key.value_counts().index:
        m = (key == lev).to_numpy()
        if m.sum() < 30:
            continue
        yy, ss, pp = yte[m], score[m], pred[m]
        ic, sl = platt(ss, yy)
        rows.append({"facet": facet, "group": lev, "n": int(m.sum()), "positives": int(yy.sum()),
                     "observed": yy.mean(), "predicted": ss.mean(),
                     "Brier": np.mean((ss - yy) ** 2), "ECE": ece(yy, ss),
                     "cal_intercept": ic, "cal_slope": sl, "recall_observed": recall(yy, pp),
                     # recall the model itself implies if its probabilities are right
                     "recall_if_calibrated": (ss * pp).sum() / ss.sum()})
cal = pd.DataFrame(rows)
cal.to_csv(RES_DIR / "r2_subgroup_calibration.csv", index=False)
say(cal.round(3).to_string(index=False))

say("\n=== D2. HbA1c gap: base rate or miscalibration? (R1-M1) ===")
g_te, g_va = tested[te] == 1, tested[va] == 1
s_va = S_va[("HGB", "Full")]
shared = THR[("HGB", "Full")]
tuned, platt_pred, note = np.zeros(len(te), int), np.zeros(len(te), int), []
for name, mt, mv in (("tested", g_te, g_va), ("not tested", ~g_te, ~g_va)):
    t = best_threshold(yva[mv], s_va[mv], COST_FN)
    ic, sl = platt(s_va[mv], yva[mv])
    tuned[mt] = (score[mt] >= t).astype(int)
    platt_pred[mt] = (1 / (1 + np.exp(-(ic + sl * logit(score[mt])))) >= BAYES).astype(int)
    note.append(f"{name}: tuned threshold {t:.3f}, Platt intercept {ic:.3f}, slope {sl:.3f}")
base_cost = cost_boot(pred)
rows = []
for name, p in ((f"Shared threshold {shared:.3f}", pred),
                ("Threshold tuned per group (validation)", tuned),
                ("Platt per group (validation) + Bayes 0.167", platt_pred)):
    rt, ru = recall(yte[g_te], p[g_te]), recall(yte[~g_te], p[~g_te])
    gap = recall_boot(g_te.astype(int), p) - recall_boot((~g_te).astype(int), p)
    c = cost_fn(yte, p, None)
    rows.append({"policy": name, "recall_tested": rt, "recall_untested": ru,
                 "gap": text(rt - ru, gap), "cost_per_1000": round(c, 1),
                 "delta_cost_vs_shared": text(c - cost_fn(yte, pred, None),
                                              cost_boot(p) - base_cost, 1)})
pol = pd.DataFrame(rows)
pol.to_csv(RES_DIR / "r2_hba1c_thresholds.csv", index=False)
say("\n".join(note))
say(pol.round(3).to_string(index=False))
h = cal[cal["facet"] == "HbA1c"].set_index("group")
obs = h.loc["Tested", "recall_observed"] - h.loc["Not tested", "recall_observed"]
imp = h.loc["Tested", "recall_if_calibrated"] - h.loc["Not tested", "recall_if_calibrated"]
say(f"Recall gap observed {obs:+.3f}; gap implied by the model's own probabilities {imp:+.3f}")

(RES_DIR / "r2_diabetes_summary.txt").write_text("\n".join(SUMMARY) + "\n", encoding="utf-8")
print(f"\nStep 7 done in {time.time() - T0:.0f}s with {N_BOOT} resamples. "
      "Everything to send is in results/r2_diabetes_summary.txt")