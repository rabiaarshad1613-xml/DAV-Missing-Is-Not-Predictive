"""Step 8 - Round-2 reviewer experiments on the PhysioNet 2012 ICU data.

Same split, model settings and seed as Step 5. Nothing from Steps 1-6 is
overwritten: all outputs start with r2_icu_.

  E  Explicit stay-ID disjointness checks                       (R1-M3)
  A  Paired bootstrap of the ablation differences, Brier        (R2-M2, R2-m2)
  B  Platt / isotonic recalibration, slope and intercept        (R1-M2, R2-m2)
  C  Holm-adjusted subgroup contrasts, subgroup calibration     (R1-M1)
  D  Lactate gap with thresholds tuned per group                (R1-M1)
  F  Does the 5:1 threshold drift across ICU types?             (R1-m1)

Run Step 4 first (it writes results/icu_clean.pkl), then:
    python src/08_round2_icu.py
"""
import time

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import COST_FN, COST_FP, N_BOOT, RES_DIR, SEED
from evaluation import best_threshold, cost_fn

T0 = time.time()
BAYES = COST_FP / (COST_FP + COST_FN)          # 1/6 at 5:1
SUMMARY = []


def say(line=""):
    print(line, flush=True)
    SUMMARY.append(line)


# ---------------------------------------------------------------- data, split
D = pd.read_pickle(RES_DIR / "icu_clean.pkl")
meta, X = D["meta"], D["decoded"].copy()
VARS, UNITS = D["ts_vars"], D["icu_names"]
y = meta["In-hospital_death"].astype(int).to_numpy()
rid = meta.index.to_numpy()
unit = meta["ICUType"].map(UNITS).fillna("Unknown").to_numpy()
X["ICUType"] = unit
DESC = [c for c in X.columns if c.startswith("desc_")]
VALUE = [c for c in X.columns if c.split("_")[-1] in ("mean", "min", "max", "last")
         and c not in DESC]
COUNT = [c for c in X.columns if c.endswith("_count")]
IND = [f"{v}_measured" for v in VARS]
X = pd.concat([X, pd.DataFrame({f"{v}_measured": (X[f"{v}_count"] > 0).astype(int)
                                for v in VARS}, index=X.index)], axis=1)

dev = np.where(meta["set"].isin(["a", "b"]))[0]
te = np.where(meta["set"] == "c")[0]
tr, va = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=SEED)
ytr, yva, yte = y[tr], y[va], y[te]

say("=== E. Stay-ID disjointness (R1-M3) ===")
ids = {s: set(rid[(meta["set"] == s).to_numpy()]) for s in "abc"}
assert len(set(rid)) == len(rid), "duplicate stay IDs"
assert not ids["a"] & ids["b"] and not ids["a"] & ids["c"] and not ids["b"] & ids["c"]
assert not set(rid[tr]) & set(rid[va])
assert not (set(rid[tr]) | set(rid[va])) & set(rid[te])
say("PASSED: sets A, B, C and train / validation / test share no stay ID")

# C = clinical values, C+Ind = C plus ONLY the measured / not-measured flags,
# Full = C plus counts and imputation indicators (the paper's model)
SETS = {"C": (DESC + VALUE, False), "C+Ind": (DESC + VALUE + IND, False),
        "Full": (DESC + VALUE + COUNT, True)}


def fit(kind, fs, idx):
    num, flag = SETS[fs]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=flag,
                                                keep_empty_features=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["ICUType"])])
    clf = (LogisticRegression(max_iter=5000) if kind == "LR" else
           HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=False,
                                          random_state=SEED))
    return Pipeline([("prep", prep), ("clf", clf)]).fit(X.iloc[idx][num + ["ICUType"]], y[idx])


def predict(pipe, fs, idx):
    return pipe.predict_proba(X.iloc[idx][SETS[fs][0] + ["ICUType"]])[:, 1]


# ------------------------------------------- bootstrap (one stay = one unit)
def weights(n):
    rng = np.random.default_rng(SEED)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n)
                     for _ in range(N_BOOT)]).astype(np.float32)


W = weights(len(te))


def ci(v):
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def text(point, v, digits=3):
    lo, hi = ci(v)
    return f"{point:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def cost_boot(yy, pred, w):
    loss = COST_FP * (1 - yy) * pred + COST_FN * yy * (1 - pred)
    return 1000 * (w @ loss) / w.sum(axis=1)


def rate_boot(mask, pred, w):
    """Bootstrap of the flag rate among the rows in mask."""
    den = w @ mask.astype(float)
    return (w @ (mask * pred).astype(float)) / np.where(den > 0, den, np.nan)


def recall(yy, pp):
    return pp[yy == 1].mean() if (yy == 1).any() else np.nan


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


def apply_platt(w, s):
    return 1 / (1 + np.exp(-(w[0] + w[1] * logit(s))))


def ece(yy, s, bins=10):
    q = pd.qcut(pd.Series(s).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"y": yy, "s": s, "q": q}).groupby("q")
    return float((g.size() / len(s) * (g["y"].mean() - g["s"].mean()).abs()).sum())


# ================================================= A. paired ablation deltas
say("\n=== A. ICU ablation, paired bootstrap (R2-M2, R2-m2) ===")
S_te, S_va, THR, PRED, AP_B = {}, {}, {}, {}, {}
rows = []
for kind in ("LR", "HGB"):
    for fs in SETS:
        k = (kind, fs)
        pipe = fit(kind, fs, tr)
        S_te[k], S_va[k] = predict(pipe, fs, te), predict(pipe, fs, va)
        THR[k] = best_threshold(yva, S_va[k], COST_FN)
        PRED[k] = (S_te[k] >= THR[k]).astype(int)
        AP_B[k] = np.array([average_precision_score(yte, S_te[k], sample_weight=w) for w in W])
        rows.append({"model": kind, "features": fs, "threshold": THR[k],
                     "AUROC": roc_auc_score(yte, S_te[k]),
                     "AUPRC": average_precision_score(yte, S_te[k]),
                     "Brier": np.mean((S_te[k] - yte) ** 2),
                     "cost_per_1000": cost_fn(yte, PRED[k], None), "recall": recall(yte, PRED[k])})
        print(f"  fitted {kind} {fs} ({time.time() - T0:.0f}s)", flush=True)
models = pd.DataFrame(rows)
models.to_csv(RES_DIR / "r2_icu_ablation_models.csv", index=False)
say(models.round(4).to_string(index=False))
rows = []
for kind in ("LR", "HGB"):
    for new in ("Full", "C+Ind"):
        kn, ko = (kind, new), (kind, "C")
        dap = average_precision_score(yte, S_te[kn]) - average_precision_score(yte, S_te[ko])
        dc = cost_fn(yte, PRED[kn], None) - cost_fn(yte, PRED[ko], None)
        rows.append({"model": kind, "contrast": f"{new} - C",
                     "delta_AUPRC": text(dap, AP_B[kn] - AP_B[ko], 4),
                     "delta_cost_per_1000": text(dc, cost_boot(yte, PRED[kn], W)
                                                 - cost_boot(yte, PRED[ko], W), 1)})
deltas = pd.DataFrame(rows)
deltas.to_csv(RES_DIR / "r2_icu_ablation_paired_deltas.csv", index=False)
say(deltas.to_string(index=False))

# ========================================================== B. recalibration
say("\n=== B. Recalibration fitted on validation only (R1-M2, R2-m2) ===")
s_te, s_va = S_te[("HGB", "Full")], S_va[("HGB", "Full")]
shared, pred = THR[("HGB", "Full")], PRED[("HGB", "Full")]
pw = platt(s_va, yva)
iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(s_va, yva)
VERSIONS = {"Raw": (s_va, s_te),
            "Platt": (apply_platt(pw, s_va), apply_platt(pw, s_te)),
            "Isotonic": (iso.predict(s_va), iso.predict(s_te))}
say(f"Platt map fitted on validation: intercept {pw[0]:.3f}, slope {pw[1]:.3f}; "
    f"validation deaths {int(yva.sum())}")
say(f"Raw score equivalent to Platt = 0.167: "
    f"{1 / (1 + np.exp(-((logit(BAYES) - pw[0]) / pw[1]))):.3f}")
base_cost = cost_boot(yte, pred, W)
rows, cal_rows = [], []
for name, (v, t) in VERSIONS.items():
    ic, sl = platt(t, yte)
    cal_rows.append({"scores": name, "Brier": np.mean((t - yte) ** 2), "ECE": ece(yte, t),
                     "mean_predicted": t.mean(), "observed": yte.mean(),
                     "cal_intercept": ic, "cal_slope": sl,
                     "AUPRC": average_precision_score(yte, t)})
    for rule, thr in (("Bayes 0.167", BAYES), ("tuned on validation", best_threshold(yva, v))):
        p = (t >= thr).astype(int)
        c = cost_fn(yte, p, None)
        rows.append({"scores": name, "rule": rule, "threshold": thr, "recall": recall(yte, p),
                     "flag_rate": p.mean(), "cost_per_1000": c,
                     "delta_cost_vs_paper": text(c - cost_fn(yte, pred, None),
                                                 cost_boot(yte, p, W) - base_cost, 1)})
cal_t, rec = pd.DataFrame(cal_rows), pd.DataFrame(rows)
cal_t.to_csv(RES_DIR / "r2_icu_recalibration_quality.csv", index=False)
rec.to_csv(RES_DIR / "r2_icu_recalibration_cost.csv", index=False)
say("Calibration on held-out set C")
say(cal_t.round(4).to_string(index=False))
say("Cost on held-out set C (paper = Raw, tuned)")
say(rec.round(3).to_string(index=False))
q = pd.qcut(pd.Series(s_te).rank(method="first"), 10, labels=False)
rel = pd.DataFrame({"decile": q + 1, "predicted": s_te, "observed": yte}).groupby("decile").mean()
rel.to_csv(RES_DIR / "r2_icu_reliability.csv")
say("Reliability by decile, raw HGB scores")
say(rel.round(3).T.to_string())

# ================================================ C. Holm-adjusted subgroups
say("\n=== C. ICU subgroup contrasts, Holm-adjusted (R1-M1) ===")
mte = meta.iloc[te]
lact = X["Lactate_measured"].to_numpy()
FACETS = {
    "ICU type": unit[te],
    "Age": np.select([mte["Age"] < 0, mte["Age"] < 50, mte["Age"] < 70],
                     ["Not recorded", "<50", "50-69"], "70+"),
    "Sex": mte["Gender"].map({0: "Female", 1: "Male"}).fillna("Not recorded").to_numpy(),
    "Lactate": np.where(lact[te] == 1, "Measured", "Not measured"),
}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


rows, cal_rows = [], []
for facet, key in FACETS.items():
    levels = [v for v in pd.Series(key).value_counts().index if (key == v).sum() >= 30]
    for lev in levels:
        m = key == lev
        yy, ss, pp = yte[m], s_te[m], pred[m]
        ic, sl = platt(ss, yy)
        cal_rows.append({"facet": facet, "group": lev, "n": int(m.sum()),
                         "positives": int(yy.sum()), "observed": yy.mean(),
                         "predicted": ss.mean(), "Brier": np.mean((ss - yy) ** 2),
                         "ECE": ece(yy, ss), "cal_intercept": ic, "cal_slope": sl,
                         "recall_observed": recall(yy, pp),
                         "recall_if_calibrated": (ss * pp).sum() / ss.sum()})
    if len(levels) == 2:            # the two one-vs-rest tests are identical
        levels = ["Not measured"] if facet == "Lactate" else levels[:1]
    for lev in levels:
        m = key == lev
        for metric, on in (("recall", 1), ("FPR", 0)):
            g1, g0 = m & (yte == on), ~m & (yte == on)
            diff = pred[g1].mean() - pred[g0].mean()
            boot = rate_boot(g1, pred, W) - rate_boot(g0, pred, W)
            lo, hi = ci(boot)
            # the bootstrap SE collapses in tiny groups, so use a plus-four floor
            floor = 0.0
            for g in (g1, g0):
                r = (pred[g].sum() + 2) / (g.sum() + 4)
                floor += r * (1 - r) / (g.sum() + 4)
            se = max(np.nanstd(boot, ddof=1), np.sqrt(floor))
            rows.append({"facet": facet, "group_vs_rest": lev, "metric": metric,
                         "n": int(m.sum()), "positives": int(yte[m].sum()), "difference": diff,
                         "lo": lo, "hi": hi, "p_raw": 2 * norm.sf(abs(diff) / se)})
con = pd.DataFrame(rows)
con["p_holm"] = holm(con["p_raw"])
con["significant_after_holm"] = con["p_holm"] < 0.05
con.to_csv(RES_DIR / "r2_icu_subgroup_holm.csv", index=False)
say(f"{len(con)} contrasts in one Holm family (group minus rest of its facet)")
show = con.copy()
for c in ("p_raw", "p_holm"):
    show[c] = show[c].map(lambda v: f"{v:.2g}")
say(show.round(3).to_string(index=False))
cal = pd.DataFrame(cal_rows)
cal.to_csv(RES_DIR / "r2_icu_subgroup_calibration.csv", index=False)
say("Calibration by subgroup")
say(cal.round(3).to_string(index=False))

# ================================================ D. lactate group thresholds
say("\n=== D. Lactate gap: base rate or miscalibration? (R1-M1) ===")
g_te, g_va = lact[te] == 0, lact[va] == 0          # True = never measured
tuned, group_platt, note = np.zeros(len(te), int), np.zeros(len(te), int), []
for name, mt, mv in (("not measured", g_te, g_va), ("measured", ~g_te, ~g_va)):
    t = best_threshold(yva[mv], s_va[mv])
    w = platt(s_va[mv], yva[mv])
    tuned[mt] = (s_te[mt] >= t).astype(int)
    group_platt[mt] = (apply_platt(w, s_te[mt]) >= BAYES).astype(int)
    note.append(f"{name}: tuned threshold {t:.3f}, Platt intercept {w[0]:.3f}, slope {w[1]:.3f}, "
                f"validation deaths {int(yva[mv].sum())}")
rows = []
for name, p in ((f"Shared threshold {shared:.3f}", pred),
                ("Threshold tuned per group (validation)", tuned),
                ("Platt per group (validation) + Bayes 0.167", group_platt)):
    g1, g0 = g_te & (yte == 1), ~g_te & (yte == 1)
    c = cost_fn(yte, p, None)
    rows.append({"policy": name, "recall_not_measured": p[g1].mean(),
                 "recall_measured": p[g0].mean(),
                 "gap": text(p[g1].mean() - p[g0].mean(),
                             rate_boot(g1, p, W) - rate_boot(g0, p, W)),
                 "cost_per_1000": round(c, 1),
                 "delta_cost_vs_shared": text(c - cost_fn(yte, pred, None),
                                              cost_boot(yte, p, W) - base_cost, 1)})
pol = pd.DataFrame(rows)
pol.to_csv(RES_DIR / "r2_icu_lactate_thresholds.csv", index=False)
say("\n".join(note))
say(pol.round(3).to_string(index=False))
h = cal[cal["facet"] == "Lactate"].set_index("group")
for col, lab in (("recall_observed", "observed"),
                 ("recall_if_calibrated", "implied by the model's own probabilities")):
    say(f"Recall gap {lab}: {h.loc['Not measured', col] - h.loc['Measured', col]:+.3f}")

# ============================================== F. threshold drift by ICU type
say("\n=== F. Leave one ICU type out: does the 5:1 threshold move? (R1-m1) ===")
rows = []
for name in UNITS.values():
    m_te = te[unit[te] == name]
    if len(m_te) < 50 or y[m_te].sum() < 5:
        continue
    # model and transported threshold never see this unit
    t1, v1 = tr[unit[tr] != name], va[unit[va] != name]
    # all development stays of the unit are unseen, so they can give a local threshold
    local = dev[unit[dev] == name]
    pipe = fit("HGB", "Full", t1)
    t_far = best_threshold(y[v1], predict(pipe, "Full", v1))
    t_loc = best_threshold(y[local], predict(pipe, "Full", local))
    s, yy, w = predict(pipe, "Full", m_te), y[m_te], weights(len(m_te))
    p_far, p_loc = (s >= t_far).astype(int), (s >= t_loc).astype(int)
    p_main = pred[unit[te] == name]
    c_far, c_loc = cost_fn(yy, p_far, None), cost_fn(yy, p_loc, None)
    rows.append({"held_out_unit": name, "n_test": len(m_te), "deaths": int(yy.sum()),
                 "local_dev_deaths": int(y[local].sum()),
                 "thr_transported": t_far, "thr_local": t_loc,
                 "recall_transported": recall(yy, p_far), "recall_local": recall(yy, p_loc),
                 "cost_unit_seen": cost_fn(yy, p_main, None), "cost_transported": c_far,
                 "cost_local": c_loc,
                 "cost_local_minus_transported": text(
                     c_loc - c_far, cost_boot(yy, p_loc, w) - cost_boot(yy, p_far, w), 1)})
    print(f"  {name} done ({time.time() - T0:.0f}s)", flush=True)
drift = pd.DataFrame(rows)
drift.to_csv(RES_DIR / "r2_icu_threshold_transport.csv", index=False)
say(f"Threshold with all units seen: {shared:.3f}")
say(drift.set_index("held_out_unit").round(3).T.to_string())

(RES_DIR / "r2_icu_summary.txt").write_text("\n".join(SUMMARY) + "\n", encoding="utf-8")
print(f"\nStep 8 done in {time.time() - T0:.0f}s with {N_BOOT} resamples. "
      "Everything to send is in results/r2_icu_summary.txt")