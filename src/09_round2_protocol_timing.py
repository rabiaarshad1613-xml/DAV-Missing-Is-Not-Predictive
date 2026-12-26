import importlib.util
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (COST_FN, COST_FP, N_BOOT, RES_DIR, SEED, build_features, find_file,
                    load_id_mapping)
from evaluation import best_threshold, cost_fn

T0 = time.time()
HERE = Path(__file__).resolve().parent
SUMMARY = []


def say(line=""):
    print(line, flush=True)
    SUMMARY.append(line)


def load_step(filename):
    """Import a numbered script for its functions only (its main block does not run)."""
    spec = importlib.util.spec_from_file_location("step_" + filename[:2], HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P6, P4 = load_step("06_protocol_comparison.py"), load_step("04_icu_prepare.py")


# ------------------------------------------------------------ paired bootstrap
class Paired:
    def __init__(self, y, groups):
        self.y = y
        self.codes, uniq = pd.factorize(groups)
        self.n = len(uniq)
        rng = np.random.default_rng(SEED)
        self.W = np.stack([np.bincount(rng.integers(0, self.n, self.n), minlength=self.n)
                           for _ in range(N_BOOT)]).astype(np.float32)

    def total(self, col):
        return self.W @ np.bincount(self.codes, weights=np.asarray(col, float), minlength=self.n)

    def cost(self, p):
        loss = COST_FP * (1 - self.y) * p + COST_FN * self.y * (1 - p)
        return 1000 * self.total(loss) / self.total(np.ones(len(self.y)))

    def recall(self, mask, p):
        den = self.total(mask * self.y)
        return self.total(mask * self.y * p) / np.where(den > 0, den, np.nan)

    def auprc(self, s):
        return np.array([average_precision_score(self.y, s, sample_weight=w[self.codes])
                         for w in self.W])


def text(point, v, digits=1):
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return f"{point:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def ohe(**kw):
    return OneHotEncoder(sparse_output=False, **kw)


# ==================================================================== DIABETES
d = pd.read_pickle(RES_DIR / "clean.pkl")
ID_MAP = load_id_mapping()
X, G = build_features(d, ID_MAP)
y = (d["readmitted"] == "<30").astype(int).to_numpy()
pid = d["patient_nbr"].to_numpy()
trval, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED).split(X, y, pid))
a, b = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED + 1)
            .split(trval, y[trval], pid[trval]))
tr, va = trval[a], trval[b]
assert not set(pid[trval]) & set(pid[te]) and not set(pid[tr]) & set(pid[va])


def dia_pipe(kind, race=True):
    cat = [c for c in G["categorical"] if race or c != "race"] + G["labs"]
    ind = [c for c in G["indicators"] if race or c != "race_recorded"]
    prep = ColumnTransformer([
        ("num", StandardScaler(), G["numeric"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("ohe", ohe(handle_unknown="infrequent_if_exist",
                                      min_frequency=50))]), cat),
        ("ind", "passthrough", ind)])
    clf = LogisticRegression(max_iter=3000) if kind == "LR" else P6.hgb()
    return Pipeline([("prep", prep), ("clf", clf)]), G["numeric"] + cat + ind


def dia_fit(kind, idx, race=True):
    pipe, cols = dia_pipe(kind, race)
    return pipe.fit(X.iloc[idx][cols], y[idx]), cols


def prob(model, idx):
    pipe, cols = model
    return pipe.predict_proba(X.iloc[idx][cols])[:, 1]


print("Diabetes models ...", flush=True)
yte = y[te]
B = Paired(yte, pid[te])
# P0 exactly as in Step 6: raw file, default parsing, random split. The held-out
# test patients are removed before anything is fitted.
raw = pd.read_csv(find_file("diabetic_data.csv"), na_values=["?"], low_memory=False)
raw_y = (raw["readmitted"] == "<30").astype(int).to_numpy()
is_dev = ~raw["patient_nbr"].isin(set(pid[te]))
feats = [c for c in raw.columns if c not in ("encounter_id", "patient_nbr", "readmitted")]
kept = [c for c in feats if raw.loc[is_dev, c].isna().mean() <= P6.MISSING_COL_MAX]
num = [c for c in kept if pd.api.types.is_numeric_dtype(raw[c])]
cat = [c for c in kept if c not in num]
raw[cat] = raw[cat].astype(object)
r_tr, r_va = train_test_split(np.where(is_dev)[0], test_size=0.20,
                              stratify=raw_y[np.where(is_dev)[0]], random_state=SEED)
p0 = P6.naive_pipe(num, cat).fit(raw.iloc[r_tr][kept], raw_y[r_tr])
s0 = p0.predict_proba(raw.set_index("encounter_id")
                      .loc[d.iloc[te]["encounter_id"].to_numpy(), kept])[:, 1]
t0 = best_threshold(raw_y[r_va], p0.predict_proba(raw.iloc[r_va][kept])[:, 1])
# P1 random split inside development, P2/P3 patient-grouped split
e_tr, _ = train_test_split(trval, test_size=0.20, stratify=y[trval], random_state=SEED)
s1 = prob(dia_fit("HGB", e_tr), te)
dia_hgb = dia_fit("HGB", tr)
s2, t2 = prob(dia_hgb, te), best_threshold(y[va], prob(dia_hgb, va))
DIA = {"P0": (s0, 0.5), "P0+threshold": (s0, t0), "P1": (s1, 0.5), "P2": (s2, 0.5),
       "P3": (s2, t2)}

# ========================================================================= ICU
print(f"ICU models ... ({time.time() - T0:.0f}s)", flush=True)
D = pd.read_pickle(RES_DIR / "icu_clean.pkl")
meta, dec, nai = D["meta"], D["decoded"].copy(), D["naive"].copy()
yi = meta["In-hospital_death"].astype(int).to_numpy()
idev = np.where(meta["set"].isin(["a", "b"]))[0]
ite = np.where(meta["set"] == "c")[0]
itr, iva = train_test_split(idev, test_size=0.2, stratify=yi[idev], random_state=SEED)
unit = meta["ICUType"].astype(object).astype(str).to_numpy()
nai["ICUType"], dec["ICUType"] = unit, unit
nk = [c for c in nai.columns if c != "ICUType"
      and nai.iloc[idev][c].isna().mean() <= P6.MISSING_COL_MAX]
q0 = P6.naive_pipe(nk, ["ICUType"]).fit(nai.iloc[itr][nk + ["ICUType"]], yi[itr])
i0 = q0.predict_proba(nai.iloc[ite][nk + ["ICUType"]])[:, 1]
u0 = best_threshold(yi[iva], q0.predict_proba(nai.iloc[iva][nk + ["ICUType"]])[:, 1])
VAL = [c for c in dec.columns if c != "ICUType"]


def icu_fit(kind):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True,
                                                keep_empty_features=True)),
                          ("sc", StandardScaler())]), VAL),
        ("cat", ohe(handle_unknown="ignore"), ["ICUType"])])
    clf = LogisticRegression(max_iter=5000) if kind == "LR" else P6.hgb()
    return Pipeline([("prep", prep), ("clf", clf)]).fit(dec.iloc[itr], yi[itr])


icu_hgb = icu_fit("HGB")
i1 = icu_hgb.predict_proba(dec.iloc[ite])[:, 1]
u1 = best_threshold(yi[iva], icu_hgb.predict_proba(dec.iloc[iva])[:, 1])
ICU = {"P0": (i0, 0.5), "P0+threshold": (i0, u0), "P1": (i1, 0.5), "P2": (i1, 0.5),
       "P3": (i1, u1)}
BI = Paired(yi[ite], meta.index.to_numpy()[ite])

# ================================================== G. step-by-step contrasts
say("=== G. Protocol steps: policies and paired cost changes (R1-M1, R2-m4) ===")
pol, con = [], []
for ds, steps, boot in (("Diabetes", DIA, B), ("ICU", ICU, BI)):
    yy = boot.y
    P = {k: (s >= t).astype(int) for k, (s, t) in steps.items()}
    CB = {k: boot.cost(p) for k, p in P.items()}
    for k, (s, t) in steps.items():
        pol.append({"dataset": ds, "policy": k, "threshold": t,
                    "AUPRC": average_precision_score(yy, s), "recall": P[k][yy == 1].mean(),
                    "flag_rate": P[k].mean(), "cost_per_1000": cost_fn(yy, P[k], None)})
    for new, old in (("P1", "P0"), ("P2", "P1"), ("P3", "P2"), ("P3", "P0"),
                     ("P0+threshold", "P0"), ("P3", "P0+threshold")):
        diff = cost_fn(yy, P[new], None) - cost_fn(yy, P[old], None)
        boot_d = CB[new] - CB[old]
        se = np.std(boot_d, ddof=1)
        con.append({"dataset": ds, "contrast": f"{new} - {old}",
                    "delta_cost_per_1000": text(diff, boot_d),
                    "p_raw": 2 * norm.sf(abs(diff) / se) if se > 0 else np.nan})
    dap = average_precision_score(yy, steps["P3"][0]) - average_precision_score(yy, steps["P0"][0])
    say(f"{ds}: AUPRC change P3 - P0 = "
        f"{text(dap, boot.auprc(steps['P3'][0]) - boot.auprc(steps['P0'][0]), 4)}")
pol, con = pd.DataFrame(pol), pd.DataFrame(con)
ok = con["p_raw"].notna()                       # P2 = P1 on ICU, so nothing to test there
con["p_holm"] = np.nan
con.loc[ok, "p_holm"] = holm(con.loc[ok, "p_raw"])
pol.to_csv(RES_DIR / "r2_protocol_policies.csv", index=False)
con.to_csv(RES_DIR / "r2_protocol_step_deltas.csv", index=False)
say(pol.round(3).to_string(index=False))
show = con.copy()
for c in ("p_raw", "p_holm"):
    show[c] = show[c].map(lambda v: "identical" if np.isnan(v) else f"{v:.2g}")
say(f"{int(ok.sum())} contrasts in one Holm family")
say(show.to_string(index=False))

# ========================================================== H. race ablation
say("\n=== H. Recall by race, with and without race as an input (R1-m2) ===")
nr = dia_fit("HGB", tr, race=False)
s_nr, t_nr = prob(nr, te), best_threshold(y[va], prob(nr, va))
p_w, p_n = (s2 >= t2).astype(int), (s_nr >= t_nr).astype(int)
race = d.iloc[te]["race"].astype(object)
race = race.where(race.notna(), "Missing").to_numpy()
rows = []
for g in pd.Series(race).value_counts().index:
    m = (race == g).astype(int)
    pos = (m == 1) & (yte == 1)
    r1, r2 = p_w[pos].mean(), p_n[pos].mean()
    rows.append({"race": g, "positives": int(pos.sum()), "recall_with_race": r1,
                 "recall_without_race": r2,
                 "change": text(r2 - r1, B.recall(m, p_n) - B.recall(m, p_w), 3)})
race_t = pd.DataFrame(rows)
race_t.to_csv(RES_DIR / "r2_race_ablation_recall.csv", index=False)
say(race_t.round(3).to_string(index=False))

# ================================================================= T. timing
say("\n=== T. Time per 1,000 cases, milliseconds, median (R1-M3) ===")


def clock(fn, repeats):
    fn()                                        # warm-up, not counted
    out = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        out.append(1000 * (time.perf_counter() - t))
    return float(np.median(out))


rng = np.random.default_rng(SEED)
top = d["medical_specialty"].value_counts().index[:15]
batch = d.iloc[rng.choice(te, 1000, replace=False)]
prep_d = clock(lambda: build_features(batch, ID_MAP, top), 20)
Xb = build_features(batch, ID_MAP, top)[0]
dia_lr = dia_fit("LR", tr)

print("  parsing ICU set C once ...", flush=True)
t = time.perf_counter()
_, ts = P4.parse_set("c")
parse_ms = 1000 * (time.perf_counter() - t) / (len(ite) / 1000)
ids = rng.choice(np.unique(ts["RecordID"]), 1000, replace=False)
ts = ts[ts["RecordID"].isin(ids)].copy()


def icu_features():
    lo = ts["param"].map(lambda p: P4.VALID.get(p, (-np.inf, np.inf))[0]).astype(float)
    hi = ts["param"].map(lambda p: P4.VALID.get(p, (-np.inf, np.inf))[1]).astype(float)
    good = ts[(ts["value"] != -1) & (ts["value"] >= lo) & (ts["value"] <= hi)]
    g = good.sort_values(["RecordID", "minute"]).groupby(["RecordID", "param"])["value"]
    return pd.concat([g.mean().unstack(), g.min().unstack(), g.max().unstack(),
                      g.last().unstack(), g.size().unstack()], axis=1)


prep_i = parse_ms + clock(icu_features, 3)
icu_lr = icu_fit("LR")
Ib = dec.iloc[rng.choice(ite, 1000, replace=False)]
costs = {("Diabetes", "HGB"): cost_fn(yte, p_w, None),
         ("Diabetes", "LR"): cost_fn(yte, (prob(dia_lr, te) >= best_threshold(
             y[va], prob(dia_lr, va))).astype(int), None),
         ("ICU", "HGB"): cost_fn(yi[ite], (i1 >= u1).astype(int), None),
         ("ICU", "LR"): cost_fn(yi[ite], (icu_lr.predict_proba(dec.iloc[ite])[:, 1] >=
                                          best_threshold(yi[iva], icu_lr.predict_proba(
                                              dec.iloc[iva])[:, 1])).astype(int), None)}
rows = []
for ds, name, prep, fn in (
        ("Diabetes", "LR", prep_d, lambda: dia_lr[0].predict_proba(Xb[dia_lr[1]])),
        ("Diabetes", "HGB", prep_d, lambda: dia_hgb[0].predict_proba(Xb[dia_hgb[1]])),
        ("ICU", "LR", prep_i, lambda: icu_lr.predict_proba(Ib)),
        ("ICU", "HGB", prep_i, lambda: icu_hgb.predict_proba(Ib))):
    ms = clock(fn, 50)
    rows.append({"dataset": ds, "model": name, "feature_prep_ms": prep, "predict_ms": ms,
                 "total_ms": prep + ms, "cost_per_1000": costs[(ds, name)]})
tim = pd.DataFrame(rows)
tim.to_csv(RES_DIR / "r2_latency.csv", index=False)
say(tim.round(1).to_string(index=False))
say("Prediction includes imputation, scaling and one-hot encoding. ICU preparation includes "
    "reading the text files; diabetes preparation starts from rows already in memory.")
say(f"Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, "
    f"{platform.system()} {platform.release()}, Python {platform.python_version()}")

(RES_DIR / "r2_protocol_summary.txt").write_text("\n".join(SUMMARY) + "\n", encoding="utf-8")
print(f"\nStep 9 done in {time.time() - T0:.0f}s with {N_BOOT} resamples. "
      "Everything to send is in results/r2_protocol_summary.txt")