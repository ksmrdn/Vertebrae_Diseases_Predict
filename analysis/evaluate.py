"""
Re-evaluate the vertebral column classifiers with a protocol that does not leak.

Writes analysis/results.json, and with --save also model/pipeline.joblib +
model/metadata.json (the model the app loads).

Data: column_3C_weka.csv, the UCI "Vertebral Column" 3-class file (310 patients).
All 310 rows are kept. The 2020 version dropped one patient (degree_spondylolisthesis
418.5) after looking at the data; that row is reported as a sensitivity check.

Features: pelvic_incidence is exactly pelvic_tilt + sacral_slope in every row
(max difference 1e-8), so it carries no information of its own. The main protocol uses the 5
independent measurements; the 6-feature version is reported for comparison. The app
computes PI from PT + SS, so a user cannot enter an impossible combination.

Protocol (fixed before any result was seen):
  - Every model is a Pipeline(StandardScaler, classifier): the scaler is fitted on the
    training folds only. (2020: the scaler was fitted on all rows before the split.)
  - Outer loop: repeated stratified 5-fold CV, 10 repeats = 50 test folds, seed 42.
  - Hyperparameters: GridSearchCV inside each outer training fold (5-fold, macro F1),
    so the reported scores never saw tuning on their own test fold (nested CV).
  - Metrics on each outer test fold: macro F1 (primary), balanced accuracy, accuracy,
    recall per class, log loss. Reported as mean and standard deviation over 50 folds.
  - Baselines: majority class, and stratified random guessing.

Error priority (decided by the author before any result was seen):
  telling a sick patient "Normal" is the expensive error: treatment is delayed. Telling a
  healthy patient "sick" costs a follow-up check. So the app does not take the most
  likely class; it says "Normal" only if P(Normal) >= t. The threshold t is tuned on the
  training folds only (out-of-fold probabilities from the inner CV): the smallest t that
  catches at least 95% of sick patients (Hernia or Spondylolisthesis predicted as either
  disease). Hernia predicted as Spondylolisthesis, or the reverse, still sends the patient
  to a follow-up, so it is reported but is not the expensive error.
  Extra metrics: sick recall (sensitivity), missed-disease rate, false-alarm rate (Normal
  patients flagged as sick).

Selection rule (fixed before any result was seen):
  at the 95% target, the lowest mean false-alarm rate; if another model is within one
  standard error of it, prefer the simpler one in the order
  LogReg < NaiveBayes < KNN < SVM < Tree < Forest.
  Plain argmax results (macro F1 etc.) are reported next to it for comparison.

Also reproduced: the 2020 protocol (scale on all 309 rows, one 80/20 split with
random_state=21, the saved SVC's parameters), then the same model on 100 other splits.

Run:  venv/bin/python analysis/evaluate.py [--save]
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, recall_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "column_3C_weka.csv"
FEATURES_6 = ["pelvic_incidence", "pelvic_tilt", "lumbar_lordosis_angle", "sacral_slope",
              "pelvic_radius", "degree_spondylolisthesis"]
FEATURES_5 = [f for f in FEATURES_6 if f != "pelvic_incidence"]
CLASSES = ["Hernia", "Normal", "Spondylolisthesis"]
SEED = 42
OUTER = dict(n_splits=5, n_repeats=10, random_state=SEED)
SICK_RECALL_TARGET = 0.95
SIMPLICITY = ["LogReg", "NaiveBayes", "KNN", "SVM", "Tree", "Forest"]


def models():
    """(name, estimator, param grid). Grids are small on purpose: 248 training rows."""
    cw = [None, "balanced"]
    return [
        ("LogReg", LogisticRegression(max_iter=5000),
         {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__class_weight": cw}),
        ("NaiveBayes", GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]}),
        ("KNN", KNeighborsClassifier(),
         {"clf__n_neighbors": [3, 5, 9, 15, 25], "clf__weights": ["uniform", "distance"]}),
        ("SVM", SVC(probability=True, random_state=SEED),
         [{"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10], "clf__class_weight": cw},
          {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10, 100],
           "clf__gamma": ["scale", 0.01, 0.1], "clf__class_weight": cw}]),
        ("Tree", DecisionTreeClassifier(random_state=SEED),
         {"clf__max_depth": [2, 3, 4, 6, None], "clf__min_samples_leaf": [1, 5, 10],
          "clf__class_weight": cw}),
        ("Forest", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
         {"clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 3, 5],
          "clf__class_weight": cw}),
    ]


def pipe(est):
    return Pipeline([("scale", StandardScaler()), ("clf", est)])


def sick_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    sick, normal = y_true != "Normal", y_true == "Normal"
    return {"sick_recall": float((y_pred[sick] != "Normal").mean()),
            "missed_disease_rate": float((y_pred[sick] == "Normal").mean()),
            "false_alarm_rate": float((y_pred[normal] != "Normal").mean()),
            "sick_class_swapped": float(((y_pred != y_true) & sick & (y_pred != "Normal")).sum() / sick.sum())}


def predict_with_threshold(proba, classes, t):
    """'Normal' only if P(Normal) >= t; otherwise the more likely of the two diseases."""
    classes = list(classes)
    i_n = classes.index("Normal")
    disease = [i for i in range(len(classes)) if i != i_n]
    best_disease = np.array(classes)[disease][proba[:, disease].argmax(axis=1)]
    return np.where(proba[:, i_n] >= t, "Normal", best_disease)


def tune_threshold(y, proba, classes, target=SICK_RECALL_TARGET):
    """Smallest t whose sick recall on these (out-of-fold) predictions is >= target."""
    i_n = list(classes).index("Normal")
    for t in np.unique(np.r_[proba[:, i_n], 1.0 + 1e-9]):
        if sick_metrics(y, predict_with_threshold(proba, classes, t))["sick_recall"] >= target:
            return float(t)
    return 1.0 + 1e-9


def fold_metrics(y_true, y_pred, proba, classes):
    rec = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    m = {"macro_f1": f1_score(y_true, y_pred, average="macro"),
         "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
         "accuracy": accuracy_score(y_true, y_pred),
         **{f"recall_{c}": r for c, r in zip(CLASSES, rec)},
         **sick_metrics(y_true, y_pred)}
    if proba is not None:
        m["log_loss"] = log_loss(y_true, proba, labels=list(classes))
    return m


def summarize(rows):
    df = pd.DataFrame(rows)
    out = {}
    for c in df.columns:
        v = df[c].to_numpy(dtype=float)
        out[c] = {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)), 4),
                  "se": round(float(v.std(ddof=1) / np.sqrt(len(v))), 4)}
    return out


def fit_tuned(X, y, est, grid, n_jobs=-1):
    """Grid search (macro F1), then the 95%-sick-recall threshold from out-of-fold
    probabilities of the chosen configuration. Uses only the rows it is given."""
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    if grid is None:
        model, params = clone(est).fit(X, y), {}
    else:
        gs = GridSearchCV(pipe(clone(est)), grid, scoring="f1_macro", cv=inner, n_jobs=n_jobs)
        gs.fit(X, y)
        model = gs.best_estimator_
        params = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    oof = cross_val_predict(clone(model), X, y, cv=inner, method="predict_proba", n_jobs=n_jobs)
    t = tune_threshold(y, oof, sorted(y.unique()))
    return model, params, t


def nested_cv(X, y, est, grid, n_jobs=-1):
    outer = RepeatedStratifiedKFold(**OUTER)
    rows, rows_t, thresholds, chosen = [], [], [], []
    cm, cm_t = np.zeros((3, 3), dtype=int), np.zeros((3, 3), dtype=int)
    for tr, te in outer.split(X, y):
        model, params, t = fit_tuned(X.iloc[tr], y.iloc[tr], est, grid, n_jobs)
        chosen.append(params)
        thresholds.append(t)
        proba = model.predict_proba(X.iloc[te])
        pred = model.predict(X.iloc[te])
        pred_t = predict_with_threshold(proba, model.classes_, t)
        rows.append(fold_metrics(y.iloc[te], pred, proba, model.classes_))
        rows_t.append(fold_metrics(y.iloc[te], pred_t, None, model.classes_))
        cm += confusion_matrix(y.iloc[te], pred, labels=CLASSES)
        cm_t += confusion_matrix(y.iloc[te], pred_t, labels=CLASSES)
    th = np.array(thresholds)
    return {"argmax": summarize(rows), "threshold": summarize(rows_t),
            "threshold_values": {"median": round(float(np.median(th)), 4),
                                 "min": round(float(th.min()), 4), "max": round(float(th.max()), 4)},
            "cm_argmax": cm.tolist(), "cm_threshold": cm_t.tolist()}, chosen


def most_common(params):
    if not params:
        return None
    s = pd.Series([json.dumps(p, sort_keys=True, default=str) for p in params]).value_counts()
    return {"most_common": json.loads(s.index[0]), "share": round(s.iloc[0] / len(params), 3)}


def old_protocol(raw):
    """The 2020 notebook: drop the DS outlier, scale on all rows, split once (seed 21)."""
    df = raw[raw.degree_spondylolisthesis < 400].reset_index(drop=True)
    X = pd.DataFrame(StandardScaler().fit_transform(df[FEATURES_6]), columns=FEATURES_6)
    y = df["class"]
    svc = SVC(C=1.578, kernel="linear", degree=6, probability=True, random_state=SEED)

    def one(seed):
        xtr, xts, ytr, yts = train_test_split(X, y, test_size=0.20, random_state=seed)
        p = clone(svc).fit(xtr, ytr).predict(xts)
        cm = confusion_matrix(yts, p, labels=CLASSES)
        n = cm.sum()
        # 2020 "accuracy per class" = (TP + TN) / n, which counts the other classes' hits
        tn_style = {c: (cm[i, i] + (n - cm[i, :].sum() - cm[:, i].sum() + cm[i, i])) / n
                    for i, c in enumerate(CLASSES)}
        return {"accuracy": accuracy_score(yts, p), "macro_f1": f1_score(yts, p, average="macro"),
                **sick_metrics(yts, p),
                "recall_Hernia": recall_score(yts, p, labels=["Hernia"], average=None)[0],
                "n_test_Hernia": int((yts == "Hernia").sum()),
                "per_class_accuracy_2020_style": {k: round(v, 4) for k, v in tn_style.items()}}

    seed21 = one(21)
    others = [one(s) for s in range(1000, 1100)]
    acc = np.array([o["accuracy"] for o in others])
    her = np.array([o["recall_Hernia"] for o in others])
    return {
        "rows": len(df), "split_seed_21": {k: (round(v, 4) if isinstance(v, float) else v)
                                           for k, v in seed21.items()},
        "100_other_splits": {
            "accuracy_mean": round(float(acc.mean()), 4), "accuracy_min": round(float(acc.min()), 4),
            "accuracy_p5": round(float(np.percentile(acc, 5)), 4),
            "accuracy_p95": round(float(np.percentile(acc, 95)), 4),
            "accuracy_max": round(float(acc.max()), 4),
            "share_at_or_above_seed_21": round(float((acc >= seed21["accuracy"] - 1e-9).mean()), 3),
            "recall_Hernia_mean": round(float(her.mean()), 4),
            "recall_Hernia_min": round(float(her.min()), 4),
            "recall_Hernia_max": round(float(her.max()), 4)},
    }


def pick(results):
    fa = lambda n: results[n]["threshold"]["false_alarm_rate"]
    best = min(results, key=lambda n: fa(n)["mean"])
    b = fa(best)
    close = [n for n in results if fa(n)["mean"] <= b["mean"] + b["se"]]
    chosen = min(close, key=SIMPLICITY.index)
    return best, close, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="fit the chosen model on all rows and save it")
    args = ap.parse_args()
    t0 = time.time()
    raw = pd.read_csv(DATA)
    y = raw["class"]
    X5, X6 = raw[FEATURES_5], raw[FEATURES_6]
    assert (raw.pelvic_incidence - raw.pelvic_tilt - raw.sacral_slope).abs().max() < 1e-6

    out = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(),
                    "sklearn": sklearn.__version__, "rows": len(raw),
                    "class_counts": y.value_counts().to_dict(), "outer_cv": OUTER,
                    "features": FEATURES_5}}

    print("baselines ...")
    out["baselines"] = {}
    for name, strat in [("majority", "most_frequent"), ("stratified_random", "stratified")]:
        m, _ = nested_cv(X5, y, DummyClassifier(strategy=strat, random_state=SEED), None)
        out["baselines"][name] = m["argmax"]

    results = {}
    for name, est, grid in models():
        print(f"{name} ...", flush=True)
        m, chosen = nested_cv(X5, y, est, grid)
        m["params_chosen_in_inner_cv"] = most_common(chosen)
        results[name] = m
        a, t = m["argmax"], m["threshold"]
        print(f"  argmax: macro F1 {a['macro_f1']['mean']:.3f}  missed {a['missed_disease_rate']['mean']:.3f}  "
              f"false alarm {a['false_alarm_rate']['mean']:.3f} | threshold: missed "
              f"{t['missed_disease_rate']['mean']:.3f}  false alarm {t['false_alarm_rate']['mean']:.3f}  "
              f"macro F1 {t['macro_f1']['mean']:.3f}", flush=True)
    out["models_5_features"] = results
    best, close, chosen = pick(results)
    out["selection"] = {"rule": f"at sick recall target {SICK_RECALL_TARGET}: min mean false-alarm rate; "
                                "within 1 SE prefer simpler " + " < ".join(SIMPLICITY),
                        "best_by_mean": best, "within_1_se": close, "chosen": chosen}
    print("selection:", out["selection"])

    est, grid = next((e, g) for n, e, g in models() if n == chosen)
    print("checks for the chosen model ...")
    m6, _ = nested_cv(X6, y, est, grid)
    keep = raw.degree_spondylolisthesis < 400
    mdrop, _ = nested_cv(X5[keep].reset_index(drop=True), y[keep].reset_index(drop=True), est, grid)
    out["checks_chosen_model"] = {"six_features_incl_PI": {k: m6[k] for k in ("argmax", "threshold")},
                                  "outlier_dropped_309_rows": {k: mdrop[k] for k in ("argmax", "threshold")}}

    print("2020 protocol ...")
    out["protocol_2020"] = old_protocol(raw)

    if args.save:
        model, params, t = fit_tuned(X5, y, est, grid)
        import joblib
        (ROOT / "model").mkdir(exist_ok=True)
        joblib.dump(model, ROOT / "model" / "pipeline.joblib")
        r = results[chosen]
        meta = {"model": chosen, "params": params, "normal_threshold": round(t, 6),
                "decision_rule": "Normal only if P(Normal) >= normal_threshold, else the more likely disease",
                "sick_recall_target": SICK_RECALL_TARGET,
                "features": FEATURES_5, "classes": list(model.classes_),
                "trained_on_rows": len(raw), "sklearn": sklearn.__version__,
                "python": platform.python_version(), "date": time.strftime("%Y-%m-%d"),
                "cv_estimate_threshold": {k: r["threshold"][k] for k in
                                          ("sick_recall", "missed_disease_rate", "false_alarm_rate",
                                           "macro_f1", "accuracy")},
                "input_range_seen_in_training": {f: [np.floor(raw[f].min() * 100) / 100, np.ceil(raw[f].max() * 100) / 100]
                                                 for f in FEATURES_6}}
        (ROOT / "model" / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
        out["saved_model"] = {"params": meta["params"]}
        print("saved model/pipeline.joblib:", meta["params"])

    out["meta"]["runtime_s"] = round(time.time() - t0, 1)
    (ROOT / "analysis" / "results.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote analysis/results.json in {out['meta']['runtime_s']} s")


if __name__ == "__main__":
    sys.exit(main())
