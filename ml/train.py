"""Replicate the ALY6040 Group 1 Craigslist price-segment study.

usage: python ml/train.py <vehicles.csv> <out_dir>
Writes metrics.json, comparison tables, confusion matrices, ROC curves and
the XGBoost pipeline (model.joblib). ml/export_model.py turns it into the
model.json served by the PHP backend.
"""
import json, sys, time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve, average_precision_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CLASSES, RAW_INPUTS, engineer, price_category  # noqa: E402

SEED = 42
SVM_TRAIN_N = 15000  # RBF-SVM is O(n^2); trained on a stratified subsample
REPORTED = {  # ALY6040 report, Sections 8-12 (blank = not reported)
    "XGBoost": {"accuracy": 0.742, "f1_weighted": 0.733, "auc_macro": 0.913, "avg_precision": 0.765, "overfit_gap": 0.139},
    "RandomForest": {"auc_macro": 0.868, "avg_precision": 0.662, "overfit_gap": 0.059},
    "DecisionTree": {"auc_macro": 0.831, "avg_precision": 0.617, "overfit_gap": 0.073},
    "LogisticRegression": {"auc_macro": 0.841, "avg_precision": 0.587, "overfit_gap": 0.015},
    "SVM": {"auc_macro": 0.759, "avg_precision": 0.434, "overfit_gap": 0.009},
}
REPORTED_XGB_CLASS = {"Budget": (0.780, 0.780, 0.780), "Mid-Range": (0.688, 0.616, 0.650),
                      "Premium": (0.738, 0.873, 0.800), "Luxury": (0.810, 0.274, 0.351)}


def load_clean(path):
    cols = ["id", "price"] + RAW_INPUTS
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    n0 = len(df)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["odometer"] = pd.to_numeric(df["odometer"], errors="coerce")
    df = df.drop_duplicates("id")
    df = df[df["price"].between(500, 200_000)]          # drop $0 / placeholder / absurd prices
    df = df[df["year"].between(1950, 2022)]
    df.loc[df["odometer"] > 500_000, "odometer"] = np.nan
    # report Sec.3: median odometer within manufacturer-year groups
    grp = df.groupby(["manufacturer", "year"])["odometer"].transform("median")
    df["odometer"] = df["odometer"].fillna(grp).fillna(df["odometer"].median())
    steps = {"raw_rows": n0, "clean_rows": len(df)}
    return df.reset_index(drop=True), steps


def make_pipe(model):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("select", SelectKBest(f_classif, k=25)),
                     ("scale", RobustScaler()),
                     ("model", model)])


def models():
    return {
        "XGBoost": XGBClassifier(max_depth=4, min_child_weight=7, reg_alpha=0.1, reg_lambda=1.0,
                                 gamma=0.5, subsample=0.7, colsample_bytree=0.6, learning_rate=0.05,
                                 n_estimators=500, tree_method="hist", eval_metric="mlogloss",
                                 random_state=SEED, n_jobs=-1),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_leaf=5,
                                               random_state=SEED, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=SEED),
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
        "SVM": SVC(kernel="rbf", probability=True, random_state=SEED),
    }


def score(y, pred, proba):
    yb = label_binarize(y, classes=range(4))
    return {"accuracy": accuracy_score(y, pred),
            "precision_weighted": precision_score(y, pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y, pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
            "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "auc_macro": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
            "avg_precision": average_precision_score(yb, proba, average="macro")}


def main(csv, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df, steps = load_clean(csv)
    X = engineer(df[RAW_INPUTS])
    y_lbl = price_category(df["price"])
    y = y_lbl.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    steps["n_engineered_features"] = X.shape[1]
    steps["class_share"] = y_lbl.value_counts(normalize=True).reindex(CLASSES).round(4).to_dict()
    print(steps, flush=True)

    # 60 / 20 / 20 stratified split (report Sec. 8.1)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    steps.update(train=len(X_tr), val=len(X_va), test=len(X_te))

    results, cms, rocs, fitted = {}, {}, {}, {}
    for name, mdl in models().items():
        t = time.time()
        Xf, yf = X_tr, y_tr
        if name == "SVM":
            Xf, _, yf, _ = train_test_split(X_tr, y_tr, train_size=SVM_TRAIN_N, stratify=y_tr, random_state=SEED)
        pipe = make_pipe(mdl).fit(Xf, yf)
        r = {"test": score(y_te, pipe.predict(X_te), p := pipe.predict_proba(X_te)),
             "val_accuracy": accuracy_score(y_va, pipe.predict(X_va)),
             "train_accuracy": accuracy_score(yf, pipe.predict(Xf)),
             "train_rows_used": len(Xf), "fit_seconds": round(time.time() - t, 1)}
        r["overfit_gap"] = r["train_accuracy"] - r["test"]["accuracy"]
        results[name], fitted[name] = r, pipe
        cms[name] = confusion_matrix(y_te, pipe.predict(X_te), labels=range(4))
        yb = label_binarize(y_te, classes=range(4))
        fpr_grid = np.linspace(0, 1, 101)
        rocs[name] = np.mean([np.interp(fpr_grid, *roc_curve(yb[:, k], p[:, k])[:2]) for k in range(4)], axis=0)
        print(name, {k: round(v, 3) for k, v in r["test"].items()}, "gap", round(r["overfit_gap"], 3), flush=True)

    xgb = fitted["XGBoost"]
    rep = classification_report(y_te, xgb.predict(X_te), target_names=CLASSES, output_dict=True)
    cv = cross_val_score(make_pipe(models()["XGBoost"]), X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                         scoring="accuracy", n_jobs=1)
    sel = xgb.named_steps["select"].get_support()
    feat_names = X.columns[sel].tolist()
    imp = sorted(zip(feat_names, xgb.named_steps["model"].feature_importances_.tolist()), key=lambda t: -t[1])

    metrics = {"data": steps, "models": results, "xgb_per_class": {c: rep[c] for c in CLASSES},
               "xgb_cv_accuracy": {"mean": cv.mean(), "std": cv.std(), "folds": cv.tolist()},
               "selected_features": feat_names, "xgb_importance": imp,
               "confusion_matrices": {k: v.tolist() for k, v in cms.items()},
               "reported": REPORTED, "reported_xgb_per_class": REPORTED_XGB_CLASS,
               "runtime_min": round((time.time() - t0) / 60, 1)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    joblib.dump({"pipeline": xgb, "classes": CLASSES, "raw_inputs": RAW_INPUTS,
                 "test_metrics": results["XGBoost"]["test"]}, out / "model.joblib", compress=3)

    # comparison table
    rows = []
    for name, r in results.items():
        rp = REPORTED.get(name, {})
        rows.append({"Model": name, **{k: round(v, 3) for k, v in r["test"].items()},
                     "OverfitGap": round(r["overfit_gap"], 3), "Rep_Acc": rp.get("accuracy"),
                     "Rep_F1w": rp.get("f1_weighted"), "Rep_AUC": rp.get("auc_macro"),
                     "Rep_AP": rp.get("avg_precision"), "Rep_Gap": rp.get("overfit_gap")})
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)

    # figures
    fig, axes = plt.subplots(1, 5, figsize=(24, 5))
    for ax, (name, cm) in zip(axes, cms.items()):
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > .5 else "black")
        ax.set_xticks(range(4), CLASSES, rotation=30); ax.set_yticks(range(4), CLASSES)
        ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    grid = np.linspace(0, 1, 101)
    for name, tpr in rocs.items():
        ax.plot(grid, tpr, label=f"{name} (AUC {results[name]['test']['auc_macro']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Macro-averaged one-vs-rest ROC (test set)"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    names, vals = zip(*imp[:15][::-1]); ax.barh(names, vals); ax.set_title("XGBoost feature importance (top 15)")
    fig.tight_layout(); fig.savefig(out / "xgb_importance.png", dpi=130); plt.close(fig)
    print("done in", metrics["runtime_min"], "min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
