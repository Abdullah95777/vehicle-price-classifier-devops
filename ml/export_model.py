"""Export the trained scikit-learn/XGBoost pipeline (model.joblib) to plain JSON
so the PHP backend can evaluate it without Python.

    python ml/export_model.py backend/model/model.joblib backend/model/model.json

It also writes backend/tests/fixtures/parity_cases.json: varied vehicles with
the engineered features and class probabilities computed here in Python. The
PHP test suite replays them, so CI fails if the PHP port ever drifts.

The JSON holds every fitted parameter the PHP code needs:
  * impute  - SimpleImputer(median) fill value for each of the 50 engineered features
  * select  - indices of the 25 features kept by SelectKBest
  * scale   - RobustScaler center and scale for the 25 selected features
  * xgb     - per-class base margins and the boosted trees (one tree per class per round)
Run it again after every retrain (ml/train.py) and commit the new model.json.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import RAW_INPUTS, engineer  # noqa: E402


def _tree(node):
    """XGBoost JSON dump node -> compact {f, t, y, n, m} / {v} form."""
    if "leaf" in node:
        return {"v": node["leaf"]}
    kids = {c["nodeid"]: _tree(c) for c in node["children"]}
    return {"f": int(node["split"][1:]), "t": node["split_condition"],
            "y": kids[node["yes"]], "n": kids[node["no"]], "m": node["missing"] == node["yes"]}


def export(model_path, out_path):
    bundle = joblib.load(model_path)
    pipe = bundle["pipeline"]
    imp, sel, scl, xgb = (pipe.named_steps[k] for k in ("impute", "select", "scale", "model"))
    booster = xgb.get_booster()
    cfg = json.loads(booster.save_config())
    if cfg["learner"]["objective"]["name"] != "multi:softprob":
        raise SystemExit("Only multi:softprob XGBoost models are supported")
    n_class = int(cfg["learner"]["learner_model_param"]["num_class"])
    trees = [_tree(json.loads(t)) for t in booster.get_dump(dump_format="json")]

    # Base margin per class: the raw margin of any row minus the sum of its leaves.
    probe = np.zeros((1, booster.num_features()), dtype=np.float32)
    margin = booster.predict(xgboost.DMatrix(probe), output_margin=True)[0]
    leaves = booster.predict(xgboost.DMatrix(probe), pred_leaf=True)[0]
    leaf_sum = np.zeros(n_class)
    for i, leaf_id in enumerate(leaves):
        node = json.loads(booster.get_dump(dump_format="json")[i])
        leaf_sum[i % n_class] += _find_leaf(node, int(leaf_id))
    base = (margin - leaf_sum).tolist()

    out = {
        "classes": list(bundle["classes"]),
        "raw_inputs": list(bundle["raw_inputs"]),
        "features": [str(f) for f in imp.feature_names_in_],
        "impute": imp.statistics_.tolist(),
        "select": np.flatnonzero(sel.get_support()).tolist(),
        "scale": {"center": scl.center_.tolist(), "scale": scl.scale_.tolist()},
        "xgb": {"num_class": n_class, "base_margin": base, "trees": trees},
    }
    Path(out_path).write_text(json.dumps(out, separators=(",", ":")))
    print(f"Wrote {out_path}: {len(trees)} trees, {len(out['select'])} selected features")


def _find_leaf(node, leaf_id):
    if node["nodeid"] == leaf_id:
        return node["leaf"]
    for c in node.get("children", []):
        v = _find_leaf(c, leaf_id)
        if v is not None:
            return v
    return None


def parity_cases(model_path, out_path, n_random=300, seed=7):
    """Hand-picked edge cases + random vehicles, with Python's features and probabilities."""
    pipe = joblib.load(model_path)["pipeline"]
    rng = np.random.default_rng(seed)
    pick = lambda opts: opts[rng.integers(len(opts))]
    makes = ["ford", "Toyota", " BMW ", "mercedes-benz", "tesla", "kia", "harley-davidson", "land rover",
             "ferrari", "unknown-make", "", None]
    conds = ["new", "like new", "Excellent", "good", "fair", "salvage", "mint", "", None]
    cyls = ["4 cylinders", "6 cylinders", "8 cylinders", "10 cylinders", "12 cylinders", "other", 6, "", None]
    fuels = ["gas", "Diesel", "hybrid", "electric", "other", None]
    titles = ["clean", "rebuilt", "salvage", "lien", "missing", "parts only", None]
    trans = ["automatic", "Manual", "other", None]
    drives = ["4wd", "fwd", "rwd", None]
    types = ["sedan", "SUV", "pickup", "truck", "coupe", "convertible", "hatchback", "wagon", "van",
             "mini-van", "minivan", "bus", None]
    rows = [
        {"year": 2018, "odometer": 35000, "manufacturer": "bmw", "condition": "excellent", "fuel": "gas",
         "type": "sedan", "transmission": "automatic", "title_status": "clean"},
        {"year": 2002, "odometer": 220000},
        {"year": 2020, "odometer": 10000, "type": "pickup"},
        {"year": 2017, "odometer": 45000, "manufacturer": "toyota", "type": "SUV"},
        {"year": 1900, "odometer": 0}, {"year": 2022, "odometer": 0}, {"year": 2021, "odometer": 1e7},
        {"year": 2018, "odometer": 30000}, {"year": 2018, "odometer": 30000.5}, {"year": 2011, "odometer": 200000},
    ]
    for _ in range(n_random):
        rows.append({"year": int(rng.integers(1950, 2023)),
                     "odometer": float(pick([0, 500, 30000, 60000, 100000, 150000, 200000]) + rng.integers(0, 90000)),
                     "manufacturer": pick(makes), "condition": pick(conds), "cylinders": pick(cyls),
                     "fuel": pick(fuels), "title_status": pick(titles), "transmission": pick(trans),
                     "drive": pick(drives), "type": pick(types)})
    full = [{k: r.get(k) for k in RAW_INPUTS} for r in rows]
    feats = engineer(pd.DataFrame(full))
    proba = pipe.predict_proba(feats)
    cases = [{"input": r, "features": [None if np.isnan(v) else v for v in f.tolist()],
              "proba": [float(p) for p in pr]} for r, f, pr in zip(rows, feats.to_numpy(), proba)]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(cases))
    print(f"Wrote {out_path}: {len(cases)} parity cases")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "backend/model/model.joblib"
    dst = sys.argv[2] if len(sys.argv) > 2 else "backend/model/model.json"
    cases = sys.argv[3] if len(sys.argv) > 3 else "backend/tests/fixtures/parity_cases.json"
    export(src, dst)
    parity_cases(src, cases)
