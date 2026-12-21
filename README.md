# Vehicle Price Segment Classifier — Replication + Full-Stack Deployment (Lab 13)

Replicates the ALY6040 Group 1 study (*Craigslist vehicle price-segment classification*,
[Abhijit1407/vehicle-price-classification](https://github.com/Abhijit1407/vehicle-price-classification))
and deploys the resulting XGBoost model as an **Angular + PHP** application, containerised with
**Docker / Docker Compose**, versioned with **Git / GitHub**, and checked by **GitHub Actions CI**.

![App](docs/screenshots/angular_flask_prediction.png)

## 1. Dataset

| Item | Value |
|---|---|
| Source | Kaggle — [austinreese/craigslist-carstrucks-data](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data), **Version 10** (the 2021 release used by the report) |
| Raw records | 426,880 listings, 26 columns, posted 4 Apr – 4 May 2021 |
| After cleaning | 382,361 (price $500–$200,000, year 1950–2022, odometer > 500k set to missing, de-duplicated by id) |
| Target | Budget ≤ $8k · Mid-Range $8k–20k · Premium $20k–40k · Luxury > $40k |
| Class share (ours) | Budget 27.5% · Mid-Range 34.1% · Premium 31.0% · Luxury 7.4% |

> ⚠️ Kaggle's **Version 11** (Nov 2026) is a different scrape (2026 listings, 41 columns). Download **Version 10** to reproduce.
> The data file is **not** committed (1.45 GB); place it at `data/vehicles.csv`.

## 2. Method (as described in the report)
Median odometer imputation within manufacturer–year groups → 50 engineered features (temporal, mileage,
brand tier, condition, fuel, transmission, body, title, drive) → median imputation → `SelectKBest(f_classif, k=25)`
→ `RobustScaler` → stratified **60/20/20** train/validation/test split → five classifiers. XGBoost uses the
report's exact hyper-parameters (max_depth 4, min_child_weight 7, α 0.1, λ 1.0, γ 0.5, subsample 0.7,
colsample 0.6, lr 0.05, 500 trees). RBF-SVM trained on a 15,000-row stratified subsample (O(n²) cost).

```bash
pip install -r ml/requirements.txt
python ml/train.py data/vehicles.csv ml/outputs      # ~5 min on 2 CPUs
cp ml/outputs/model.joblib ml/outputs/metrics.json backend/model/
python ml/export_model.py                             # model.joblib -> backend/model/model.json + PHP parity cases
```

## 3. Results — replication vs. report (test set, n = 76,473)

| Model | Accuracy | Precision (w) | Recall (w) | F1 (w) | AUC (macro OvR) | Reported AUC | Train–test gap | Reported gap |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.726 | 0.727 | 0.726 | 0.724 | 0.917 | 0.913 (acc 0.742, F1 0.733) | 0.002 | 0.139 |
| **Random Forest** | **0.769** | **0.771** | **0.769** | **0.768** | **0.939** | 0.868 | 0.025 | 0.059 |
| Decision Tree | 0.721 | 0.721 | 0.721 | 0.720 | 0.908 | 0.831 | 0.002 | 0.073 |
| Logistic Regression | 0.693 | 0.695 | 0.693 | 0.689 | 0.892 | 0.841 | 0.000 | 0.015 |
| SVM (RBF) | 0.702 | 0.707 | 0.702 | 0.696 | 0.903 | 0.759 | 0.009 | 0.009 |

XGBoost 5-fold CV accuracy: **0.724 ± 0.002** (report: std 0.020).

XGBoost per class (precision / recall / F1) — ours vs. report:

| Class | Ours | Report |
|---|---|---|
| Budget | 0.779 / 0.768 / 0.773 | 0.780 / 0.780 / 0.780 |
| Mid-Range | 0.684 / 0.684 / 0.684 | 0.688 / 0.616 / 0.650 |
| Premium | 0.723 / 0.792 / 0.756 | 0.738 / 0.873 / 0.800 |
| Luxury | 0.748 / 0.490 / 0.592 | 0.810 / 0.274 / 0.351 |

![Confusion matrices](docs/confusion_matrices.png)
![ROC](docs/roc_curves.png)

### Interpretation
* **XGBoost reproduces closely** — accuracy 1.6 points lower, AUC 0.004 higher, per-class pattern the same
  (Budget strongest, Luxury recall weakest).
* **The report's ranking does not reproduce.** With the same features, Random Forest beats XGBoost on every
  metric (+4.3 accuracy points, +0.022 AUC). All baselines score much higher AUC than reported (e.g. SVM 0.903 vs 0.759),
  so the report's baselines were probably under-tuned or trained differently.
* **The reported 13.9% XGBoost overfitting gap is not consistent with its own settings** — depth-4 trees with
  γ = 0.5 and lr = 0.05 give a 0.2% gap here. This XGBoost configuration under-fits, if anything.
* Differences we cannot remove: the report does not publish its exact cleaning rules (it keeps 304,798 rows and
  reports 43.1% Premium; we keep 382,361 with 31.0% Premium), its 53-feature list, or baseline hyper-parameters.

## 4. Application architecture

```
Browser ──► Angular (4200) ──HTTP/JSON──► PHP API (5000) ──► XGBoost pipeline (model.json, evaluated in pure PHP)
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Liveness + class list |
| `/api/metrics` | GET | Replication metrics vs. reported |
| `/api/predict` | POST | `{year, odometer, manufacturer, condition, cylinders, fuel, title_status, transmission, drive, type}` → segment + probabilities |

The PHP backend (`backend/src/`) does not need Python at run time. `ml/export_model.py` writes every fitted
parameter of the pipeline (median imputer, `SelectKBest` mask, `RobustScaler`, all 2,000 XGBoost trees) to
`backend/model/model.json`, and `backend/src/Features.php` is a line-by-line port of the training feature code
(`ml/features.py`). The export also writes 310 test vehicles with Python's own features and probabilities
(`backend/tests/fixtures/parity_cases.json`); the PHPUnit suite replays them, so the PHP predictions are checked
against `predict_proba` on every CI run (they agree to within 1.2e-7, i.e. float32 rounding).

## 5. Run

Local:
```bash
cd backend && composer install && vendor/bin/phpunit      # tests
cd backend && php -S 0.0.0.0:5000 public/index.php         # API on http://localhost:5000
cd frontend && npm install && ng serve      # http://localhost:4200
```
Docker:
```bash
docker compose up --build        # backend waits until /api/health is healthy, then frontend starts
docker compose ps
docker compose down
```

## 6. CI (GitHub Actions — `.github/workflows/ci.yml`)
On push / pull request to `main`: **(1)** PHPUnit API tests + 310 Python-parity cases, **(2)** Angular build + Vitest unit tests,
**(3)** `docker compose build`, start the stack, wait for health check, smoke-test `/api/health` and `/api/predict`, shut down.

**What CI does not prove:** a green run shows the images build, the API answers, and the tests pass. It is not
evidence of model accuracy, production readiness, public deployment, or continuous deployment — no image is pushed
to a registry and nothing is deployed.
