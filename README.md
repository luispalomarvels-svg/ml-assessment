# Freight Rate Prediction

Predicts `posted_rate` for truckload freight. The model trains on labelled loads from Jan–Oct 2025 and predicts 12,000 loads from Nov–Dec 2025, plus a fixed December chart for one lane.

**Result:** out-of-time validation MAPE of **2.52%**, averaged over 3 expanding-window folds. The model is a hybrid: a log-linear trend model with LightGBM fitted on its residuals.

## Deliverables

| File | What it is |
|---|---|
| `validation_predictions.csv` | Final predictions: `load_id,predicted_rate` (12,000 rows) |
| `data/december_chart_inputs.csv` | December inputs with `predicted_rate` filled |
| `scorer_results/candidate_december.png` | December chart produced by `score.py` |
| `report/report.pdf`, `report/report.docx` | Validation and split approach, model reasoning, December chart |

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python -m src.eda              # optional: print the key data findings
python -m src.train            # out-of-time validation + fit final model -> artifacts/
python -m src.predict          # validation_predictions.csv + fill data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m report.build_report  # report/report.pdf + report/report.docx
```

All steps are deterministic (fixed seeds). The whole pipeline runs in under a minute on a laptop.

## Project structure

```
data/                    input CSVs (as provided)
src/
  data.py                loading, cleaning, outlier flagging, lookups
  features.py            feature matrix (shared by training and inference)
  model.py               HybridRateModel: linear trend + LightGBM residual
  train.py               out-of-time validation, baselines, final fit
  predict.py             validation + December predictions
  eda.py                 key exploratory findings
report/build_report.py   builds the PDF/DOCX report from artifacts/metrics.json
score.py                 provided scorer (unchanged)
```

## Approach in brief

**Data quality**
- 677 rates (1.4%) are 2–5× too high or too low compared with similar loads, so they're treated as entry errors and removed from training.
- 292 negative weights are sign errors and are fixed with `abs()`.
- 300 missing weights are left as NaN; LightGBM handles them.
- Missing `market_index` values are filled with that day's market mean, because the index is market-wide and daily.

**Split**

The task is forecasting forward in time, so a random split would leak future market conditions into training. Validation uses expanding-window folds, each tested on the following 2 months:

| Fold | Train | Test |
|---|---|---|
| 1 | Jan–Apr | May–Jun |
| 2 | Jan–Jun | Jul–Aug |
| 3 | Jan–Aug | Sep–Oct |

A separate check holds out 8 cities, because `validation.csv` contains 8 cities never seen in training.

**Model**

Rates follow `market_index` plus an upward drift of about 8% a year. Tree models can't extrapolate a trend, so a log-linear model carries the trend and LightGBM learns the non-linear remainder from time-free features. Coordinates are used instead of city names so the model generalises to unseen cities.

| Model | Mean MAPE (3 folds) |
|---|---|
| Rate-per-mile lookup | 4.38% |
| Log-linear | 3.19% |
| LightGBM only | 2.91% |
| **Hybrid (chosen)** | **2.52%** |

Full details are in [report/report.pdf](report/report.pdf).
