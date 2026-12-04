"""Validate on time-based folds, then fit the final model on all clean data.

Run: python -m src.train
"""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.data import (
    ARTIFACTS_DIR,
    clean_features,
    daily_market_index,
    flag_rate_outliers,
    load,
    mape,
    rmse,
)
from src.features import build_features
from src.model import LGBM_PARAMS, HybridRateModel

# Expanding-window folds: train on all earlier months, test on the next 2 months.
# Mirrors the real task (train Jan-Oct -> predict Nov-Dec); a random split would
# leak future market conditions into training and overstate accuracy.
FOLDS = [(5, 6), (7, 8), (9, 10)]


def score(y, p):
    return {"MAE": float(np.mean(np.abs(y - p))), "RMSE": rmse(y, p), "MAPE": mape(y, p)}


def baseline_rpm(train, test):
    """Median rate-per-mile by equipment and distance band."""
    bins = np.quantile(train["distance"], np.linspace(0, 1, 21))
    bins[0], bins[-1] = 0, np.inf
    key = lambda d: [d["equipment"], pd.cut(d["distance"], bins)]
    table = (train["posted_rate"] / train["distance"]).groupby(key(train), observed=True).median()
    return table.reindex(pd.MultiIndex.from_arrays(key(test))).to_numpy() * test["distance"].to_numpy()


def baseline_loglinear(X_tr, y_tr, X_te):
    enc = lambda X: pd.get_dummies(X.fillna(X_tr.median(numeric_only=True)), columns=["equipment"])
    return np.exp(LinearRegression().fit(enc(X_tr), np.log(y_tr)).predict(enc(X_te)))


def lightgbm_only(X_tr, y_tr, X_te):
    return np.exp(lgb.LGBMRegressor(**LGBM_PARAMS).fit(X_tr, np.log(y_tr)).predict(X_te))


def evaluate_folds(df, market):
    month = df["date"].dt.month
    rows = []
    for start, end in FOLDS:
        tr = df[(month < start) & ~df.is_outlier]
        te_all = df[month.between(start, end)]
        te = te_all[~te_all.is_outlier]
        X_tr, X_te = build_features(tr, market), build_features(te, market)
        y_tr, y_te = tr["posted_rate"], te["posted_rate"].to_numpy()

        hybrid = HybridRateModel().fit(X_tr, tr["date"], y_tr)
        preds = {
            "rpm_baseline": baseline_rpm(tr, te),
            "loglinear": baseline_loglinear(X_tr, y_tr, X_te),
            "lightgbm_only": lightgbm_only(X_tr, y_tr, X_te),
            "hybrid (chosen)": hybrid.predict(X_te, te["date"]),
        }
        fold = f"{start:02d}-{end:02d}"
        for name, p in preds.items():
            rows.append({"fold": fold, "model": name, **score(y_te, p)})

        # Reference: chosen model scored against raw labels incl. corrupted rows.
        p_raw = hybrid.predict(build_features(te_all, market), te_all["date"])
        rows.append({"fold": fold, "model": "hybrid on raw labels",
                     **score(te_all["posted_rate"].to_numpy(), p_raw)})
    return pd.DataFrame(rows)


def evaluate_unseen_cities(df, market, n_cities=8):
    """validation.csv contains 8 cities absent from training. Simulate that by
    removing 8 random cities from training and scoring only loads that touch them."""
    month = df["date"].dt.month
    cities = sorted(set(df.pickup) | set(df.delivery))
    held = set(np.random.default_rng(0).choice(cities, n_cities, replace=False))
    touches = df.pickup.isin(held) | df.delivery.isin(held)
    tr = df[(month < 9) & ~df.is_outlier & ~touches]
    te = df[(month >= 9) & ~df.is_outlier & touches]
    model = HybridRateModel().fit(build_features(tr, market), tr["date"], tr["posted_rate"])
    p = model.predict(build_features(te, market), te["date"])
    return {"cities": sorted(held), "n": len(te), **score(te["posted_rate"].to_numpy(), p)}


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    df = clean_features(load("train_test.csv"))
    validation = clean_features(load("validation.csv"))
    market = daily_market_index(df, validation)
    df["is_outlier"] = flag_rate_outliers(df)
    print(f"Rows: {len(df):,} | corrupted rates removed from training: "
          f"{df.is_outlier.sum()} ({df.is_outlier.mean():.1%})")

    folds = evaluate_folds(df, market)
    summary = folds.groupby("model")[["MAE", "RMSE", "MAPE"]].mean().sort_values("MAPE")
    print("\nPer-fold (test = 2 months after training window):")
    print(folds.round(2).to_string(index=False))
    print("\nMean across folds:\n" + summary.round(2).to_string())

    unseen = evaluate_unseen_cities(df, market)
    print(f"\nUnseen-city check ({unseen['n']:,} loads): MAE={unseen['MAE']:.2f} "
          f"RMSE={unseen['RMSE']:.2f} MAPE={unseen['MAPE']:.2f}%")

    # Final model on all clean Jan-Oct data.
    clean = df[~df.is_outlier]
    X_all = build_features(clean, market)
    final = HybridRateModel().fit(X_all, clean["date"], clean["posted_rate"])
    joblib.dump({"model": final, "market_by_day": market}, ARTIFACTS_DIR / "model.joblib")
    print(f"\nFinal model trend: {final.trend_per_year:+.1%} per year")

    metrics = {
        "rows": len(df),
        "outliers_removed": int(df.is_outlier.sum()),
        "trend_per_year": final.trend_per_year,
        "folds": folds.to_dict("records"),
        "mean": summary.reset_index().to_dict("records"),
        "unseen_cities": unseen,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model and metrics to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
