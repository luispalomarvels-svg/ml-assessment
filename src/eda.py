"""Print the key exploratory findings that shaped cleaning and modelling.

Run: python -m src.eda
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.data import clean_features, flag_rate_outliers, load


def main():
    raw = load("train_test.csv")
    val = load("validation.csv")
    print(f"Train: {len(raw):,} rows, {raw.date.min():%Y-%m-%d} to {raw.date.max():%Y-%m-%d}")
    print(f"Validation: {len(val):,} rows, {val.date.min():%Y-%m-%d} to {val.date.max():%Y-%m-%d}")

    print("\n-- Data quality --")
    print("Missing values (train):", raw.isna().sum()[lambda s: s > 0].to_dict())
    neg = raw.weight < 0
    print(f"Negative weights: {neg.sum()} | median |neg| = {-raw.weight[neg].median():,.0f} "
          f"vs median positive = {raw.weight[raw.weight > 0].median():,.0f}  -> sign error")
    df = clean_features(raw)
    out = flag_rate_outliers(df)
    print(f"Corrupted rates (2-5x too high / too low): {out.sum()} ({out.mean():.1%})")

    print("\n-- Generalisation --")
    lanes = lambda d: set(zip(d.pickup, d.delivery))
    cities = lambda d: set(d.pickup) | set(d.delivery)
    print(f"Validation lanes unseen in train: {len(lanes(val) - lanes(raw))} of {len(lanes(val))}")
    print(f"Validation cities unseen in train: {sorted(cities(val) - cities(raw))}")

    print("\n-- What drives the rate --")
    df = df[~out]
    within_day = df.groupby("date").market_index.std().mean()
    print(f"market_index std within a day: {within_day:.3f} (overall {df.market_index.std():.3f})"
          " -> it's a daily market signal")

    # Remove distance/equipment effects, then look at what's left per day.
    X = pd.get_dummies(df[["equipment"]]).astype(float).assign(log_d=np.log(df.distance))
    resid = np.log(df.posted_rate) - LinearRegression().fit(X, np.log(df.posted_rate)).predict(X)
    daily = pd.DataFrame({"resid": resid, "mi": df.market_index, "date": df.date}).groupby("date").mean()
    days = (daily.index - daily.index[0]).days
    A = np.c_[np.ones(len(daily)), daily.mi, days]
    coef, *_ = np.linalg.lstsq(A, daily.resid, rcond=None)
    r2 = 1 - np.var(daily.resid - A @ coef) / np.var(daily.resid)
    print(f"Daily rate level ~ market_index + time trend: R^2 = {r2:.2f}, "
          f"trend = {np.exp(coef[2] * 365) - 1:+.1%} per year")

    rpm = (df.posted_rate / df.distance).groupby(df.equipment).median()
    print("Median $/mile by equipment:", rpm.round(2).to_dict())


if __name__ == "__main__":
    main()
