from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

# Rows whose rate-per-mile is outside these multiples of the "typical" rate
# for the same equipment and distance band are treated as corrupted labels.
OUTLIER_LOW, OUTLIER_HIGH = 0.5, 2.0


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, parse_dates=["date"])


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Negative weights mirror the positive distribution exactly -> sign entry error.
    df["weight"] = df["weight"].abs()
    df["equipment"] = df["equipment"].str.strip()
    return df


def flag_rate_outliers(df: pd.DataFrame) -> pd.Series:
    """True for rows whose posted_rate looks like a data-entry error (~1.4% of rows)."""
    rpm = df["posted_rate"] / df["distance"]
    band = pd.qcut(df["distance"], 20)
    typical = rpm.groupby([df["equipment"], band], observed=True).transform("median")
    ratio = rpm / typical
    return (ratio < OUTLIER_LOW) | (ratio > OUTLIER_HIGH)


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """market_index is a market-wide daily value (+ small noise), so the daily mean
    is a reliable fill for missing values and for inputs that don't carry it."""
    combined = pd.concat([f[["date", "market_index"]] for f in frames])
    return combined.groupby("date")["market_index"].mean()


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            parts.append(
                f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
            )
    return pd.concat(parts).groupby("city")[["lat", "lon"]].first()


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(np.abs(y - p) / y) * 100)
