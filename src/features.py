import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

FEATURES = [
    "distance",
    "log_distance",
    "weight",
    "equipment",
    "market_index",
    "quote_signal",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "day_of_week",
]


def build_features(df: pd.DataFrame, market_by_day: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["weight"] = df["weight"]  # NaNs are left for LightGBM to route
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)

    # Fill missing market_index with that day's market-wide mean.
    X["market_index"] = df["market_index"].fillna(df["date"].map(market_by_day))
    X["quote_signal"] = df["quote_signal"]

    # Coordinates (not city names) so the model generalises to unseen cities/lanes.
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[col] = df[col]
    X["day_of_week"] = df["date"].dt.dayofweek
    return X[FEATURES]
