import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.features import EQUIPMENT

LGBM_PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    n_estimators=800,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)

TREND_START = pd.Timestamp("2025-01-01")
TREND_COLS = ["log_distance", "market_index", "days"] + [f"eq_{e}" for e in EQUIPMENT]


def _trend_matrix(X: pd.DataFrame, dates: pd.Series, fill: pd.Series) -> pd.DataFrame:
    T = pd.DataFrame(index=X.index)
    T["log_distance"] = X["log_distance"]
    T["market_index"] = X["market_index"].fillna(fill["market_index"])
    T["days"] = (dates - TREND_START).dt.days
    for e in EQUIPMENT:
        T[f"eq_{e}"] = (X["equipment"] == e).astype(float)
    return T[TREND_COLS]


class HybridRateModel:
    """log(rate) = linear part + LightGBM correction.

    Why two stages: rates drift upward over time (~8%/year) on top of the
    market index. Trees can't extrapolate a trend into Nov/Dec, so a linear
    model carries the trend and LightGBM learns the non-linear remainder
    (distance curve, coordinates, weight, ...) from features without time.
    """

    def fit(self, X: pd.DataFrame, dates: pd.Series, y: pd.Series):
        self.fill_ = X[["market_index"]].median()
        log_y = np.log(y.to_numpy())

        self.linear_ = LinearRegression().fit(_trend_matrix(X, dates, self.fill_), log_y)
        residual = log_y - self.linear_.predict(_trend_matrix(X, dates, self.fill_))

        self.gbm_ = lgb.LGBMRegressor(**LGBM_PARAMS).fit(X, residual)
        return self

    def predict(self, X: pd.DataFrame, dates: pd.Series) -> np.ndarray:
        log_pred = self.linear_.predict(_trend_matrix(X, dates, self.fill_)) + self.gbm_.predict(X)
        return np.exp(log_pred)

    @property
    def trend_per_year(self) -> float:
        return float(np.exp(self.linear_.coef_[TREND_COLS.index("days")] * 365) - 1)
