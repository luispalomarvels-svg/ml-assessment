"""Predict validation.csv and the December chart inputs with the trained model.

Run: python -m src.predict
"""
import joblib
import pandas as pd

from src.data import ARTIFACTS_DIR, DATA_DIR, ROOT, city_coordinates, clean_features, load
from src.features import build_features


def predict(df: pd.DataFrame, bundle: dict) -> pd.Series:
    X = build_features(df, bundle["market_by_day"])
    return pd.Series(bundle["model"].predict(X, df["date"]), index=df.index).round(2)


def complete_december_inputs(dec: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """The chart file only has lane, distance, equipment, weight and date.
    Fill the rest the same way the model sees it in real data."""
    coords = city_coordinates(reference)
    full = dec.copy()
    for side in ("pickup", "delivery"):
        full[f"{side}_lat"] = full[side].map(coords["lat"])
        full[f"{side}_lon"] = full[side].map(coords["lon"])
    # market_index: NaN here -> build_features fills it from the daily market mean
    # observed in validation.csv for the same date (it's an input, not a label).
    full["market_index"] = float("nan")
    # quote_signal is load-level noise with no daily pattern -> use the typical value.
    full["quote_signal"] = reference["quote_signal"].median()
    return full


def main():
    bundle = joblib.load(ARTIFACTS_DIR / "model.joblib")
    train = clean_features(load("train_test.csv"))
    validation = clean_features(load("validation.csv"))

    # 1) Final 12,000 validation predictions, in template order.
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    rates = predict(validation, bundle).set_axis(validation["load_id"])
    template["predicted_rate"] = template["load_id"].map(rates)
    assert template["predicted_rate"].notna().all(), "some load_ids were not predicted"
    template[["load_id", "predicted_rate"]].to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"Wrote {len(template):,} rows to validation_predictions.csv")

    # 2) December chart: fill predicted_rate in place, keeping the original columns.
    dec_path = DATA_DIR / "december_chart_inputs.csv"
    dec = pd.read_csv(dec_path, parse_dates=["date"])
    full = complete_december_inputs(dec, pd.concat([train, validation]))
    dec["predicted_rate"] = predict(full, bundle)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec.to_csv(dec_path, index=False)
    print(f"Filled {len(dec)} December rows in {dec_path.relative_to(ROOT)} "
          f"(range ${dec.predicted_rate.min():,.0f} - ${dec.predicted_rate.max():,.0f})")


if __name__ == "__main__":
    main()
