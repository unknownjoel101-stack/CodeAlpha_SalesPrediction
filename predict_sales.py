"""
Predict sales from an advertising budget using the trained model.

Usage:
    python predict_sales.py <TV> <Radio> <Newspaper>
    (spend in thousands of dollars)

Example:
    python predict_sales.py 150 30 20
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "sales_model.joblib"
DATA_PATH = Path(__file__).resolve().parent / "advertising.csv"
CHANNELS = ["TV", "Radio", "Newspaper"]


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    if not MODEL_PATH.exists():
        sys.exit("Model not found. Run `python sales_prediction.py` first.")

    spend = [float(v) for v in sys.argv[1:]]
    data = pd.read_csv(DATA_PATH)
    for ch, v in zip(CHANNELS, spend):
        lo, hi = data[ch].min(), data[ch].max()
        if not lo <= v <= hi:
            print(f"Warning: {ch}={v} is outside the training range "
                  f"({lo}-{hi}); the prediction may be unreliable.")

    X = pd.DataFrame([spend], columns=CHANNELS)
    sales = joblib.load(MODEL_PATH).predict(X)[0]
    print(f"Predicted sales: {sales:.2f} thousand units "
          f"(about {sales * 1000:,.0f} units)")


if __name__ == "__main__":
    main()
