import json
import pickle
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    test_df = pd.read_csv("data/processed/test.csv")

    target = "Rent"
    y_test = test_df[target]
    X_test = test_df.drop(columns=[target])

    with open("artifacts/model.pkl", "rb") as f:
        pipe = pickle.load(f)

    y_pred = pipe.predict(X_test)

    metrics = {
        "test_mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "test_r2": round(float(r2_score(y_test, y_pred)), 4),
        "test_rows": len(y_test),
    }

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    with open("artifacts/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Evaluation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("Metrics saved to artifacts/metrics.json")


if __name__ == "__main__":
    main()
