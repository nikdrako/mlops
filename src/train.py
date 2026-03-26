import json
import pickle
from pathlib import Path

import yaml
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

import mlflow
import mlflow.sklearn


def load_data(path: Path):
    return pd.read_csv(path)


def build_pipeline(cat_cols, num_cols, n_estimators, max_depth, min_samples_leaf, random_state):
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    cat_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]
    )

    preprocessor = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline([("preprocess", preprocessor), ("model", model)])


def save_predictions_plot(y_true, y_pred, output_path: Path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.1, s=5)
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", lw=1)
    ax.set_xlabel("Actual Rent")
    ax.set_ylabel("Predicted Rent")
    ax.set_title("Actual vs Predicted Rent")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def save_feature_importance(pipe, cat_cols, num_cols, output_path: Path, top_n=20):
    model = pipe.named_steps["model"]
    importances = model.feature_importances_

    ohe = pipe.named_steps["preprocess"].named_transformers_["cat"].named_steps["encoder"]
    cat_feature_names = list(ohe.get_feature_names_out(cat_cols))
    feature_names = list(num_cols) + cat_feature_names

    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    top = feat_imp.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    top.plot(kind="barh", ax=ax)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top-{top_n} Feature Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    n_estimators = params["n_estimators"]
    max_depth = params["max_depth"]
    min_samples_leaf = params["min_samples_leaf"]
    random_state = params["random_state"]

    train_df = load_data(Path("data/processed/train.csv"))
    test_df = load_data(Path("data/processed/test.csv"))

    TARGET = "Rent"

    y_train = train_df[TARGET]
    X_train = train_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]
    X_test = test_df.drop(columns=[TARGET])

    cat_cols = X_train.select_dtypes(include="object").columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    pipe = build_pipeline(
        cat_cols,
        num_cols,
        n_estimators,
        max_depth,
        min_samples_leaf,
        random_state,
    )

    db_path = Path(__file__).resolve().parent.parent / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("House_Rent_Prediction")

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    with mlflow.start_run():
        mlflow.set_tag("author", "student")
        mlflow.set_tag("model_type", "RandomForest")
        mlflow.set_tag("dataset_version", "house_rent_v1")
        mlflow.set_tag("task", "regression")

        mlflow.log_params(
            {
                "model": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "random_state": random_state,
            }
        )

        pipe.fit(X_train, y_train)

        # Train metrics
        y_train_pred = pipe.predict(X_train)
        train_metrics = compute_metrics(y_train, y_train_pred)
        for name, val in train_metrics.items():
            mlflow.log_metric(f"train_{name}", val)

        # Test metrics
        y_test_pred = pipe.predict(X_test)
        test_metrics = compute_metrics(y_test, y_test_pred)
        for name, val in test_metrics.items():
            mlflow.log_metric(f"test_{name}", val)

        print(f"Train  MAE={train_metrics['mae']:.2f}  RMSE={train_metrics['rmse']:.2f}  R2={train_metrics['r2']:.4f}")
        print(f"Test   MAE={test_metrics['mae']:.2f}  RMSE={test_metrics['rmse']:.2f}  R2={test_metrics['r2']:.4f}")

        # Artifacts: Actual vs Predicted
        plot_path = artifacts_dir / "actual_vs_predicted.png"
        save_predictions_plot(y_test, y_test_pred, plot_path)
        mlflow.log_artifact(str(plot_path))

        # Artifacts: Feature Importance
        fi_path = artifacts_dir / "feature_importance.png"
        save_feature_importance(pipe, cat_cols, num_cols, fi_path)
        mlflow.log_artifact(str(fi_path))

        # Save model as pickle for DVC pipeline
        model_path = artifacts_dir / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(pipe, f)

        # Log model to MLflow
        mlflow.sklearn.log_model(pipe, artifact_path="model")

        print("Run logged successfully.")


if __name__ == "__main__":
    main()
