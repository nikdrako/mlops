"""
Airflow DAG: ML Training Pipeline (House Rent Prediction)

Stages:
  1. Sensor   – check that raw data file exists
  2. Prepare  – run data preparation (src/prepare.py)
  3. Train    – run model training   (src/train.py)
  4. Evaluate – run evaluation        (src/evaluate.py)
  5. Branch   – decide: quality gate pass → register model, fail → notify
  6. Register – register model in MLflow Model Registry (Staging)
  7. Notify   – log a warning when quality gate fails
"""

from datetime import datetime, timedelta
import json
import os

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.sensors.filesystem import FileSensor
from airflow.operators.empty import EmptyOperator

# ── Config ────────────────────────────────────────────────────────
R2_THRESHOLD = float(os.getenv("R2_THRESHOLD", "0.50"))
METRICS_PATH = "/opt/airflow/artifacts/metrics.json"
MODEL_PATH = "/opt/airflow/artifacts/model.pkl"

default_args = {
    "owner": "student",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


# ── Helper functions ──────────────────────────────────────────────
def _check_quality_gate(**kwargs):
    """Read metrics.json and decide: register or notify."""
    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    r2 = float(metrics.get("test_r2", 0))
    print(f"Quality Gate: R² = {r2:.4f}  (threshold = {R2_THRESHOLD})")

    if r2 >= R2_THRESHOLD:
        return "register_model"
    else:
        return "notify_failure"


def _register_model(**kwargs):
    """Register the trained model in MLflow Model Registry as 'Staging'."""
    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow/mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    model_name = "HouseRentModel"

    # Ensure registered model exists
    try:
        client.create_registered_model(model_name)
        print(f"Created registered model: {model_name}")
    except mlflow.exceptions.MlflowException:
        print(f"Registered model '{model_name}' already exists")

    # Find the latest run
    experiment = client.get_experiment_by_name("House_Rent_Prediction")
    if experiment is None:
        raise ValueError("Experiment 'House_Rent_Prediction' not found")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError("No runs found in experiment")

    latest_run = runs[0]
    run_id = latest_run.info.run_id
    model_uri = f"runs:/{run_id}/model"

    # Register new version
    mv = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=run_id,
    )
    print(f"Registered model version {mv.version}")

    # Transition to Staging
    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage="Staging",
    )
    print(f"Model version {mv.version} → Staging")

    # Log metrics for reference
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    print(f"Metrics: {metrics}")


def _notify_failure(**kwargs):
    """Log a notification that the model did not pass Quality Gate."""
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    print(f"⚠ Model FAILED Quality Gate. R² = {metrics.get('test_r2')} < {R2_THRESHOLD}")
    print("Pipeline stopped. Model was NOT registered.")


# ── DAG ───────────────────────────────────────────────────────────
with DAG(
    dag_id="ml_training_pipeline",
    default_args=default_args,
    description="End-to-end ML pipeline: data prep → train → evaluate → register",
    schedule="@weekly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml", "house-rent", "mlops"],
) as dag:

    # 1. Sensor: check data availability
    check_data = FileSensor(
        task_id="check_data_available",
        filepath="/opt/airflow/data/raw/house_rent.csv",
        fs_conn_id="fs_default",
        poke_interval=30,
        timeout=300,
        mode="poke",
    )

    # 2. Data Preparation
    prepare_data = BashOperator(
        task_id="prepare_data",
        bash_command="cd /opt/airflow && python src/prepare.py",
    )

    # 3. Model Training
    train_model = BashOperator(
        task_id="train_model",
        bash_command="cd /opt/airflow && python src/train.py",
    )

    # 4. Evaluation
    evaluate_model = BashOperator(
        task_id="evaluate_model",
        bash_command="cd /opt/airflow && python src/evaluate.py",
    )

    # 5. Branch: quality gate
    quality_gate = BranchPythonOperator(
        task_id="quality_gate",
        python_callable=_check_quality_gate,
    )

    # 6a. Register model (if passed)
    register_model = PythonOperator(
        task_id="register_model",
        python_callable=_register_model,
    )

    # 6b. Notify failure (if failed)
    notify_failure = PythonOperator(
        task_id="notify_failure",
        python_callable=_notify_failure,
    )

    # 7. Join point
    end = EmptyOperator(
        task_id="end",
        trigger_rule="none_failed_min_one_success",
    )

    # ── Task dependencies ─────────────────────────────────────────
    check_data >> prepare_data >> train_model >> evaluate_model >> quality_gate
    quality_gate >> [register_model, notify_failure]
    [register_model, notify_failure] >> end
