"""DAG integrity tests – verify DAGs load without errors."""

import os
import sys
import pytest


@pytest.fixture(scope="module")
def dagbag():
    """Load all DAGs from the dags/ folder via Airflow DagBag."""
    os.environ.setdefault("AIRFLOW_HOME", os.path.join(os.getcwd(), "airflow_home_test"))
    os.environ["AIRFLOW__CORE__LOAD_EXAMPLES"] = "False"
    os.environ["AIRFLOW__CORE__DAGBAG_IMPORT_TIMEOUT"] = "0"

    from airflow.models import DagBag

    dag_folder = os.path.join(os.path.dirname(__file__), "..", "dags")
    bag = DagBag(dag_folder=dag_folder, include_examples=False)
    return bag


class TestDAGIntegrity:
    """Ensure DAG files are syntactically correct and loadable."""

    def test_no_import_errors(self, dagbag):
        """All DAG files must import without errors."""
        assert len(dagbag.import_errors) == 0, f"DAG import errors: {dagbag.import_errors}"

    def test_dag_loaded(self, dagbag):
        """At least one DAG must be found."""
        assert len(dagbag.dags) > 0, "No DAGs found in dags/ folder"

    def test_ml_pipeline_dag_exists(self, dagbag):
        """The ml_training_pipeline DAG must exist."""
        assert (
            "ml_training_pipeline" in dagbag.dags
        ), f"DAG 'ml_training_pipeline' not found. Available: {list(dagbag.dags.keys())}"

    def test_ml_pipeline_has_tasks(self, dagbag):
        """The ml_training_pipeline DAG must contain expected tasks."""
        dag = dagbag.dags["ml_training_pipeline"]
        task_ids = {t.task_id for t in dag.tasks}

        expected_tasks = {
            "check_data_available",
            "prepare_data",
            "train_model",
            "evaluate_model",
            "quality_gate",
            "register_model",
            "notify_failure",
            "end",
        }
        missing = expected_tasks - task_ids
        assert not missing, f"Missing tasks in DAG: {missing}"

    def test_ml_pipeline_task_count(self, dagbag):
        """The DAG should have exactly 8 tasks."""
        dag = dagbag.dags["ml_training_pipeline"]
        assert len(dag.tasks) == 8, f"Expected 8 tasks, got {len(dag.tasks)}: " f"{[t.task_id for t in dag.tasks]}"

    def test_dag_has_no_cycles(self, dagbag):
        """DAG structure must be a valid directed acyclic graph (no cycles)."""
        dag = dagbag.dags["ml_training_pipeline"]
        # Airflow validates this on load; if it loaded, there are no cycles.
        # Double-check by verifying topological sort doesn't raise.
        assert dag.topological_sort() is not None
