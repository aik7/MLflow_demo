

export MLFLOW_BACKEND_STORE_URI="sqlite:////home/$USER/Projects/AmSC/mlflow_demo/mlflow/db/mlflow.db"
export MLFLOW_ARTIFACT_ROOT="/home/$USER/Projects/AmSC/mlflow/artifacts"


mlflow server \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --default-artifact-root "$MLFLOW_ARTIFACT_ROOT" \
  --host 127.0.0.1 \
  --port 5000
