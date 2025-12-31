

export MLFLOW_BACKEND_STORE_URI="sqlite:////home/$USER/Projects/AmSC/mlflow_demo/db/Mlflow.db"
export MLFLOW_ARTIFACT_ROOT="/home/$USER/Projects/AmSC/Mlflow_demo/artifacts"


mlflow server \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --default-artifact-root "$MLFLOW_ARTIFACT_ROOT" \
  --host 127.0.0.1 \
  --port 5000 \
  --serve-artifacts
