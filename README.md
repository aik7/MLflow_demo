# MLflow Demo

## Main Packages
* MLflow (Streamlines th ML lifecycle: Tracking, Reproducibility, Model Registry) 
* RayTune (Distributed hyperparameter optimization)
* PyTorch Lightning (Clean, scalable training code)
* Hydra (Clean, hierarchical experiment configuration)


## Enable System Metric Logging

* For MLflow 3.8

```
mlflow.start_run(log_system_metrics=True):
```
or
```
mlflow.enable_system_metrics_logging()  # globally
```

* For MLflow 2.10
```
export MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=true
```

* Need to install the following packages
    * `psutil` for CPU system metrics, Disk and Network Metrics
    * `nvidia-ml-py` (NVML) Python bindings for NVIDIA Management Library low-level GPU monitoring API

## Training
```
python train.py
```

## Hyperparameter Tuning
```
python tune.py
```

## MLflow Version
* For MLflow 2.10
```
python -m pip install "mlflow==2.10.*"
```
```
with mlflow.start_run(run_name=run_name, nested=True) as run:
```

* For MLflow 3.8
```
with mlflow.start_run(run_name=run_name, parent_run_id=parent_run_id) as run:
```

## Directory Organization

```
├── conf
│   ├── config.yaml
│   ├── data
│   │   └── mnist.yaml
│   ├── hpo
│   │   ├── ray_basic.yaml
│   │   └── search_space.yaml
│   ├── model
│   │   └── mlp.yaml
│   └── train
│       └── base.yaml
├── src
│   ├── util_data
│   │   ├── load_data.py
│   ├── util_hpo
│   │   └── set_scheduler.py
│   ├── util_model
│   │   ├── model_train.py
│   └── util_sys
│       ├── load_yaml.py
├── requiements.txt
├── train.py
└── tune.py
```