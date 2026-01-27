# MLflow Demo

## Main Packages
* MLflow 3.8.1 (Streamlines th ML lifecycle: Tracking, Reproducibility, Model Registry) 
* Ray Tune 2.53.0 (Distributed hyperparameter optimization)
* PyTorch Lightning (Clean, scalable training code)
* Hydra (Clean, hierarchical experiment configuration)


## Enable System Metric Logging

```
mlflow.start_run(log_system_metrics=True):   # locally, good for HPO runs
```
or
```
mlflow.enable_system_metrics_logging()       # globally, good for a single training run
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

## AmSC AWS server
```
export MLFLOW_TRACKING_URI="https://mlflow.american-science-cloud.org"
export AMSC_MLFLOW_API_KEY="<your_key>"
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