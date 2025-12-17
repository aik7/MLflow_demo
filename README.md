# MLflow Demo

## Packages
* MLflow (Streamlines th ML lifecycle: Tracking, Reproducibility, Model Registry) 
* RayTune (Distributed hyperparameter optimization)
* PyTorch Lightning (Clean, scalable training code)
* Hydra (Clean, hierarchical experiment configuration)


## How to run for a data using a model

```
export RAY_RESULTS_DIR="$HOME/Projects/AmSC/mlflow_demo/ray_results"
```

* Training
```
python train.py
```

* Hyperparameter Tuning
```
python tune.py
```

## How to run for multiple data using multiple model

```
python main_loop.py 
```

```
python main_loop.py -m data=mnist,cifar10 model=mlp,resnet18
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
├── modules
│   ├── core.py
│   ├── __init__.py
│   └── __pycache__
├── README.md
├── requiements.txt
├── scripts
│   └── kill_port.sh
├── train.py
└── tune.py
```


## Docker-Compose

*  start MLflow stack
```
make up
```
* Stop everything
```
make down
```
* Watch MLflow logs
```
make logs
```
* Check running service
```
make ps
```