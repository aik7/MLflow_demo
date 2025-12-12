# MLflow Demo

## Packages
* MLflow (Streamlines th ML lifecycle: Tracking, Reproducibility, Model Registry) 
* RayTune (Distributed hyperparameter optimization)
* PyTorch Lightning (Clean, scalable training code)
* Hydra (Clean, hierarchical experiment configuration)


## How to run

* Training
```
python train.py
```

* Hyperparameter Tuning
```
python tune.py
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