import os                                                                                                                         
import yaml

import mlflow
from omegaconf import OmegaConf
# from hydra import compose, initialize
import hydra

import ray
from ray import tune
from ray.train import Checkpoint
from ray.air import session, RunConfig
from ray.tune.schedulers import ASHAScheduler

from modules.core import DataConfig, ModelConfig, TrainConfig, MNISTDataModule, LitMLP

os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"
os.environ.pop("MLFLOW_EXPERIMENT_ID", None)



def to_number(x):
    """Convert YAML values to Python numbers if possible."""
    if isinstance(x, (int, float)):
        return x
    if isinstance(x, str):
        # Try int first
        try:
            return int(x)
        except ValueError:
            pass
        # Then float 
        try:
            return float(x)
        except ValueError:
            pass
    raise TypeError(f"Cannot convert {x!r} (type {type(x)}) to number")


def load_search_space(path: str):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    raw = cfg["search_space"]
    space = {}

    for key, spec in raw.items():
        t = spec["type"]
        if t == "loguniform":
            low = to_number(spec["min"])
            high = to_number(spec["max"])
            space[key] = tune.loguniform(low, high)

        elif t == "uniform":
            low = to_number(spec["min"])
            high = to_number(spec["max"])
            space[key] = tune.uniform(low, high)

        elif t == "randint":
            low = int(to_number(spec["low"]))
            high = int(to_number(spec["high"]))
            space[key] = tune.randint(low, high)

        elif t == "choice":
            # assume values is a list; elements can be str/int/float – Ray is fine
            space[key] = tune.choice(spec["values"])

        else:
            raise ValueError(f"Unknown search type: {t}")

        print("added to search space:", key, "->", space[key])

    return space


def train_with_config(ray_config):
    """
    Single Ray trial:
    - Loads base Hydra config
    - Overwrites some fields using ray_config
    - Trains a Lightning model
    - Logs to MLflow
    - Reports val_loss to Ray
    """
    import lightning.pytorch as pl
    from lightning.pytorch.loggers import MLFlowLogger

    # load base config via Hydra programmatically
    with hydra.initialize(version_base=None, config_path="conf"):
        base_cfg = hydra.compose(config_name="config")

    # override config values from Ray search space
    base_cfg.model.lr = ray_config["lr"]
    base_cfg.model.hidden_dim = ray_config["hidden_dim"]
    base_cfg.data.batch_size = ray_config["batch_size"]
    base_cfg.train.max_epochs = ray_config.get(
        "max_epochs", base_cfg.train.max_epochs
    )

    data_cfg = DataConfig(**base_cfg.data)
    model_cfg = ModelConfig(**base_cfg.model)
    train_cfg = TrainConfig(**base_cfg.train)

    # MLflow: one run per trial
    with mlflow.start_run(nested=True):

        # save resolved config for this trial
        os.makedirs("artifacts", exist_ok=True)
        cfg_path = os.path.join("artifacts", "config_trial.yaml")
        with open(cfg_path, "w") as f:
            f.write(OmegaConf.to_yaml(base_cfg))
        mlflow.log_artifact(cfg_path)

        mlf_logger = MLFlowLogger(
            experiment_name=None,
            tracking_uri=mlflow.get_tracking_uri(),
            run_id=mlflow.active_run().info.run_id,
        )

        dm = MNISTDataModule(data_cfg)
        model = LitMLP(model_cfg)

        trainer = pl.Trainer(
            max_epochs=train_cfg.max_epochs,
            accelerator="gpu" if train_cfg.gpus > 0 else "cpu",
            devices=train_cfg.gpus if train_cfg.gpus > 0 else "auto",
            precision=train_cfg.precision,
            log_every_n_steps=train_cfg.log_every_n_steps,
            deterministic=train_cfg.deterministic,
            gradient_clip_val=train_cfg.gradient_clip_val,
            val_check_interval=train_cfg.val_check_interval,
            fast_dev_run=train_cfg.fast_dev_run,
            logger=mlf_logger,
        )

        trainer.fit(model, datamodule=dm)

        # save checkpoint
        trainer.save_checkpoint("model.ckpt")

        # Ray metric (optimize val_loss)
        val_loss = trainer.callback_metrics["val_loss"].item()
        session.report(
            {"val_loss": val_loss},
            checkpoint=Checkpoint.from_directory(".")
        )


def main_tune():

    # load base config once for global HPO settings
    with hydra.initialize(version_base=None, config_path="conf"):
        cfg = hydra.compose(config_name="config")
    
    # MLflow setup
    tracking_uri = cfg.mlflow.tracking_uri
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_hpo)

    # load from YAML path in config
    search_space = load_search_space(cfg.hpo.search_space_file)

    # Scheduler
    scheduler = ASHAScheduler(
        grace_period=cfg.hpo.scheduler.grace_period,
        reduction_factor=cfg.hpo.scheduler.reduction_factor,
        max_t=cfg.hpo.max_epochs,
    )

    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)

    resources_cfg = cfg.hpo.resources_per_trial
    # Convert to a plain dict (i.e. {"cpu": 2, "gpu": 0},)
    resources = OmegaConf.to_container(resources_cfg, resolve=True)

    # Parent MLflow run
    with mlflow.start_run(run_name="ray_tune_sweep"):

        ray.init(ignore_reinit_error=True, log_to_driver=False)

        tuner = tune.Tuner(
            tune.with_resources(
                train_with_config,
                resources=resources, 
            ),
            run_config=RunConfig(verbose=cfg.hpo.verbose),
            tune_config=tune.TuneConfig(
                metric=cfg.hpo.metric,
                mode=cfg.hpo.mode,
                scheduler=scheduler,
                num_samples=cfg.hpo.num_samples,
            ),
            param_space=search_space,
        )

        results = tuner.fit()

        best = results.get_best_result(metric=cfg.hpo.metric, 
                                        mode=cfg.hpo.mode)
        mlflow.log_params(best.config)
        mlflow.log_metric(f"best_{cfg.hpo.metric}", 
                          best.metrics[cfg.hpo.metric])


if __name__ == "__main__":
    main_tune()
