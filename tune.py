import os                                                                                                                         
import yaml

import mlflow
from omegaconf import OmegaConf

import hydra

import ray
from ray import tune
from ray.train import Checkpoint
from ray.air import session, RunConfig
from ray.tune.schedulers import ASHAScheduler
from ray.tune import CLIReporter

import lightning.pytorch as pl
from lightning.pytorch.loggers import MLFlowLogger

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


def train_with_config(ray_config, mlflow_tracking_uri, mlflow_experiment, parent_run_id):

    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(mlflow_experiment)

    # TODO: avoid this hard coding, push it to config?
    run_name = f"train_lr={ray_config['lr']:.2e}_bs={ray_config['batch_size']}"

    with mlflow.start_run(run_name=run_name, parent_run_id=parent_run_id) as run:
        # (Optional) if parent_run_id is set but your MLflow UI needs the tag:
        mlflow.set_tag("mlflow.parentRunId", parent_run_id)

        # save resolved config for this trial
        os.makedirs("artifacts1", exist_ok=True)
        cfg_path = os.path.join("artifacts1", "config_trial.yaml")
        with open(cfg_path, "w") as f:
            f.write(OmegaConf.to_yaml(ray_config))
        mlflow.log_artifact(cfg_path)

        mlf_logger = MLFlowLogger(
            tracking_uri=mlflow.get_tracking_uri(),
            run_id=run.info.run_id,          # <-- attach Lightning to THIS run
            experiment_name=run_name,
        )

        # load base config via Hydra programmatically
        with hydra.initialize(version_base=None, config_path="conf"):
            base_cfg = hydra.compose(config_name="config")

        # get the data, model, and train configuration
        data_cfg = DataConfig(**base_cfg.data)
        model_cfg = ModelConfig(**base_cfg.model)
        train_cfg = TrainConfig(**base_cfg.train)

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

    # TODO: improve this part, so we can select scheduler
    # Scheduler
    scheduler = ASHAScheduler(
        grace_period=cfg.hpo.scheduler.grace_period,
        reduction_factor=cfg.hpo.scheduler.reduction_factor,
        max_t=cfg.hpo.max_epochs,
    )

    # Had to remove this in order to remove an error
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)

    # hardware resources for the HPO
    resources_cfg = cfg.hpo.resources_per_trial
    resources = OmegaConf.to_container(resources_cfg, resolve=True)

    # Parent MLflow run
    with mlflow.start_run(run_name="ray_tune_sweep") as parent:
        parent_run_id = parent.info.run_id
        ray.init(ignore_reinit_error=True, log_to_driver=False)

        trainable = tune.with_parameters(
            train_with_config,
            mlflow_tracking_uri=tracking_uri,
            mlflow_experiment=cfg.mlflow.experiment_hpo,
            parent_run_id=parent_run_id,
        )

        # reporter = CLIReporter(
        #     metric_columns=["val_loss"],
        #     parameter_columns={
        #         "lr": lambda v: f"{v:.2e}",  # this seems not working
        #         "batch_size": lambda v: str(v),
        #     },
        # )

        tuner = tune.Tuner(
            tune.with_resources(
                trainable, 
                resources=resources, 
            ),
            run_config=RunConfig(
                verbose=cfg.hpo.verbose, 
                # progress_reporter=reporter,
            ),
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
