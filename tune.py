import os                                                                                                                         

import mlflow
from omegaconf import OmegaConf

import hydra

import ray
from ray import tune
from ray.train import Checkpoint
from ray.air import session, RunConfig
from ray.tune.schedulers import ASHAScheduler
# from ray.tune import CLIReporter

import lightning.pytorch as pl
from lightning.pytorch.loggers import MLFlowLogger

from modules.core import DataConfig, ModelConfig, TrainConfig, MNISTDataModule, LitMLP
from modules.util_sys.load_yaml import (
    load_search_space,
    load_search_yaml,
    make_run_name,
    merge_base_with_ray,
)

os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"
os.environ.pop("MLFLOW_EXPERIMENT_ID", None)


def train_with_config(
    config,
    *,
    base_cfg_dict,
    search_yaml,
    mlflow_tracking_uri,
    mlflow_experiment,
    parent_run_id,
):
    # MLflow setup
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(mlflow_experiment)
    
    # generate run_name
    run_name = make_run_name(config, search_yaml)
    
    with mlflow.start_run(run_name=run_name, parent_run_id=parent_run_id) as run:
        # if parent_run_id is set but your MLflow UI needs the tag:
        # mlflow.set_tag("mlflow.parentRunId", parent_run_id)

        ##  save resolved config for this trial
        # os.makedirs("artifacts1", exist_ok=True)
        # cfg_path = os.path.join("artifacts1", "config_trial.yaml")
        # with open(cfg_path, "w") as f:
        #     f.write(OmegaConf.to_yaml(ray_config))
        # mlflow.log_artifact(cfg_path)

        mlf_logger = MLFlowLogger(
            tracking_uri=mlflow.get_tracking_uri(),
            experiment_name=run_name,
            run_id=run.info.run_id,        
        )

        base_cfg = merge_base_with_ray(base_cfg_dict, config)

        # get the data, model, and train configuration
        data_cfg  = DataConfig(**base_cfg["data"])
        model_cfg = ModelConfig(**base_cfg["model"])
        train_cfg = TrainConfig(**base_cfg["train"])

        # set the data module and model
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

    # load base config 
    with hydra.initialize(version_base=None, config_path="conf"):
        cfg = hydra.compose(config_name="config")

    # load from YAML path in config
    search_yaml = load_search_yaml(cfg.hpo.search_space_file)
    search_space = load_search_space(search_yaml)

    # hardware resources for the HPO
    base_cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    resources = OmegaConf.to_container(cfg.hpo.resources_per_trial, resolve=True)

    # MLflow setup
    tracking_uri = cfg.mlflow.tracking_uri
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_hpo)

    # TODO: improve this part, so we can select scheduler
    # Scheduler
    scheduler = ASHAScheduler(
        grace_period=cfg.hpo.scheduler.grace_period,
        reduction_factor=cfg.hpo.scheduler.reduction_factor,
        max_t=cfg.hpo.max_epochs,
    )

    # Had to remove this in order to remove an error
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)   

    # Parent MLflow run
    with mlflow.start_run(run_name=f"{cfg.mlflow.run_name}") as parent:

        ray.init(ignore_reinit_error=True, log_to_driver=False)

        trainable = tune.with_parameters(
            train_with_config,
            base_cfg_dict=base_cfg_dict,
            search_yaml=search_yaml,
            mlflow_tracking_uri=tracking_uri,
            mlflow_experiment=cfg.mlflow.experiment_hpo,
            parent_run_id=parent.info.run_id,
        )

        tuner = tune.Tuner(
            tune.with_resources(
                trainable, 
                resources=resources, 
            ),
            run_config=RunConfig(
                verbose=cfg.hpo.verbose, 
            ),
            tune_config=tune.TuneConfig(
                metric=cfg.hpo.metric,
                mode=cfg.hpo.mode,
                scheduler=scheduler,
                num_samples=cfg.hpo.num_samples,
            ),
            param_space=search_space,
        )

        try:
            results = tuner.fit()
        finally:
            ray.shutdown()

        best = results.get_best_result(metric=cfg.hpo.metric, 
                                       mode=cfg.hpo.mode)
        mlflow.log_params(best.config)
        mlflow.log_metric(f"best_{cfg.hpo.metric}", 
                          best.metrics[cfg.hpo.metric])


if __name__ == "__main__":
    main_tune()
