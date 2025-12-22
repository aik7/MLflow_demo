import os
from pathlib import Path 
import yaml
import mlflow
from omegaconf import DictConfig, OmegaConf
import hydra
import ray
from ray import tune
from ray.tune import Tuner
from ray.air import session, RunConfig
from ray.tune.search.optuna import OptunaSearch

import pytorch_lightning as pl
from pytorch_lightning.loggers import MLFlowLogger

from src.util_sys.load_yaml import (
    load_search_space,
    get_nested,
    load_search_yaml,
    make_run_name,
    merge_base_with_ray,
)


def train_lightning_tune(config, base_cfg_dict):
    """
    Runs ONE Ray Tune trial.
    `config` comes from Ray Tune search space (trial hyperparams).
    `base_cfg_dict` is the resolved Hydra config for dataset/model, etc.
    """

    # --- build MLflow logger (one MLflow run per trial) ---
    mlf = MLFlowLogger(
        experiment_name=base_cfg_dict["experiment_name"],
        tracking_uri=base_cfg_dict["mlflow"]["tracking_uri"],
        run_name=base_cfg_dict["run_name"],  # we set a nice name outside
        tags={
            "dataset": base_cfg_dict["data"]["name"],
            "model": base_cfg_dict["model"]["name"],
            "ray_trial_id": session.get_trial_id(),
        },
    )

    # Log params (Lightning logger logs some, but it’s good to explicitly log all)
    # MLFlowLogger exposes its run_id after first log; easiest is use mlflow directly too:
    mlflow.set_tracking_uri(base_cfg_dict["mlflow"]["tracking_uri"])
    mlflow.set_experiment(base_cfg_dict["experiment_name"])

    # --- build your datamodule & model from base_cfg_dict + trial config ---
    # Example: merge hyperparams into model/data cfg:
    merged = dict(base_cfg_dict)
    merged["hparams"] = dict(config)

    # placeholder:
    dm = None
    model = None

    base_cfg_dict = OmegaConf.to_container(config, resolve=True) 

    default_max_epochs = (
        getattr(config, "trainer", None).max_epochs
        if getattr(config, "trainer", None) is not None and hasattr(config.trainer, "max_epochs")
        else get_nested(base_cfg_dict, "trainer.max_epochs", 10)
    )

    trainer = pl.Trainer(
        max_epochs=config.get("max_epochs", default_max_epochs),
        logger=mlf,
        enable_checkpointing=True,
        enable_progress_bar=False,
    )

    # trainer.fit(model, datamodule=dm)
    # val_loss = trainer.callback_metrics["val_loss"].item()

    # --- report to Ray Tune ---
    # tune.report(val_loss=val_loss)
    tune.report(val_loss=0.123)  # replace


def run_tune(cfg: DictConfig, data_name: str, model_name: str):
   
    
    base_cfg = OmegaConf.to_container(cfg, resolve=True)

    # Ensure data/model identity is stored
    base_cfg["data"]["name"] = data_name
    base_cfg["model"]["name"] = model_name

    # nice base run name per pair (actual trial runs will differ)
    base_cfg["run_name"] = f"{data_name}__{model_name}"

    # resources
    resources = OmegaConf.to_container(cfg.hpo.resources_per_trial, resolve=True)

    # load from YAML path in config
    search_space = load_search_space(cfg.hpo.search_space_file)

    # Ray Tune search space from Hydra (simple interpreter)
    # Here’s a minimal mapping for loguniform/choice:
    # ps = cfg.hpo.search_space

    # param_space = {}
    # for k, v in ps.items():
    #     if "choice" in v:
    #         param_space[k] = tune.choice(v["choice"])
    #     elif "loguniform" in v:
    #         lo, hi = v["loguniform"]
    #         param_space[k] = tune.loguniform(lo, hi)
    #     else:
    #         param_space[k] = v  # literal fallback

    
    algo = OptunaSearch(metric=cfg.hpo.metric, mode=cfg.hpo.mode)

    tuner = Tuner(
        tune.with_resources(
            tune.with_parameters(train_lightning_tune, base_cfg_dict=base_cfg),
            resources=resources,  # MUST be a plain dict
        ),
        tune_config=tune.TuneConfig(
            metric=cfg.hpo.metric,
            mode=cfg.hpo.mode,
            num_samples=cfg.hpo.num_samples,
            search_alg=algo,
        ),
        run_config=RunConfig(
            name=f"tune__{data_name}__{model_name}",
            verbose=0,
        ),
        param_space=search_space,
    )

    results = tuner.fit()
    return results


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    ray.init(ignore_reinit_error=True)

    # loop combos (or use Hydra multirun instead)
    for d in cfg.sweep.data_list:
        for m in cfg.sweep.model_list:
            run_tune(cfg, data_name=d, model_name=m)

    ray.shutdown()

if __name__ == "__main__":
    main()