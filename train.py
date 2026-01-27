import os

import mlflow
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import MLFlowLogger

from hydra import main as hydra_main
from omegaconf import OmegaConf

from src.util_data.load_data import DataConfig, build_datamodule
from src.util_model.model_train import ModelConfig, TrainConfig, build_model
from src.amsc_mlflow_auth import enable_amsc_x_api_key

# Globally enable system metrics monitoring
mlflow.config.enable_system_metrics_logging()


# def enable_amsc_x_api_key():

#     import mlflow.utils.rest_utils as rest_utils

#     api_key = os.environ.get("AMSC_MLFLOW_API_KEY")
#     print("api key", api_key)

#     if not api_key:
#         return  # silently skip if not running on AmSC

#     _orig = rest_utils.http_request

#     def patched(host_creds, endpoint, method, *args, **kwargs):
#         headers = dict(kwargs.get("headers") or kwargs.get("extra_headers") or {})
#         headers["X-Api-Key"] = api_key

#         if "headers" in kwargs and kwargs["headers"] is not None:
#             kwargs["headers"] = headers
#         else:
#             kwargs["extra_headers"] = headers

#         return _orig(host_creds, endpoint, method, *args, **kwargs)

#     rest_utils.http_request = patched
    
    
@hydra_main(version_base=None, config_path="conf", config_name="config")
def main(cfg):

    enable_amsc_x_api_key()
    
    # ------------------- MLflow setup -------------------
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        cfg.mlflow.tracking_uri,
    )
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(cfg.mlflow.experiment_train)

    # ------------------- Build configs -------------------
    data_cfg  = DataConfig(**cfg.data)
    model_cfg = ModelConfig(**cfg.model)
    train_cfg = TrainConfig(**cfg.train)

    # ------------------- Start MLflow run -------------------
    with mlflow.start_run(
        run_name=f"{cfg.model.name}_lr={model_cfg.lr}_bs={data_cfg.batch_size}"):

        # set up Lightning logger bound to current MLflow run
        mlf_logger = MLFlowLogger(
            experiment_name=cfg.mlflow.experiment_train,
            tracking_uri=mlflow.get_tracking_uri(),
            run_id=mlflow.active_run().info.run_id,
        )

        # build data + model
        dm = build_datamodule(data_cfg)
        model = build_model(model_cfg)

        # trainer
        trainer = Trainer(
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


if __name__ == "__main__":
    main()
