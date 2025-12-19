# model_train.py
from dataclasses import dataclass
import torch
from torch import nn
import lightning.pytorch as pl


# -------------------------
# Model config
# -------------------------
@dataclass
class ModelConfig:
    name: str
    input_dim: int
    hidden_dim: int
    num_layers: int
    num_classes: int
    lr: float
    weight_decay: float
    dropout: float

@dataclass
class TrainConfig:
    max_epochs: int
    gpus: int
    precision: int
    log_every_n_steps: int
    deterministic: bool
    gradient_clip_val: float
    val_check_interval: float
    fast_dev_run: bool
    
# -------------------------
# MLP model
# -------------------------
class LitMLP(pl.LightningModule):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.save_hyperparameters(cfg.__dict__)

        layers = []
        in_dim = cfg.input_dim
        for _ in range(cfg.num_layers):
            layers.append(nn.Linear(in_dim, cfg.hidden_dim))
            layers.append(nn.ReLU())
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            in_dim = cfg.hidden_dim
        layers.append(nn.Linear(in_dim, cfg.num_classes))

        self.net = nn.Sequential(*layers)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams["lr"],
            weight_decay=self.hparams["weight_decay"],
        )


# -------------------------
# Model factory
# -------------------------
def build_model(cfg: ModelConfig) -> pl.LightningModule:
    if cfg.name.lower() == "mlp":
        return LitMLP(cfg)
    else:
        raise ValueError(f"Unknown model: {cfg.name}")
