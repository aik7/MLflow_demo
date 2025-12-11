from dataclasses import dataclass
import os

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import lightning.pytorch as pl


# -------------------------
# Config dataclasses
# -------------------------
@dataclass
class DataConfig:
    name: str
    root: str
    batch_size: int
    num_workers: int
    pin_memory: bool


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
# Data module
# -------------------------
class MNISTDataModule(pl.LightningDataModule):
    def __init__(self, cfg: DataConfig):
        super().__init__()
        self.cfg = cfg
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )

    def prepare_data(self):
        datasets.MNIST(self.cfg.root, train=True, download=True)
        datasets.MNIST(self.cfg.root, train=False, download=True)

    def setup(self, stage=None):
        self.mnist_train = datasets.MNIST(
            self.cfg.root, train=True, transform=self.transform
        )
        self.mnist_val = datasets.MNIST(
            self.cfg.root, train=False, transform=self.transform
        )

    def train_dataloader(self):
        return DataLoader(
            self.mnist_train,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
        )

    def val_dataloader(self):
        return DataLoader(
            self.mnist_val,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
        )


# -------------------------
# Lightning model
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
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams["lr"],
            weight_decay=self.hparams["weight_decay"],
        )
        return optimizer
