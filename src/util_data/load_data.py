# data_loader.py
from dataclasses import dataclass
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import lightning.pytorch as pl


# -------------------------
# Data config
# -------------------------
@dataclass
class DataConfig:
    name: str
    root: str
    batch_size: int
    num_workers: int
    pin_memory: bool


# -------------------------
# MNIST DataModule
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
        self.train_set = datasets.MNIST(
            self.cfg.root, train=True, transform=self.transform
        )
        self.val_set = datasets.MNIST(
            self.cfg.root, train=False, transform=self.transform
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
        )

    def test_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
        )

# -------------------------
# Data factory
# -------------------------
def build_datamodule(cfg: DataConfig) -> pl.LightningDataModule:
    if cfg.name.lower() == "mnist":
        return MNISTDataModule(cfg)
    # elif cfg.name == "cifar10":
    #     return CIFAR10DataModule(cfg)
    else:
        raise ValueError(f"Unknown dataset: {cfg.name}")
