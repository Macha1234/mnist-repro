"""MNIST の DataLoader を作る．"""

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from mnist_repro.config import TrainConfig

# MNIST の学習データ全体の平均と標準偏差
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

Batch = tuple[Tensor, Tensor]


def build_dataloaders(
    config: TrainConfig, device: torch.device
) -> tuple[DataLoader[Batch], DataLoader[Batch]]:
    """学習用と評価用の DataLoader を作る．データがなければ data_dir にダウンロードする．

    Args:
        config: 学習の設定．
        device: 学習に使うデバイス．CPU 以外のときは読み込み用のワーカーを使う．

    Returns:
        (学習用 DataLoader, 評価用 DataLoader)
    """
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    )
    train_set = datasets.MNIST(config.data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(config.data_dir, train=False, download=True, transform=transform)

    use_workers = device.type != "cpu"
    num_workers = 1 if use_workers else 0
    pin_memory = device.type == "cuda"
    # シャッフルの順番もシードで決まるようにする
    generator = torch.Generator().manual_seed(config.seed)

    train_loader: DataLoader[Batch] = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        persistent_workers=use_workers,
        pin_memory=pin_memory,
    )
    test_loader: DataLoader[Batch] = DataLoader(
        test_set,
        batch_size=config.test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=use_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader
