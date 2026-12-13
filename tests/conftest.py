"""テストで共通して使うフィクスチャ．"""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mnist_repro.data import Batch


@pytest.fixture
def tiny_loader() -> DataLoader[Batch]:
    """MNIST と同じ形の乱数データ 32 枚 (バッチサイズ 8) を返す DataLoader．

    本物の MNIST をダウンロードせずにテストするために使う．
    """
    generator = torch.Generator().manual_seed(0)
    images = torch.randn(32, 1, 28, 28, generator=generator)
    labels = torch.randint(0, 10, (32,), generator=generator)
    return DataLoader(TensorDataset(images, labels), batch_size=8)  # type: ignore[arg-type]
