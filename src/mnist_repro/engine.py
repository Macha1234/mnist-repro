"""1 エポック分の学習と，評価データでの評価．"""

import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from mnist_repro.data import Batch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalResult:
    """評価の結果．"""

    loss: float  # 1 サンプルあたりの平均損失
    correct: int  # 正解した数
    total: int  # 評価したサンプルの数

    @property
    def accuracy(self) -> float:
        """正解率 (0 から 1)．"""
        return self.correct / self.total


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Batch],
    optimizer: Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 10,
    max_batches: int | None = None,
) -> list[float]:
    """モデルを 1 エポック学習する．

    Args:
        model: 学習するモデル．
        loader: 学習データの DataLoader．
        optimizer: オプティマイザ．
        device: 計算に使うデバイス．
        epoch: 今のエポック番号 (ログに出すだけ)．
        log_interval: 何バッチごとにログを出すか．
        max_batches: 指定すると，そのバッチ数で打ち切る (動作確認用)．

    Returns:
        各バッチの損失のリスト．
    """
    model.train()
    batch_losses: list[float] = []
    for batch_idx, (data, target) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = F.nll_loss(model(data), target)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()

        batch_losses.append(loss.item())
        if batch_idx % log_interval == 0:
            logger.info(
                "epoch %d [%d/%d] train_loss=%.6f", epoch, batch_idx, len(loader), batch_losses[-1]
            )
    return batch_losses


def evaluate(model: nn.Module, loader: DataLoader[Batch], device: torch.device) -> EvalResult:
    """モデルを評価し，平均損失と正解数を返す．"""
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss_sum += F.nll_loss(output, target, reduction="sum").item()
            correct += int((output.argmax(dim=1) == target).sum().item())
            total += len(target)
    return EvalResult(loss=loss_sum / total, correct=correct, total=total)
