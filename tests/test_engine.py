import math

import pytest
import torch
from torch.optim import Adadelta
from torch.utils.data import DataLoader

from mnist_repro.data import Batch
from mnist_repro.engine import EvalResult, evaluate, train_one_epoch
from mnist_repro.model import Net

CPU = torch.device("cpu")


def test_train_one_epoch_returns_loss_of_every_batch(tiny_loader: DataLoader[Batch]) -> None:
    model = Net()
    optimizer = Adadelta(model.parameters(), lr=1.0)
    losses = train_one_epoch(model, tiny_loader, optimizer, CPU, epoch=1)
    assert len(losses) == len(tiny_loader)
    assert all(math.isfinite(loss) for loss in losses)


def test_train_one_epoch_updates_parameters(tiny_loader: DataLoader[Batch]) -> None:
    model = Net()
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = Adadelta(model.parameters(), lr=1.0)
    train_one_epoch(model, tiny_loader, optimizer, CPU, epoch=1)
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))


def test_train_one_epoch_stops_at_max_batches(tiny_loader: DataLoader[Batch]) -> None:
    model = Net()
    optimizer = Adadelta(model.parameters(), lr=1.0)
    losses = train_one_epoch(model, tiny_loader, optimizer, CPU, epoch=1, max_batches=2)
    assert len(losses) == 2


def test_evaluate_counts_all_samples(tiny_loader: DataLoader[Batch]) -> None:
    result = evaluate(Net(), tiny_loader, CPU)
    assert result.total == 32
    assert 0 <= result.correct <= result.total
    assert math.isfinite(result.loss)


def test_evaluate_does_not_change_parameters(tiny_loader: DataLoader[Batch]) -> None:
    model = Net()
    before = [p.detach().clone() for p in model.parameters()]
    evaluate(model, tiny_loader, CPU)
    assert all(torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))


def test_accuracy() -> None:
    result = EvalResult(loss=0.1, correct=3, total=4)
    assert result.accuracy == pytest.approx(0.75)
