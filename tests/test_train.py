import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from mnist_repro import train
from mnist_repro.config import TrainConfig, load_config
from mnist_repro.data import Batch


@pytest.fixture
def config(
    tmp_path: Path, tiny_loader: DataLoader[Batch], monkeypatch: pytest.MonkeyPatch
) -> TrainConfig:
    """結果を tmp_path に保存する設定．MNIST の代わりに tiny_loader を使うようにする．"""

    def fake_build_dataloaders(
        config: TrainConfig, device: torch.device
    ) -> tuple[DataLoader[Batch], DataLoader[Batch]]:
        return tiny_loader, tiny_loader

    monkeypatch.setattr(train, "build_dataloaders", fake_build_dataloaders)
    return TrainConfig(
        epochs=2,
        use_accel=False,
        output_dir=str(tmp_path / "outputs"),
        model_dir=str(tmp_path / "models"),
    )


def test_run_experiment_saves_all_outputs(config: TrainConfig, tmp_path: Path) -> None:
    run_dir = train.run_experiment(config, run_name="test")

    assert run_dir == tmp_path / "outputs" / "test"
    for name in ("config.yaml", "environment.json", "metrics.json", "train_batch_loss.csv"):
        assert (run_dir / name).is_file()
    assert "epoch 2" in (run_dir / "train.log").read_text(encoding="utf-8")
    assert (tmp_path / "models" / "test.pt").is_file()

    # 保存された設定を読み直すと，実行に使った設定と同じになる
    assert load_config(run_dir / "config.yaml") == config

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert [e["epoch"] for e in metrics["epochs"]] == [1, 2]
    assert metrics["final"] == metrics["epochs"][-1]

    # ヘッダ 1 行 + (4 バッチ x 2 エポック)
    csv_lines = (run_dir / "train_batch_loss.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_lines) == 1 + 4 * 2


def test_same_seed_gives_same_metrics(config: TrainConfig) -> None:
    run_a = train.run_experiment(config, run_name="a")
    run_b = train.run_experiment(config, run_name="b")
    assert (run_a / "metrics.json").read_text() == (run_b / "metrics.json").read_text()


def test_dry_run_runs_one_batch_of_one_epoch(config: TrainConfig) -> None:
    dry_config = TrainConfig(
        dry_run=True,
        save_model=False,
        use_accel=False,
        output_dir=config.output_dir,
        model_dir=config.model_dir,
    )
    run_dir = train.run_experiment(dry_config, run_name="dry")

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["epochs"]) == 1
    csv_lines = (run_dir / "train_batch_loss.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_lines) == 1 + 1
    assert not Path(dry_config.model_dir).exists()


def test_existing_run_name_is_not_overwritten(config: TrainConfig) -> None:
    train.run_experiment(config, run_name="same")
    with pytest.raises(FileExistsError):
        train.run_experiment(config, run_name="same")
