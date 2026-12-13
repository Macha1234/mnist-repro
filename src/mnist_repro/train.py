"""設定に従って学習と評価を行い，結果をファイルに保存する．"""

import csv
import json
import logging
import platform
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torchvision
from torch.optim import Adadelta
from torch.optim.lr_scheduler import StepLR

from mnist_repro.config import TrainConfig, save_config
from mnist_repro.data import build_dataloaders
from mnist_repro.engine import evaluate, train_one_epoch
from mnist_repro.model import Net
from mnist_repro.utils import get_git_info, select_device, set_seed

logger = logging.getLogger(__name__)


def _save_json(data: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _save_environment(device: torch.device, path: Path) -> None:
    """どのコード・どの環境で実行したかを保存する．"""
    _save_json(
        {
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "git": get_git_info(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": str(device),
        },
        path,
    )


def run_experiment(config: TrainConfig, run_name: str | None = None) -> Path:
    """学習と評価を行い，結果を output_dir/run_name/ に保存する．

    保存するファイル:
        config.yaml: 使った設定
        environment.json: Git のコミット，ライブラリのバージョン，デバイス
        metrics.json: エポックごとの損失と正解率
        train_batch_loss.csv: バッチごとの学習の損失
        train.log: 実行中のログ

    Args:
        config: 学習の設定．
        run_name: 実験の名前．None のときは実行した日時を使う．

    Returns:
        結果を保存したディレクトリ．
    """
    run_name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(config.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    package_logger = logging.getLogger("mnist_repro")
    file_handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    package_logger.addHandler(file_handler)
    package_logger.setLevel(logging.INFO)
    try:
        _run(config, run_name, run_dir)
    finally:
        package_logger.removeHandler(file_handler)
        file_handler.close()
    return run_dir


def _run(config: TrainConfig, run_name: str, run_dir: Path) -> None:
    set_seed(config.seed)
    device = select_device(config.use_accel)
    save_config(config, run_dir / "config.yaml")
    _save_environment(device, run_dir / "environment.json")
    logger.info("run_dir=%s device=%s", run_dir, device)

    train_loader, test_loader = build_dataloaders(config, device)
    model = Net().to(device)
    optimizer = Adadelta(model.parameters(), lr=config.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=config.gamma)

    epochs = 1 if config.dry_run else config.epochs
    max_batches = 1 if config.dry_run else None
    history: list[dict[str, float | int]] = []

    with (run_dir / "train_batch_loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "batch", "loss"])

        for epoch in range(1, epochs + 1):
            lr = float(scheduler.get_last_lr()[0])
            batch_losses = train_one_epoch(
                model, train_loader, optimizer, device, epoch, config.log_interval, max_batches
            )
            result = evaluate(model, test_loader, device)
            scheduler.step()

            writer.writerows((epoch, i, loss) for i, loss in enumerate(batch_losses))
            history.append(
                {
                    "epoch": epoch,
                    "lr": lr,
                    "train_loss": mean(batch_losses),
                    "test_loss": result.loss,
                    "test_accuracy": result.accuracy,
                    "test_correct": result.correct,
                    "test_total": result.total,
                }
            )
            # 途中で止まっても結果が残るように，エポックごとに保存する
            _save_json({"final": history[-1], "epochs": history}, run_dir / "metrics.json")
            logger.info(
                "epoch %d test_loss=%.4f test_accuracy=%d/%d (%.2f%%)",
                epoch,
                result.loss,
                result.correct,
                result.total,
                100 * result.accuracy,
            )

    if config.save_model:
        model_path = Path(config.model_dir) / f"{run_name}.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_path)
        logger.info("model saved to %s", model_path)
