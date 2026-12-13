"""MNIST の学習を実行するスクリプト．

使い方:
    uv run python scripts/train.py
    uv run python scripts/train.py --epochs 3 --seed 2 --run-name seed2
"""

import argparse
import logging
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

from mnist_repro.config import TrainConfig, load_config
from mnist_repro.train import run_experiment


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む．TrainConfig の各項目は --項目名 で上書きできる．"""
    parser = argparse.ArgumentParser(description="MNIST の学習と評価を行う")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/default.yaml"), help="設定ファイル (YAML)"
    )
    parser.add_argument("--run-name", default=None, help="実験の名前 (省略すると実行した日時)")
    for field in fields(TrainConfig):
        option = "--" + field.name.replace("_", "-")
        if field.type is bool:
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(option, type=field.type, default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    overrides = {f.name: getattr(args, f.name) for f in fields(TrainConfig)}
    config = load_config(args.config, overrides)
    run_dir = run_experiment(config, args.run_name)
    print(f"結果を保存しました: {run_dir}")


if __name__ == "__main__":
    main()
