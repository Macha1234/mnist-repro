"""実験設定 (ハイパーパラメータ) の定義と，YAML ファイルの読み書き．"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainConfig:
    """学習の設定．デフォルト値は元の PyTorch MNIST example と同じ．"""

    batch_size: int = 64
    test_batch_size: int = 1000
    epochs: int = 14
    lr: float = 1.0
    gamma: float = 0.7
    seed: int = 1
    log_interval: int = 10
    use_accel: bool = True
    dry_run: bool = False
    save_model: bool = True
    data_dir: str = "data"
    output_dir: str = "outputs"
    model_dir: str = "models"

    def __post_init__(self) -> None:
        for name in ("batch_size", "test_batch_size", "epochs", "log_interval"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} は 1 以上にしてください: {getattr(self, name)}")
        if self.lr <= 0:
            raise ValueError(f"lr は正の値にしてください: {self.lr}")


def _check_type(name: str, value: Any, expected: type) -> Any:
    """value が expected 型かを確認する．float の項目に int が来たときだけ変換する．"""
    if expected is float and type(value) is int:
        return float(value)
    if type(value) is not expected:
        raise TypeError(
            f"{name} は {expected.__name__} 型にしてください: {value!r} ({type(value).__name__})"
        )
    return value


def make_config(values: Mapping[str, Any]) -> TrainConfig:
    """辞書から TrainConfig を作る．知らないキーや型の違う値があればエラーにする．"""
    field_types = {f.name: f.type for f in fields(TrainConfig)}
    unknown = set(values) - set(field_types)
    if unknown:
        raise ValueError(f"設定にないキーがあります: {sorted(unknown)}")
    checked = {
        name: _check_type(name, value, field_types[name])  # type: ignore[arg-type]
        for name, value in values.items()
    }
    return TrainConfig(**checked)


def load_config(
    path: Path | None = None, overrides: Mapping[str, Any] | None = None
) -> TrainConfig:
    """YAML ファイルから設定を読み込む．

    Args:
        path: YAML ファイルのパス．None のときはデフォルト値を使う．
        overrides: YAML の値を上書きする値．値が None のキーは無視する．

    Returns:
        読み込んだ設定．
    """
    values: dict[str, Any] = {}
    if path is not None:
        with path.open(encoding="utf-8") as f:
            values.update(yaml.safe_load(f) or {})
    if overrides is not None:
        values.update({k: v for k, v in overrides.items() if v is not None})
    return make_config(values)


def save_config(config: TrainConfig, path: Path) -> None:
    """設定を YAML ファイルに保存する．"""
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(config), f, sort_keys=False)
