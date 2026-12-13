from pathlib import Path
from typing import Any

import pytest

from mnist_repro.config import TrainConfig, load_config, make_config, save_config

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "default.yaml"


def test_default_yaml_matches_dataclass_defaults() -> None:
    assert load_config(DEFAULT_CONFIG_PATH) == TrainConfig()


def test_load_config_without_file_uses_defaults() -> None:
    assert load_config() == TrainConfig()


def test_overrides_replace_yaml_values() -> None:
    config = load_config(DEFAULT_CONFIG_PATH, {"epochs": 3, "seed": None})
    assert config.epochs == 3
    # 値が None の上書きは無視される
    assert config.seed == TrainConfig().seed


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    config = TrainConfig(epochs=2, lr=0.5, dry_run=True)
    path = tmp_path / "config.yaml"
    save_config(config, path)
    assert load_config(path) == config


def test_int_is_accepted_for_float_field() -> None:
    config = make_config({"lr": 1})
    assert config.lr == 1.0
    assert isinstance(config.lr, float)


def test_unknown_key_raises() -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        make_config({"learning_rate": 0.1})


@pytest.mark.parametrize(
    "values",
    [
        {"epochs": "3"},
        {"epochs": 1.5},
        {"batch_size": True},
        {"use_accel": 1},
    ],
)
def test_wrong_type_raises(values: dict[str, Any]) -> None:
    with pytest.raises(TypeError):
        make_config(values)


@pytest.mark.parametrize(
    "values",
    [
        {"batch_size": 0},
        {"epochs": -1},
        {"lr": 0.0},
    ],
)
def test_invalid_value_raises(values: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_config(values)
