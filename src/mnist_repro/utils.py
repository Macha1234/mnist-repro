"""シードの固定，デバイスの選択など，実験の再現性に関する関数．"""

import random
import subprocess

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Python，NumPy，PyTorch の乱数シードを固定する．"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(use_accel: bool) -> torch.device:
    """計算に使うデバイスを選ぶ．

    Args:
        use_accel: True のとき，GPU (CUDA / MPS など) が使えればそれを使う．

    Returns:
        GPU を使うときはそのデバイス，それ以外は CPU．
    """
    if use_accel and torch.accelerator.is_available():
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is not None:
            return accelerator
    return torch.device("cpu")


def _run_git(*args: str) -> str | None:
    """git コマンドを実行して出力を返す．失敗したときは None を返す．"""
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip()


def get_git_info() -> dict[str, str | bool | None]:
    """今のコミットのハッシュと，コミットしていない変更があるかどうかを返す．

    Git で管理されていない場所で実行したときは，どちらも None になる．
    """
    commit = _run_git("rev-parse", "HEAD")
    status = _run_git("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else status != ""}
