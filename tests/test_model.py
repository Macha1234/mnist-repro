import pytest
import torch

from mnist_repro.model import NUM_CLASSES, Net


@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_output_shape(batch_size: int) -> None:
    model = Net()
    output = model(torch.randn(batch_size, 1, 28, 28))
    assert output.shape == (batch_size, NUM_CLASSES)


def test_output_is_log_probability() -> None:
    model = Net().eval()
    output = model(torch.randn(4, 1, 28, 28))
    # 対数確率なので，exp を取ってクラス方向に足すと 1 になる
    assert torch.allclose(output.exp().sum(dim=1), torch.ones(4), atol=1e-5)


def test_eval_mode_is_deterministic() -> None:
    model = Net().eval()
    x = torch.randn(4, 1, 28, 28)
    # eval モードでは dropout が効かないので，同じ入力には同じ出力が返る
    assert torch.equal(model(x), model(x))
