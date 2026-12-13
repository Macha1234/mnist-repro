"""MNIST 用の CNN モデル．"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

NUM_CLASSES = 10
# 28x28 の画像が conv 2 回 (3x3, padding なし) と 2x2 の max pooling を通ると
# 64 チャネル x 12 x 12 = 9216 次元になる
FLATTENED_FEATURES = 64 * 12 * 12


class Net(nn.Module):
    """畳み込み 2 層 + 全結合 2 層の CNN．元の example の Net と同じ構造．"""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(FLATTENED_FEATURES, 128)
        self.fc2 = nn.Linear(128, NUM_CLASSES)

    def forward(self, x: Tensor) -> Tensor:
        """画像からクラスごとの対数確率を計算する．

        Args:
            x: 形状 (N, 1, 28, 28) の画像．

        Returns:
            形状 (N, 10) の対数確率 (log_softmax の出力)．
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)
