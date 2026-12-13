# mnist-repro

PyTorch 公式の [MNIST example](https://github.com/pytorch/examples/tree/main/mnist)
(`mnist/main.py`) を，再現性のある実験プロジェクトとして書き直したものです．
モデルの構造，オプティマイザ，ハイパーパラメータのデフォルト値は元のコードと同じです．

東京農工大学大学院「人工知能応用特論Ⅰ」の期末レポートとして作成しました．

## 元のコード

- リポジトリ: https://github.com/pytorch/examples
- ファイル: [`mnist/main.py`](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py)
  (コミット `acc295d` の時点のもの)
- ライセンス: BSD 3-Clause (このリポジトリの `LICENSE` は元のリポジトリのものです)

## 元のコードからの変更点

| 項目 | 元のコード | このリポジトリ |
| --- | --- | --- |
| パッケージ管理 | `requirements.txt` (バージョン指定なし) | `uv` (`pyproject.toml` と `uv.lock`) |
| 構成 | `main.py` 1 ファイル | `src/mnist_repro/` に役割ごとに分割 |
| 型ヒント | なし | すべての関数に付け，`mypy --strict` で確認 |
| テスト | なし | `pytest` (`tests/`) |
| ハイパーパラメータ | コマンドライン引数のみ．記録は残らない | `configs/default.yaml` で管理し，実行ごとに使った設定を保存 |
| 実験結果 | `print` で表示するだけ | 実行ごとに `outputs/<実験名>/` に保存 |
| 乱数シード | `torch.manual_seed` のみ | Python，NumPy，PyTorch，DataLoader のシャッフルを固定 |
| データの場所 | `../data` (プロジェクトの外) | `data/` (プロジェクトの中) |
| モデルの保存先 | 実行したディレクトリに `mnist_cnn.pt` | `models/<実験名>.pt` |
| 学習データのシャッフル | GPU を使うときだけ | 常にシャッフルする |
| コードの整形 | なし | `ruff` |

## セットアップ

[uv](https://docs.astral.sh/uv/) が必要です．

```bash
git clone https://github.com/Macha1234/mnist-repro.git
cd mnist-repro
uv sync
```

MNIST は最初の実行のときに `data/` に自動でダウンロードされます．

## 実行方法

```bash
# configs/default.yaml の設定で学習 (14 エポック)
uv run python scripts/train.py

# 設定の一部をコマンドラインで上書きする
uv run python scripts/train.py --epochs 3 --seed 2 --run-name seed2

# 1 エポック・1 バッチだけ実行して動作確認する
uv run python scripts/train.py --dry-run
```

`configs/default.yaml` にある項目は，すべて `--項目名` で上書きできます
(例: `batch_size` は `--batch-size`，`use_accel` を無効にするときは `--no-use-accel`)．

## 保存される実験結果

1 回実行するごとに `outputs/<実験名>/` が作られ，以下のファイルが保存されます．
`--run-name` を省略すると，実験名は実行した日時 (例: `20261213-183000`) になります．

| ファイル | 内容 |
| --- | --- |
| `config.yaml` | 使ったハイパーパラメータとシード |
| `environment.json` | Git のコミット，Python・PyTorch のバージョン，使ったデバイス |
| `metrics.json` | エポックごとの学習損失・評価損失・正解率 |
| `train_batch_loss.csv` | バッチごとの学習損失 |
| `train.log` | 実行中のログ |

学習済みモデルは `models/<実験名>.pt` に保存されます．
保存された `config.yaml` を `--config` に渡すと，同じ設定でもう一度実行できます．

```bash
uv run python scripts/train.py --config outputs/seed2/config.yaml --run-name seed2-again
```

## テストとコードのチェック

```bash
uv run pytest          # テスト
uv run ruff check      # lint
uv run ruff format     # 整形
uv run mypy            # 型チェック
```

テストでは MNIST の代わりに小さい乱数データを使うので，データのダウンロードは不要です．

## ディレクトリ構成

```
mnist-repro/
├── configs/
│   └── default.yaml        # 学習の設定
├── data/                   # MNIST (Git の管理外)
├── models/                 # 学習済みモデル (Git の管理外)
├── outputs/                # 実験結果 (Git の管理外)
├── scripts/
│   └── train.py            # 学習を実行するスクリプト
├── src/mnist_repro/
│   ├── config.py           # 設定の定義と YAML の読み書き
│   ├── data.py             # DataLoader の作成
│   ├── model.py            # CNN モデル
│   ├── engine.py           # 1 エポックの学習と評価
│   ├── train.py            # 学習全体の流れと結果の保存
│   └── utils.py            # シードの固定，デバイスの選択
├── tests/                  # pytest のテスト
├── pyproject.toml
└── uv.lock
```
