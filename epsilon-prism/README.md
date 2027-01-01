<div align="center">

# Epsilon-Prism

**Riichi Mahjong AI**

人の牌譜を使わず、自己対戦だけで打ち方を育てる麻雀AI。四人打ちと三人打ちに対応。

[![Java 21](https://img.shields.io/badge/Java-21-ED8B00?logo=openjdk&logoColor=white)](https://openjdk.org/projects/jdk/21/)
[![DJL / PyTorch](https://img.shields.io/badge/DJL-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://djl.ai/)
[![Parameters: 9.40M](https://img.shields.io/badge/Parameters-9.40M-7c3aed)](../README.md#epsilon-シリーズ)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](../LICENSE)

</div>

## ビルド

[共通の手順](../BUILDING.md)でビルドします。学習には、LinuxとGPUが要ります。AMDのGPUでは`-Pnative-hip`、NVIDIAのGPUでは`-Pcuda,native-cuda`を付けて、専用のカーネルを組み込みます。以下のコマンドは、リポジトリのルートで実行します。

```bash
jar=epsilon-prism/target/epsilon-prism-1.0-SNAPSHOT-all.jar
```

## 学習済みモデルで打つ

学習済みのモデルは[Releases](https://github.com/KoutaChan/Epsilon/releases)から取り、zipを`models`に展開します。v2・v3・v4のどれも、同じ形のディレクトリです。

```text
models/epsilon-prism-v4.0-balance/
├─ policy.json
└─ m0/
   ├─ model.json
   └─ weights.bin
```

このディレクトリを渡すと、CPUだけで打てます。次の例は、モデルを1席、規則で打つ相手を残りの席に置き、席を入れ替えながら16個の牌山を打って、順位を表にします。四人打ちか三人打ちかは、モデルから読みます。

```bash
java -jar $jar evaluate --model models/epsilon-prism-v4.0-balance --opponent heuristic --walls 16
```

初めて動かすときは、PyTorchのライブラリーを自動で取ります。大きさは、CPU用が約0.2GB、NVIDIA用が約4GB、AMD用が約6GBです。

## 学習

学習のディレクトリを決めて設定を作り、学習を始めます。白紙から、自己対戦だけで学びます。

```bash
java -jar $jar settings create --run runs/prism
java -jar $jar train --run runs/prism
```

既定では、四人打ちの平均順位を良くするように学びます。設定を作るときに、次のように選べます。

| 学び方 | `settings create`に付ける物 |
| --- | --- |
| 天鳳の段位ポイント（四人打ち、ラスを避ける） | `--preset tenhou` |
| 1位を重く見る順位点（四人打ち） | `--preset first-place` |
| ほかの順位点（四人打ち） | `--set reward.unit=POINTS --set "reward.points=[45,5,-15,-35]"` |
| 三人打ちの平均順位 | `--set variant=TENHOU_3P` |
| 三人打ちの段位ポイント | `--set variant=TENHOU_3P --set reward.unit=TENHOU_PT --set "reward.points=[135,0,-135]"` |
| 並べるネットワークの本数（既定は3） | `--set network.networks=1` |
| 使うGPU | `--set "machine.gpus=[0,1]"` |
| 別の学習の続きから始める | `--set start=runs/other` |

止めるときはCtrl+Cを押すか、別の端末で`control stop`を実行します。別の端末では、先に上の`jar=…`の行を実行してください。どちらの止め方でも、状態を保存してから終わります。`train`が終わった後に同じコマンドを実行すると、続きから再開できます。時間を決めて学ぶときは`--minutes`を付けます。

```bash
java -jar $jar status --run runs/prism
java -jar $jar control stop --run runs/prism
java -jar $jar train --run runs/prism --minutes 60
```

学習した方策は、区切りごとに番号を付けて`runs/prism/snapshots`に残します。始めの短い区切りの方策は、新しい8個だけを残します。区切りの途中で止めたときは、続きから学ぶための状態だけを保存するので、いちばん新しい方策は、最後の区切りの物です。学習の様子は`runs/prism/logs`のログで見られます。

学習率や使うGPUなどは、途中で変えられます。変更は、次に学習を始めたときから効きます。学習中なら、`control restart`で保存して止め、動いていた`train`が終わってから、もう一度始めます。

```bash
java -jar $jar settings change --run runs/prism --change "machine.gpus=[0,1]" --reason "Add the second GPU"
java -jar $jar control restart --run runs/prism
java -jar $jar train --run runs/prism
```

## 対戦

2つの方策を同じ牌山で打たせて、順位の差を測ります。`--model`と`--opponent`には、方策のディレクトリか学習のディレクトリを渡します。学習のディレクトリなら、最新の方策で打ちます。

```bash
java -jar $jar evaluate --model runs/prism --opponent models/epsilon-prism-v4.0-balance --split 2v2 --walls 10000 --inference.devices gpu0 --inference.kernels NATIVE --inference.precision BFLOAT16 --inference.max-batch 1024
```

## 対局

RiichiLabのランク戦は`play-riichi`、天鳳の個室は`play-tenhou`で打てます。牌譜の解析は[Epsilon AI レビュアー](../epsilon-reviewer/README.md)を使います。

```bash
java -jar $jar play-tenhou --model runs/prism --room 1234
```

## 詳しく

コマンドの一覧は`help`、1つのコマンドの引数は`help <コマンド>`、設定の一覧は`settings template`で見られます。

コマンドは、結果を終了コードで返します。

| 終了コード | 意味 |
| --- | --- |
| 0 | 終えた。`train`では、学び終えたか、`--minutes`の時間が過ぎて保存した |
| 1 | 誤りで止まった |
| 2 | 引数か設定の誤りで、始めなかった |
| 3 | `control stop`かCtrl+Cで、状態を保存して止まった |
| 4 | `settings`のコマンドが、設定か、設定の指すファイルに問題を見つけた |
| 75 | `control restart`で、状態を保存して止まった |
| 76 | GPUを譲る合図で、状態を保存して止まった |
| 130 | 2回目のCtrl+Cなどで、保存を待たずに終わった |

<div align="center">

[シリーズ一覧](../README.md) / [ライセンス](../LICENSE) / [第三者ライセンス](../LICENSES/README.md)

</div>
