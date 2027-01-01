# ビルド

JDK 21を用意し、`JAVA_HOME`を設定してください。Mavenは同梱のWrapperを使います。x86_64のLinuxとWindows、Apple SiliconのmacOSで動きます。

PyTorchの計算に使う[djl-rocm](https://github.com/KoutaChan/djl-rocm)は、GitHub Packagesから取ります。公開の部品を取るときも認証が要るので、`read:packages`の権限だけを付けたGitHubのトークンを作り、`~/.m2/settings.xml`に書いてください。

```xml
<settings>
  <servers>
    <server>
      <id>github</id>
      <username>GitHubのユーザー名</username>
      <password>トークン</password>
    </server>
  </servers>
</settings>
```

以下のコマンドは、リポジトリのルートで実行します。

```powershell
.\mvnw.cmd package
```

Linux・macOSでは`./mvnw package`を使います。特定のモジュールだけをビルドする場合は、例えばPRISMなら`.\mvnw.cmd -pl epsilon-prism -am package`を実行します。テストを回さずに組み立てるときは`-DskipTests`を付けます。

実行用JARは、それぞれのモジュールの`target/`に生成されます。

| 用途 | 実行用JAR |
| --- | --- |
| Epsilon-Prism | `epsilon-prism/target/epsilon-prism-1.0-SNAPSHOT-all.jar` |
| Epsilon AI レビュアー | `epsilon-reviewer/backend/target/epsilon-reviewer-1.0-SNAPSHOT-all.jar` |

PRISMの学習と、専用のカーネルを使う対局には、GPU用のカーネルを同梱したJARが要ります。使うGPUに合わせて、次のどちらかの手順でビルドします。CPUで打つだけなら、上の手順のままで動きます。

<details>
<summary>AMD GPUを使う場合（Linux / ROCm）</summary>

CMake 3.28以降とROCm 7.2を用意し、`-Pnative-hip`でビルドします。ROCm用のJNIも選ばれます。対応する世代はRDNA 3（`gfx1100`・`gfx1101`・`gfx1102`）とRDNA 4（`gfx1200`・`gfx1201`）です。

```bash
./mvnw -Pnative-hip package
```

ROCmの場所が`/opt/rocm`でないときは`-Dprism.hip.rocm=<場所>`で指定します。カーネルは既定で`gfx1100`（RX 7900シリーズ）用に組みます。ほかのGPUで使うときは`-Dprism.hip.arch=<世代>`を付けます。いくつかの世代を入れるときは、`'-Dprism.hip.arch=gfx1100;gfx1201'`のように`;`で区切り、引用符で囲みます。

カーネルを組まずに、PyTorchの計算だけをAMD GPUで行う場合は、`-Procm`でビルドします。

GPU実行環境の準備は[djl-rocm](https://github.com/KoutaChan/djl-rocm)を参照してください。

</details>

<details>
<summary>NVIDIA GPUを使う場合（Linux / Windows・CUDA）</summary>

CMake 3.28以降、CUDA Toolkit 12.8の`nvcc`、対応するC++コンパイラーを用意し、`-Pcuda,native-cuda`でビルドします。CUDA用のJNIも選ばれます。対応する世代は`sm_86`・`sm_89`・`sm_120`です。Windowsでは推論だけが使えます。学習にはLinuxが必要です。

```bash
./mvnw -Pcuda,native-cuda package
```

WindowsではVisual Studioのx64開発者コマンドプロンプトで、`./mvnw`を`.\mvnw.cmd`に替えて実行します。カーネルは既定で`sm_120`（RTX 50シリーズ）用に組みます。ほかのGPUで使うときは`-Dprism.cuda.arch=<番号>`を付けます。例えばRTX 40シリーズは`89`、RTX 30シリーズは`86`です。いくつかの世代を入れるときは、`"-Dprism.cuda.arch=86;89;120"`のように`;`で区切り、二重引用符で囲みます。

カーネルを組まずに、PyTorchの計算だけをNVIDIA GPUで行う場合は、`-Pcuda`でビルドします。

</details>

<details>
<summary>GPUのテスト</summary>

GPUを使うテストは、既定のビルドでは走りません。AMD GPUでは`-Procm-tests`、NVIDIA GPUでは`-Pcuda-tests`を、カーネルを組むプロファイルと一緒に付けます。学習のカーネルも確かめるので、Linuxで走らせます。

配布モデルの価値を照らすテストには、`epsilon-prism-v760`と`epsilon-prism-3p-u3-v413`の中身を、それぞれ`prism-v2b-v760`と`prism3p-u3-v413`という名前で並べたディレクトリを`-Dprism.publishedModels=<ディレクトリ>`か環境変数`PRISM_PUBLISHED_MODELS`で渡します。どちらも無ければ、このテストは走りません。

```bash
./mvnw -Pnative-hip,rocm-tests -Dprism.publishedModels=<ディレクトリ> -pl epsilon-prism -am verify
```

時間のかかるテストは`-Pslow-tests`で足せます。カーネルの配列の番号を検査しながら動かすときは、`-Dkernel.checked=ON`でビルドし、`-Depsilon.prism.kernel.checked=true`を付けて実行します。

</details>

[シリーズ一覧へ戻る](README.md#epsilon-シリーズ)
