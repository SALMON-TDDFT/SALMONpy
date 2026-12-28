# SALMONpy：Pythonで物質応答・電子の動き・光の伝播を計算する

[薄膜チュートリアル](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/tutorials/thin-film/README.md) · [更新内容](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/RELEASE_NOTES.md)

[導入手順（Linux・Windows・macOSのwheelとSi ZIP）](WHEEL.md)

[English](README.en.md)

導入済みの方は、[今ある計算に機能を追加する](examples/README.md#add-to-existing)から目的を選べます。

物質の光応答、電子の動き、光の伝播を単独で計算し、文書化した接続仕様で組み合わせられます。自作の電流計算コードの接続、構造・光パルスの準備、既存結果の解析にも使えます。現在は開発版で、PyPIには未公開です。

| 使い方 | できること | 準備 |
|---|---|---|
| Pythonから材料応答を計算する | LD・SBE、パルス・構造・解析 | 配布用wheel（Pythonパッケージ）を導入 |
| 座標を指定した格子で光を伝播させる | 直列／空間MPIのE/H・LD・相反テンソル・真空PML | 対応するwheel。MPIにはmpi4pyも必要。[使い方](FDTD_MATERIALS.md#座標を指定した格子でfdtd状態を使う) |
| SALMONを別プロセスで実行する | DFT・TDDFT・FDTD・バンド計算 | 対応するSALMON実行ファイルを追加 |
| Pythonから一ステップずつ計算を進める | 電子計算とFDTDの結合、自作コードとの連携 | 対応する共有ライブラリとMPIを追加 |

初めての場合は最初の行から進めます。追加の計算プログラムは[準備手順](RUNTIME.md)で導入します。対応するビルド済み配布物を優先し、ない場合だけ同梱ソースを明示的にビルドします。別のSALMONリポジトリを取得する必要はありません。

## v0.1.0a11のソースルートからのビルド

Ubuntu/Debianでソースから導入する場合は、Python 3.10以上の新しい仮想環境で実行します。
旧版a10のGitからの導入はUbuntu 24.04、Python 3.13、gfortran 13.3で確認済みです。
展開したa11ソースのルートで実行してください。Siの修正済み電流参照値は維持しています。ここでの導入確認はLD/SBEのみです。

```sh
sudo apt install gfortran libopenblas-dev pkg-config git
python -m pip install .
python -m salmonpy.quickstart
```

配布用wheelがある場合は次の手順だけで導入できます。

## 最初の計算：二つのコマンド

OS・CPU・Python版に合う配布用wheelを用意します（Python 3.10以上）。
現在PyPI未公開なので、下のファイル名は実際に受け取ったwheelへ置き換えます。
ビルド済みwheelを使う場合はFortranコンパイラは不要です。

```sh
python -m pip install --only-binary=:all: "PATH_TO_COMPATIBLE_WHEEL.whl"
python -m salmonpy.quickstart
```

`SALMONpy first calculations: PASS` と出れば、二つの計算が完了です。
ローレンツ＝ドルーデ（LD）模型を1000更新、合成2バンド模型の半導体ブロッホ方程式（SBE）を500更新します。
各1スレッドで実行し、追加入力・MPI・SALMON実行ファイル・描画ソフトは不要です。計算中の通信もありません。

表示された保存先には `summary.json`、二つの計算ログ、SBEの結果が入ります。
通常は数秒程度ですが、パッケージの取得・導入時間は環境によります。
保存場所を選ぶ場合は `--output NEW_DIRECTORY` を付けます。既存フォルダを上書きしません。
これは導入確認であり、実材料の物性・収束を確認する計算ではありません。
失敗時はログを読み、別の計算プログラムの構築や導入を自動で始めないでください。

次は下の目的別一覧か[サンプル集](examples/README.md)を使います。
基底状態や電子計算へ進む場合は[DFT](DFT.md)と[計算プログラムの準備](RUNTIME.md)を参照してください。[Si固定入力例](SI_INTRO.md)には各OSに対応するZIPが必要です。上記の導入手順でLinux、Windows、Apple Silicon用のZIPを選択します。擬ポテンシャルの個別取得は[こちら](PSEUDOPOTENTIALS.md)。
導入状態だけを調べる場合は `python -m salmonpy.doctor --json` を使います。

JSON入力・保存レポート・コマンドの出力はUTF-8を使います。WindowsでPythonから出力を受け取る場合も、`subprocess.run(..., text=True, encoding="utf-8")`のように読込み側の文字コードを指定してください。

## 目的から選ぶ

A/cは光のベクトルポテンシャルを光速で割った量、Eは電場、Hは磁場強度です。GSは、時間発展の初期条件として保存する基底状態を指します。

| やりたいこと | 入口 | 必要な準備 |
|---|---|---|
| 材料の誘電率・Eに対するP/J | `salmonpy.LorentzDrude` | wheel |
| 結晶のA/c→j応答（SBE） | `salmonpy.sbe` | wheel、実材料にはバンド・遷移行列データ |
| 場（j→A）と物質の結合：横波／縦波／薄膜／1次元伝播 | `salmonpy.maxwell` | NumPy、物質側の部品。[FIELDS.md](FIELDS.md) |
| 光パルス・構造・解析・結果読み込み | `fields` / `geometry` / `analysis` / `outputs` | NumPy、描画にはMatplotlib |
| DFTの基底状態・力 | `salmonpy.dft` | 対応する計算プログラム・擬ポテンシャル |
| 結晶のA/c→j応答（TDDFT） | `salmonpy.tddft` | 対応する計算プログラム・整合する基底状態 |
| 光伝播（FDTD） | `salmonpy.fdtd` | 対応する計算プログラム |
| バンド計算・描画 | `salmonpy.bands` | 対応する計算プログラム・基底状態・Matplotlib |
| ASEの構造・経路・energy/forces | `salmonpy.ase` / `salmonpy.ase_calculator` | 上記に加え任意のASE依存 |

[Pythonサンプルと実行方法](examples/README.md)から始めてください。
各機能の対応範囲は [WORKFLOWS.md](WORKFLOWS.md)、[DFT.md](DFT.md)、
[ASE_CALCULATOR.md](ASE_CALCULATOR.md) に記載しています。
wheel内のLD/SBEと、別途準備が必要なSALMON本体は区別してください。

## 並列計算の選び方

以下のランク数・点数はサンプルの構成であり、パッケージ全体の上限ではありません。実際に使えるMPI配置は計算部品ごとの対応条件で確認します。
LD・SBE・TDDFTを混ぜて光伝播を計算したい場合は、まず[通常混在サンプルの手順](COUPLED.md)と`salmonpy.examples.mpi_mixed_native`を参照してください。材料ID・並び・厚み・各電子計算の並列数を指定して組み立てます。入力準備と実行は分け、実計算は計算ノードで起動します。

| 目的 | サンプルの起動方法 | このサンプルの構成 |
|---|---|---|
| 多材料LDの光伝播 | 直列Pythonから `fdtd_mpi_layers` | FDTDが空間を分担し、各MPIプロセスが担当領域のLD状態を管理 |
| 自作A→Jモデルの群内並列 | `mpiexec -n 5` で `mpi_response` | 二つの物質群、各2ランク・一物質・一マクロ点 |
| 保存GSから二点のTDDFT応答 | `mpiexec -n 3` で `mpi_tddft` | 二つの1ランク物質群、各点に独立した直列ワーカー |

[材料とMPI FDTD](FDTD_MATERIALS.md)、[応答サービス](DISTRIBUTED.md)、
[実行コマンドと出力](examples/README.md)を参照してください。後二者の場役は所定のAを配ります。
TDDFT内部MPIとE/H結合には、別入口の[実験的なPythonから直接呼ぶFDTDと電子計算の結合](COUPLED.md)を使います。
標準例は `mpi_coupled_tddft`（場2＋物質2群×2＝6ランク）です。
バッチFDTDの起動をMPIジョブ内で入れ子に呼びません。

## AIに依頼する場合

まず [AI_USAGE.md](AI_USAGE.md) と下記の検索コマンドを使い、既に回答された条件を再利用して、
研究計算の前に不足する「目的・使ってよい総メモリ・CPUコア数」を確認します。最初の合成模型テストには追加の選択は不要です。

```sh
python -m salmonpy.manual
python -m salmonpy.manual レーザーによる電子の動き
python -m salmonpy.doctor --json
```

検索は上位5件の概要と開始案内を返します。タスクIDを選んで`python -m salmonpy.manual --task TASK_ID`で詳細を読みます。検索結果は既定で要約です。全タスク一覧（`task_catalog`）や全項目は`--all-fields`、表示件数の変更は`--limit N`を使います。Pythonでは`search`で概要、`task_details`で一つのタスクを取得できます。
`sample_files` が実行例、`beginner_intake` が資源上限の確認手順です。
環境診断で検出したCPU数を、そのまま利用許可と解釈しません。
対応する計算ではメモリ見積もりと実測を利用できます。見積もりが上限を超えた場合は警告し、自動では停止しません。未測定の条件では上限を保証しません。

外部SALMONを確認する場合は、監査済みの記録値を指定します。

```sh
python -m salmonpy.doctor --executable PATH_TO_SALMON --sha256 VALIDATED_SHA256
```

ハッシュ一致はファイルの同一性だけを示します。対応機能・バイナリ互換性や実行成功は
検証しません。準備・OS別検証状況は [PACKAGING.md](PACKAGING.md) を参照してください。

## LDのPython API

```python
import numpy as np
from salmonpy import LorentzDrude

material = LorentzDrude(
    plasma_frequency=0.5,
    strength=[0.8, 0.2],
    resonance=[0.0, 0.3],
    damping=[0.01, 0.02],
)
E = np.zeros((101, 3))
E[:, 0] = 1e-3
result = material.respond(E, dt=0.1)
# result.time: (101,), result.polarization/current: (101, 3)

with material.new_state(dt=0.1, initial_field=E[0]) as state:
    P, J = state.step(E[1])  # fields at t=0.1; physical P and J
```

値はSALMONの原子単位・Gaussian単位系で渡します。角周波数・減衰率・プラズマ周波数は原子時間の逆数、時間は原子時間、E・P・Jも対応する原子単位です。eVやfsで指定した値は換算が必要です。振動子の強度は無次元で、各振動子は次の式に従います。

```
dP/dt = J
dJ/dt = f * wp**2 * E / (4*pi) - gamma*J - w0**2*P
```

`respond` は最初のEを初期条件とし、P=J=0から計算します。最初のサンプルでは時間を進めません。`step` には次の時刻のEを渡し、内部で保持した前のEと合わせて更新します。dtは各状態で固定です。`respond` を呼ぶたびに独立した状態を作り、別々の `new_state` の計算履歴は混ざりません。

PとJは全振動子の和です。FDTD更新用の補助量Qとは区別してください。

`permittivity(omega)` は時間依存を exp(-i omega t) とする連続モデルの誘電率です。
`epsilon_infinity + sum(f*wp**2 / (w0**2 - omega**2 - i*gamma*omega))`
で評価し、瞬時に応答する背景の `epsilon_infinity` は既定で1です。上の例は等方的な材料です。方向によって異なる応答には `salmonpy.ld.TensorLorentzDrude` を使います。フィッティングと対応する材料条件は[LDガイド](LD.md)を参照してください。有限のdtによる時間発展はこの連続モデルの近似なので、dtを小さくして結果を確認します。

計算中のP・JなどはFortran側で保持され、`step` のたびに計算状態を作り直す必要はありません。使い終わった状態は `close()` または `with` で終了します。同じ状態を複数スレッドから同時に操作しないでください。

SBE、TDDFT、FDTDの実行例は[サンプル集](examples/README.md)から選べます。結晶のTDDFTとSBEはA駆動です。物質ごとに固定する設定と呼び出しごとに渡す値の区別は[入力設定](INPUT_CONTRACT.md)を参照し、確定した設定は `material.config` と `state.config` で確認できます。

場の次元は構造と目的に合わせます。3次元FDTDでも必要な場所だけにTDDFTを置き、他の領域をLDなどで扱えます。計算費用はTDDFT点数と各点の電子計算量から見積もります。[次元と費用の選び方](COUPLED.md#次元と応答モデルの選び方)を参照してください。

SALMONの力は診断値です。構造最適化・フォノン生成には採用せず、QEなど別の計算手段で準備した構造・力の定数を使います。

## 電子計算の対応範囲

別プロセス型DFTは周期・固定イオン・非スピン偏極のPZ、TB-mBJ、Libxc-PZ/PBEに対応します。
TB-mBJは模型ポテンシャルで、全エネルギーと力は未検証の診断値です。HSEは[別のGS計算入口](NATIVE_GS.md)を使います。
結晶の別プロセス型TDDFTは整合する基底状態と中点伝播を使います。分子のE駆動は[固定イオン・PZの別入口](ISOLATED_TDDFT.md)です。
対応するPython入口があることと、すべての条件・環境で検証済みであることを区別します。

## 実行環境と出力先

以下の `python` はSALMONpyを導入した環境のPythonです。Python 3.10以上を使い、環境によってはコマンド名または実行ファイルの絶対パスを指定します。Windowsで `python3` という名前があることは前提にしません。

サンプルはwheelに含まれ、`python -m salmonpy.examples.NAME` で実行できます。ソースのビルドや `tools/`、開発用テストを使う場合は、リポジトリのルートから実行してください。

例の実行ファイルパス・SHA256は、自分の環境で検証した値へ置き換えます。`executable_path` と `validated_sha256` は利用者が渡す値です。出力先には書き込める新しいディレクトリを使います。相対パスの基準はPythonを起動した作業ディレクトリで、パッケージのインストール先ではありません。

解析にはNumPy、描画にはMatplotlibが必要です。画面を開けない計算ノードでは `import matplotlib; matplotlib.use('Agg')` でファイル保存用の描画方式を選べます。SALMON計算プログラムの対応環境はwheelとは別に確認します。[配布・ビルド](PACKAGING.md)を参照してください。

## ソースから開発する場合

ソース構築のコンパイラ・BLAS要件は [PACKAGING.md](PACKAGING.md) を参照してください。
リポジトリのルートで明示的に構築します。再構築後はPythonを再起動します。

```sh
python -m salmonpy.build_native
python -m unittest discover -s salmonpy/tests -v
```

## AIへの相談と関連資料

`python -m salmonpy.manual --lang ja "TDDFT"` で目的に合う手順を検索できます。
`python -m salmonpy.doctor --lang ja` で実行環境を確認できます。

公開版SALMON VRへの接続は [SALMON_VR.md](SALMON_VR.md) を参照してください。

[ナノ構造の近接場で分子を駆動し、構造からの戻り場と放射を計算する](FDTD_MATERIALS.md#局所格子でナノ構造と分子を同時に計算する).

### AIと光科学研究を進める

光科学研究用Skillは、目的に合う計算方法の選択、既存GSの再利用、収束確認、解析をAIに案内します。

研究を段階ごとに進める場合は[5つの研究Workflow](RESEARCH_WORKFLOWS.md)を使います。AIが各段階の数値条件を提案し、人間の確認後に計算します。新規GSのSCF後は保存・残差図で停止し、次の処理を利用者が選びます。
インストールしたSALMONpyと同じ版を、次のコマンドで新しいフォルダへ取り出せます。計算・通信・コンパイルは行いません。既存フォルダには上書きしません。

```sh
python -m salmonpy.skill export ~/.codex/skills/salmonpy-optics-research
```

SALMONpyを更新したときは、既存のSkillフォルダを別の場所へ退避してから、同じ出力先へ再度書き出してください。独自の追記があれば退避先から必要な部分だけ戻します。

Codexでは上の配置を使い、新しいチャットで `$salmonpy-optics-research` と呼び出します。
Claude Codeでは `~/.claude/skills/salmonpy-optics-research` またはプロジェクト内の `.claude/skills/salmonpy-optics-research` を出力先に指定し、`/salmonpy-optics-research` と呼び出します。
その他のAIでは各製品の配置・呼び出し手順を確認してください。
SkillはSALMONpy本体や計算プログラムをインストールするものではありません。

たとえば次のように依頼できます。

> $salmonpy-optics-research 保存済みのSiのGSから、パルスを変えたときの電流を
> 比較したい。使える資源は4 GiB・4コア。まず既存データを使えるか確認して。

管理ノードで準備だけ行う場合は「入力とジョブスクリプトの作成まで。
計算は起動しない」と依頼に添えてください。既存の設定ファイルやGSの場所が
分かっていれば一緒に伝えると、同じ条件の聞き直しや不要な再計算を減らせます。


AI向けの `python -m salmonpy.manual --task TASK_ID` は対応条件・関連節・節の目次を返します。
節本文には子の節を含みません。必要な節は、返されたIDを `--section SECTION_ID` に指定して読みます。
ガイド全文が必要な場合だけ `--full` を指定します。人間向けのガイド本文は通常どおり読めます。

外部の電子計算プログラムを接続する場合は、[MDI接続の準備とPython入口](LMC.md)を参照してください。準備専用サンプルはMPIや計算を開始しません。

計算を伴う研究は、研究ごとに一度作る研究フォルダを通します。作成はファイルの書き出しだけです。

```sh
python -m salmonpy.research prepare NEW_RESEARCH_DIR --task research_optical_fdtd_workflow --purpose "研究の問い" --lang ja
```

`--task`は5つの研究Workflow（`research_gs_workflow`、`research_crystal_workflow`、
`research_optical_fdtd_workflow`、`research_mixed_workflow`、`research_molecular_workflow`）から選びます。
版の合うSkill、Workflow、入力のひな型、比較計画・計算環境・進捗の記入用Markdown、研究記録`research.json`を配置します。
既存フォルダへは上書きしません。数値・相対パスは未採用の例です。分子用の入力例は保存E/Hの一方向駆動用で、
戻り場を含むデモ一式とは異なります。監査・計算・投入は開始しません。以後の提案・監査・人間の確認（通常のチャットでは `record-chat`、端末では `accept`）・
SCF後の停止は、フォルダ内の`README.md`とSkillの手順に従います。準備完了は実行許可や物理的な合格を意味しません。
以前の`skill prepare`サブコマンドはこの命令に統合し、削除しました。


### 会話開始時に研究手順を渡すHook

研究の相談では、計算を組み立てる前に導入版のSkill本文を読んでください。
Hookがない場合も、次の命令の出力にある`additionalContext`を読みます。

```sh
echo '{"hook_event_name":"SessionStart"}' | python -m salmonpy.skill hook --full
```

Hook対応ホストでは、研究用プロジェクトで次を実行して設定を表示します。
使用するPython環境で実行してください。設定にはそのPythonとSALMONpyの絶対パスが入ります。

```sh
python -m salmonpy.skill hook-config --host codex
python -m salmonpy.skill hook-config --host claude
```

設定先はAIで実際に開いている研究フォルダ（`research prepare`で作ったフォルダ）です。別の作業コピーにだけ置いても、その会話には届きません。
SALMONpyの開発リポジトリやソースチェックアウトには設定しません。開発の会話では`AGENTS.md`の案内に従い、必要なときだけ本文を読みます。
同じホストでSkillを製品の機能として登録（インストール）している場合は、Hookと登録のどちらか一方にします。
両方あると本文が二重に渡り、版が違えば食い違う手順が混ざります。
受け取った版とSHA256は、研究フォルダの`progress.md`の「Skillの受領」に記録し、フォルダの`skill/SKILL.md`と照合します。
Codexはプロジェクトの`.codex/hooks.json`、Claude Codeは`.claude/settings.local.json`の
`hooks.SessionStart`へ対応する設定を追加します。既存設定は上書きせず、同じHookの重複登録を避けてください。
Codexは`/hooks`で設定を確認・信頼した後に有効になります。ホストが対応するかも確認してください。
開始・再開・要約後に本文を渡し、計算・ビルド・ダウンロード・MPI初期化は行いません。
Claude Codeは1つのHook文字列が10,000文字を超えると一時ファイルへ退避し、先頭のプレビューだけを見せます。
そこでClaude Code向けの設定（`hook`）は、Skill先頭の「核」（必ず止まる条件）だけを上限内で全文渡し、
残りは受領情報のsourceから読むようAIに指示します。核の終わりはSKILL.mdの`salmonpy-skill-core-end`の印です。
Codex向けの設定は上限なし（`additionalContextLimit: 0`）とし、`hook --full`で本文全体を渡します。
核が上限を超える場合や印が1つでない場合は、一部だけを渡さずエラーにします。
大きな出力をホストが一時ファイルへ退避した場合は、AIはその全文を読みます。
プレビューや冒頭・末尾だけの確認、ハッシュの一致だけでは全文を読んだことになりません。
退避先を読めなければ、受領情報のsourceが示すSkill本文を直接読みます。
本文の版・SHA256・参照先も渡しますが、これはAIの遵守や計算への承認を証明するものではありません。
計算条件は人間に提案し、新しいSCF後はGSと残差図を保存して止まる研究手順を維持します。
Python環境を移動・交換したら設定を生成し直してください。Hookが失敗した場合は本文を直接読んで続けます。
ホスト非対応でもSkillの登録・インストールを待たず本文を読み、必要な参照文書とWorkflowへ進めます。

仕様：[Codex Hooks](https://learn.chatgpt.com/docs/hooks)・
[Claude Code Hooks](https://code.claude.com/docs/en/hooks)。

[開発者向け資料](../docs/development/README.md)

## 起動前診断

対象の検査だけを選びます。Siの準備済みフォルダとソース内の薄膜例を使い、パスとハッシュは実際のものに置き換えてください。MPI例は別のローカルドライバー用です。Si入門と薄膜例は単一ランクです。

```sh
python -m salmonpy.check si intro --memory-budget-gib 4 --threads 1
python -m salmonpy.check runtime intro/runtime --required dft tddft --namelist intro/gs.inp
python -m salmonpy.check film intro/runtime tutorials/thin-film/film.json
python -m salmonpy.check materials materials.json
python -m salmonpy.check bundle prepared --manifest-sha256 TRUSTED_SHA256
python -m salmonpy.check job driver.py --inputs input.json
python -m salmonpy.check mpi 4 --cores 8 --threads 2 --blas 1 --cmd python driver.py
python -m salmonpy.check checkpoint saved --manifest-sha256 TRUSTED_SHA256 --resume plan.json
```

```python
from salmonpy.check import diagnose
report = diagnose("si", directory="intro", threads=1, memory_budget_gib=4)
print(report["decision"], report["errors"], report["warnings"])
```

JSONの判定を確認します。`reject`（終了値1）では `hint` を参考にエラーを修正して再検査します。`warn` は終了値0でも警告を確認します。`allow` は指定項目の合格のみを示し、実行許可は与えません。引数の構文エラーは終了値2です。配列容量は一部の概算で、ピークメモリと物理的収束は未判定です。

jobは静的解析、mpiはローカルCPU配分と任意のPythonコマンドの検査です。MPIは起動しません。runtimeは導入済みファイルと任意のXC指定を照合します。materialsは組み込み材料定義を解決し、参照ファイルのハッシュを示します。改変の検出には、独立に控えたmanifest.jsonのSHA256をbundleに渡します。native-direct/4ではcomplete.jsonのSHA256を使います。計画なしではディスク上の整合性とメタデータのみ検査します。同一配置の再開計画には独立に用意したsignature、compatibility、identity、step、field_step、stop_stepが必要です。実際の復元時の検査と研究者承認は引き続き必要です。

## 実行条件の再現

バッチDFT・FDTD、Siの3例、薄膜例ではソルバー起動前に出力先に `run-input.json` を新規作成します。Pythonと材料JSONは同じ展開済みDFT入力を記録します。薄膜の最終入力は各薄膜・真空サブフォルダを参照してください。入力、擬ポテンシャル、ドライバー、実行ファイル、結果も保管します。記録単独から元ファイルを復元することはできません。

記録には展開済み条件、SALMONpy・Python・NumPyの版、実行ファイルのSHA256、ランタイムに登録された版情報、MPI・スレッド指定、検査結果が入ります。単体実行ファイルでは配布版がnullの場合があります。MPI指定は実際のプロセス配置を保証しません。正常終了は従来の結果記録で別途確認してください。

ファイル全体のSHA256を独立に控えます。下記の照合対象は記録本体のみです。ハッシュ未指定時は警告します。内部ハッシュはキー順を固定した空白なしのUTF-8 JSONから計算し、ファイル全体のハッシュと区別します。再利用時は外部ファイルも再検査します。

```sh
python -m salmonpy.check record OUTPUT_DIR --sha256 TRUSTED_FILE_SHA256
```

```python
from salmonpy.run_record import read
record = read("OUTPUT_DIR", sha256="TRUSTED_FILE_SHA256")
print(record["resolved_input"], record["parallel"])
```
