# Pythonから電子計算と光伝播を結合する（MPI・実験的機能）

[English](COUPLED.en.md)

外から電場を与えて電流を計算するだけでなく、電子が生む電流をFDTDへ戻し、光と物質の相互作用を計算する方法です。Pythonから両方の計算を一ステップずつ進めます。

一つのMPIジョブを、電磁場を担当するプロセス群と、物質の電子状態を担当するプロセス群に分けます。各物質のk点・軌道・実空間の並列計算は、その物質を担当する群の中で行います。LDの状態はFDTDを担当する群が管理します。計算中に別の `mpiexec` を起動する必要はありません。

マクロ点は、電磁場の格子上で物質応答を計算する点です。まず一つの物質群に一物質・一マクロ点を割り当てます。同じ物質を複数点で使う場合はモデル共有、異なる物質を同じ群で扱う場合はモデル登録の説明へ進んでください。以下に各方法の条件を示します。

電磁場は `salmonpy.coupled.NativeEHField`、電子計算は `NativeTDDFTMaterialProvider` と `NativeTDDFTBackend` で用意し、`CoupledStepper` で結びます。これらはAPIの名前です。独立した計算を別プロセスで実行する場合は `TDDFTResponseBackend` または通常のFDTD実行方法を使います。

## 目的から手順を選ぶ

| やりたいこと | 読む場所 |
|---|---|
| 最初の電子計算＋FDTDを試す | [準備](#初回準備と資源) → [実行例](#実行例) |
| 材料ID・並び・厚みから層構造を作る | [層構造の設定](#物質id並び厚みからmpi構成を準備する) |
| 同じ物質を複数点で計算する | [TDDFT](SHARED_TDDFT.md)・[HSE](SHARED_HSE.md) |
| 異なる物質を同じMPI群で扱う | [TDDFTのモデル登録](TDDFT_REGISTRY.md)・[HSEのモデル登録](SHARED_HSE.md#異なる入力のhseモデルを同一プロセスで扱う) |
| 保存・再開や失敗時の状態保持を使う | [保存・再開](CHECKPOINTING.md)・[時間更新の失敗処理](NATIVE_STEPPING.md) |

## 一つの計算状態か、複数の計算状態か

電子計算の入口は、必要な状態の数と物質入力で選びます。以下の名前はPythonメソッド名です。

| 目的 | 入口 | 状態の扱い |
|---|---|---|
| 一つの物質・一つの点から始める | `backend.create_state(...)` | この方法では各プロセスで初期化は1回まで |
| 同じ物質を複数の点や波形で計算する | `backend.open_model(...)` → `model.new_state(...)` | 共通の物質入力から独立した計算状態を作る |
| 異なる物質入力を同じMPI群で扱う | `backend.open_registry(...)` → `registry.open_model(...)` | モデルごとに入力を保持し、同じ群で順に呼び出す |

複数状態はメインスレッドから順に操作します。スレッドからの同時実行を意味しません。実際に使える汎関数・対称性・MPI分割は、各専用ガイドと使う計算ライブラリの対応範囲を確認してください。FDTDを担当する各プロセスでは、正常に初期化する場は一つです。初期化エラー後の再試行は、ライブラリが復帰に対応するエラーに限って可能です。

## 次元と応答モデルの選び方

FDTDの次元は構造・入射条件・求める観測量に合わせて選びます。TDDFTを使うこと自体による1次元への制限や優先順位はありません。3次元FDTDでも、必要な場所だけにTDDFT点を置き、他の領域をLDなどで扱えます。

計算費用を左右するのは、FDTDの次元だけでなく、独立した電子状態を計算するTDDFT点の数、各点の電子格子・状態数・k点・計算時間です。TDDFT点が多いと計算量とメモリが大きくなるため、見積もり時に注意してください。1次元伝播や層構造は、物理的に適切な場合の選択肢です。ここでの次元は電磁場・マクロ配置の次元で、微視的な電子状態の次元とは別です。

SBEや自作の電流計算コードも選べますが、モデルの有効範囲と各点の独立状態、A/c→電荷電流密度の仕様を確認します。3次元であることだけを理由にTDDFTを別モデルへ置き換えたり、利用者の構造を1次元化したりしません。通常の混在サンプルはSBEとFDTDのE/H更新を結合する例であり、自動的な1次元化を行いません。

現在の40³格子・TDDFT二点のサンプルは接続回帰用で、物性の収束を確認した例ではありません。
横方向に一様な1次元多層膜の実装例とは区別します。格子の横方向を単に1セルへ減らすだけでは1次元化できません。

## 初回準備と資源

最初に、目的・使える総メモリ・総CPU並列数を確認します。標準例は場2ランク＋物質2群×2ランク＝6ランク、
電子状態は2個です。サンプルは各ランク1スレッドで計測しました。スレッド数は許可されたCPU予算の中で選び、OpenMPとBLASのスレッドを予算へ含めます。
混在サンプルには不確実性付きのメモリ見積もり・計測があります。予算超過は警告のみで上限を強制しません。小さなGSで測定してから規模を増やします。

この入口には**実行環境のMPIで明示的に構築した共有ライブラリ**が必要です。
配布用直列計算プログラムや通信検査用ブリッジは代用できません。import時にはビルドしません。
現在のビルド手順はmacOS/Linux・GNU互換コンパイラを対象とします。

```sh
python tools/prepare_salmon_runtime.py NEW_SOURCE
python tools/build_embedded_tddft.py NEW_SOURCE NEW_BUILD --jobs 2 \
  --cmake-arg=-DCMAKE_Fortran_COMPILER=mpifort \
  --cmake-arg=-DCMAKE_C_COMPILER=mpicc \
  --cmake-arg=-DBLA_VENDOR=OpenBLAS \
  --cmake-arg=-DOPENMP_FLAGS=-fopenmp \
  --cmake-arg=-DCMAKE_BUILD_TYPE=Release \
  --cmake-arg='-DCMAKE_Fortran_FLAGS_RELEASE=-O2 -ffree-line-length-none -fallow-argument-mismatch'
```

MPIラッパー・BLASの所在は環境に合わせます。Cラッパーも指定したOpenMPオプションに対応する必要があります。
ビルドはMPI・PICを有効にし、ソースとオブジェクトの固有値ドライバー監査を行い、
ライブラリSHA256・ソースハッシュ・構築コマンドを `NEW_BUILD/build.json` に記録します。
wheelにも構築ツールを `salmonpy/_runtime_source/tools` に同梱します。
`importlib.resources.files('salmonpy').joinpath('_runtime_source')` で場所を調べられます。

mpi4pyとライブラリは同じMPIを使用します。共有ライブラリは呼び出し元プログラム依存で、他のMPI環境へコピーして動くとは限りません。
Libxcが必要なら対応したビルド設定を明示します。今回の内部分割の数値検証はPZとTB-mBJです。

## 実行例

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 6 python -m salmonpy.examples.mpi_coupled_tddft \
  NEW_BUILD/build.json GS_BUNDLE RT_INPUT NEW_OUTPUT
```

`GS_BUNDLE` は保存済みGS、相対パスの擬ポテンシャル、RT入力を含む自己完結した束です。
`RT_INPUT` はその中のファイル名。GS作成条件と汎関数・格子などを一致させます。
このローダーはDFTを自動実行せず、保存形式も変換しません。
`NEW_OUTPUT` は同じ計算群の全ランクから読める共有ファイルシステム上の新規保存先です。

標準例は40³の場格子と二つの隣接する電子マクロセルです。人工的な光パルスによる接続確認で、
収束した多層膜や実験を再現する条件ではありません。`--field-ranks 1 --material-ranks 2` なら計5ランクです。
各物質群の内部分割は `(k, orbital, x, y, z)`、積は群のランク数と一致させます。
標準例は軌道方向を分割します。k点・バンド数・実空間格子に対して有効な分割を選びます。

`ResponseSession` に渡す `MaterialBinding` のprovider/backendは利用者のコードへ交換できます。
初期物質の読み込みとA→Jの物理計算は別の仕様です。物理的な**電荷電流密度**を返し、
電子数電流の符号変換を二重に行わないでください。群内通信は渡された `solver_comm` に限定します。

## 1ランクのMultiscale1Dと分散TDDFT

`CoupledStepper.from_multiscale(context, bindings, field=None)` はPythonの
`Multiscale1D` 状態を同じ物質群へ接続します。場群は1ランクに限定し、そのランクで
`model.new_state(dt=dt, steps=steps)` を作り、物質ランクでは `None` を渡します。
全ランクでfactoryと `step()` を呼びます。物質セル1〜Nを
`context.plan.point_ids` の順に対応付けます。同じGSを二つの物質群に渡しても、
時間発展中の状態は独立です。場1ランク＋物質2群×2ランクなら計5ランクです。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 5 python -m salmonpy.examples.mpi_multiscale_tddft \
  NEW_BUILD/build.json GS_BUNDLE RT_INPUT NEW_OUTPUT --material-ranks 2 --steps 400
```

`--material-ranks 1` なら計3ランクで起動します。物質2セル、間隔5原子単位、
真空(300, 50)、dt=0.02原子単位、z偏光の人工パルスを使います。軌道分割は用意したGSに
適合させてください。`response.json` に端点A/j履歴と時刻宣言、`field.npz` にt=0を含む
格子全体のA履歴、`communication.json` に計測を保存します。再開ファイルではありません。
サンプルはビルドやGS準備を自動実行しません。

factoryは計算処理状態を作る前に物質点のA(0)を検査します。非ゼロなら点と値を示して拒否します。
左側の真空セルを増やすか、入射パルスを遅らせてください。真空中の入射Aは非ゼロでも構いません。
物質点のA(0)を黙ってゼロへ置き換えません。初版は物質点の初期Aがゼロの場合に限定し、
計算処理状態は一プロセス一回の生成という制約を保持します。

更新順は「前回j → Multiscale1Dの場更新 → 新しいA → 物質更新」です。
初回フィードバックはゼロです。場と物質の時計はともにn·dt（offset 0）で、
E/H用の半ステップ変換は適用しません。`step()` は場ランクで点順の
`A_over_c` と `J_charge` を返します。元の場状態を保持すれば `grid_A` と `grid_E`
を読めます。後者は中心差分で時刻(n−1)·dtです。
返される各frameの `E_time` にEの時刻を明記します。Multiscale1Dの中心差分Eは
(n−1)·dt、Aはn·dtで、計算処理E/HのEはn·dtです。配列の添字だけでEとAを同時刻と扱わないでください。
`coupled.response.initial_current` は点IDをキーとする物理的なt=0電流の辞書です。
独自状態が初期電流を公開しない場合は `None` です。この観測量と初回のゼロフィードバックは区別します。
サンプルは `response.json` の `initial_current` に保存します。
初期化時に全地点の値をバイト列で共有します。各ランクは初回参照時にだけ
全地点の辞書を展開し、以降は同じ辞書を返します。参照時のMPI通信はありません。
出力だけに使う場合は、出力担当ランクだけで参照すると他のランクでの辞書展開を省けます。

終了は `coupled.response`、存在するランクの `coupled.field`、Pythonコンテキストの順です。
時間発展後の失敗では結合を無効にし、群をまたいだ原子的な巻き戻しや再開は保証しません。

複数の場ランクに担当表がある直接通信の performance モードでは、
`CoupledStepper` と `FieldSubcycledStepper` の `J` と各フレームの地点配列は
`stepper.current_rows` の順です。各行は `plan.point_ids` の添字に対応します。
重複担当には同じ電流が届き、空担当の配列は `(0, 3)` です。
`current_rows is None` の場合は従来の全点形式です。

全点出力時は全場ランクで同じステップ列の `stepper.gather_history(frames)` を呼びます。
場代表は各地点のA送信元から一度だけ値を受け取り、全点順のフレームを取得します。
通常の更新中にはこの集約はありません。保存APIには集約前の各担当の履歴を渡してください。
座標格子FDTDでも場と応答の両方が performance の場合、初期化後の
`field.A`、`field.E`、`field.volumes` は担当行順です。共有地点のA・Eだけを
場ランク間で交換し、ランク順に寄与を合算します。単独担当・空担当はこの通信を行いません。
体積は初期化時に確定します。加算順が従来のMPI集約と異なる場合は丸め差が生じ得ます。
通常格子の `NativeEHField` も、場と応答がともに performance の直接通信では
`field.A` と `field.E` を担当行順で保持します。中心所有者がハローを使って
両側の電場を読み、共有地点の完成したA・Eだけを他の担当へ送ります。
`sample_fields()` は担当分を返し、空担当では空の辞書を返します。
この経路には `sp_eh_sample_mask` と `sp_eh_local_substeps` を含むライブラリが必要です。
checked経路、単独使用、明示的なH観測は従来の集約を使います。

`coupled.response.communication_report()` は全ランクで呼び、ランク別の通信計測を取得します。
A配布とj回収を物質計算とは別に測ります。通信呼び出し時間には他ランクの待ち時間も入り得るため、
純粋なネットワーク遅延とは解釈しません。計測の失敗と計算の失敗を分け、取得不能な値はその旨を残します。
単一呼び出し元プログラムの計測から複数ノードでの拡張性能を主張しません。

受け入れ検査はSALMONの二点Weylマルチスケール出力に対する格子全体のAと各点のjの比較、
直列ワーカーとの比較、ランク数を変えた一致確認です。合成GSによる検査は接続と更新順の検証で、
物理的な収束検証とは区別します。

## 電磁場を渡す時刻と格子上の位置

新しい方式名は `salmonpy.eh-centered-current/1`。従来のWeyl形式のマルチスケールとは
離散化が異なるため、両者のビット一致は主張しません。通常のFDTD更新順と光源の評価時刻は維持します。

| 量 | 場の時計での時刻 |
|---|---|
| n回目更新後のE、従来ログのE/H（Hは時間平均） | n·dt |
| 新しいAとJ、更新後の生のH | (n+1/2)·dt |
| E更新へ渡す前回のJ | (n−1/2)·dt |

電子計算のローカル時刻0は、場の時刻dt/2です。初期E・H・AとフィードバックJは0に固定します。
初期GSの計算電流が非ゼロでも、勝手に初期フィードバックへ代入しません。
更新は「前回JでE/H更新 → EからA更新 → TDDFTでJ更新」の順です。
`A_new = A_old − dt * S(E_n)` で、結晶に渡す量は常にA/cです。

この表は `salmonpy.time/2` の形で宣言しています（`NativeEHField.timing`：入力 j は offset ½・lag 1・t=0 不使用、出力 A は offset ½）。
`CoupledStepper` は全点の物質側の宣言を MPI で集め、電子系の時計（場の時計 + ½、`ELECTRONIC_CLOCK_OFFSET`）に置いて照合し、
食い違いがあれば最初のステップの前に拒否します。照合結果は `stepper.timing` と `response.json` に残ります。[FIELDS.md](FIELDS.md) を参照してください。


整数番号kをΔt/2ごとに付けると、更新前のA・電子状態・J・生のHは2n−1、E(n)と平均済みH(n)は2n、更新後のA・電子状態・J・生のHは2n+1です。FDTDのE更新は前回J(2n−1)を使い、`middlepoint`のTDDFTでは旧Aと新Aの平均を使います。`A_new-A_old = -Δt*S(E_n)`なので、両者が参照する中点は同じ2nです。

結晶TDDFTは、伝播中には運動項と擬ポテンシャル位相に同じ中点Aを使い、更新後の電流・エネルギー評価では両方を更新後のAへ揃えます。[Aと観測量の時間ステップ](SHARED_TDDFT.md#結晶tddftのaと観測量の時間ステップ)を参照してください。固定したA時系列での伝播は変えず、時刻が不一致だった観測量を修正しています。

分子の一方向E/H入力も、現在の`middlepoint`では同じ電子時計の対応です。2枚組の場を2回の半ステップ伝播と解釈しません。[分子の番号表](ISOLATED_TDDFT.md#半ステップと更新番号)を参照してください。

Sは既存FDTDの観測位置への補間と同じです。例えばExは `(i,j,k)` と `(i−1,j,k)` の辺の平均、
Ey/Ezはそれぞれy/z方向の隣接辺の平均です。電流はその転置写像で、対応する二辺へ半分ずつ戻します。
各マクロ点が一様格子の一セル体積を代表するため、追加の体積係数はありません。
MPI境界では各場ランクが自分の所有する辺へ加算します。

マクロ点は境界から10セル以上離し、光源面・その周囲と、背景のLD/誘電体の構成則が使われる辺を避けます。
周囲3³セルが真空であることを検査します。LDを別の場所に置くことはできます。


## 光を電子より細かい刻みで更新する

`FieldSubcycledStepper` の `sampling` は全ランクで同じ値を指定します。
既定の `dynamic` は電子ステップごとに場グループ内で観測の有無を確認します。
観測方法が固定なら、終端だけを取得する `electronic-endpoint` または毎光学ステップで
取得する `per-optical-step` を選ぶと、この確認通信を省けます。
`electronic-endpoint` で観測コールバックを渡すと、標準の非保護performance経路では
検出ランクが診断を出してMPIジョブを停止します。

初期の物理電流が既知の場合は、全ランクで `initial_current=response.initial_current` を明示して渡せます。全点IDに有限な3成分電流が必要で、最初の光更新からその値を使います。背景電流の差し引きや過去の電流の作成は行いません。省略時はゼロで開始します。この引数は新規開始用で、保存状態の復元には保存／再開の入口を使います。

`CoupledStepper` は光と電子が同じdtの場合の入口です。
電子1回の間に光をm回更新する場合は `FieldSubcycledStepper(response, field, field_steps=m)` を使います。
`response.dt` を電子の刻みδt、`field.dt` を光の刻みΔtとし、δt=mΔtの整数比を明示します。
LDは光の更新ごとに進み、外部の電子状態はδtごとに更新します。

各電子更新では「光をm回更新 → Aを電子へ渡す → 電子を1回更新して新しい電流を受け取る」という順序です。`current_policy`で場へ渡す電流を選び、省略時は線形外挿を使います。

- `"hold-last-accepted"`（保持方式との比較用に明示指定）：直前に受理した電流をm回とも保持します。更新式と結果は従来どおりです。電子時刻の原点は光刻みΔtの半分で、電子更新nの時刻はnδt+Δt/2です。
- `"linear-extrapolation"`（標準）：受理電流J_n、J_{n−1}から、光更新s=0,…,m−1へ `J_s = J_n + (J_n−J_{n−1})(s+1/2)/m` を渡します。最初の区間は保持です。過去の値だけによる陽的な外挿で、反復・陰的解法は使いません。

```python
stepper = FieldSubcycledStepper(response, field, field_steps=m)
```

全ランクで `stepper.run_until(stop, callbacks_at=plan, on_frame=record)` を呼ぶと、再開後も絶対電子step番号で指定した終点まで進みます。場側の `plan(n)` は最大256更新先まで副作用なしで観測関数の組を返し、動的観測の判定をまとめます。`record(frame)` は受理ごとに呼び、省略時はフレームを作りません。既定は保存なしです。定期保存には開始stepを合わせた全ランク共通の `schedule` と `save(step)` を渡します。時間制限による停止時は戻り値で到達stepを確認してください。


外挿方式を標準として使いますが、結合全体の2次精度を保証するものではありません。Si/PZでは光刻みに対する電流差は約2次でした。電子刻みの仕事量不一致は予測子・修正子なしで約1次、有効時は1.70→1.87次でした。用途ごとに電子・光の両刻みを確認してください。

標準の外挿方式では電子へ渡すA/cを `A_e = A_field + Δt(E_end−E_initial)/2` とし、Eの台形積分に対応させます。電子更新nの受理時刻はnδtで、原点は0です。場内部のAやE/Hの更新は変更しません。Eの光更新番号lはlΔt、平均前のHは半ステップずれた時刻です。新方式の電子Aと場内部Aを同じ時刻の値として扱わないでください。
電子の運動項と擬ポテンシャル位相には同じ中点A、観測量には同じ更新後のAを使います。電子中点のAは両端Aの平均であり、光の全履歴を電子ソルバーへ渡す方式ではありません。

電流外挿は場の担当領域内でFortranが計算します。A/Jの群間通信は電子更新ごとで、光の各更新に全体通信を追加しません。`step()`を電子更新の回数だけ全ランクから呼びます。`before_field_step`／`after_field_step`で各光更新を観測でき、実注入電流は`stepper.field_current`です。返り値の`field_step`と`electronic_step`、`timing`の`scheme`、両dt、`electronic_time_origin_au`、`current_policy`を保存してください。

観測コールバックを指定しない場合は、光のm回の更新とA積分を各場ランクのFortran処理で進め、電子更新の終端でAとEをまとめて交換します。直接通信のperformance経路では共有地点だけが対象です。いずれかの場ランクが`before_field_step`または`after_field_step`を使う場合は、全場ランクで各光更新のE取得を維持します。単独の`step()`では経路の選択を電子更新ごとに場の担当群だけで揃えます。異常合意・隣接交換は別の通信です。`field.point_sampling_counts()`で点値集約の回数を照会できます。一括更新には対応するFDTD計算ライブラリの`sp_eh_substeps`機能が必要です。

| Aの出力 | 意味 | 時刻 |
|---|---|---|
| `frame["A_electronic_over_c"]` | 電子ハミルトニアンへ実際に渡したA/c | nδt（標準外挿） |
| `frame["A_field_integral_over_c"]`、`field.A`、`field.sample_fields()["A"]` | Eの右端積分による場のA/c | (光更新番号+½)Δt |

標準外挿では両者の差は`Δt*(E−E_initial)/2`です。電子応答を再現する後処理では`A_electronic_over_c`を使います。場のマニフェストにも、積分方法・補正・時刻を区別して記録します。

`export_history()`は受理電流・その一つ前の電流・初期Eを含む、担当ランクごとの独立したデータを返します。場と電子状態を同じ更新番号へ別途復元してから、全ランクで`restore_history(payload)`を呼びます。この操作自体は再計算しません。同じMPI配置・方式が必要です。この履歴だけで場・電子状態を復元したり、一括復元の原子性を保証したりはしません。別保存ファイルと組み合わせる場合は、下記の共通目録で履歴と保存ファイルを紐付けてください。

この入口はA駆動の周期系に対応します。分子E/H駆動、任意の非整数比、
電子より粗い光刻み、複数光更新をまとめた保護付き復元・ディスク再開はこの入口では未検証です。
途中失敗後はその結合状態を続行せず、既定の1対1結合の復元保証を流用しないでください。

## TDDFT＋FDTDの時間刻みを選ぶ

電子の刻みδtと光の刻みΔtを別々に設定します。`FieldSubcycledStepper`ではδt=mΔtとし、光をm回進めてから電子を1回更新します。光の刻みは光格子のCFL条件を満たす必要があり、電子との比だけでは決まりません。

収束を調べるときは同じGS・格子・k点・パルス・終了時刻を使い、まず電子の刻みを固定して光の刻みを半分にします。その後、電子の刻みも変えて比較します。電流は同じ物理時刻で比べ、吸収量はFDTDへ渡した電流を使った **Σ Δt V J·E** で評価します。Eは各光更新の前後の平均です。場の仕事Wと電子エネルギー増加ΔE_elの差 `ΔE_el−W` は、結合の時間精度を判断する主要な指標です。ここでJは電荷電流なので連続極限は `dE_el/dt = ∫J·E dV`（正符号）です。空間配置・伝播法・観測量の誤差も差に含まれるため、光刻みと電子刻みを別々に変えて評価します。2次精度は外挿式だけから保証せず、3段階以上の実測で確認します。

電流と吸収量の相対差5%は最初の目安です。必要な精度に合わせて小さくしてください。電子数の減少率も確認します。格子・k点・電子刻みの収束は、光刻みの収束とは別に確認します。

### Siでの比較例

比較用の保持方式（`current_policy="hold-last-accepted"`）・予測子修正子なしで、電子0.04 au・4次Taylor、電子格子16³、k点2×2×2、光格子40³・幅20 bohrで、20原子時間まで比較した例です。FDTD中の1点にSi/PZの応答を配置しています。

| 光dt (au) | 光更新数／電子1更新 | 吸収エネルギー (Ha、マクロ点体積込み) |
|---|---:|---:|
| 0.01 | 4 | 7.27652472×10⁻⁵ |
| 0.005 | 8 | 7.13166003×10⁻⁵ |
| 0.0025 | 16 | 7.05918506×10⁻⁵ |

隣接する条件の電流の相対RMS差は0.0231%→0.0114%、吸収量の相対差は2.03%→1.03%（細かい側を分母）です。この短時間・弱励起の例では5%の目安を満たしますが、長時間・強励起や他の物質にも適切な刻みとは限りません。

### 自己無撞着な局所ポテンシャルの中点評価

Si/PZのRT比較では、Aを中点で評価するだけでは電子の収束がほぼ1次にとどまり、Hartree・XCの局所ポテンシャルも時間中心で評価すると約2次に戻りました。細分化しても1次に近い場合はこの点を確認します。比較では次を指定しました。

```fortran
&propagation
 propagator='middlepoint', n_hamil=4, yn_predictor_corrector='y'
/
```

外挿方式・電子dt=0.04／0.02／0.01 au・光はその1/4・終了16 auでは、電流差の次数は1.99、仕事と電子エネルギーの不一致は1.70→1.87次でした。0.01 auでの不一致は吸収の約0.0033%、電流の隣接相対RMS差は約0.00079%です。今回の時間精度の目安として十分と判断しました。吸収量の小さい隣接差からの次数は0.65で、全観測量の2次収束を一括して保証するものではありません。
この検証はRT入力を読むSi/PZの経路です。保持GSからの直接変換や他のXC・伝播法への設定反映・精度は、個別の対応範囲を確認してください。空間格子・k点・長時間の精度は別に確認します。

## 保存する電磁場・出力・制限

- 一プロセスにつき計算処理状態の生成は一回です。同じプロセスで再初期化・複数状態・スレッド共有はできません。
  同じGSから独立した二群の計算は可能です。別の試行は新しいMPIジョブで始めます。
- 入力・初期状態・dt・内部分割は生成時に固定。各段でAまたは前回Jだけを渡します。
- SALMONの相対I/Oに合わせ、呼び出し中だけ作業ディレクトリを切り替え、戻します。
  メインスレッド限定です。同じプロセスで並行する相対パスI/Oを行わないでください。
- 反復の途中で場または物質を単独に進めると、結合器は同期不一致を拒否します。
  計算処理更新後の異常では再試行・巻き戻しをしません。close後、新しいジョブで再開します。
- closeは物質応答 → 場 → Pythonコンテキストの順に全群で実行します。FortranはMPI自体を終了しません。
  計算処理の停止・通信障害にはジョブ側のタイムアウトが必要で、サンプルは異常時にジョブ全体を停止します。
- 再開、非ゼロ初期場、インパルス光源、回転、異なるマクロ体積はこの入口では未対応です。光の複数更新は別の`FieldSubcycledStepper`を明示します。

`response.json` は点ID順のA/c、E、前回J、新しい電荷電流と二つの時計を保持します。
場の `salmonpy-coupled-field.json` は写像、MPI分割、ライブラリ、終了状態を記録します。
物質ごとの作業コピーとSALMON出力も残します。大きい密度などはRT入力で選択し、保存間隔を指定します。
これらのJSONは完全な再開ファイルではありません。

ローカル回帰では既存の真空/LD FDTDとの一致、三方向のMPI境界の電流注入、
場1/2ランクの一致、TDDFTのA履歴再実行を確認しています。物理量の格子・時間・GS収束と大規模性能は別途確認が必要です。

## 異なる材料と時間刻み

同じ`ResponseSession`の物質状態は、材料・格子・XCが異なっても電子の受け渡し間隔δtを共有します。
既定の`CoupledStepper`は光も同じ刻みで、dt不一致を拒否します。
光を細かくする場合だけ、明示的に`FieldSubcycledStepper`を選び、δt=mΔtを指定します。
電子を光より細かくする方式や非整数比は、この入口では対応していません。
途中Aの補間、返す電流の時間平均、未来電流の予測は自動適用しません。
半ステップの原点は光のΔt/2です。電子のδt/2へ読み替えないでください。

## LD・SBE・TDDFTの混在に向けた入口

`mpi_mixed_multiscale`は、同じ1次元場にLDと合成SBEを配置する接続サンプルです。
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.mpi_mixed_multiscale NEW_OUTPUT
```
場1ランク、物質点2ランクで動かし、非ゼロの応答と独立した直列更新との一致を検査します。点ID10/20と物質キー、A/c・電荷電流j、通信時間を保存します。LDは端点A差分からEを得ます。FDTDのE/H更新の半陰的LD更新と同じ方式ではありません。

4ランクにして`--runtime RUNTIME --bundle GS_BUNDLE --input rt.inp`を指定すると、管理済み直列TDDFTワーカーを第三点に接続する入口を使えます。Si入門系の実GS（PZ、16³格子、2×2×2 k点）を用いた4ランク・100ステップの三種類混在実行は、直列計算と完全一致しました。実GSと対応計算プログラムを明示的に用意してください。これは管理済み直列ワーカーの検証で、TDDFT群内部のMPI並列とは別の経路です。光学物性の収束は保証しません。

最終構成は、FDTDランク内の多数のLD状態と、別MPI群のSBE/TDDFT状態の混在です。この小規模サンプルの「LD一セルに一ランク」を本番の配置方針にしないでください。実材料の収束や三次元混在対応を保証するサンプルではありません。

## FDTDのE/H更新内のLDと、SBE・内部MPI TDDFT

`mpi_mixed_native`は、場1ランクが二種類のLD領域を持ち、別の1ランクがSBE、別の2ランクが1点のTDDFTを担当する接続試験です。外側4ランクでTDDFTの軌道分割を内部2ランクにします。
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native BUILD_JSON SERIAL_RUNTIME GS_BUNDLE NEW_OUTPUT
```
`--tddft-ranks 1`なら外側3ランクです。`--without-ld`はLD領域を真空にする対照条件です。BUILD_JSONは同じMPI環境で明示ビルドした`tools/build_embedded_tddft.py`の記録、SERIAL_RUNTIMEは応答再計算の比較用です。自動ビルド・ダウンロードは行いません。

LDはFDTDのE/H更新の既存の係数・補助量・更新順を使います。電子状態はA/c駆動を維持し、受け渡しは電荷電流jです。点ID10はSBE、20はTDDFT、LD領域ID1/2は場の材料格子上で管理します。電子点の周辺はLDと重複させません。半ステップずれの場時計と物質の局所時計を区別します。

この40³格子・電子2点の小さな三次元配置は接続検査用です。TDDFTの費用は独立した電子計算点の数と各点の条件から見積もります。巨大な多数LD、分散した複数FDTDランク、全計算再開、物理収束の検証とは区別してください。計算処理異常は回復可能ではなく、サンプルはMPIジョブを停止します。

検証済み: 128ステップ、TDDFT内部1/2ランクの場・電流比較、直列応答再計算、LDなし対照、LD単独の従来一致、wheel導入後実行。

### FDTD群も並列化する

場をy方向に2分割する例（場2＋SBE1＋TDDFT1＝外側4ランク）:
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native BUILD_JSON SERIAL_RUNTIME GS_BUNDLE NEW_OUTPUT --field-grid 1 2 1 --tddft-ranks 1 --compare REFERENCE_OUTPUT
```
REFERENCE_OUTPUTには、同じサンプルを場1ランク・TDDFT1ランク（外側3ランク）で実行した出力を指定します。`--compare`を省略すれば単独実行です。比較は同じステップ数・dt・材料設定・点順を要求し、A/c・E・jの履歴を確認します。必要な外側ランク数は`product(field-grid)+1+tddft-ranks`です。

x/y/z各方向の2分割は、128ステップで場1ランクの結果と完全一致しました。y/z分割では両LD材料が両方の場区画に分かれます。場2ランクとTDDFT内部2ランクを同時に使う5ランク構成は、今回の4コア枠では未検証です。大規模性能・メモリ上限の保証ではありません。

## 物質ID・並び・厚みからMPI構成を準備する

`salmonpy.layers.assemble_native_layers` は `salmonpy.native-layers/1` の配置と、物質IDからLDモデルまたは `MaterialBinding` への辞書を受け取ります。物理パラメータと初期状態は既存の設定ローダーで用意し、配置ではIDを参照します。自作応答コードも明示的な `MaterialBinding` で接続できます。

```python
import json
from salmonpy.layers import assemble_native_layers

layout = json.loads(layout_path.read_text())
assembly = assemble_native_layers(
    layout, materials, grid=grid, dt=dt, steps=steps, source=source,
    field_grid=(1, 1, 1),
    ranks_per_point={"sbe-point": 1, "si-tddft": 2}, rank_budget=4,
)
report = assembly.record()
print(report["required_ranks"], report["layers"])
# parallel_plan を ParallelContext.create、calculation と points を
# NativeEHField、bindings を ResponseSession に渡します。
```

上の変数は事前に用意したモデル、Grid、PlaneWaveと計算条件です。構成の作成はソルバー・MPIの起動やダウンロードをしません。表示された必要ランク数で、環境のMPI起動方法を使います。

`examples/mixed_layers.json` はSBE、Si、真空、Drude、Lorentzの順の例です。長さは明示的にBohr。各層は一意な `id`、`material_id`（真空はnull）、`thickness`、横方向2軸の `transverse_cells` を持ちます。`axis` は光源の伝播軸と一致させ、`origin_cell` は最初の軸方向セルと横方向の基準セルです。厚みは格子幅で切り上げ、要求値・実際の厚み・終端を含まないセル範囲・物質ID・ランクを記録します。横方向の開始位置は `anchor-count//2` です。

電子物質の各格子セルに独立した状態とMPI群を割り当て、LDは場のランク内で管理します。有限の直方体配置であり、無限膜の均質化や代表点への間引きはしません。厚みや断面積を増やすと電子点と必要ランクが増えます。ランク予算超過は警告のみで、全物質点と必要ランク数を維持します。実行には表示された必要ランク数が必要です。未知のID、計算処理不整合、吸収境界との重なり、LD構成則の近傍に入る電子点は拒否します。真空の隙間も明示指定が必要です。ランク予算はメモリ上限ではなく、`memory_bytes` は未推定です。初期状態準備、MPI起動、物理的な収束確認は別途行います。

上記4ランクの `mpi_mixed_native` コマンドに `--layers 配置JSONのパス --rank-budget 4` を追加できます。このサンプルの既知IDは `sbe-point`、`si-tddft`、`drude`、`lorentz` です。公開の構成関数では任意の明示的な物質IDを使えます。SBE/LDだけの配置ではTDDFTの計算プログラムとGSは不要で、サンプルの位置引数には未使用の仮パスを指定できます。LDだけならFDTD単独入口を使います。

### 同じ物質から複数の独立点を作る

同梱の配置JSONを読み、Si層の厚みを2から4 Bohrへ変えると、Siが2セルになり、同じ初期状態を使う独立したTDDFT点が2つ作られます。

```python
import json
from pathlib import Path

layout = json.loads(Path("mixed_layers.json").read_text())
for layer in layout["layers"]:
    if layer["material_id"] == "si-tddft":
        layer["thickness"] = 4
Path("two_si_points.json").write_text(json.dumps(layout, indent=2))
```

`mpi_mixed_native` に `--layers two_si_points.json --tddft-ranks 1 --rank-budget 4` を指定して4ランクで実行します（場1＋SBE1＋TDDFT1×2）。物質IDは共通でも、点IDとMPI群と時間発展状態は別です。厚みを増やすと後続の層も移動するため、報告されるセル範囲を確認してください。

SBEを2点にする場合は、上の条件を `sbe-point` に変更します。どちらも128ステップで各点の異なるA/c履歴を独立に再生し、電流一致を確認しています。同一プロセスに複数のPythonから直接呼ぶTDDFT状態を置く検証ではありません。

### 結合サンプルの再実行による保存／再開

`mpi_mixed_native` の `--save-at 64` は64ステップで停止し、出力先の `checkpoint/` に入力照合情報とA・E・電流履歴を保存します。同じ全ステップ数・配置・ライブラリ・GS・MPI構成を指定し、新しい出力先と `--resume 保存先/checkpoint` で再開します。`--compare 連続実行の出力先` で最終履歴を比較できます。

これは初期状態から保存時刻まで場・LD・電子状態を同じ順序で再計算する再開です。過去のA・E・電流が完全一致することを検査してから続きを計算します。内部状態の直接保存ではなく、過去部分の計算時間が再び必要です。初期状態とライブラリを保持してください。現時点では同じ環境・構成の同梱サンプル専用です。汎用の結合状態アーカイブは未実装です。同梱サンプルの直接復元は次節を参照してください。

### 内部状態を直接保存して再開する

POSIX環境では、`mpi_mixed_native` と `mixed_hse_models` の定期保存・時間制限による停止時保存は、最新の成功世代を1つ保持します。全ランクで保存成功を確認した後、同じ実行で作成した直前の定期保存を自動削除します。再開元、明示指定の保存、観測出力、別実行のファイルは対象外です。実行中は出力先を外部から変更しないでください。整理を完了できない場合は標準エラーに理由を出し、旧世代や退避物が残る場合があります。

**MPI配置を変更して再開する場合**は、保存ジョブと再開ジョブの両方で全ランクに `--checkpoint-repartition` を指定します。定期保存・時間指定保存にも同じ指定を使います。手動保存と読取は `mpi_mixed_native` では `--direct-save-at` と `--direct-resume`、`mixed_hse_models` では `--save-at` と `--resume` です。前者のリプレイには使えません。場の分割は `--field-grid PX PY PZ` で指定します。物質グループと地点対応を保ち、各バックエンドが対応する分割だけ変更できます。例えば単一Γ点のPacked ACEでk点分割の変更はできません。再分割指定なしで保存したデータは、元の配置で再開してください。

再分割指定だけでは保存されません。保存しない再開では `--confirm-checkpoint no --confirm-timed-checkpoint no` を明示します。保存する場合は保存の有無と時間指定の有無をそれぞれ確認し、時間指定値・保存見積り・余裕の合計をジョブ時間上限未満にしてください。

同梱の `mpi_mixed_native` で `--direct-save-at 64` を指定すると、64ステップで停止し、`OUTPUT/direct-checkpoint/` に各ランクの内部状態を保存します。同じ入力・ライブラリ・GS・MPI構成で、新しい出力先と `--direct-resume 保存先/direct-checkpoint` を指定すると、保存時刻までの時間発展を繰り返さずに再開します。全ステップ数は元の128のまま指定します。`--compare 連続実行の出力先` で比較できます。`result.json` の `restored_step` と `native_steps_this_job` が開始時刻と今回の実行ステップ数です。

保存対象は計算処理のE/H・PML、LDのP/J/Qと旧場、電子の波動関数バッファ・密度・局所ポテンシャル・Hartree履歴・RT履歴・A・電流、Pythonの積算A・直前電流・時計です。SBEの密度行列も直接保存します。復元時は静的な入力・係数・初期資源を準備してから動的状態を読みます。全ランクのファイル一覧とSHA256を記した完了ファイルがない保存、不一致の入力・ライブラリ・構成は拒否します。

対象は同じ環境・分割を使う周期結晶・中点伝播サンプルです。XCはPZ、TB-mBJ（自動／固定cval）、Libxc-PZ／PBEに対応します。Libxcには対応ライブラリを明示ビルドした計算プログラムが必要です。自作の計算コードの汎用保存、別MPI分割、HSEや他のXCは別途対応・検証が必要です。既定の失敗時に元の状態を保つ復元では扱える復元用の別状態の準備失敗時も元の状態を維持します。明示的な無保護経路や未処理の計算処理異常には再試行保証がありません。大きな状態の保存量とメモリには余裕を持たせてください。

直接保存形式v2はXC名・導関数設定・入力cvalを照合し、Libxcのハンドルは新しい初期化で再作成します。元の計算プログラムと保存ファイルのハッシュを保持してください。サンプルのRUNTIME引数には管理済み計算プログラムのほか、明示構築・監査したシリアル参照計算用のシリアル版SALMON実行ファイルも指定できます（MPI版を参照用子プロセスに使わないでください）。別のXCを試す場合は、そのXCで用意したGSとRT入力を使います。

#### TB-mBJ／Libxc-PBEの内部MPI直接再開

同じXCで準備したGS/RTバンドルを使い、外側4ランク（場1、SBE1、TDDFT軌道分割2）で実行します。`--tddft-ranks 2 --rank-budget 4 --layers 配置JSON` を指定し、連続実行、`--direct-save-at 63` で止める保存実行、新しい出力先への `--direct-resume 保存先/direct-checkpoint --compare 連続実行出力先` の順で実行してください。全ステップ数は128のままです。

TB-mBJ（自動係数／cval=1.2）とLibxc-PBEで、この構成の再開後65ステップと連続128ステップのA/c・E・電流がビット単位で一致しました。同じ二段階MPI構成での直接再開の検証であり、MPI分割を変更する再開は対象外です。場2ランクとTDDFT2ランクを同時に使うにはSBEを含め5ランクとなり、今回の4コア枠では未検証です。

直接再開のチェックサム検証はランク間で分担します。ランク0が完了manifestの原文を照合し、各ランクが担当範囲を検査します。検証がすべて成功したことを確認してから内部状態を復元します。保存先は全ランクから同じ内容を参照できる共有ディレクトリが必要です。ノードごとの異なるローカルコピーは対象外です。`result.json` の `checkpoint_validation` に各ランクの検証ファイル数・バイト数を記録します。ステッパーの `checkpoint_validation` はランク0では全ランク分、他のランクでは自分の1件だけを含むリストです。 MPIの Gather を使う場合、ランク0の一覧は参照専用で、各項目は参照時に生成します。編集する場合は list(coupled.checkpoint_validation) でコピーしてください。

## HSEを外側MPI／FDTDへ接続する

`FastHSEMaterialProvider` と `FastHSEResponseBackend` は、HSEの専用serialワーカーを既存のA/c→電荷電流j仕様へ接続します。FDTDは既存のMPI入口、LDは場ランク内、各HSE点は1ランクの物質群が独立した子プロセスを所有します。HSE内部MPIは使用しません。呼び出し元プログラムのカレントディレクトリを変更せず、import時にMPI初期化・ビルド・取得はしません。

```python
from salmonpy.fast_hse import FastHSEMaterialProvider, FastHSEResponseBackend
from salmonpy.material_response import MaterialBinding

binding = MaterialBinding(
    "hse-point",
    FastHSEMaterialProvider(bundle_directory, "rt.inp", max_steps=256),
    FastHSEResponseBackend(worker_build_json, existing_work_root, threads=1),
)
# このbindingを既存のassemble_native_layers / ResponseSessionへ渡します。
```

監査済みHSEの構築記録から、ワーカーを新しい外部ディレクトリへ明示構築します。対応するHSE計算プログラムを使用してください。

```sh
python tools/build_fast_hse_worker.py FAST_PR_BUILD_JSON NEW_WORKER_DIRECTORY
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 3 python -m salmonpy.examples.mpi_mixed_native FIELD_BUILD_JSON UNUSED_REFERENCE HSE_BUNDLE NEW_OUTPUT --fast-hse-build NEW_WORKER_DIRECTORY/build.json --layers PATH_TO_mixed_hse_layers.json --dt .001 --steps 256 --rank-budget 3
```

`mixed_hse_layers.json` はLD2材料＋SBE＋HSEの配置です。`UNUSED_REFERENCE` はこのHSE専用例では未使用の位置引数で、存在しない仮パスで構いません。HSEの独立参照計算は同じ専用ワーカーで行います。場2ランクでは `mpiexec -n 4 ... --field-grid 1 2 1 --rank-budget 4` とします。各HSE群は1ランク限定です。子ワーカーがその群の割り当てCPUを使い、呼出元ランクは応答を待ちます。OpenMPを増やす場合は別途CPU予算を割り当ててください。

入力は `tddft_response`、`xc='hse06'`、明示的な高速伝播器（`hse_taylor4`／`hse_taylor4_full`／`hse_ptcn`）を含む元GS/RTバンドルです。ワーカーは選択したdtと上限ステップ数だけを設定し、他の物理条件を保持します。内部並列数は1、学習型には対応するdense-k／固定占有／全支持領域の条件が必要です。初期ゼロ場のサンプルは初期HSE電流が1e-12 au以下であることを要求し、基準電流を差し引きません。合成テスト入力は `tools/prepare_fast_hse_coupled_fixture.py` で作れますが、実材料のGSや物理収束の代わりにはなりません。

`--direct-save-at 127` で場/PML/LD/SBEとHSEワーカーの内部状態を同時刻に保存し、新しいジョブで `--direct-resume SAVE_OUTPUT/direct-checkpoint --compare CONTINUOUS_OUTPUT` を指定します。HSEのLOAD応答により受理済みステップ・電流も復元し、保存したA・結合履歴と照合します。過去127ステップを再実行せず、残り129ステップを進めます。共有保存先・同一ワーカー／初期バンドル／入力／MPI構成が必要です。新しいワーカーの初期資源作成と、検証用の独立参照再生は別途行います。

対象はmacOS/Linux向けPOSIXワーカー（`/dev/stdin`使用）です。今回の実測はApple Silicon。このワーカー方式ではHSE内部MPIを使いません。変更した分割への再開、GPU、任意計算処理の一般保存、計算処理異常後の継続は未対応です。

HSEワーカーへの入力は原子単位（unit_system=au）に限定します。内部パルスを無効にし、ae_shape1はnoneまたは明示的なゼロimpulse、ae_shape2はnone、trans_longiはtrとします。FDTDからのAと内部パルスの二重駆動を拒否します。状態のtimeは受理済みstep×dtです。

## HSEの内部k点MPI

`salmonpy.fast_hse_mpi.NativeFastHSEBackend` は、Python側で用意した物質コミュニケータ内でHSEを集合的に実行します。MPIの初期化・終了は呼び出し元プログラムが管理します。import時にMPI読込やビルドは行いません。1群1点、1プロセスにつき初期化1回、メインスレッド専用です。呼出中は作業ディレクトリを一時変更するため、相対パスを使う別スレッドと併用しないでください。

`tools/prepare_hse_rt_state.py NEW_SOURCE --explicit-routing` で新しいソースを準備し、`tools/build_fast_hse_mpi.py PREPARED_SOURCE NEW_OUTPUT --jobs 2 --cmake-arg=...` で明示ビルドします。呼び出し元プログラムと同じMPIのFortran/Cコンパイラ、OpenBLAS/LAPACK、FFTW、必要ならLibxcのパスをRUNTIMEガイドに従って指定します。MPI/HSEを必須とし、GPU・Poisson-FFTW・ScaLAPACK・EigenExa構成は拒否します。記録にはソースとアダプターのハッシュを含めます。実行エンジンは固定したHSEのみです。

```python
from salmonpy.fast_hse import FastHSEMaterialProvider
from salmonpy.fast_hse_mpi import NativeFastHSEBackend
from salmonpy.material_response import MaterialBinding

binding = MaterialBinding("hse-point",
    FastHSEMaterialProvider(bundle_directory, "rt.inp", max_steps=256),
    NativeFastHSEBackend(mpi_build_json, existing_shared_work_root))
# assemble_native_layers / ParallelPlanでこの点に2ランクを割り当てる。
```

分割を省略した既定経路は、群全体をk点で分割します（`nproc_ob=1,nproc_rgrid=1,1,1`）。ランク数はk点数以下にします。計算処理は`nproc_k`を群サイズに、dtと容量を指定値に設定します。群に十分なk点を用意してください。外場・固定占有・全支持領域の制約は上記と共通です。 通常ACEの全k点HSE06では `decomposition=(1,2,1,1,1)` で軌道分割を選べます。入力条件と同一分割の保存／復元は[HSEの軌道並列](SHARED_HSE.md#軌道空間mpi分割)を参照してください。この指定を省略したサンプルは引き続きk点分割です。サンプルでは結合後の独立比較用にserialワーカーのビルド記録も指定します。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 4 python -m salmonpy.examples.mpi_mixed_native FIELD_BUILD_JSON UNUSED_REFERENCE HSE_BUNDLE NEW_OUTPUT --fast-hse-build SERIAL_WORKER_BUILD_JSON --fast-hse-mpi-build MPI_BUILD_JSON --hse-ranks 2 --layers PATH_TO_mixed_hse_layers.json --dt .001 --steps 256 --rank-budget 4
```

場1＋SBE1＋HSE2で4ランクを使い、2種類のLDは場ランク内に保持します。同じ引数で連続実行、`--direct-save-at 127`、新しいジョブで`--direct-resume SAVE_OUTPUT/direct-checkpoint --compare CONTINUOUS_OUTPUT`を順に実行します。HSEは群サイズ・群内ランク・k範囲を含むランク別ファイルを保存し、全ファイルを検査してから数値状態を反映します。初期化は静的な交換／FFT資源を再構築し、過去の時間発展は行いません。同じバイナリ・元GS・入力・分割と共有保存先が必要です。早期の不正・切断ファイルは数値反映前に拒否します。既定の失敗時に元の状態を保つ復元では、扱える復元用の別状態の準備失敗時も元の全状態を維持します。明示した無保護経路や未処理の計算処理異常には再試行保証がありません。

Apple Siliconで微視的8³格子・4×1×1 k点の合成入力を実測しました。Taylor／学習PT-CNとも場1＋SBE1＋HSE2、dt=.001、256ステップ中127で直接保存し、残り129回の呼出後にA/c・E・jの全履歴がビット単位で一致しました。独立serialHSE応答との最大HSE電流差は4.07e-16／1.71e-16 auです。接続・再開の回帰検査であり、物理収束・大規模性能の保証ではありません。

層構成時、計算処理は任意で `supported_group_sizes=(1,2)` のように対応ランク数を宣言できます。空でない正の整数の重複なしtupleに限定し、未対応ランク数はMPI・初期状態準備より前に拒否します。HSEは `(1,2)` を宣言します。宣言しない自作の計算コードは既存のexecution・分割検査を使います。この属性は数値精度・再開機能の認証ではなく、直接ResponseSessionへ接続する場合にも、同じ検査と宣言のランク間照合を物質準備前に行います。

直接保存の外側形式は`salmonpy.native-direct/4`です。入力・計算プログラム・保存対応の宣言・MPIの群と点の所有関係を照合してから読み込みます。既定では保存時と同じ分割が必要です。分割変更は後述の対応範囲で明示指定してください。旧形式の読替えは行いません。既存の`direct-state/1`結合アダプターでは、形式・保存／復元操作・群内分割を明示します。共通処理は宣言の整合と外側ファイルを検査し、独自の数値データの検査と復元はそのバックエンドが担当します。snapshotメソッドがあるだけでは直接保存対応とみなしません。

保存対応の宣言とMPI互換性の照合は共通API `salmonpy.checkpointing` を使います。自作の計算コードや直列呼び出し元プログラムからの利用は[CHECKPOINTING.md](CHECKPOINTING.md)を参照してください。外側の形式と各バックエンドの内部形式を区別してください。

計算処理混在サンプルの場・電子・LD/SBE保存処理も `CheckpointTarget`／`execute_checkpoint` を通します。外側の形式とバックエンドの対応情報を照合し、コールバック失敗を共有した後は次の処理へ進みません。完了情報の公開失敗も全ランクへ通知します。

通常サンプルの`--direct-resume`は失敗時に元の状態を保つ復元が既定です。場内LD・SBE・Pythonから直接呼ぶTDDFT／HSEとPython側の時計・電流を、全群の候補成功後に反映します。古いABIと即時LOADのみの対象は読込前に拒否し、自動で従来方式へ切り替えません。通常サンプルは保護付き復元に統一しています。途中失敗からの継続・再試行と保証範囲は[CHECKPOINTING.md](CHECKPOINTING.md)を参照してください。

`--memory-budget-gib 4`は全MPIランク合計4GiBの助言予算です。通常状態と復元用の別状態の同時保持分を報告し、超過時も停止しません。[MEMORY.md](MEMORY.md)を参照してください。

## 混在サンプルのIDと再開

`python -m salmonpy.examples.mpi_mixed_native` は `--run-id`、論理点ID、物質ID、物質定義・初期状態のSHA256、MPI所有ランク、LDの材料番号対応を保存します。`mixed-example` は試験用の既定ラベルです。実験ごとに明示した `--run-id` を使用してください。定義の識別には出力先や一時ディレクトリを含めません。

`identity.json`、通常実行の `result.json` と `point-response` アーカイブに同じ識別情報を引き継ぎます。直接保存の外側の形式は `salmonpy.native-direct/4`、再計算方式は `salmonpy.native-replay/2` です。数値状態の内部形式と更新順は変更しません。直接復元はIDとMPI分割を数値状態の読み込み前に照合し、保存時は全ランクでのID一致を検査します。

旧版向けの引数・再開形式・欠落項目の補完は提供しません。現在のAPIと保存形式を使用してください。混在計算サンプルは常に物質・初期状態の識別情報を保存します。

## Pythonから直接呼ぶTDDFTの更新前エラー拒否（限定対応）

新しく準備・ビルドした標準embedded TDDFTには `sp_tddft_error_protocol() == 1` があり、以下を結合先の物質MPI群だけで照合します。10: 不正・非有限入力／古いA／入力ファイル不在、11: ランク間不一致、12: 状態未作成・使用済み初期化、13: ステップ上限、14: 未確定の復元用の別状態あり。これらは数値更新前に全ランク同じコードで返り、既存の最後に成功した計算状態を変更しません。初期化前の10/11は初期化から終了までの期間を消費せず、Pythonからも入力を修正して初期化を再試行できます。失敗時の作業ディレクトリは診断用に残ります。

Pythonは版付きの仕様と全ランク一致を確認できた拒否だけを `InputError` とします。旧ライブラリ・未知のコード・非有限な戻り値は `RuntimeFailure` のままで、状態保持を推定しません。MPI群の全員が同じ入口へ参加する必要があります。無効なポインタ、MPI・プロセス異常、確保失敗は対象外です。本項の更新前検査ではソルバー深部を扱いません（次節の限定した深部復帰を参照）。初期化に入った後は引き続き1プロセス1初期化から終了までの期間です。HSEとPythonから直接呼ぶFDTDのエラー仕様はこの変更では拡張していません。

この保証は個別TDDFT状態の更新前拒否です。結合ドライバで他の部品が既に進んだ場合、全体の巻き戻しを保証せず、従来どおりセッションを失敗扱いにします。通常計算中の一般的な原子性が完成したとは判断しないでください。

## 格子サイズと並列数を選ぶ

利用可能なメモリとCPU数を指定し、OSや他の処理に必要な余裕を残してください。メモリ予算は警告の目安で、計算規模を自動変更する設定でも、実行を停止する上限でもありません。

`mpi_mixed_native` の `--field-shape 96 96 96` はFDTDの格子点数を変更します。各軸は40以上の偶数で、MPI分割に整合させます。既定値は40³のままで、格子間隔も2 bohrのままです。外側の真空領域が広がるため、異なる格子サイズを同一物理条件の比較に混ぜないでください。既定の物質点の物理座標は保ちます。電子状態のGS格子・k点は変更しないため、96³のTDDFT検証を意味しません。この3D例は接続検証です。実用途では次元を構造に合わせ、TDDFT点数と各点の条件から費用を評価します。

FDTD2＋SBE1＋TDDFT2は `mpiexec -n 5 ... --field-grid 1 2 1 --tddft-ranks 2`。FDTD12＋SBE1＋TDDFT2は `mpiexec -n 15 ... --field-grid 3 2 2 --field-shape 96 96 96 --tddft-ranks 2`。`...` には既存のPythonモジュール呼び出しとBUILD・RUNTIME・GS・新規出力先を入れます。`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` を指定してください。

ソース配布の `tools/test_mixed_scaling.py BUILD RUNTIME GS NEW_OUTPUT --rank-budget 18 --memory-budget-gib 48` は導入済みwheelを用い、同じ96³の入力で4/5/7/11/15ランクを順番に2回ずつ比較します。各計算のA/E/jを最初の計算と照合します。格子サイズが違う結果は比較拒否します。MPI実装固有の引数は `--launcher-arg` で指定し、計測中は他の重い処理を避けてください。

結果の `coupled_loop_seconds_max` は初期化・保存・直列参照計算を除いた時間発展区間です。通信計測には待ち時間が含まれ、純粋な通信帯域ではありません。FDTD内部のハロー通信は個別に分解していません。メモリは各ランクのピークRSSの和であり、同時刻の総常駐量や全システム使用量ではありません。時間・資源の計測失敗を計算失敗と混同しないでください。短い反復測定だけで一般的な並列効率や物理精度を保証しません。

## TDDFT深部の数値異常と直接巻き戻し

新しく準備・ビルドした標準Pythonから直接呼ぶTDDFTは `sp_tddft_recovery_protocol() == 1` を持ち、各ステップの数値状態をメモリへ退避します。伝播後の波動関数（20）、密度（21）、Hartree場（22）、XCポテンシャル／エネルギー（23）、電流／全エネルギー（24）を検査し、保護経路の伝播器エラー（25）も返します。検査は物質MPI群全体で合意してから戻ります。エラー時は波動関数・密度・場・伝播履歴・XC状態・カウンタ・管理フラグを最後に成功した計算状態へ直接戻し、伝播の再実行をしません。失敗したステップの通常RT出力も追加しません。

Pythonの `NativeTDDFTBackend` が返す状態の `advance(A_old,A_new)` は、版付き仕様と全ランク一致を確認できた復帰だけを `NumericalError` で通知します。`A` と `steps` はそのままで、原因を修正して同じ受理時刻から再試行できます。不正な波形を自動的に弱めたり、固定dtを変更したりしません。旧ライブラリや未知のエラーは `RuntimeFailure` の保守的な扱いを維持し、復帰を推定しません。

対象は周期・非スピン分極・固定イオン・中点伝播のPZ、TB-mBJ（自動／固定係数）、Libxc-PZ/PBEです。SOC、+U、jellium、イオン運動／力出力、Gram–Schmidt、projection/unfold、microscopic Maxwell結合などの保護対象外設定は更新前に15を返します。標準バッチ計算は従来の演算経路を使います。既存の外部checkpoint形式も変更しません。メモリ退避・有限性検査の費用が毎ステップ増えるため、資源見積もりには余裕を残してください。予算は警告のみです。

これはTDDFT群の状態保証です。FDTD・他の物質がすでに進んだ混在ステップ全体を自動巻き戻しする仕様ではありません。MPI／プロセス停止、確保失敗、未制御の外部ライブラリSTOP、初期化深部のSTOPや出力装置障害は未対応です。試験専用の一部ランク障害注入は `SALMONPY_RECOVERY_TESTING` を明示して別ビルドした場合のみで、本番ビルドには注入用C入口がありません。

## HSEの深部数値異常からの復帰

新しい `NativeFastHSEBackend` 用ライブラリは `sp_fast_hse_recovery_protocol() == 1` を宣言します。対応範囲は周期・非スピン分極・固定イオンのHSE06、Taylor4／学習PT-CN、物質群内k点分割のMPI1／2です。通常版HSEへの切替はしません。

各ステップ前に電子状態とACE・因子／PT-CN履歴・交換キャッシュ・カウンタを退避します。FFTプランやMPIコミュニケータなどの所有資源はコピーしません。波動関数・密度・Hartree・XC・端点の有限性検査に加え、対応したACE演算エラー、PT-CNの収束／Gram／射影検査、履歴更新エラーを物質群全体で合意して返します。最後に成功した計算状態を直接戻し、過去ステップや交換履歴を再計算しません。失敗試行の通常RT出力を追加せず、A・時計・電流・エネルギーを維持します。診断ログは残ることがあります。

Pythonは宣言された版と全ランクの既知エラーを確認できる場合だけ `NumericalError` を返し、同じ受理時刻から修正した入力で再試行できます。旧ライブラリ・未知エラーは `RuntimeFailure` の保守的扱いを維持します。dtや入力振幅を自動変更しません。退避と検査のメモリ・時間費用は増え、予算超過は警告のみです。

これはHSE物質群の保証で、FDTDや他の物質を含む混在ステップ全体の自動巻戻しではありません。初期化深部、確保失敗、プロセス／MPI停止、未制御の外部STOP、出力装置障害は対象外です。異常を捕捉できない場合に継続を推定しないでください。

検証用 `tools/test_fast_hse_deep_recovery_mpi.py BUILD GS NEW_OUTPUT --steps 32 --fault-step 13` は2ランク、OMP／BLAS1、外側のtimeoutで実行します。`--split` は4ランクの独立2群です。`--overflow-A 1e100` はPT-CNの実数値発散試験用で、科学計算の入力ではありません。`--faults` は `SALMONPY_RECOVERY_TESTING` を明示した別ビルドだけに使い、本番には注入用入口を含めません。合成小規模系の実装検証であり、物理精度の収束保証ではありません。

## Pythonから直接呼ぶFDTDの数値異常復帰

新しい標準呼び出し元プログラムが管理するMPIライブラリは `sp_eh_recovery_protocol() == 1` を宣言します。`NativeEHField.advance` は対応する検査付き入口を選び、場・PML・場内の全LD・電流格子・時計をメモリ退避します。E更新後（20）、LD更新後（21）、H更新後（22）、点サンプル／積算A／通常観測出力の演算（23）の異常を場MPI群で合意し、退避した状態へ直接戻します。波の再伝播はしません。既知の復帰では `NumericalError` を返し、PythonのA・E・時計・failedも維持するため、入力を修正して再試行できます。失敗試行の通常観測ファイルは追加しませんが、診断・進行表示は残る場合があります。

対象は現在のFDTDのE/H更新平面波経路と場内LDです。線形応答専用経路、ASE／ART、周波数別観測は更新前に拒否します。バッチFDTDは従来経路を維持します。新しい入口を持たない旧バイナリ・未知エラーでは復帰を推定せず、従来の失敗扱いです。初期化・確保・MPI／プロセス停止・外部STOP・出力装置障害は保証外です。場群単体の保証であり、`CoupledStepper`／`ResponseSession`全体を自動巻戻し・自動再試行する機能ではありません。退避と検査の費用を見込み、メモリ予算は引き続き警告に使います。

`tools/test_eh_deep_recovery_mpi.py BUILD NEW_OUTPUT` を1／2ランク、OMP／BLAS1、外側timeoutで実行します。`--split` は4ランクの独立2群です。`--faults` は明示した別の `SALMONPY_RECOVERY_TESTING` ビルドだけに使います。本番には注入入口を含めません。数値オーバーフローの試験値は科学入力ではありません。

## 明示した仕様での混在ステップ保護

`CoupledStepper.step_protected(targets)` は自作コードと完全な退避・復元コールバックを接続する任意の入口です。[STEPPING.md](STEPPING.md) と6ランクの `examples/mpi_protected_step.py` を参照。計算処理全体の保護は未対応で、個別ソルバーの復帰から推定しません。

監査済み計算処理全体の保護は [NATIVE_STEPPING.md](NATIVE_STEPPING.md) の別プロトコルと `--protect-steps` で利用できます。別のHSE GSは `--hse-bundle`、同時TDDFT／HSEの例は `examples/mixed_tddft_hse_layers.json` です。

## HSEの対称性opt-in

NativeFastHSEBackend(...,allow_symmetry=True)は内部kランク1／2・Taylor／PT-CNに対応し、学習には新しい履歴capabilityが必要。
通常混在例は--hse-symmetry --hse-reference-bundle FULL_K_BUNDLEを明示する。
Aが対称性を破ったときのInputErrorから、全体を戻すには--protect-steps／step_protectedを使う。
直接／保護付き再開と2種類の場内LD・SBE・PBE-TDDFT・HSE混在を検証した。
初期状態・場の局所方向・XCの適合性は別途確認する。極小勾配の安定評価と元の失敗例での検証も含め、
[対称性ガイド](FAST_HSE_SYMMETRY.md)を参照。

縮約k点の内部2ランクと同一分割での直接再開に対応します。追加の計算処理 k-MPI capabilityが必要です。分割変更による再開は未対応。詳しくは対称性ガイドを参照してください。

### 警告と実行エラーの区別

メモリ・ランク数の予算、推奨規模や物理精度の注意は警告として扱い、実行可能な計算を止めません。入力や刻み幅を自動変更しません。読み出せない・破損したファイル、配列寸法や実際のMPI分割の不整合、計算処理が停止する既知の未対応条件はエラーにします。未検証であることだけを理由に拒否しません。

HSE入力検査では、有限な占有数の範囲逸脱や電子数との和の不一致は警告のみで、値を切り詰めたり再規格化したりしません。起動時の波動関数検査はバイト数の整合確認にとどめ、巨大ファイルの有限性全走査を毎回追加しません。そのためNaNを含む軌道を起動前に検出する保証はありません。旧GSヘッダーから物理的なGSの同一性を証明することもできません。

SCF未収束は警告のみです。有限な保存状態は後続計算に使え、`GroundStateResult.converged=False` と保存された残差・閾値・反復数で識別できます。

HSEの計算処理起動前に、自動生成k格子と保持対称性の適合・代表点数・重み、物質種ごとの擬ポテンシャル参照、GSのヘッダー・占有数・軌道のバイト数を検査します。KYの検査は計算処理と同様に継続レコード・余分な末尾列・Eを省略した指数を扱います。他の認識済みPP形式は参照と読み出し可否までで、内容検査は計算処理に委ねます。対応GS形式は計算処理 endianの4バイトrecord marker・整数／論理値、binary64占有数、単一global real64／complex128軌道ファイルです。任意の `file_kw`、unfolding、偶数Gamma端点格子は現在のHSE経路の制約です。GSを作ったMPIランク数と今回のランク数の一致は要求しません。直接RT checkpointの分割互換性検査とは別です。

HSEの外場はCartesianの3成分A/cで、x・y・z・円偏光を固定z条件で制限しません。縮約k点では実際のAを各ステップで保持対称性と照合し、不適合なら状態変更前に拒否します。適合群がなければ全k点の初期状態を使います。新コアは一般セルの対称性付き初期化にも対応します。[対称性ガイド](FAST_HSE_SYMMETRY.md)を参照してください。

### HSEで独立した状態を使う

同じ物質から複数の計算を作る場合は[Python共有モデル](SHARED_HSE.md)を使います。
異なる物質入力は[モデル登録](SHARED_HSE.md#異なる入力のhseモデルを同一プロセスで扱う)で指定します。
状態ごとに波形・dt・容量・出力先を設定し、MPI群内で同じ順序で呼び出してください。
同時スレッド呼出しには対応しません。数値状態の復元と、保存済みテキスト出力の再開は
使用するチェックポイント入口の仕様に従ってください。



## FDTD＋内蔵LDのパフォーマンスモード

同じ入力で通常モードの計算を確認した後、場のオブジェクト作成時に明示します。場の担当MPI群の全ランクで同じ値を指定してください。実行途中には変更しません。

```python
field = NativeEHField(
    context, calculation, build_record, work_directory,
    points=point_indices, grid=field_grid,
    execution_mode="performance",
)
A_next = field.advance(J_previous)  # 通常どおり電荷電流密度を渡す
```

既定は `performance` です。異常調査には `execution_mode="checked"` を指定します。`performance` は毎更新の全配列有限値走査、A/Jのランク間一致検査、検査だけのMPI合意、更新前状態の自動コピー・自動巻き戻しを省きます。空間分割に合わせた `advance_owned` にも適用します。Aの積分もFortranで行います。

初期化時の入力・MPI配置・型・時刻の検査、ビルド時の禁止ソルバー監査、既存ライブラリのSHA確認は維持します。更新中もポインタ境界や状態寿命の最低限のローカル検査、物理演算に必要なハロー通信・電場採取、テンソルソルバーの収束／破綻処理、指定された通常出力は残ります。電流の値・単位・所有者・呼出順の正しさは呼出元の責任です。

性能モードでは異常値をそのまま返す場合があり、内部ソルバーの異常でジョブ全体が終了する場合もあります。失敗時の元状態保持や、その場での再試行は保証しません。必要な保存点は明示的に作り、再起動できるようにしてください。明示的な保護付き更新・収支観測・保存／復元を呼べば、その処理自身の検査やコピーは実行します。自動で隠して無効化しません。

この指定が省略するのはFDTDとその内部LD更新の診断です。SBE／TDDFT／HSEの物質更新や結合ドライバ外側の検査は現時点では変更しません。計算全体が無検査になる指定ではありません。マニフェストの `execution_mode` で場の設定を確認できます。

開発用の `tools/test_diagonal_field_energy_mpi.py` も `--execution-mode performance` を受け付けます。収支観測を指定しない実測では `--observe` を付けません。ツールの最終保存・資源計測は開発検査の出力であり、性能モードの毎ステップ処理ではありません。新しい `sp_eh_step_performance` を含む場ライブラリを明示的に再ビルドしてください。

## TDDFTの性能モード

`NativeTDDFTBackend(..., execution_mode="performance")` は、呼び出し元が
MPIを管理する経路で検査を省く指定です。既定は `"performance"` で、
バックエンドと返される状態の設定は読み取り専用です。検証対象は周期系・固定
イオン・スカラーのPZ、TB-mBJ、Libxc-PZ/PBEで、全A/cを与える横波配置と
middlepoint時間発展です。単一状態・共有モデル・異なるモデルの登録に対応します。
別プロセス型・HSE・分子には未対応です。

初期化・ライブラリのSHA256照合・明示的な保存／復元は検査します。更新時は
Pythonの新旧A・有限値・一致の検査通信、作業ディレクトリの検査合意、Fortran
の引数合意・全状態退避・異常復帰用の数値走査を省きます。物理計算に必要な
通信と更新順は維持します。配列形状・容量・有効期間の境界検査はローカルに
残します。各ランクが有効で一致した呼び出しを行う責任は呼び出し元にあります。
非有限値は伝播し、Fortranの異常でMPIジョブが終了する場合もあります。戻り値
で更新失敗を検出した場合は、そのPython状態を失敗扱いにし、通常モードの
「状態を保持して再試行」の保証で続行しません。

明示的な電子数取得・観測・保護付き操作・出力には検査と負荷が残ります。
外側の結合ドライバーとFDTDは別の設定です。同梱例 `mpi_coupled_tddft` の
`--matter-execution-mode performance` はTDDFTだけを切り替えます。
C入口 `sp_tddft_step_performance(Aold,Anew,J_matter)` はSALMONの物質電流を
返し、Pythonで一度だけ電荷電流へ符号変換します。この経路のAoldはABI上の
引数で、前ステップとの一致は検査しません。

小さな合成GSを用い、4種類のXCそれぞれで内部1・2ランクを比較しました。
通常・性能・変更前ライブラリの電流と実測電子数が完全一致し、明示的な
メモリ内復元後も一致しました。実材料の収束や一般的な高速化の保証ではありません。

## 共有・登録TDDFTの状態ごとのモード

`NativeTDDFTBackend(..., shared_model=True, execution_mode="performance")`
または `registry_model=True` で、通常のセッションが作る状態の既定値を指定します。
モデルを直接使う場合は `model.new_state(point_id, execution_mode="checked")`
または `"performance"` で状態ごとに上書きできます。省略時はモデルの既定値を
使います。`registry.open_model(..., execution_mode=...)` で登録モデルごとの
既定値も選べます。作成後の状態の選択は読み取り専用で、他の状態とは独立です。
同じ登録管理器を再利用しても、前の物質設定のモードを引き継ぎません。

性能更新でもハンドルの世代・有効期間・容量・ABIの境界はローカルに検査します。
トークン・新旧A・モデル切替の診断合意、数値走査、自動退避を省きます。
モデル入力・作業領域の切替と物理計算に必要な通信は残します。通常モードの
状態は従来の集合的検査を維持します。明示的な保存／復元は検査し、復元先の
状態のモードを変えません。性能更新の失敗時に自動復元・再試行は保証しません。

合成入力で通常・性能状態の交互更新、独立実行との比較、4種類のXC、異なる
PZ↔TB-mBJ・Libxc-PZ↔PBEの登録切替を内部1・2ランクで確認しています。
実材料の収束検証や速度評価ではありません。

## HSEの性能モード

`NativeFastHSEBackend(..., execution_mode="performance")` は呼び出し元が
MPIを管理する更新を切り替えます。既定は `"performance"` です。
選択は状態ごとに固定されます。単一状態・共有モデル・異なるモデルの登録に
対応します。別プロセス型には、下記の `FastHSEResponseBackend` の同名引数を使います。

新旧Aの合意、Pythonの有限値走査、電子状態・交換状態の自動退避、数値異常
復帰用の診断合意・走査を省きます。初期化・ライブラリ照合・ローカルな有効期間／
容量／形状・明示的な保存／復元・観測の検査は残ります。ソルバーの破綻判定、
FFT・Hartree・交換の計算に必要な通信、学習準備状態の通信も維持します。
縮約に残した対称性とAの整合条件は計算式の前提なので維持し、status34なら
更新前に拒否して有効なAで再試行できます。それ以外の更新失敗はPythonの
状態を失敗扱いとし、自動復元を保証しません。Fortranの異常でジョブが終了する
場合もあります。

学習用データを取り込む処理は、両モードでエネルギー・出力処理の前に保ちます。
状態が所有する一時フラグで処理順と異常復帰診断を分け、更新後に戻します。
プロセス共有の実行モード変数は増やしません。Taylor／PT-CN、全／縮約k点、
内部1／2ランクの合成入力で、電流・エネルギー・学習履歴とメモリ内復元後の
一致を確認しています。物理的収束や速度の評価ではありません。

`mpi_mixed_native --hse-execution-mode performance` は
`--fast-hse-mpi-build` を必要とし、HSE更新だけを
切り替えます。場と外側の結合処理は、それぞれの設定の検査を維持します。

## 共有・登録HSEの状態ごとのモード

バックエンドの `execution_mode` がモデルの既定値になります。
`model.new_state(point_id, execution_mode="checked")` または `"performance"`
で状態ごとに上書きし、省略時はモデルの既定値を使います。
`registry.open_model(..., execution_mode=...)` で登録モデルごとの既定値も
指定できます。セッションが登録管理器を再利用しても各物質設定の選択を維持します。
通常・性能の状態を混在でき、電子状態・交換資源・学習履歴・A／電流・出力履歴を
それぞれ保持します。プロセス共有のモード変数は追加しません。

性能更新でもハンドルの世代・有効期間の境界と、縮約対称性に関するAの数学的な
条件は維持します。診断用のトークン合意と自動復帰用コピーを省きます。
モデル入力・作業領域の切替、物理通信、学習処理順は維持します。通常モードの
状態は従来の検査・異常復帰経路を使います。明示的なメモリ／ディスク保存と
復元の検査・負荷は残り、復元先の状態のモードは変えません。性能更新の異常時に
自動復元を保証するものではありません。

`shared_fast_hse --execution-mode performance` はpoint-aを指定モード、
point-bを通常モードにし、point-aの再開も例示します。`--second-initial` を
指定すると、異なる入力モデルの登録を使います。通常の `mpi_mixed_native` の
`--hse-execution-mode performance` も共有HSE点に対応し、場・外側の結合検査は
それぞれの設定を維持します。

## 別プロセスの周期系TDDFT：性能モード

`TDDFTInitialState.new_state(..., execution_mode="performance")` または
`crystal.respond(initial, drive, execution_mode="performance")` でA駆動の
周期系ワーカーを切り替えます。`TDDFTResponseBackend(execution_mode=...)` も
応答セッションの各ワーカーへ選択を伝えます。外側セッション・場の検査は別設定
のままです。既定は `"performance"` で、状態ごとに固定されます。分子とHSEの
別プロセス型ワーカーは、この指定の対象ではありません。

ワーカーは専用の `INIT_PERFORMANCE` を受理し、
`SALMONPY_TDDFT_PERFORMANCE_V1` で応答する必要があります。古い実行
ファイルには自動で別の経路へ下げず、未対応を知らせます。モードはその子プロセス
の環境だけに渡し、Python本体の環境や同一プロセスで呼ぶ計算には設定しません。
初期化・実行ファイルのSHA256・通信形式／ステップ番号・容量・明示的出力の検査
は維持します。更新時のPython／ワーカーの入力・電流の有限値検査と、失敗後の
自動再起動・履歴再計算を省きます。失敗した性能ワーカーは閉じ、通常モードの
「状態を保って再試行」の保証で続行しません。物理計算・更新順・要求された電子数
出力・ソルバーの破綻処理は残します。新しい全体通信は加えません。

明示的な `snapshot()` / `restore()` と出力のため、受理済み履歴は保持します。
このワーカーの明示的restoreは、候補を起動して**保存履歴を再計算する方法**です。
波動関数内部状態の直接復元ではありません。snapshotの検査と再計算した電流の
比較は維持し、他方のモードで作ったsnapshotでも復元先のモードを保ちます。
明示的なsnapshot・出力保存では非有限値を検査します。GSコピーと整合性検査は
変更せず、この指定だけで起動時I/Oを減らすものではありません。

`tddft_response` と `mpi_tddft` の例は `--execution-mode performance` に
対応します。対応するワーカーを明示的にビルドまたは取得します。importでは
ビルドしません。

## 外側MPI結合の性能モード

`ResponseSession(..., execution_mode="performance")`、または `CoupledStepper.from_multiscale(..., execution_mode="performance")` で外側の性能モードを選びます。既定は `"performance"`。全ランクが同じ値を指定します。部品ごとの性能モードは別に指定してください。

A/J配列の形と所有者、時間ステップ番号、通信順序は維持し、通常の統合経路では局所の有限値検査を行い、異常確認専用の合意とA/Jの状態ヘッダーを省きます。`step_fields` の場の契約検査は残します。通常の更新には自動巻き戻しの保証はありません。明示的な `step_protected(targets)` は、このモードでも退避・復元・合意を実行します。

外側性能モードは、実際のE/H FDTD＋内蔵LD＋2点TDDFTでも検証しています。3／6ランク（FDTD 1／2分割、各TDDFT群1／2ランク）の96ステップで、通常の連続実行と通常／性能モードの明示的な保護復元・再試行後のA/E/Jが完全一致しました。既存の合成初期軌道を用いた接続試験であり、実材料の物理的収束や速度向上の証明ではありません。

HSEでも、`NativeFastHSEBackend(..., execution_mode="performance")` と `ResponseSession(..., execution_mode="performance")` を別々に指定します。E/Hの場も性能モードにする場合は `NativeEHField(..., execution_mode="performance")` を指定します。明示的な `step_protected(targets)` は場・LD・HSEの内部状態を退避し、処理途中に返された例外から復元して再試行できます。プロセス終了やMPI障害への復帰を意味しません。縮約k点では外場が保つ対称性の条件を引き続き満たす必要があります。

### A/E/H受け渡しの性能モード

調査には場、物質、外側の各APIで `execution_mode="checked"` を明示します。`mpi_coupled_tddft`、`mpi_mixed_native`、`mixed_hse_models` は `--audit` で一括指定できます。保存済み状態を扱う場合は記録済みモードに合わせてください。

座標格子FDTDの通常の分割performance更新では、状態コードを各ランクで判定します。異常時には検出ランクが場のステップ番号と原因を出力し、MPI全体の停止を要求します。数値内積、境界交換、点データの集約は維持します。

**停止動作**　標準の統合結合で `ResponseSession` が `performance` の場合、通常のstepで外側の異常確認通信を行いません。検出したランクがランク番号、群、試行step、原因を標準エラーに出力し、全参加者を含む複製通信器で `MPI_Abort(1)` を要求します。例外を捕捉しての継続や再試行はできません。独立した場・電子側の検査設定、初期化、単独セッション、独自の応答経路、明示的な保護ステップは別です。

`ResponseSession(..., field_contracts=contracts, execution_mode="performance")` を `PacketCoupledStepper` に渡します。A/E/Hの値の重複した有限値走査を省き、配列形状・単位・位置・時間ステップ番号の契約は維持します。通常の統合performance経路はH取得前の異常合意も省きます。`step_protected(targets)` は通常の結合と同じく明示的な退避・復元を行い、受け渡しアダプターのステップ番号と失敗状態も戻します。自作物質の内部状態と副作用を覆う `StepTarget` を指定してください。

分子の性能モードでも、本計算・自己真空参照FDTDと分子を一括で直接保存／再開できます。保存した時間ステップ番号をFortran側の値と照合し、別MPIジョブでの復元中に時間発展を呼ばないことを検証しています。条件と確認用の出力項目は [分子の放射・結合](DIPOLE_RADIATION.md) を参照してください。

## 別プロセス型HSEの使い分け

`FastHSEResponseBackend(..., execution_mode="performance")` で子プロセスの性能モードを選びます。既定は `"performance"`、選択は状態ごとに固定です。Python本体のMPI・作業ディレクトリ・スレッド設定を計算から分離できるので、この経路は維持します。1物質点に1つの直列CPUワーカーを使い、内部MPIを使う大規模計算や縮約k点には `NativeFastHSEBackend` を選びます。別プロセス型は従来から全k点の範囲で、縮約入力は初期化できません。性能モードによってこの物理対応範囲は変えません。

新しいワーカーは、初期化後・更新前に `MODE_PERFORMANCE` を受理し、`SALMONPY_HSE_PERFORMANCE 1` を返す必要があります。未対応の実行ファイルには黙って通常モードへ下げず、状態を閉じて未対応を知らせます。ビルドは明示的に `tools/build_fast_hse_worker.py` で行い、importではビルドしません。

更新時のA・電流・エネルギーの有限値走査と旧Aの照合、Fortran側の追加診断・自動退避を省きます。初期化、実行ファイルのSHA、通信形式・ステップ番号、形状・容量・有効期間、明示的な保存／復元の検査は維持します。数値演算と学習／出力の処理順は変更せず、既存の `rt_step(..., checked=...)` を使います。ワーカーの異常後に自動再起動・履歴再計算はしません。他の独立状態と呼び出し元を終了する処理は追加しませんが、その失敗した状態の継続は保証しません。

直接チェックポイントを復元する場合、復元先が選んだモードを維持します。保存形式はバックエンド側に委ね、旧Aの復元やファイルの認証は既存のチェックポイント契約に従います。`mpi_mixed_native --hse-execution-mode performance` は、MPI版と別プロセス版のどちらのHSEバックエンドにも選択を渡します。外側の結合モードは別指定です。


## 多数点の測定

`tools/measure_mixed_performance.py` で、実E/H・2種類のLD・独立SBE状態・共有モデルから
作る独立TDDFT状態の通常／性能モードを比較できます。9ランクの計算を直ちに起動する
開発用ツールなので、割り当て済みの計算資源で使います。両モードで毎ステップの明示的な
保護退避を維持します。必要な入力・測定値の意味・限界はMEMORYガイドを参照してください。
点ファイルを間引いても、マクロ点電流は全ステップ比較します。


観測間隔だけの効果は `measure_mixed_performance.py --study observation` で調べます。
64点・1024ステップ・9ランクを固定し、通常／性能と間隔1／16を各2回比較する計算を直ちに起動します。
マクロ点履歴は毎ステップ保持し、間引いたE/Hは行番号ではなく共通ステップ番号で比べます。
段階別のランクごとの時間と、参加ランク分を合算するPython通信回数の読み方はMEMORYガイドを参照してください。
計測のために保護退避や結合アルゴリズムを変更しません。


## 分子の電気・軌道磁気応答を反復して戻す（実験的）

ここで説明する`MolecularFeedbackStepper`は、同じ電子区間の終端場・分極を反復して合わせる入口です。[局所格子のナノ構造・分子サンプル](FDTD_MATERIALS.md#局所格子でナノ構造と分子を同時に計算する)は別の方式で、過去の場を外挿して電子を1回進め、得た電流で場を進めます。同一区間の反復は行いません。また、そのサンプルは直接真空自己場のE/H全体を差し引きます。本節の自己縦電場だけを除く方式と、精度・自己場の扱い・復元条件を取り違えないでください。

`MolecularFieldTransfer` と `MolecularFeedbackStepper` は、1分子状態・1つの源領域を
既存のE/HのFDTDへ接続する入口です。Hartree項を維持し、実際に注入した分極から
自己縦電場だけを引きます。磁化電流は一度だけ加え、磁場は引きません。
透磁率1、対応するYee配置、直交格子が対象です。スピン磁化は含みません。

呼び出し側で場と分子状態を準備してください。以下は計算ノード側で実行する更新です。
この入口はGSを作らず、ダウンロード・コンパイル・MPI初期化もしません。
分子状態は直接格子入力で初期化し、密度取得・軌道磁化・逐次格子入力の検証記録が必要です。
初期E/Hと格子配置は場・分子で揃えておきます。

```python
from salmonpy.near_field import MolecularFieldTransfer
from salmonpy.coupled import MolecularFeedbackStepper

# field, state, fine_grid は準備済み。start/cells は源を含むFDTD部分領域。
with MolecularFieldTransfer.from_field(
    field, fine_grid, start=source_start, cells=source_cells,
    dt=state.dt, optical_steps=10, magnetic=True,
) as transfer:
    coupling = MolecularFeedbackStepper.from_isolated(field, state, transfer)
    result = coupling.step()
    print(result["step_index"], result["converged"])
    print(result["interval"].work, result["work_gap"])
```

実行可能な関数例は `salmonpy.examples.molecular_feedback.feedback_steps`。
`python -m salmonpy.examples.molecular_feedback` は説明を表示するだけです。
寸法・原点・刻みは移送計画の作成時に固定します。分子の位置をFDTD点へ丸めません。
部分領域は、余白を含む分子の格子全体を覆う必要があります。
直接Coulomb計算の費用は部分領域のセル数の2乗に比例するので、全FDTD領域を渡さず
必要な部分領域を選びます。大きい領域は警告しますが、計算可能なら自動停止しません。

`optical_steps` は電子1更新に含める光更新数です。光の刻みは `state.dt / optical_steps`。
Hは半更新の両側を平均した整数更新の値を読み、電子へは区間の始端・終端を返します。
反復上限や混合率は `max_iterations`、`mixing`、`atol`、`rtol` で指定できます。
有限な未収束結果は警告と `converged=False` を残して継続します。
`work` の最初の4成分はFDTD仕事、補正場の仕事、自己エネルギー変化、その収支残差。
続く5成分は磁化電流の仕事、磁場変化からの仕事、その差、除去場への磁気仕事、Faraday残差です。
`work_gap` は測定した電子源と実注入源の仕事の差で、上記の離散式の残差とは別です。

自作コードは継承なしで接続できます。`sources()` は同じ分子格子上のP・Mを返し、
`advance(E, H_left, H_right, next_step)` が電子を1回更新します。保存・復元には既存の
`StepTarget` を渡します。自作の場や移送も、同じメソッド・刻み・配置の契約で置換できます。

```python
from salmonpy.stepping import StepTarget

targets = (
    StepTarget("field", field, save_field, restore_field, release_field),
    StepTarget("molecule", model, save_model, restore_model, release_model),
)
coupling = MolecularFeedbackStepper(
    field, transfer, sources=read_P_M, advance=advance_model, targets=targets,
)
```

対象は数値状態と出力の両方を覆ってください。`StepRecoveryError.original_preserved=True`
なら受理状態へ戻っており、同じ `step()` を再試行できます。Falseなら再試行せず、
対象を閉じてください。外側全体のMPIは作らず、場の担当群の呼出し順は利用者が管理します。

**検証範囲と残件**：C₂H₂・PZ・固定イオン・スピンなし、既存の実FDTDと1分子で接続・
反復・途中復元を検証しました。18×18×16の非立方格子と自作バックエンドも確認しています。
移送が保存するのは離散電荷と仕事であり、失われた空間分解能や多極子精度は自動で回復しません。
粗い格子で分子源が解像されるか、物理的な格子・時間収束を確認してください。
一括ディスク再開は下記の入口で行えます。分子内部の軌道MPIは末尾の専用入口を使います。複数分子の同時更新は未対応です。
同じ場に複数のstepperを作り順に呼ぶ方法は、分子を同時に更新する計算にはなりません。
途中で新しいcouplerを作り直す操作を、一括保存からの再開として使わないでください。

### E/H成分と物質を置く位置

基準点を `(i,j,k)` とすると、Ex/Ey/Ezはそれぞれ
`(i+1/2,j,k)`、`(i,j+1/2,k)`、`(i,j,k+1/2)` にあります。
Hx/Hy/Hzは `(i,j+1/2,k+1/2)`、`(i+1/2,j,k+1/2)`、`(i+1/2,j+1/2,k)` です。
同じ配列添字でも、成分間で同じ物理位置とは限りません。
等方・対角LDの各P/Jは対応するEの位置に置き、非対角LDは共通の物質点への平均と各E位置への返却を対にします。
結晶TDDFT/SBEは周囲のEをマクロ点へ平均してAを更新し、電流は各方向の隣接E位置へ半分ずつ戻します。
分子の移送は、分極を一つのマクロ点へまとめず、成分別のE位置へ配ります。
以下でいう面は、Yee格子のEが乗る辺を、電荷中心の周囲の制御体積から見た面です。
Hにも専用の成分配置を用い、E/Hを同じ位置とみなして受け渡しません。

### 粗い源格子への分配と場の返却

分子の分極は周囲の複数のFDTD格子面へ積分して分配します。
電荷の重みはセル中心間の距離による一次関数、分極の重みは隣り合う電荷中心間の区間の重なりから作ります。
係数は原点と格子幅から初期化時に一度だけ作り、毎ステップ使い回します。
分子からFDTDへの分配と、FDTDから分子への場の返却は、格子体積を含む転置の関係です。
これにより双極子、離散電荷保存、両側のJ・Eの仕事が対応します。
格子幅と原点が一致すれば、同じ分極がそのまま移ります。

源領域は、ゼロの周縁を含む分子格子の各側に少なくとも
`max(0, (FDTD格子幅 - 分子格子幅)/2)` の余白を設けてください。
これは分配先を切り落とさないための条件です。足りない場合は`start`と`cells`を広げます。
分子位置をFDTD格子点へ丸める必要はありません。配置や格子を変更したら移送オブジェクトを作り直します。

局在合成分極の15条件（格子幅比0.5〜8と3位置）では、双極子と一様E/Hの再現、電荷保存、仕事、磁気curlの対応を丸め誤差内で確認しました。
これは粗いFDTD格子で表せない近接場の変化や高次モーメントを復元する保証ではありません。
源幅・格子・時間刻みの収束は、物理的な応答について別途確認してください。

### 場・電子状態・分配履歴をまとめて保存する

電子更新を受理した後に、`coupling.save_checkpoint("checkpoint-002")` を明示的に呼びます。
自動保存は既定では行いません。保存先は新しいディレクトリにし、既存の保存を上書きしません。
光を電子より細かく更新する場合も、電子更新の途中ではなく、受理した境界で保存します。

```python
# 計算ノード：場と分子は準備済み
coupling = MolecularFeedbackStepper.from_isolated(field, state, transfer)
for _ in range(2):
    result = coupling.step()
coupling.save_checkpoint("checkpoint-002")
# ここでプロセスを終了できる
```

別のプロセスでは、同じ入力・計算プログラム・MPI分割で場と分子の受け皿を初期化してから読み込みます。
元のGSは引き続き参照できるようにしてください。保存処理はGSを複製せず、SCFも行いません。
**再開前に光の準備計算や過去の電子更新を繰り返しません。**

```python
coupling = MolecularFeedbackStepper.from_isolated(field, state, transfer)
history = coupling.restore_checkpoint("checkpoint-002")
print(coupling.step_index, field.step_index)  # 電子と光の番号を個別に確認
result = coupling.step()                     # 次の電子更新から続行
```

保存対象は、FDTD内部の場・PML・存在するLD状態と出力、電子の内部状態と出力、
分極・磁化の実測値と前回値、実際に注入した値、固定参照、移送の内部状態です。
実測値と注入値が有限の反復誤差で異なっていても、その違いを維持します。
光と電子の番号、および計算開始前に進めた光更新数の差も保存します。
移送係数は同じ幾何設定から初期化しますが、過去の時間発展や分極の再構築は行いません。
追加の解析履歴が必要なら、受理更新ごとに一つのJSONレコードを持つリストを
`save_checkpoint(..., history=records)` に渡すと、復元時に返ります。

読み込み時には入力・配置・計算プログラム・MPI分割・ファイル照合値・ステップ番号を検査します。
独立した候補へ読み込み、全て準備できてから切り替えます。
準備中の失敗では元の状態を維持し、`AtomicRestoreError.original_preserved=True` の場合は再試行できます。
自作候補の確定処理はI/Oや数値計算をせず、失敗しない所有権の切り替えにしてください。
確定段階の契約違反やOS/MPI障害まで無条件に巻き戻せる保証ではありません。

自作バックエンドでは、`checkpoint_backends={"field": field_disk, "molecule": molecule_disk}` を
`MolecularFeedbackStepper` に渡します。各バックエンドはJSON化できる`identity`、`step_index`、
`save(folder)`、`stage(folder)`を提供し、保存形式は自由です。
`stage`は元の状態を変えず、`step_index`・`commit()`・`discard()`を持つ候補を返します。
出力の差し替えには省略可能な`prepare_publish()`、旧資源の解放には`finish()`を使えます。
独自のMPIコールバックは、担当群内の呼び出しを完了してからエラーを返してください。

サンプル`feedback_steps`には`resume`と、保存して終了する`checkpoint`・`checkpoint_at`があります。
`steps`は再開分を含む最終電子ステップ番号です。
場・分子のMPI分割変更は後述の対応条件を確認してください。複数分子の同時更新は別の対応です。


### 分子内部MPIで反復と一括再開を使う

場を担当する全ランクが同じ順序で接続・更新・保存／復元を呼びます。
準備済みの`MolecularMPIController`と`restore_factory`は場グループのランク0だけが渡し、
他の場ランクは`None`を渡します。
分子内部の並列計算は、SALMONに既にある軌道・空間分割を使います。
この入口はそこから源を取り出して結合するもので、TDDFTやポアソン計算を新たに並列化するものではありません。
軌道1／2ランク、空間x方向2分割、軌道2×空間2の4ランクで反復と一括再開を確認しています。電子・磁気の源移送、
自己縦場の差し引き、電子1更新内の光の複数更新は同じ処理を使います。
反復で不採用になった候補は、メモリ上の電子状態と実際の観測出力を受理済みの番号へ戻します。

```python
coupling = MolecularFeedbackStepper.from_mpi(
    field, controller if field.context.is_leader else None, transfer,
    restore_factory=make_fresh_controller if field.context.is_leader else None,
)
result = coupling.step()
coupling.save_checkpoint(checkpoint_directory)
```

`make_fresh_controller()`は、**現在の分子とは独立した、用意済みのMPIグループ**上の
未更新のコントローラーを返す関数です。入力・ライブラリ・電子刻み・最大更新数・
分子のMPI分割を揃えます。同じグループや作業先を別のコントローラーで包む方法は使えません。
ライブラリは新しいMPI起動やランクの追加を行いません。
例えば場1＋分子2なら通常3ランク、独立の復元候補を1群予約すると計5ランクです。
準備済みの候補が複数ある場合は、例えば次のように順に渡します。

```python
available = iter(prepared_fresh_controllers)
def make_fresh_controller():
    return next(available)
```

再開は`coupling.restore_checkpoint(checkpoint_directory)`で行います。
候補側に電子状態を直接読み、場・分配履歴も含めた準備が成功してから、
元のコントローラーが参照する接続先を切り替えます。元オブジェクトへの参照は維持されます。作業先は候補側へ切り替わるため、以後の分子出力は
`controller.directory`から読みます。旧作業先の出力は上書きしません。
準備失敗なら候補を閉じ、元の場・電子状態・出力・分配履歴を保持します。
`AtomicRestoreError.original_preserved=True`なら再試行できますが、失敗した候補群は再利用せず、
次の未使用群を用意してください。分子グループは1プロセスにつき1寿命です。
候補と元の電子状態、場の候補を同時に保持するメモリも確保します。
`restore_factory`なしでも更新・保存は可能ですが、一括復元は実行できません。

サンプル`feedback_steps(..., molecular_mpi=True, restore_factory=make_fresh_controller)`も
同じ入口を使います。通常の反復はディスク保存をせず、明示した保存境界だけで書き出します。
保存後は光・電子の過去の更新を繰り返さず、復元した番号の次から進めます。
確認した短いC₂H₂試験では、分子1／2ランクは丸め誤差内で一致し、
同じ分割の一括再開・反復失敗後の再試行は連続実行とビット一致しました。
これは物理的な収束や、プロセス自体の終了・MPI障害からの回復を保証するものではありません。


分子を空間2分割する場合、分子を動かす`run_molecular_mpi`と場側の
`MolecularMPIController`の両方へ、例えば`decomposition=(1, 1, 2, 1, 1)`を渡します。
並びは`(k点, 軌道, x, y, z)`です。復元候補にも同じ値を使います。
波動関数の境界データ交換はSALMONの既存処理を使い、ハミルトニアンと同じ局所範囲で微分を評価します。
非局所射影は空間グループ内で合計してから各領域の磁気応答を求めます。
密度は軌道方向の合計済みの値を、代表の空間グループから一度だけ取り出します。
密度・磁化の単独取り出しはx/y/z方向の2分割と軌道2×空間2の4ランクも確認済みです。
双方向反復・一括再開は空間x方向2分割と軌道2×空間x2の混合並列で確認し、場は1／2ランクで確認しました。
分子の分割変更は後述の確認範囲で使えます。場の分割変更も後述の範囲で使えます。多数のランク・多ノードの精度と性能は別に確認してください。


### 軌道と空間を組み合わせる

例えば`decomposition=(1, 2, 2, 1, 1)`なら、分子は軌道2×空間x2の4ランクです。
`run_molecular_mpi`、`MolecularMPIController`、復元候補のすべてに同じ値を渡します。
並列化はSALMON既存の処理を使い、結合側に別のTDDFTソルバーを用意しません。

| 分子内部の分割 | `decomposition` | 場1を含む通常の総ランク数 |
|---|---|---:|
| 分割なし | `(1, 1, 1, 1, 1)` | 2 |
| 軌道2 | `(1, 2, 1, 1, 1)` | 3 |
| 空間x2 | `(1, 1, 2, 1, 1)` | 3 |
| 軌道2×空間x2 | `(1, 2, 2, 1, 1)` | 5 |

候補は同じ物質点の復元先として、独立した`solver_comm`と作業先を使います。
復元候補も4ランクずつ必要です。元状態を残しながら1回復元するなら計9ランク、
候補の失敗後にも別候補で再試行する2群を予約するなら計13ランクです。
更新と保存だけなら候補群を確保する必要はありません。
保存元のジョブに候補を置かず、再開先のジョブで確保する使い方も可能です。
候補の予約数が変わっても場の分割は揃えます。分子の分割を変える場合は後述の手順に従い、
再開先のコントローラーと候補を同じ分割にします。

固定イオン・スピンなしC₂H₂/PZの短い検証では、空間並列のみとの最大差は約7.1×10⁻¹⁵でした。
同じ混合分割で電子2・光1220を保存して終了し、別起動で電子3・光1230まで再開すると、
P/M・実注入源・E/H・仕事履歴と実際の観測出力は連続実行とビット一致しました。
反復中の失敗後の再試行も同様です。復元途中の失敗や候補枯渇時には、
元の場・分子4ランクすべての電子状態・分配履歴・出力を保持することも確認しています。
物理的な収束、多ノードや大きな並列数での性能を保証する検証ではありません。


### 場を複数ランクに分ける

場グループの両ランクで`NativeEHField(..., grid=(2, 1, 1))`を作ります。
各ランクは同じ源領域の設定で移送オブジェクトを作り、`MolecularFeedbackStepper.from_mpi`を呼びます。
分子の`MolecularMPIController`と`restore_factory`を渡すのは場グループのランク0だけです。
他の場ランクは両方に`None`を渡します。`feedback_steps`サンプルも同じ規則で、
全場ランクが同じ順序で反復・保存・復元を呼びます。分子側のランクは自分のグループで
`run_molecular_mpi`を実行し、場のstepperは呼びません。

分子密度の取り出しとP/Mへの変換は場の代表だけで行います。
必要な源配列と端点反復の判定を場グループ内で共有し、微視的密度や保存トークンは配りません。
FDTDは各Yee成分を所有する領域で源を受け取ります。
移送や利用者コールバックの局所的な失敗は、次の場の集団通信へ進む前に場グループ内で共有し、
全場ランクを受理済み状態へ戻します。更新ごとの全アプリケーション通信は追加しません。

場2ランク、分子`decomposition=(1, 2, 2, 1, 1)`なら通常は計6ランクです。
独立した復元候補1群を予約するなら計10ランク、復元失敗後に別候補で再試行する2群なら計14ランクです。
電子状態は場の代表が一度だけ保存し、場・移送・実注入履歴は各場ランクが保存します。
場と分子の分割は、後述の条件で変更できます。
復元候補は再開先の分子分割に揃え、未使用候補の予約数は保存元と変えて構いません。

格子点からずれたC₂H₂/PZの短い試験で、源領域を場の分割境界にまたがせ、
場1／2ランクのP/M・注入電流・E/Hが完全一致することを確認しました。
電子2・光1220で保存して終了し、別起動で電子3・光1230まで再開すると、
仕事履歴と実際の分子・場の観測ファイルも連続実行と完全一致しました。復元時の過去の更新は0回です。
代表でない場ランクで反復中、または電子候補の読み込み後に失敗させても元の状態を保持し、
再試行は連続実行と一致しました。単一マシン上の短い接続検証であり、物理収束や多ノード性能の保証ではありません。


### 分子のMPI分割を変えて一括再開する

再開先の分割で分子コントローラーを用意し、同じ`restore_checkpoint`を呼びます。
例えば保存元が`(1, 2, 2, 1, 1)`の4ランクでも、`(1, 1, 1, 1, 1)`の1ランクで再開でき、
逆向きにも変更できます。並びは`(k点, 軌道, x, y, z)`で、孤立分子のk点方向は1です。
`restore_factory`が返す候補は、**再開先**の分子分割・電子刻み・最大更新数・物質入力・
計算ライブラリに揃えます。保存元が1ランクでも、4ランクへ再開する候補は4ランク必要です。

分子だけの分割を変更する場合はFDTDの分割を保ちます。場も変更する場合は次節の条件を使います。
源領域、移送ライブラリ、反復条件、物質入力と計算ライブラリは揃えます。
保存された場・分極・磁化・実注入履歴を直接戻し、電子状態はSALMONの既存処理で再配置します。
SCFや過去の電子・光の更新を繰り返しません。電子状態の保存ファイル数は保存元と再開先で異なって構いません。

固定イオン・スピンなしC₂H₂/PZの短い試験では、場2ランクを保ち、
分子4→1、4→空間2、1→軌道2×空間2の4ランクを確認しました。
独立した連続実行との差は丸め誤差の範囲で、注入電流の最大差は7×10⁻¹⁵未満、E/Hは6×10⁻¹⁶未満でした。
分割変更では合計の計算順が変わるため、実際の観測ファイルも数値として比較します。
復元時の時間発展は0回です。準備中の失敗と再試行は保護付き復元の規則に従い、
失敗した候補は使い回しません。同じ分割の再開は従来どおり完全一致を確認します。

自作バックエンドは`checkpoint_compatible(saved_identity) -> bool`を追加すると、
自分が対応する設定変更を明示できます。省略時は保存時と現在の識別情報の完全一致が必要です。
受け付けた変更の検査とデータの再配置は、そのバックエンドの`stage`が担当します。
この判定で源領域・移送・反復条件の不一致を許可することはできません。
MPIを使うコールバックは、自分のグループの通信を完了してから戻るか例外を返します。
場の分割変更は次節を参照してください。複数分子と物理収束は引き続き別の確認が必要です。


### FDTDの分割を変えて一括再開する

物理的な格子数・格子幅・形状・材料・光源・観測点を保ち、再開先の場グループと
`NativeEHField(..., grid=(NX, NY, NZ))`を新しい分割で作ります。
分子コントローラーと独立した復元候補も準備して、全場ランクが
`coupling.restore_checkpoint(saved_directory)`を同じ順序で呼びます。
過去の光・電子の更新やSCFを繰り返す必要はありません。
場と分子の分割を同時に変える場合、分子候補は再開先の分子分割に揃えます。

保存データには、E/Hの成分、PMLの分割場、直前のH、外部電流、LDの分極・電流履歴などが入ります。
Fortranが各保存領域と再開先領域の重なりを使ってコピーし、Yee成分の位置を保ちます。
補間ではなく、同じ物理格子上での担当の変更です。通信資源と固定の材料係数は再開先のものを使います。
分子の分配・実注入履歴も直接戻し、元の状態はすべての候補の準備が成功するまで維持します。

現在の対応範囲はCPUのE/H計算、PlaneWaveパルス、PML、通常の点観測、
真空・等方LD・非対角成分を持つテンソルLDです。
この結合入口はPlaneWaveのみを受け付け、Impulseによる線形応答、ASE／ART、
計算中に蓄積する周波数領域の観測には対応していません。同じ分割での再開でも
この制限は変わりません。通常の時系列を保存して後処理でスペクトルを求めることは可能です。
Impulseなどの専用観測は、別のバッチFDTD計算の機能です。
対応する計算ライブラリで保存したデータが必要です。入力・計算ライブラリ・移送ライブラリの
照合は維持するため、違う版へ保存ファイルだけを持ち込む操作とは区別します。

短いC₂H₂/PZ結合試験で、場1↔2ランクはLD内部状態・仕事履歴・実際の観測ファイルまで完全一致しました。
テンソルLDのx方向2分割→y方向2分割でも丸め誤差内で一致しました。
場1・分子1から場2・分子4へ同時に変更する再開も確認しています。いずれも復元時の時間発展は0回です。
NaN、打ち切られたファイル、保存領域の欠落・重複、一部ランクでの読み込み失敗は、
元の場・LD・観測出力を保持したまま拒否します。復元途中の分子候補や移送の失敗も保護付き復元の規則に従います。
物理的な収束、多数ランク・多ノードでの性能、すべての境界条件への一般化を保証する試験ではありません。

自作の場バックエンドは、対応する識別情報の変更を`checkpoint_compatible(saved_identity)`で検査し、
`stage_partitions(folders)`で保存元の全領域から独立した復元候補を作れます。
候補の契約は通常の`stage`と同じです。識別情報を文字列で表す既存の自作バックエンドも利用できます。

## 多重刻みの履歴と保存ファイルをまとめて検査する

`salmonpy.checkpointing.save_checkpoint_bundle`で、各ランクの
`export_history()`と既存の場・電子保存ファイルを一つの目録に紐付けます。
`read_checkpoint_bundle`は全ファイルの検査が成功してから履歴を返します。
場・電子を別途復元し、その後`restore_history`を呼びます。
使い方・同じMPI配置の条件・保存時の選択責任は[保存と復元](CHECKPOINTING.md)を参照してください。
一括復元を追加するものではありません。

<a id="subcycled-direct"></a>

## 多重刻みを一括保存／再開する

光を電子1更新につきm回進める計算では、電子更新番号nと光更新番号m×nを
同じ保存データに記録します。場のE/H・LD・PML、対応する電子状態、A、受理電流・
一つ前の電流・初期Eを保存します。保存は明示的に呼んだ時だけ行います。

```python
# 参加する全ランクで、step()が正常に完了した境界から呼ぶ。
if stepper.step_index == save_step:
    stepper.save_checkpoint("checkpoint-new", comm=world)

# 別ジョブでは同じ入力・計算容量・MPI配置でstepperを用意し、
# 新しい出力先を使う。過去のstep()を呼び直さない。
restored_step = stepper.restore_checkpoint("checkpoint-new", comm=world)
for n in range(restored_step, total_electronic_steps):
    frame = stepper.step()
```

`world`は場と物質群を含む呼び出し元の既存コミュニケータです。
保存先は新しいフォルダにし、復元には同じ模型・入力・計算プログラム・最大更新数・
MPI配置・電流外挿方式を使います。静的な計算資源の準備やGS読込は必要ですが、
SCFをやり直したり、保存した時刻までの時間発展を再実行したりはしません。

復元前に全ファイルのハッシュ、物質・所有ランク、方式を照合します。履歴と
物理状態の候補をすべて読み終えてから切り替えます。候補の読込に失敗した場合は
元の状態を保持します。プロセス・MPI自体が終了する障害からの自動復旧ではありません。
更新途中の保存と、異なる物理入力への移行はこの入口の対象外です。場のMPI分割変更は下記の明示指定で行います。
毎更新の通信や数値伝播の処理順は変わりません。

復元後の物質状態は`stepper.response.states`から取り直してください。以前の状態オブジェクトを保持したまま使い続けません。

この「履歴」は次の更新に必要な内部履歴です。過去の観測時系列全体を自動で
結合する機能ではないので、再開前の出力も保持してください。

確認例は電子dt=0.04 au・光dt=0.01 au、全64電子更新です。等方LDを含むFDTDと
合成SBE（場1／2ランク）およびSi/PZのTDDFT（場1・電子内部2ランク）で、電子47・
光188更新から残り17・68更新だけを進め、電流・E/Aが連続実行と一致しました。
Siでは波動関数・密度・エネルギー・電子数も一致しています。これは保存／再開の
接続確認であり、格子・k点・刻みの物理的収束を兼ねるものではありません。

同じ刻み・ランク構成で、TB-mBJ（自動c）・Libxc-PZ・Libxc-PBEでも一括再開を確認しました。
電子47／光188から別プロセスで復元し、残り17／68更新の電流・場・有効な電子状態・
実観測出力が連続実行と一致しています。この確認では既存PZの軌道を共通の初期値として
使っており、各XCで収束した基底状態や物性の検証ではありません。実際の研究では対象の
XCで準備したGSを使ってください。Libxcには対応する計算ライブラリが必要です。
HSEでも、学習Taylor・全k点とPT-CN・対称性縮約k点を、場1＋電子内部2ランクで確認しました。
電子dt=0.01 au・光dt=0.0025 au、電子47／光188から残り17／68更新だけを進め、
電流・場・エネルギー出力・交換演算子と学習履歴が連続実行と一致しました。
このHSE確認は既存の小さな合成軌道を用いた保存／再開試験であり、実物質の精度検証ではありません。
その他の設定・MPI分割変更を、これらの結果から対応済みとは判断しません。

<a id="subcycled-repartition"></a>

### 次のジョブで場のMPI分割を変える

分割変更に備える場合は、保存・復元の両方に`repartition=True`を指定します。
追加の場データを保存するため、通常の保存よりディスク使用量が増えます。
格子点数・格子幅・材料・光源は変えず、担当領域の分け方だけを変えます。

```python
# 保存側：電子n／光m*nの受理完了後、全参加ランクで呼ぶ。
stepper.save_checkpoint("checkpoint-new", comm=world, repartition=True)

# 次のジョブ：場のMPIランク数や分割方向を変えたstepperを用意する。
# この例は場だけを変更する。物質群・点IDを維持し、出力先は新しくする。
n = stepper.restore_checkpoint("checkpoint-new", comm=world, repartition=True)
for step in range(n, total_electronic_steps):
    frame = stepper.step()
```

保存した場をFortranで新しい担当領域へ配分し、電子状態は物質群内のランク番号で
対応づけます。外側のランク番号が変わっても、物質IDと点の担当群を維持します。
通常XCの周期系・スピン非分極TDDFTでは、対応する計算ライブラリを使えば電子の内部k点・軌道・空間分割も変更できます（下記）。HSEでは全k点と対称性縮約k点の分割変更も下記の条件で検証しています。SOCの分割変更は未対応です。
計算プログラム・入力・刻み・最大更新数・電流の扱いも同一にします。
場の再分割に対応する計算ライブラリが必要です。

SBE・PZ-TDDFT・HSE学習Taylorで場1↔2ランク、PZでx分割→y分割を確認しました。
電子47／光188から残り17／68更新だけを進め、担当領域のE/H・LD・PML、電流・
履歴・実出力が再開先と同じ配置の連続計算に一致しています。電子側はSBEが1ランク、
TDDFT/HSEが内部2ランクです。候補準備後の失敗でも元の状態を保持し、再試行後も
一致しました。その他の設定や物理的な収束の保証とは区別してください。

### 電子の内部k点・軌道・空間並列を変える

通常XCの周期系・スピン非分極TDDFTでは、`repartition=True`を保存・復元の両方に
指定し、再開先の`NativeTDDFTBackend`の`decomposition`を変更できます。
5つの成分は`(k点並列数, 軌道並列数, 空間x, 空間y, 空間z)`です。たとえば
`(2, 1, 1, 1, 1)`から`(1, 2, 1, 1, 1)`へ変更します。
これはMPIの担当の変更であり、物理的なk点メッシュ・格子・状態数は変えません。

```python
# 保存側のstepper：内部k点2並列などで作成したもの。
stepper.save_checkpoint("checkpoint-new", comm=world, repartition=True)

# 別ジョブでは、内部1並列・軌道2並列・k点×軌道の混合並列などに
# BackendとParallelPlanを合わせ、新しい出力先でstepperを作成する。
n = stepper.restore_checkpoint("checkpoint-new", comm=world, repartition=True)
for step in range(n, total_electronic_steps):
    frame = stepper.step()
```

物質群・点ID・その並び、入力・GS、刻み、計算容量と計算ライブラリは維持します。
空間分割も、たとえば`(1, 1, 1, 1, 1)`↔`(1, 1, 2, 1, 1)`、またはx分割→y分割へ
変更できます。群のランク数は新しい分割の積と合わせます。電子の再分配に対応したライブラリが必要です。
ライブラリの取得・ビルドをimportや復元が暗黙に行うことはありません。

Fortranでグローバルな格子添字を使い、軌道・密度・ポテンシャル・電流分布・伝播履歴を
新しい担当領域へ移します。受信側のMPI／FFT資源は保持し、エネルギー・力に使う
逆格子電子密度も保存値から移します。この移送処理はFFT・Poisson計算を呼びません。
復元先で新しいMPI資源を持つ状態を初期化する必要はありますが、SCFや過去の時間発展は
再実行しません。すべての候補の準備後に切り替えます。
欠落・重複した範囲やNaN／Infを含む軌道は、元の状態を書き換える前に拒否します。

PZで内部k点1↔2、軌道1↔2、k点↔軌道、k点×軌道の混合4並列↔1を確認しました。
TB-mBJとLibxc-PBEでもk点2→1を確認しています。場と電子の分割を同時に変える例、
候補途中失敗・NaN／Inf拒否後の再試行も確認対象です。電子47／光188から残り17／68
更新だけを進めた結果は、MPIの加算順による丸め差の範囲で連続実行と一致しました。
これは保存／再開の検証であり、物理的な格子・k点・刻みの収束確認とは区別します。
PZの空間1↔2並列とx→y分割も、場1ランクで確認しました。電子47／光188から残り17／68
更新だけを実行し、候補準備後の失敗・再試行も含め、連続実行との差は電流7.6e-18 au以下、
物理領域の軌道1.6e-15以下、エネルギー出力列1.1e-13 Ha以下でした。元のGSは変更していません。
TB-mBJ（cの自動決定）とLibxc-PBEでも、空間1↔2とx→y、候補途中失敗後の保持・再試行を
確認しました。最大差はそれぞれ、電流6.2e-18／7.0e-18 au、軌道3.6e-13／1.7e-15、
エネルギー出力2.0e-13／1.1e-13 Haでした。

Libxc-PZでも空間1↔2・x→yと、k点2×空間2の混合4並列↔1を確認しました。
途中失敗後の保持・再試行を含め、最大差は電流8.4e-18 au、軌道1.8e-15、
エネルギー出力1.1e-13 Ha以下でした。混合並列では場1＋電子4ランクを使っています。

これは保存／再開のソフトウェア検証です。TB-mBJとLibxc-PBEも共通のPZ軌道を初期値にしており、各XCで
収束したGSや物性の検証ではありません。研究計算では採用するXCに対応したGSを用意します。
上記以外のXCの空間分割・大きなランク数・SOCは別途検証が必要です。

### HSEの内部k点MPI分割を変える

CPU計算では、`repartition=True`を保存・復元の両方に指定して、
HSEの内部k点分割を変更できます。電子の軌道・空間分割は1のままにします。
対応する計算ライブラリが必要です。入力・k点メッシュ・時間刻み・保存容量・電流方式は同じに保ちます。

電子の軌道・密度・ポテンシャルと、HSEのACE因子、占有数、電流用キャッシュ、学習・PT-CN履歴を
保存データから直接移します。FFT資源とMPI通信領域は受信側を使います。
経過した時間ステップを再実行せず、全群の候補準備が成功してから反映します。
入力・読込・候補準備の失敗では元状態を保持し、修復後に再試行できます。
最後の反映処理そのものの失敗は保持保証の対象外です。

学習Taylor法とPT-CN、内部1↔2ランク、場1ランクの多重刻み計算で、電子47／光188ステップから
残り17／68ステップだけ実行し、連続実行との一致を確認しました。
片方の電子ランクだけに途切れたファイルを渡す試験と、候補準備後の失敗でも保持・再試行を確認しています。
PT-CNでは、全8点を4代表点に縮約した計算でも内部1↔2ランクの再開を確認しました。
代表点・対称操作・重み・展開後の点の対応は変えず、担当ランクだけを変更します。
位相キャッシュも保存値を直接移し、同じ配置の連続実行とビット一致しています。
代表点・重み・位相を壊したデータを片方のランクだけに渡した場合も、拒否後の保持・再試行を確認しています。
これはソフトウェアの保存／再開検証です。その他の対称性設定、圧縮ACE、軌道・空間分割変更、より大きいMPI群は別途検証が必要です。
条件数・FFT処理回数などの診断値は、分割変更後には移送元の最大値を引き継ぐ場合があり、物理量とは区別します。


### HSE通常ACEの軌道ランク数を変える再開

`NativeFastHSEBackend(..., decomposition=(1,2,1,1,1))` の通常ACEでは、
多重刻みの一括保存・復元の両方に `repartition=True` を指定すると、軌道1↔2ランクへ直接再開できます。
全k点・固定占有・HSE06・`hse_taylor4`・`exx_factor_mode='off'`・CPU・軸に平行な直方体セルが対象です。
k点担当と空間担当は各1のまま、入力・刻み・容量を維持します。この段落は通常ACEの条件です。学習ACEは下記、縮約k点・PBE0・空間分割の変更は別の対応範囲です。

軌道列とACE因子・キャッシュをFortranで再分配し、移行先のFFT・MPI資源を保持します。
電子47／光188ステップで保存し、残り17／68更新だけを実行する試験で連続実行との一致を確認しました。
電流差は1.2e-18 au以下、エネルギー出力差は1.1e-14 Ha以下でした。
候補準備後の失敗では受理済み状態と出力を保持し、再試行後も同じ許容誤差内で一致しました。
これは短いソフトウェア比較で、物理的収束・長時間安定性・メモリ削減の保証ではありません。

### 学習ACEの軌道ランク数を変える再開

全k点・固定占有・HSE06・`hse_taylor4`・CPU・軸に平行な直方体セルでは、
`exx_factor_mode='learned'` と `decomposition=(1,2,1,1,1)` を組み合わせられます。
対応する計算ライブラリを使い、学習間隔・開始までの更新数・教師数も同じに保ちます。
一括保存・復元の両方で `repartition=True` を指定すると、学習履歴と係数を含めて軌道1↔2ランクへ直接再開できます。
k点担当と空間担当は各1のままです。PT-CN・縮約k点・PBE0・空間分割への拡張を示すものではありません。

電子47／光188ステップで保存し、残り17／68更新だけを進める通常モードの比較で、
連続実行との電流差は1.5e-18 au以下、エネルギー出力差は1.1e-14 Ha以下でした。
同一分割の再開は比較した数値配列と交換状態が一致し、候補準備後の失敗、一部ランクだけの読込失敗でも元状態・出力の保持と再試行を確認しました。
性能モード・導入wheel・より大きい計算の確認は別途です。

### PBE0・遮蔽PBE0の多重刻み再開

`FastHSEMaterialProvider`と`NativeFastHSEBackend`では、`xc='pbe0'`の入力も使えます。
通常PBE0はTaylor法、遮蔽PBE0はTaylor法と学習交換の組み合わせを確認しています。
遮蔽係数ファイルは入力フォルダ内に置き、`pbe0_rsh_file`で指定します。
GSは同じ汎関数・遮蔽係数・構造・擬ポテンシャルで準備し、
`data_for_restart/hybrid_gs.bin`を含めて保持してください。
別の汎関数のGSを、そのまま対応GSとして読み込むことはできません。
対応する計算ライブラリが必要で、別プロセス型のHSEワーカーではPBE0を扱いません。

CPU・全k点・スピンなしの計算で、`repartition=True`による内部k点1↔2並列の一括再開を確認しました。
軌道・空間分割は1のままです。電子47／光188ステップを復元し、残り17／68ステップだけを計算して、
連続実行の電流・E/A・エネルギー出力と一致しました。
候補準備後の失敗と、片方の電子ランクだけの読込失敗でも元状態を保ち、再試行できます。
この確認は短い未収束GSからの保存／再開試験です。物性の収束やPBE0の対称性縮約、
PT-CNの対応を示すものではありません。軌道・空間分割変更の新しい確認範囲は[HSE／PBE0ガイド](SHARED_HSE.md)を参照してください。

## 接続時の物理量の照合

結晶の`couple`、`CoupledStepper`、`FieldSubcycledStepper`、A/E/Hパケットの接続では、
`salmonpy.time/2`の単位・軸・符号・ゲージ・空間標本化を開始前に照合します。
点の値は`('xyz',)`で、点IDの並びは別に管理します。異なる宣言を黙って変換しません。

`MolecularFeedbackStepper`の分子へ返すE/Hは、原子単位・軸`('z','y','x','xyz')`・
空間標本化`electronic-grid`です。必要なら`drive_metadata`に各E/Hの
`unit`・`axes`・`convention`・`gauge`・`spatial_sampling`を指定して照合できます。
磁気応答を使わない場合はEだけです。E/H自体は`gauge-invariant`で、
これと分子ハミルトニアンのゲージ指定は区別します。既存の準備段階で検査し、更新中の通信は増やしません。

層構造の準備は計算を開始しません。形式・単位・光源との軸の一致・有限で正の厚み・セル範囲・物質IDとランク設定を検査します。無効な配置を直して再度準備でき、返された記録を書き換えても準備済みの配置は変わりません。必要ランク数が予算を超えた場合は警告し、点を間引きません。自作コードの数値的な正しさや収束は、この配置検査では判定しません。

通常の混在サンプルで使う物質別入力一覧の形式は `salmonpy.native-tddft-materials/1` です。`bundle` の相対パスは一覧JSONのあるフォルダを基準に解決します。一覧の読込だけではファイルのコピーや計算は始めず、GSや入力内容の検査は後の物質準備で行います。`input_file` はbundle内の相対パス、`decomposition` は5個の正整数、`points_per_group` は正整数です。サンプルが使う `sbe-point`・`hse-point`・`drude`・`lorentz` はこの一覧では予約済みです。この予約はサンプル固有であり、自作モデルの一般的な物質IDを制限する規則ではありません。

分子・場・分配履歴の一括再開では、`complete.json` の形式、電子・光のステップ番号、履歴の長さ、結合条件、ファイルの目録とハッシュを照合してから、独立した復元候補を作ります。分極・磁化などの保存配列に非有限値があれば、ハッシュが一致しても候補作成前に拒否します。入力検査や候補の準備が失敗した段階では元の状態を保持して修復後に再試行できます。候補を有効にする最後の処理で失敗した場合は、この保持を保証しません。自作バックエンドは独立候補とその破棄処理を正しく実装する必要があります。

本計算と自己真空参照を別々に保持する `MolecularFeedback` の一括保存は `salmonpy.molecular-feedback-direct/1` です。復元では両FDTDのステップnと分子のステップn−1、各計算の条件、MPI配置、履歴と保存ファイルを照合してから候補を作ります。この形式は `MolecularFeedbackStepper` の分配履歴付き保存形式とは交換できません。入力の不一致や候補準備の失敗では元の状態を保持しますが、最後の有効化に失敗した場合や候補の破棄自体に失敗した場合まで保持を保証するものではありません。

多重刻みの接続では、場と電子状態が未更新であること、担当点と時間刻みの比、A入力・電荷電流j出力の宣言を更新前に照合します。異なる電流の規約を名前だけ読み替えて接続しません。方式の宣言が一致していても、利用者のモデルが実際に返す数値の単位・符号や物理的収束まで証明できるわけではありません。観測コールバックの失敗後に、この更新全体を自動で巻き戻せるとは扱わないでください。

`select_molecular_field` の `molecular-drive/1` は、点で選んだ電場の記録です。空間分布E/Hや保存状態の形式ではありません。自己真空参照を差し引く指定では、同じ時刻・位置と、同じ分子源・配置・採取方法・源履歴の宣言を照合します。数値的に一致する宣言でも、参照計算が実際にその条件で実行されたことまでは証明しません。また、この選択は真空の放射反作用も除くため、Hartree項の二重計上だけを除く別の結合方法と混同しないでください。

空間分布を使う分子結合では、`molecular-transfer/1` は細格子・粗格子・分子位置・dt・光の更新回数・計算ライブラリなどの移送設定です。履歴そのものではありません。直接復元した移送候補を有効にする前に設定全体の一致と、候補が別の生きた状態であることを検査します。点双極子の電場選択記録 `molecular-drive/1` とは異なります。

混在計算の物質・点・配置の識別記録 `mixed-identity/1` は、直接再開と再実行による復元の両方で照合します。run／point／materialのID・初期状態と物質定義のハッシュ・担当ランク・LDの材料ID割当が違えば一致しません。これは記録の照合であり、利用者が指定したハッシュと実入力の対応を独立に証明しません。`native-replay/2` は過去のステップを再実行するサンプル用形式で、直接保存の代わりに選ぶと再計算が発生します。識別記録の一致だけで、履歴全体の妥当性が確認できたとは扱いません。


### 学習ACEの空間分割を保つ・変える保存と再開

`NativeFastHSEBackend(..., decomposition=(1,1,2,1,1), shared_model=True)`で学習ACEの空間2分割を使えます。
対応する計算ライブラリ、固定占有・全k点HSE06／Taylor4が対象です。
同じ分割では`repartition=False`（既定）、空間1↔2やx→yの分割変更では保存・復元の両方を`repartition=True`にします。
過去の伝播を再実行せず、復元失敗時の状態・出力保持と再試行を確認しています。
別のMPIジョブで同じ物理格子・GS束・伝播容量を保ち、backendの分割だけを変更します。軌道との混合は含みません。交換更新時の全格子一時配列は残るため、
大規模な容量・速度は別に評価します。詳しくは[共有HSEの空間MPI](SHARED_HSE.md#軌道空間mpi分割)を参照してください。

軌道×空間分割（例：軌道2×空間2の電子4ランク）のハイブリッド汎関数（HSE06／PBE0）のACEは、同じ分割を保つ直接再開に対応します。同じ分割では`repartition`を省略または`False`にし、分割変更では保存・復元の両方に`True`を指定します。k点担当を1に保ち、電子1／2／4ランク間や混合4ランクの軸変更で直接再開できます。条件と呼出例は[軌道・空間の同時分割](SHARED_HSE.md#軌道空間mpi分割)を確認してください。

Macの導入wheelでも、HSE電子側の通常／性能モードで同じ分割と混合分割変更の再開が一致しています。場は通常モードで、明示的な復元失敗後の保持・再試行を確認した範囲です。

## 非一様格子・CP材料と結晶TDDFT

PZ、TB-mBJ（自動c）、Libxc-PZ／PBE、HSE06通常／学習ACEを、既存Si軌道による短い接続・再開試験で確認しています。通常XCと通常ACEの確認は電子1ランクです。試験用の刻みや軌道を、各物質の収束済み採用値として扱わないでください。

HSE06学習ACEでは、全k点・固定占有・CPU・軸に沿ったセル・Taylor4が対象です。電子側の直列、軌道2、空間2（x/y/z）、軌道2×空間2の混合4ランクを使えます。分割指定は `(k, 軌道, x, y, z)` で、たとえば `NativeFastHSEBackend(..., decomposition=(1,2,2,1,1), shared_model=True)` が軌道2×空間x2です。場側の `grid` とは独立に指定します。

保存・復元に `repartition=True` を明示すると、場2ランクを保ったまま電子1／2／4ランク間や混合x→y/zへ、学習履歴を含む状態を直接移せます。過去の更新を再実行しません。復元候補の準備・読み込みに失敗した場合は元状態・出力を保持し、修復した保存データから再試行できます。最終の差し替え処理そのものの失敗までを保証するものではありません。

場側だけの1↔2ランク変更に加え、場2＋電子混合4ランクと場1＋電子1ランクを同時に変える双方向の再開も確認しています。47更新目から過去の再伝播なしで継続し、37更新済みの受理状態で候補失敗後の保持・再試行を確認しました。

同じ2×2×2のk点メッシュを保ち、電子側のk点担当1↔2ランクを変える直接再開も場2ランク固定で確認しています。`decomposition=(2,1,1,1,1)` がk点担当2ランクです。47更新目の学習履歴を再分配し、復元候補・1ランクだけの読み込み失敗後も受理済み状態と出力を保持して再試行できます。k点メッシュ自体の変更を意味しません。

通常PBE0（Taylor）と遮蔽PBE0（学習Taylor）でも、場2ランク固定・電子k点担当1↔2の直接再開と候補失敗後の状態保持・再試行を確認しています。各汎関数・遮蔽条件に一致する保存GSと`hybrid_gs.bin`が必要です。RSHファイルを使う場合はGSと同じ内容を渡します。PBE0の軌道・空間・混合分割変更も、ソース版とMac用wheelの通常／性能モードで確認しています。通常のGS準備・作業コピーを使う公開Python入口でも同じ結果が得られています。条件と分割指定は[HSE／PBE0ガイド](SHARED_HSE.md)を参照してください。これは物性の収束や大規模な容量・速度の検証ではありません。

場・電子・外側結合を性能モードにするには、`CoordinateEHField(..., execution_mode="performance")`、`NativeFastHSEBackend(..., execution_mode="performance")`、`ResponseSession(..., execution_mode="performance")`を併せて指定します。場側の既定値は`performance`です。HSE06学習ACEの直列・k点2・軌道2・空間2・混合4ランクと、通常／遮蔽PBE0のk点1／2ランクで通常モードとの一致を確認しています。対応する電子分割変更と場側1↔2の直接再開、復元候補失敗後の状態保持・再試行も確認しています。場側の性能モードは全状態のバックアップと各更新の外側検査合意を省いて直接更新します。初期設定・保存／復元・内部の安全検査と必要なMPIハロー通信は維持します。伝播失敗時の自動復帰は保証しません。保存と再開では同じモードを使います。場側性能プロトコル1を持つ計算ライブラリが必要で、未対応なら通常モードへ黙って切り替えません。この一致試験は速度向上の実測ではありません。

`CoordinateEHField` は、セル面の座標を指定した `FDTD` と結晶TDDFTを
`FieldSubcycledStepper` で双方向に結びます。TiO₂などのCP材料はFDTD側に置き、
結晶TDDFT点に接続する電場6辺を PML 外、背景ID 0 とすれば、真空層を挟まずに接合できます。
[接合位置と6辺の検査例](FDTD_MATERIALS.md#crystal-contact)を参照してください。

![TiO₂ の右端は −5 bohr。中心が 0 の Si は、接合面の Ex を含む6辺を担当。](yee-contact-ja.png)

場群は `grid=(px,py,pz)` で空間分割します。積を場群のランク数に合わせます。
電子群のMPI分割は独立に設定し、対応するTDDFTバックエンドに従います。
一括再開は同じ配置に加え、場側のMPI分割変更にも対応します。この範囲はMac・Python3.14のwheel導入版でも確認しています。 各モードは上記の引数で明示します。独立した`FDTD.new_state`へこの引数を渡すものではありません。

```python
from salmonpy.coupled import CoordinateEHField, FieldSubcycledStepper
# context: 合意済みの場群／電子群のParallelContext
# calculation: cell_facesを持つFDTD、sourceはCurrentSource
# response: A/cを入力し物理的な電荷電流密度を返すResponseSession
# 人間が入力と比較計画を確認した後、割り当てた計算資源で実行する。
field = None
if context.group.role == 'field':
    field = CoordinateEHField(context, calculation, NEW_FIELD_DIRECTORY,
                              points={10: (i, j, k)}, grid=FIELD_GRID)
coupled = FieldSubcycledStepper(response, field, field_steps=4)
# 全群で同じ順序で呼ぶ。電子dt = 4 * 光dt。
# frame = coupled.step()
# coupled.save_checkpoint(NEW_CHECKPOINT, comm=world)
# coupled.restore_checkpoint(SAVED_CHECKPOINT, comm=world)
```

`points` の整数は0始まりの節点番号です。位置は各軸の `cell_faces[d][index]`。
E成分は対応方向の両隣のYee辺から距離で線形補間します。結晶点の代表体積Ωは
各軸の隣接セル幅の平均の積です。電流は同じ重みをΩ/V辺倍して返します。
これにより `Σ V辺 J辺・E辺 = Σ Ω J点・E点` が成り立ちます。
全ての数値処理はFortranで行います。等間隔では各方向に1/2ずつの取得・返却です。
境界直近、PML内、CP/LD材料と重なる支持辺は拒否します。

`field.volumes` は全体の代表体積、`field.work_history` の各行は担当する辺だけの
`[点で評価した仕事, Yee格子で評価した仕事]`（Ha、光1更新分）です。
時間平均の場 `(E[l]+E[l+1])/2` と、その光区間に実際に注入した電流を使います。
これは空間移送の仕事の整合を測ります。電子の全エネルギー増加との一致や、
CP材料まで含めた収支は、この点の仕事だけでは評価できません。後述の仕事形式の収支を使います。CPの蓄積エネルギー・
熱の分離は未接続なので `energy_balance_applicable=False` のままです。

一括保存は場・CP/LD・PML・電子状態・A/E・直前と現在の電流・仕事履歴を含みます。
同じ入力・計算ライブラリで直接復元し、過去の伝播を再実行しません。場側の分割変更は下記の明示指定を使います。
候補準備が失敗した場合は受理済み状態を残します。未完了の光／電子区間の
自動巻き戻しとは別の機能です。通常の等間隔 `NativeEHField` は従来の入口を使います。

### 結晶結合の場側MPIと出力

場の各ランクは担当セルと1層のハローを保持します。分割境界上の結晶点でも、
同じFortran重みを使って担当するE辺だけを取得し、電流は必要なハローにも配置します。
電子1更新に含まれる光の更新では、局所Aを蓄積し、終端のA/Eを一度に集約します。
光の各更新でコールバック観測をする場合は、各回のA/E集約が必要です。
この回数は疎なA/Eの集約だけです。FDTD自身のハロー交換、材料計算や異常合意の
通信がなくなるという意味ではありません。

座標格子のMPI performanceモードでは、電子1更新あたり光2〜32更新をFortranで一括実行できます。ハロー交換と数値集約は各光更新で行い、解析履歴は指定間隔を維持します。全格子場は電子更新の終端でPythonへ渡します。光更新ごとの観測、断面保存、保護付き更新、checkedモード、範囲外の更新数、一括入口のないライブラリでは従来の逐次呼び出しを使います。checkpointは受理済みの電子更新境界で保存します。

`CoordinateEHField(..., analysis_interval_steps=1)` は既定で全場stepを記録します。
`None` は解析用の観測値と仕事量を記録せず、履歴用一時ファイルも作りません。
正の整数 N は通算場stepが N の倍数のときだけ記録します。全場ランクで同じ指定が必要です。
`field.analysis_steps` は仕事量の記録番号です。間引いた仕事量は各記録stepの値で、区間合計ではありません。
エネルギー収支には区間の起点も含みます。記録なしではランク0に空の配列が返ります。
checkpointは記録間隔にかかわらず最終状態を保存し、再開後は同じ通算番号で記録を続けます。
A/Jの出力間隔、checkpoint保存間隔は独立です。

`CoordinateEHField(..., diagnostic_interval_steps=8)` で、初期と通算光stepの8の倍数だけ
全格子のエネルギー・発散・収支を評価します。既定は1です。全場ランクと再開前後で同じ正整数を指定します。
有限値検査、観測点のE/H更新、仕事量と境界損失の積算は毎step続きます。
生の履歴の詳細診断列は次の診断まで直前値を保持し、診断の最大値は評価したstepだけが対象です。
`gather_energy_balance()` は記録と診断の両方に該当する時刻だけを返し、
再開区間では最初の有効な行を基準にします。全診断を残すには記録間隔を1または診断間隔の約数にします。

座標格子のアニメーション用断面は、観測点履歴・checkpoint と独立に指定します。
`CoordinateEHField` に `plane_indices=((2, 4), (0, 12)), plane_interval_steps=10`
を渡すと、場の絶対 step 番号が10の倍数になるたびに z=4、x=12 の順に保存します。
軸は x=0, y=1, z=2、格子番号は0始まりです。間隔は既定の `None` で記録なし、
`1` で全stepです。再開時は新しい出力先を使ってください。場の全ランクで
`close()` を完了後、共有ディレクトリの `planes.bin` 1個を次のように読みます。
書き込み失敗は終了時に通知され、不完全なファイルは読み取れません。
E/H は倍精度で、形状は (3, z, y, x) から断面の法線軸を除いたものです。
Yee 格子の成分位置と時刻差（E は n、H は n+1/2）を保ち、補間しません。

```python
from salmonpy.coupled import read_coordinate_planes
for step, te, th, axis, index, E, H, faces in read_coordinate_planes(directory / "planes.bin"):
    print(step, te, th, axis, index, E.shape, H.shape)
```

保存した断面を動画にするには Matplotlib と FFmpeg（libx264）を使います。
下例は z 方向の格子番号4で Ex・Hy を毎秒12フレームで表示します。
軸と各成分に x, y, z が指定できます。全時刻を一度検査し、成分別に色範囲を
固定して再読します。Yee 格子の位置・時刻を表示し、補間しません。
既存動画は上書きしません。MP4 は可視化用です。数値解析には元ファイルを使ってください。

```sh
python -m salmonpy.plane_movie planes.bin fields.mp4 --axis z --index 4 --electric x --magnetic y --fps 12
```

各ファイルには電場3成分の物質ID（0は真空）を断面ごとに一度だけ保存し、
PMLは各軸両端の厚さを記録します。黒線は選択した電場成分の格子でIDが変わる境界です。
H側にも同じ線を参考表示します。灰色は各パネルの断面位置でのPMLです。
`salmonpy.coupled.read_coordinate_plane_geometry(path, axis, index)` で
ID配列とPML厚さを取得できます。旧ファイルは `None` を返し、境界なしで表示します。
連結時は物質IDとPML厚さの一致も必要です。

再開前後のファイルは時刻順に並べ、最後に出力名を指定します。
Python では `read_coordinate_planes([first, second])` または
`render([first, second], output, axis="z", index=4)` を使います。
MPI 分割は変更できます。格子座標・断面の指定順・時間刻み・記録間隔は全区間で
揃えてください。区間間の欠落・重複・逆順を検出すると動画を出力しません。
空の区間はフレームを追加しません。先頭や末尾のファイルの指定漏れや、
同じ格子・時刻条件の別計算との混在はファイルだけでは判別できません。

```sh
python -m salmonpy.plane_movie run1/planes.bin run2/planes.bin run3/planes.bin joined.mp4 --axis z --index 4
```

`field.gather_fields()` と `field.gather_work()` は場群の全ランクで明示的に呼びます。
場群のランク0だけが、全場配列と全体の点／格子の仕事履歴を受け取ります。
自動的に全場を集めたり、光の各更新で不要な全体観測を集約したりしません。

保存には各ランクの局所A/E・CP/LD・PML・ハロー・光の更新番号も含みます。
復元候補は生きている場とは別に読み、全群の準備が成功してから差し替えます。
呼び出し元のMPIを終了しません。小さい格子ではハローの割合が大きいため、
並列化だけで実行時間やランク当たりメモリが減るとは限りません。

### 場側のMPI分割を変更して再開する

この座標格子の入口では通常の一括保存も分割変更に必要な情報を含みます。
復元時に、全群で `repartition=True` を指定します（保存時の指定も可能です）。新しいジョブでは
同じ物理格子・CP/LD材料・PML・点位置・光源・時間刻み・更新回数・計算ライブラリを使い、
場群のランク数と `FIELD_GRID` を変更します。電子群の設定は対応するバックエンドの
範囲を守ります。今回の検証では電子群1ランクを固定しました。

```python
# 保存するジョブ（全群で呼ぶ）
# coupled.save_checkpoint(NEW_CHECKPOINT, comm=world, repartition=True)
# 別のジョブで、新しい場群とFIELD_GRIDに合わせてfield/response/coupledを作る。
# coupled.restore_checkpoint(SAVED_CHECKPOINT, comm=world, repartition=True)
```

保存した担当セルから、場・CP/LD・PMLとハローを新しい領域へ直接移します。
光や電子を過去の時刻から走らせ直す処理はありません。Aの積分履歴は点全体の値を
保持して新しい所有ランクへ割り当て、以後は新しい担当辺のEを積分します。
ランクごとのAはこの積分の分担値で、物理的なYee格子上のAではありません。
TDDFTへ渡すのは常に点全体のAです。

再開専用のcheckpointでは解析履歴は新しい区間から始まります。全履歴付きの旧形式を全step記録で読む場合、過去の仕事履歴は全体量として新しい場ランク0へ引き継ぎ、他の場ランクの過去部分は0にします。
再開後の増分は新しい担当領域で評価します。`gather_work()` の全体履歴は継続しますが、
過去の仕事を新しい空間分割へ割り振り直した分布として解釈しません。

必要な供給タイルを一つずつ読み、復元候補と履歴を準備してから全群で受け付けます。
途中の読み込み・整合性エラーでも生きている状態を差し替えず、元の保存データで再試行できます。
生きた状態・候補・読み込み中のタイルを同時に保持するため、復元時のピークメモリには余裕を持たせます。
分割変更後の結果は浮動小数点の加算順序に由来する丸め差を含み得ます。

### CPを含む仕事によるエネルギー収支

`state.work_balance_history` は、材料へ渡した累積仕事を使った収支です。
CPでもLDでも利用できます。`MPIFDTDState` では報告ランク0だけが読み、追加通信はしません。
結晶との結合では、場群全員で `field.gather_energy_balance()` を明示的に呼び、場群ランク0で受け取ります。
光の各更新に集約通信を追加しません。

列は `FDTDState.work_balance_history_columns` で確認できます。
`time_au` に続く量は、最初の行からの場エネルギー変化・材料の仕事・外部源の仕事・
境界への仕事・収支残差（いずれもHa）・符号付き相対残差です。
正の仕事は場から出る向きで、残差はこれら4量の和です。
相対残差は、初期場エネルギーの絶対値と4量の絶対値の最大値で割ります。
場エネルギーはE/Hの半ステップを整えた離散エネルギーです。
境界への仕事には吸収境界の損失を含み、材料の仕事にはCP/LDの全材料電流、
外部源の仕事には指定した源と結晶TDDFTから注入した電流を含みます。
結晶側の吸収仕事と足し合わせる際は、同じ注入電流の仕事を二度加えないでください。

材料の仕事は蓄積分と散逸分の合計です。全てを熱とみなしたり、
パルス途中の瞬間的な負の仕事を非受動性と判定したりしません。
CP項ごとの係数は符号を持ち得るため、独立な正の振動子のエネルギー式を適用できません。
従来の蓄積量・熱を分けた `energy_balance_applicable=False` とNaN列は維持します。
それらをゼロで埋める代わりに、この仕事形式の収支を使います。
蓄積量と不可逆な熱を個別に求める機能は未対応です。

保存済みの数値配列だけを診断する場合は、`coordinate_work_balance(times, values)` を使えます。
`times` は `(N,)` の原子時間、`values` は `(N,4)` の
`[場エネルギー, 累積材料仕事, 累積源仕事, 累積境界仕事]`（Ha）です。
Fortranで計算し、計算状態の生成・時間発展・MPI通信はしません。
これは有限性と収支の検査で、物理的収束や実験との一致を保証する値ではありません。

### 担当地点の履歴を区間ごとに保存する

直接通信の performance モードで `current_rows` がある場合、全場ランクが空担当も含め、
同じ時刻列と新しい共有ディレクトリ名で呼びます。物質ランクは保存に参加しません。
次の例では `output` は作成済みの共有ディレクトリを指す Path です。

```python
frames = []
for step in range(1, steps + 1):
    frame = stepper.step()
    if frame is not None:
        frames.append(frame)
        if len(frames) == 64 or step == steps:
            stepper.save_history_interval(output / f"history-{step:09d}", frames)
            frames.clear()
```

完了した区間だけに `manifest.json` があります。各 `field-*.npz` の `rows` は
plan.point_ids の添字、`point_ids` は十進文字列です。各列は（時刻、地点、3成分）の
float64配列で、共有地点はAの送信元だけが保存します。時刻などはmanifestのframesにあります。
保存失敗時は全場ランクで例外を処理し、外側の停止処理に渡してください。途中ファイルは残り、
既存ディレクトリは再利用しません。ハードリンクを使える共有ファイルシステムが必要です。
この出力は再開用checkpointには使えません。

各NPZは列ごとに1フレーム最大4,096行ずつ書き込みます。保存のために区間全体を
配列化する必要はありません。呼び出し元のフレームは保存成功後に解放してください。

同じ応答セッションでは、各場ランクの担当行と送信経路のダイジェストを保存時に照合します。
全員が同じ検査世代で配置も変わらなければ、地点番号の再交換を省きます。
1ランクでも変更や検査記録の欠落があれば、全場ランクで再検査します。
時刻列、列名、配列形状、保存先は区間ごとに確認します。

8場ランク以上では、最大担当行数、区間のフレーム数、列数、地点IDの桁数から
1ファイル64 MiBを目安に、連続する1～128ランクをまとめます。1ランク分は分割しないため、
目安を超えることがあります。集約数は区間ごとに変わり得ます。

各区間の `manifest.json` を確認してください。`salmonpy.field-history/2` の場合は
`ranks_per_file` を幅として、場ランク r の配列は `group-{r // 幅 * 幅}.npz` 内の
`field-{r}/rows`、`field-{r}/J_charge` などに保存します。8場ランク未満または
集約数1では `salmonpy.field-history/1` のランク別ファイルを使います。
行を出力しないランクの配列と、空の組のファイルは作りません。

最大担当を単独にすると残りの集約幅が2倍以上になり、場ランク数が元の幅の4倍以上なら、
経路診断を利用して `salmonpy.field-history/3` を使います。`isolated_rank` のランク h は
`group-{h}.npz` に単独で書きます。h の前後はそれぞれ 0 と h+1 を起点に
`ranks_per_file` ごとに区切り、各組の先頭ランクをファイル番号にします。
配列名は /2 と同じです。

大きな単独担当は `salmonpy.field-history/4` で行をほぼ均等に分けます。
配列本体16 MiBを目安に最大8分割し、担当ランクが1ファイルずつ順に書き出します。
単独ファイルの代わりに `group-{h}-part-{i}.npz` を読みます。
i は0以上 `isolated_parts` 未満です。各ファイルの `field-{h}/rows` で行を戻します。
それ以外の組は /3 と同じです。

複数の集中ランクを分離してファイル数を減らせる場合は、
`salmonpy.field-history/5` を使います。`isolated_groups` には
`[場ランク番号, 分割数]` の組がランク番号順に並びます。分割数が1なら /3、
2以上なら /4 の命名規則を各ランクに適用します。残りのランクは分離した
ランクをまたがず、各連続区間の先頭から `ranks_per_file` ごとにまとめます。
ファイルの列挙順にかかわらず、各メンバーの `rows` に従って地点順に並べます。
/4 までの読取プログラムで /5 を読む場合は更新が必要です。

出力先は全場ランクで同じ共有ディレクトリを使い、実行中にマウントを変更しないでください。
初回と保存先・担当世代の変更時は全員が区間印を確認します。以降は各組の先頭と
分割書込先が確認します。書き込まないランクだけで同じパスの参照先が変わっても、
その区間の保存時には検出できない場合があります。

### 座標格子の場分割を初期化時に比較する

`CoordinateEHField(..., grid=(px, py, pz), balance_grid=True)` と場の全ランクで指定します。
既定は `False` です。場ランク0が軸の入れ替えと1軸を分割しない候補を比較し、
最大A/J通数または最大バイト数が減る場合だけ採用します。1セルのハローも含めて担当を判定し、
物質群ごとのA送信元数・J送信先数・J行数、共有地点の通信相手の組数、
周期境界の交換軸数と面積の推計が増える候補は除外します。通常stepには通信を追加しません。
場ランク0の `field.grid_comparison` に比較結果、全場ランクの
`field.checkpoint_decomposition` に採用した分割が残ります。直接再開には保存時の分割を使ってください。
分割変更による加算順序の変化や実行時間はこの比較では評価しません。
