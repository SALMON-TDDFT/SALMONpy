# 二階層MPI応答（実験的API）

[English](DISTRIBUTED.en.md)

Pythonが起動済みMPIジョブを計算群に分けます。各物質群は一つ以上のマクロ点IDを担当し、各点が独立した状態を持ちます。
場を担当する群がA/cを配り、点ID順に物理的な電荷電流密度jを回収します。単位は原子単位、時刻は固定dtの端点、初期Aは0です。
このサービス単独では所定のAへの応答を計算します。**内部MPIのTDDFTとE/H結合**には追加の[Pythonから直接呼ぶFDTDと電子計算の結合](COUPLED.md)を使います。

同じMPI環境に任意依存の `salmonpy[mpi]` を導入します。通常のimportではMPIの読み込み、コンパイル、ランク起動を行いません。
mpiexecまたはスケジューラでPythonを一度起動し、全ランクが同じ集団呼び出しを実行します。

```sh
mpiexec -n 5 python -m salmonpy.examples.mpi_response NEW_JSON
```

例は、場役1ランクと、各2ランクの物質群二つです。各物質群に一つのマクロ点（ID 10と20）があり、異なる係数の材料を使います。
利用者が書いた履歴付きの人工的な応答則を使い、実材料やFDTDを計算する例ではありません。

## 利用者コードの交換口

`MaterialBinding(key, provider, backend)` で物質準備と応答を分離します。同一材料キーの点では同じbindingインスタンスを再利用します。
providerの `identity` は版と**設定内容**を識別し、全ランクで一致させます。`prepare(context)` は読み取り専用の初期データを返します。
独自形式を読み込め、SALMONの内部型に合わせる必要はありません。backendのidentityにも同じ条件があります。

- `execution`：全群メンバーが実行する `collective`、または現在1ランク群のみで使う `leader_only`。
- `reduction`：各ランクの寄与を一度だけ加算する `sum`、または群リーダーが完成した電流を持つ `leader`。後者でも他ランクは有限な3成分を返します。
  非保護のperformanceモードで場からAを受け取る場合、連続する `sum` 地点の電流を最大1,024地点ずつ
  物質群内で一括加算します。コールバックの順序は保ちます。MPIの加算順により丸め差が生じる場合があります。
  局所値は各地点で、集約値は各ブロックの完了時に検査します。
- `create_state(initial, point_id, dt, context)`：毎回独立した状態を作成。その状態は `step(A_new)` と `close()` を持ち、応答として有限な3成分の**物理的な電荷電流密度**を返します。`advance(A_old,A_new)`を持つ独自状態も接続でき、サービスが受理済みのAを保持して渡します。電子数電流や全電流と混同しないでください。

コールバックに渡す `SolverContext` は群のコミュニケータ、群名、担当点IDだけを含みます。全メンバーが同じ順序で点を処理します。
群内計算にMPI_COMM_WORLDを使ったり、MPIを初期化・終了したり、共有初期データを変更したり、一つの可変状態を複数点へ返したりしないでください。
必要なら状態closeも群内で集団実行します。prepare/createが失敗するときは、コールバック自身が構築途中の資源を群内で解放してから例外を返します。
サービス側はそれ以前に作成を完了した状態を解放します。

`ParallelPlan` はランク・点の重複を禁止し、場役を一群に限定します。`ParallelContext.create(world,plan)` は分割前に全ランクの計画一致を確認します。
`ResponseSession(context,bindings,dt=...)` が状態を準備します。全ランクから`ResponseSession.step(A)`を呼び、場群のリーダーだけが `(点数,3)` のA配列を渡し、他はNoneを渡します。
場群の全ランクには `plan.point_ids` 順のJ、物質群にはNoneが返ります。使用中のprovider/backendの設定やidentityは変更しません。
コンテキスト・コミュニケータ・状態のスレッド共有は未対応です。

不正な入力Aは伝播前に拒否します。応答計算中の例外では全群のセッションを使用不可にし、全体の巻き戻しは保証しません。
closeして既知の初期状態から再開してください。計算処理プロセスの故障や利用者コード内部のMPI停止はPython例外だけでは回復できず、
起動側のタイムアウト・ジョブ停止が必要です。セッションとFortran接続を閉じてからParallelContextを閉じます。MPI自体の終了はPythonジョブ側が担当します。

`LDMaterialProvider(model)` と `LDResponseBackend()` は既存LD状態を使い、E_new=−(A_new−A_old)/dtをLDState.stepへ渡して物理Jを返します。
方式名は `salmonpy.ld.a-endpoints/1`。**既存FDTDの半陰的なLD係数・Q結合ではなく、その更新処理には置き換えられません**。
公開TDDFTState/SBEStateのcurrentは既に電荷電流jなので、再度反転しません。生のJ_matterを使う場合のみ明示宣言した変換を一度行います。このサービスは利用者の電流の意味を推測しません。

## Fortranへの群の受け渡し

mpi4pyと同じMPIを使い、新しく準備した外部ソースから明示的にビルドします。現在はGNU互換mpifort、macOS/Linuxを対象とします。

```sh
python tools/prepare_salmon_runtime.py NEW_SOURCE
python tools/build_parallel_bridge.py NEW_SOURCE NEW_BRIDGE --fc mpifort
```

wheelにも `salmonpy/_runtime_source/tools` 配下にツールを含めます。場所はimportlib.resourcesで確認できます。
ソース・オブジェクト監査、build.json、ハッシュ、ログを残します。MPIブリッジは実行環境用に作り、直列計算プログラムへの同梱や自動コンパイルは行いません。
Python/FortranのMPI ABI互換性が必要です。実装名と初期化状態の照合は追加検査であり、あらゆるABI互換性の保証ではありません。

生成されたライブラリとbuild.jsonのSHA256を `NativeParallelContext(context,library,sha256)` に渡します。
例の `--bridge PATH --sha256 HASH` でも試せます。mpi4pyのプロセス内Fortranハンドルを受け、整数表現を確認し、SALMON通信層が群を複製します。
既定の通信・バリアはその群を使い、切り離しは複製だけを解放してMPIを終了しません。info/sum/barrierは接続検証用で、ソルバー入口ではありません。
現在は各プロセス・ライブラリに一つの接続です。計算処理試験では接続中の既存comm_init/comm_finalizeも確認します。

FDTDと電子計算の結合は[COUPLED.md](COUPLED.md)、保持するGSは[NATIVE_GS.md](NATIVE_GS.md)を使います。同一物質の複数状態は[SHARED_TDDFT.md](SHARED_TDDFT.md)／[SHARED_HSE.md](SHARED_HSE.md)、異入力の登録は[TDDFT_REGISTRY.md](TDDFT_REGISTRY.md)を参照してください。層配置・保存／再開も各入口で対応範囲を確認します。一つのMPI接続を持つことは、一つの電子状態しか持てないという意味ではありません。バッチFDTDと別プロセス型TDDFTには、それぞれの実行条件があります。

collective型のcreate_stateは、群の全ランクで成功するか、全ランクで途中の資源を解放して例外を返す仕様です。一部ランクだけの成功は対象外です。コンテキストのcloseは全群で集団実行し、どの群にも使用中の状態・接続がないことを確認してから共通のリーダー通信路を解放します。


## プロセス分離型TDDFTの接続

`TDDFTMaterialProvider(bundle,input_file,runtime=managed_runtime,max_steps=...,threads=1)`
は管理済み計算プログラムのtddft・single-rank機能を確認します。入力・資産・バイナリのハッシュとワーカー設定を材料の識別情報に含めます。
各物質群で必要になった時点で初期状態を複製し、識別情報の作成後にファイルが変わっていれば拒否します。
使用後はproviderを閉じます。すでに作った点の状態は専用コピーを持つため、その後も計算できます。
波動関数、Hartree履歴、出力先は点ごとの既存TDDFTワーカーが所有し、伝播アルゴリズムは変更しません。

`TDDFTResponseBackend()` はleader_onlyで、**物質群はそれぞれMPI 1ランクに限定**します。
一群で複数点を順に計算できますが、各点には別々の直列子プロセスが常駐し、メモリとファイルを持ちます。
全点分のメモリと稼働ワーカーのスレッド数を見積もってください。MPIランク数とOSプロセス数は同じではありません。
この直列ワーカー入口にはTDDFT内部MPIはありません。群を直接渡す計算とE/H結合には[別の計算処理入口](COUPLED.md)を使います。
電流は `TDDFTState` がすでに電荷電流 j = −J として返すので、ここでは符号を変えません。汎関数・伝播法は既存TDDFTワーカーと同じ対応範囲で、
準備済みGSの読み込みを行い、DFTを自動実行して作ることはありません。

```sh
mpiexec -n 3 python -m salmonpy.examples.mpi_tddft RUNTIME GS_BUNDLE RT_INPUT NEW_JSON
```

例は二つの1ランク物質群で計2状態を保持し、短い人工的なAランプを与えます。実際のレーザー実験を再現する条件ではありません。
実計算ではGS、空間格子、k点、バンド数、時間刻みを収束させてください。例はエラー時にMPIジョブ全体を停止し、他ランクの待ち残りを防ぎます。

独自ローダーから既存のTDDFTInitialStateを渡す場合は `TDDFTPreparedState(initial, managed_runtime)` で包みます。計算処理側でも直列計算プログラムの機能とバイナリハッシュを再確認し、未検証・不一致の初期状態は起動前に拒否します。

基本例は一群一点ですが、全体の制限ではありません。共有モデルを明示すると、同じ物質の独立した複数点を一群にまとめられます（shared_model／points_per_group）。異なる入力の同一群配置は、対応するregistry_model／model_groupsを明示します。全群メンバーが同じ順序で点を処理し、群のランク数と点数は区別します。別プロセス型TDDFTのleader_only群は1ランクで、各点には独立した直列ワーカーが必要です。LD中心の計算では、FDTDの空間MPI分割の各ランクが多数のLD状態を管理します。保存／再開やXC・SOC条件は選択した入口に従い、任意の組み合わせやスレッド同時実行を保証しません。

直列モデルの共通仕様、適合チェッカー、MPI点分散への接続は[MATERIALS.md](MATERIALS.md)を参照してください。

MPI応答サービスでの明示的なID継承・出力は[MPI_IDENTITY.md](MPI_IDENTITY.md)を参照。
`PointRun`自体は直列用です。`PointState`のディスク保存／再開は[点ID付き再開](POINT_CHECKPOINTS.md)に対応し、管理TDDFTの履歴を再計算します。この形式を分散セッション全体の直接再開と扱わず、結合の直接再開には[保存／再開の入口表](CHECKPOINTING.md)を使ってください。

`ResponseSession`は任意の`backend.supported_group_sizes`（空でない、正の整数の重複なしtuple）を物質準備前に検査します。宣言は全群で照合し、順序だけが異なるtupleは同じ集合として扱います。未宣言は従来のexecution／reduction検査を維持し、対応を自動認証しません。Aパケットラッパーも元の宣言を引き継ぎます。


[共有HSEの複数点配置と保護付き直接再開](SHARED_HSE.md#通常の混在mpiセッション).

標準TDDFTの明示的な共有モデルと複数点配置は [SHARED_TDDFT.md](SHARED_TDDFT.md) を参照。


## 全体通信を最小限にする

ジョブ全体の通信は、必要な初期化・異常時の合意・明示的に要求された最終集約に
絞ります。検証記録による計算プログラム再利用は各ランクで独立に行います。
検証専用mpi_runtime_receiptは、初期bcast一回とrank0への最後のgather一回だけです。
allgather、追加の生存確認allreduce、Barrierは使いません。最後のgatherでMPIの
生存も確認できるため、全ランクへの診断結果の複製を省きます。
サンプルは検証・報告後に終了し、ソルバーを起動しません。

NativeEHField.advanceのPythonラッパーでは、担当場グループ内の検査を六回から
二回へ統合しました。最初に入力エラーと電流、次に計算処理の状態コード・Eの有限性・
候補Aの有限性・積分エラーを合わせて交換し、全メンバーが同じ判断をします。
計算処理内部の物理的な通信をこの回数に含めてはいません。符号付きゼロの一致、
計算処理に入る前の拒否、復帰可能な異常の状態保持、合意後の確定は維持します。
数値更新の式や順序は変更しません。

物質内部の総和や近傍交換、必要な異常合意は残します。
ResponseSessionのAは所有点分だけを担当代表へScattervで配り、その物質群の中だけに
配布します。場グループには応答サービスの入力を送り返さず、単一ランク群への追加の
配布も省きます。場パケットも担当点の辞書だけをscatterし、値・単位・位置・時刻を
保持します。Jは従来から所有点分を代表へ回収しており、場グループへの返却と
コールバック・計算処理更新の順序は維持します。

場の代表がplanの先頭でなくても、点IDが交差していて担当点数が違っていても対応します。
初期化時の対応表でJを全点順へ戻し、更新ごとの点検索を省きます。
communication_reportのreceived_A_rows_by_groupに各群の受信行数を記録します。
logical_A_bytes_per_stepは論理的なデータ量で、実ネットワーク転送量ではありません。
全体通信を追加せず、異常・有限性の合意は残しています。

保存互換性のためprivateなresponse._Aの形は全点のままですが、物質側では担当行だけを
現在値として更新し、場の代表だけが応答サービスの全点A履歴を持ちます。
非担当行は複製された観測データではありません。全体の観測には場の代表の出力を
使ってください。全行を保存した旧チェックポイントも読めます。
計算処理の場A/Eと物理状態をゼロで代用する変更ではありません。
計算処理場の担当J配信はCOUPLED.mdの専用節を参照してください。外側の連続する入力合意もCOUPLED.mdの専用節に従い統合しており、
混在計算全体の通信が最適化済みという意味ではありません。


## Pythonから直接呼ぶFDTDの担当領域に応じたJ配信

新しい計算プログラムでは、CoupledStepper／PacketCoupledStepperが初期化時に
`sp_eh_current_mask`で各場ランクの電流加算範囲を取得します。点の中心だけでなく、
その点の電流を加算するYee格子の辺を持つ全ランクへ、その点のJをScattervで配ります。
分割境界をまたぐ点は両側に配り、担当点がないランクへのJデータは0件です。
各点の3成分をまとめて配信し、不要成分まで個別に圧縮する方式ではありません。

場の代表ランクは従来どおり全点順序のJを保持し、出力と保存データを作ります。
他の場ランクの結合J配列は全点と同じ形を保ちますが、担当行だけが有効です。
全点の解析には代表の出力を使ってください。A・Eの観測値、Yee辺への重み付け、
E→LD→Hの更新順、異常時の合意・復元処理は変えません。

`sp_eh_step_owned`を備える計算プログラムは担当Jを直接受け取ります。
従来の`NativeEHField.advance(J)`は全ランク同一の全点Jを受け取る仕様を維持します。
対応ABIがない旧計算プログラム、Multiscale1D、単独のResponseSessionは従来の全点配信です。
ビルドは明示的に行い、import時や計算開始時に自動再ビルドしません。

保存形式とMPI分割の互換条件は変えません。同一の対応計算プログラムと分割で保存した
従来の全行Jデータも、復元後に担当行を選んで続行できます。異なるバイナリや
MPI分割のチェックを迂回する機能ではありません。各場ランクの担当行は
場manifestの`current_rows_by_field_rank`、配信方式は`current_routing`、
明示的な`communication_report()`のランク記録では`received_current_rows`で確認できます。
これらは論理的な点数であり、ネットワーク実測バイト数ではありません。

複数場ランクの直接通信では、場内ランク0、8、16、…が所有一覧を書きます。
担当が複数いる場合は、JSONのバイト数を均等に分けて各担当に連続区間を割り当てます。
1ランク分の行も区間境界で分割し、最大128 KiBずつ送ります。小さな区間は
担当ごとに1回の書き込みにまとめます。各書き込み担当から同じ一時ファイルを
読み書きでき、重ならない範囲への並行書き込みと
同一ディレクトリでのファイル置換をサポートする共有領域が必要です。
場代表で明示的に `field.manifest` を読むと、最後に保存したファイルから所有一覧を
展開します。参照前にファイルを移動・変更しないでください。代表から電流を配る経路では
場代表に配布用の連続配列を保持します。

A/Jと異常フラグの同梱輸送、異常時だけの説明文Bcast、現在の通信回数はCOUPLED.mdの専用節を参照してください。

`communication_report()` は計測結果の出力で、計算を再開するための保存形式や入力条件ではありません。秒数には通信待ちや担当処理が含まれ、`calls` は計測区間の呼出し回数です。MPIメッセージ総数ではありません。バイト数は配列の論理量であり、ネットワーク全転送量ではありません。時計が使えない場合は秒数をNoneとし、計算の失敗とは区別します。返された記録を編集しても内部の計測値は変わりません。取得自体は集団呼出しなので、必要な報告時にだけ全担当ランクが対応して呼びます。

出力をランク0だけで行う場合は、全参加者が同じ順序で
`communication_report(writer_only=True)` を呼びます。元の通信器のランク0にだけ
従来と同じ群順・群内順の報告が返り、他のランクには `None` が返ります。
全員で同じ引数を指定してください。引数を省くと全員が報告を受け取ります。
計測値は群内の最大128ランクずつ集め、ランク0で順に展開します。最終報告には全ランクの記録が含まれます。

通常格子の `assemble_native_layers` は、全電子地点でA/Jを交換します。
`observation_ids=(201, 1, 104)` はFDTDの観測出力だけを指定順に限定し、
`observation_ids=()` は観測出力を無効にします。IDは1始まりで重複は許しません。
省略すると全点を観測します。指定時は組立記録の `observation_ids` に選択結果を
保存します。大規模配置では必要な出力だけを選ぶと出力量を削減できます。

規則格子の層組立で返す `calculation.observations` は読み取り専用の列です。
格子と層の情報から参照時に座標を求めます。全点指定と `range` 指定では
観測IDも範囲のまま保持します。任意順のリストは選択IDを保持します。
`tuple(calculation.observations)` や `dataclasses.asdict(calculation)` は
全座標を展開し、スライスは指定範囲をタプルにします。

層組立の連番配置（平均8地点以上／層）では、対応ライブラリなら
`sp_eh_init_layers` に層ごとに6整数を渡します。一般配置や旧ライブラリでは
従来どおり全地点の格子添字を渡します。新しい経路を使うには対応する
ネイティブライブラリが必要です。checkpointの添字の保存形式は共通です。

201点以上の観測には動的確保に対応したネイティブライブラリが必要です。
Pythonは `&maxwell` の前に `&observation_storage` を生成し、観測行数
`probe_rows` とエネルギー列数 `energy_slots` を指定します。手書き入力でも
配列の添字を収める正の寸法を指定してください。省略時の確保は従来の200行、
100列です。座標とエネルギーそれぞれの要素数は通信の整数範囲内に収めます。
座標格子の単一プローブ仕様は従来どおりです。

埋め込み通常格子で201点以上が格子点に一致し、面出力・面積分・面エネルギー・
従来の再開ファイル出力を使わない場合、連続する64場ランクごとに
`obs_group_<番号>_rt.data` を共有します。番号は場ランクを64で割った整数商です。
全員が空担当の組はファイルを作りません。64ビットのPOSIX位置指定書き込みに
対応した共有ディレクトリが必要です。各観測時刻で場ランク順、同一ランク内では
観測番号順です。書き込み中と途中終了時は末尾に `.partial` が付きます。
終了時に各担当の観測回数、ファイル長、ヘッダー、行境界と未書き込み区間を
確認し、全場ランクで検査に合格してから各ファイルを正式名に変更します。
各ファイルの本文は、書き込み担当のない場ランクも含めて組内で連続区間に
分け、全行を一度ずつ検査します。検査行数の差は最大1行で、組の先頭ランクは
ヘッダーも読みます。組内の全ランクから同じファイルを読める必要があります。
公開はファイル単位です。今回の実行の状態が `completed` の場合のみ使用し、
過去の出力や部分的に公開されたファイルと混同しないでください。
列は観測番号、時刻、Ex、Ey、Ez、
Hx、Hy、Hzです。番号は選択順の1始まりで、指定した輸送IDとの対応は
`observation_ids` から取得します。単位系はヘッダーを参照してください。
この経路は観測点別ファイルを生成しません。通常の単体実行は従来形式を維持します。

座標格子の分割と独立した物質地点の編成を同時に選ぶ場合は、全ランクで
`ParallelContext.create` の前に次のように呼びます。例は8ランク、地点IDは0～7です。

```python
from salmonpy.coupled import CoordinateEHField

plan, selected_grid, report = CoordinateEHField.plan_layout(
    world, shape=shape, grid=(4, 1, 1), points=points, bindings=bindings,
    field_ranks=4, material_groups=4, ranks_per_group=1, points_per_group=2)
```

全ランクで同じ配置引数を使います。この選択処理ではランク0だけが地点と
物質の対応表を読み、比較結果 report を受け取ります。全地点が同じ MaterialBinding
インスタンスを使う場合に連番・巡回・隣接2群を比較します。異種物質、
bindings の省略、group_by_stripe の明示指定では編成を固定します。
規則配置の引数を plan=既存計画 に置き換えた場合も格子だけを選びます。
返された plan でコンテキストを作り、場ランクでは CoordinateEHField に
`grid=selected_grid, balance_grid=False` を渡します。場の初期化には各場ランクで
地点表が必要です。既存のコンテキスト内で物質群の変更は行いません。

場ランクを先頭に置く均一配置は、全群一覧を作らずに構築できます。

```python
plan = ParallelPlan.regular(field_ranks=16384, material_groups=155904,
                            ranks_per_group=4, points_per_group=8)
plan.validate(640000)
```

場群名は `field`、物質群名は既定で `m0` から、地点IDは0から始まります。
`prefix`、`first_group`、`name_step`、`first_point` で変更できます。
層配置では各電子層が同じ群サイズで割り切れ、群のランク数が均一で、
モデル共有指定がなければ直接構築します。材料割当は電子層の区間ごとに保持します。
必要ランク数は `assembly.required_ranks`、地点ラベルは
`assembly.point_labels()` で取得できます。`assembly.record(include_points=False)`
は地点一覧を省きます。従来の `assembly.record()` は呼び出しごとに
独立した全地点記録を生成します。

全16群以上で物質群名の末尾が連番、ランクと地点がそれぞれ連続する
同じ長さの区間なら、全件照合後に共通の規則で保持します。場群は任意の
位置に置けます。担当群はコンテキスト作成時に固定します。
`plan.groups` は参照のたびに全件をtupleとして展開するため、反復処理中は
`context.group` を使ってください。担当外の群は値で比較してください。
`group.point_ids` は整列済みtupleです。群の辞書化には
`dataclasses.asdict(group)` を使ってください。

等間隔のランク列は内部で圧縮し、`group.ranks` の参照時に従来の順序の
タプルを返します。大きな配置では `session.bindings` の明示的な参照で
全地点の辞書を展開し、以降保持します。通常の更新は担当地点だけを参照します。
これらの参照でMPI通信は発生しません。

直接A/J経路を使うステッパーの初期化後、最初の更新前から
`session.route_diagnostics()` を任意のランクで単独で呼べます。
経路未設定時は `None`、設定後は全ランクで同じ内容を返します。
通常の通信報告にも `route_diagnostics` として含まれます。

```python
report = session.route_diagnostics()
if report is not None:
    traffic = report["metrics"]["messages"]
    print(traffic["peak_world_rank"], traffic["peak"], traffic["peak_over_mean"])
```

`messages` は電子1stepの場側A送信とJ受信の合計通数、`payload_bytes` は
倍精度3成分の合計バイト数、`owned_rows` はJ担当行数、`drive_rows` は
A送信元の行数です。各指標の `peak_share` は最大ランクの占有率（0～1）、
`peak_over_mean` は全場平均に対する倍率、`peak_over_active_mean` は
その指標が正の場ランクだけの平均に対する倍率です。最大が同率なら場内順で
先頭のworldランクを示します。全員が0なら最大ランクと倍率は `None` です。
`empty_field_ranks` は担当なしの場ランク数、`extra_shared_rows` は
重複担当による追加行数です。場の格子更新、場内交換、物質群内通信、
制御情報は含みません。初期化後の診断参照に通信は発生しません。

全ランク分の辞書を保持せずに保存する場合は、全員が同じ順序で
`session.save_communication_report("communication.json")` を呼びます。
元の通信器のランク0だけがパスを使用し、受信した値を1ランクずつ
`salmonpy.communication/1` のJSONに書き出します。自分の区間と受信中の区間の計測値を一時的に保持します。
各区間は最大128件で、エラー文の長さにより必要なメモリ量は変わります。
親ディレクトリは作成済みでハードリンクが使える必要があります。既存ファイルは上書きしません。
成功時は全員に `None` が返ります。書き込み失敗時は残りの群の送信を受け取ってから、
全員に `RuntimeFailure` を通知します。
