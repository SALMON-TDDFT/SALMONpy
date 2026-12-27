# 別プログラムの電子計算を光の計算へ接続する

外部プログラムから場を受け取り、電荷電流を返す物質モデルを、SALMONpyの電磁場計算へ接続できます。通信にはMDIを使います。まず結晶の速度ゲージによる **A → 電荷電流j** を対象とします。ElkやOctopusをそのまま接続できるという意味ではなく、相手側にも規約に沿う入口が必要です。

## 最初は接続条件だけを準備する

計算機の管理ノードなどで、次を実行します。

```bash
python -m salmonpy.examples.lmc_connection --write-input connection.json
# connection.json の並列数・物質ID・点ID・時間刻みを編集する
python -m salmonpy.examples.lmc_connection --input connection.json proposal.json
```

どちらも入力と提案の作成だけで終了します。MPI初期化、プログラムの起動、GS計算、応答計算を行いません。出力先は新しいファイルにします。時間刻みなどの例示値を実材料へそのまま採用せず、比較する量・図・使用資源と一緒に利用者へ提示します。この提案は、相手側の実行可能性や物理的な収束を保証する監査ではありません。

## 外部コード開発者向けの接続手順

相手のコードへ入口を作る場合は、規約提供者の接続ガイド・点検表を使い、
GS読込、初期J0、1区間の伝播、終端電流、保存／復元、終了を実際の関数へ対応付けます。
Skillの接続手順はこの作業と既存の検査への導線を担当し、規約や検査器を複製しません。

規範別検査器は、規約提供者の`lmc_conform.py`とそのschema・fixtureを使います。
SALMONpyには独立した検査器を同梱せず、明示した場所から呼び出します。準備例とは異なり、
次の操作はtargetに書かれたプログラムを起動します。具体的な対象・条件・資源を先に確認してください。

```bash
python -m salmonpy.lmc conformance --checker CHECKER_PATH --target TARGET_JSON --out NEW_RESULT_JSON --python PYTHON_WITH_PYMDI
```

初版は別プロセスのLorentz参照engineとMDI/TCPを対象とし、実TDDFTの比較用fixtureは未提供です。
任意の実物質コード、MDI-MPI、施設のジョブ投入へ自動切替えしません。検査器の`ids`は一覧取得だけです。
`--spec`の既定は検査器側の正本です。SALMONpyは別規約への上書き指定を渡しません。

公開Python関数`run_conformance(checker, target=..., output=..., python=...)`も同じ入口です。
結果と終了コードの組を返します。呼出前に出力先が既存でないことを確認し、呼出後には
`spec_canonical is True`、終了コードと`verdict.status`、対象JSONのハッシュと段階の一致を検査します。
既存の報告を読む場合の`check_conformance_report(document, exit_code)`は、正本フラグ・形式と
終了コード／判定の境界だけを検査し、全スキーマや対象の正しさを保証する関数ではありません。

0／`conforms`は報告した対象・版・段階・試験範囲の適合確認、1／`fails`は必須不合格、
2／`incomplete`は必須未検査、3／`error`は検査器・入力・実行の異常です。
ファイルが無い・読めない・判定が矛盾する場合は、成功と表示せず診断を返します。
合否の集約は検査器が担当し、SALMONpyは複製しません。`--only`の部分成功や参照自己試験を
対象全体の合格にしません。報告の`failed_required`と`untested_required`を根拠・ログとともに示します。
適合確認は物理的収束・GSの採用・研究の完了・次の計算の許可ではありません。

不合格0は適合を示すための必要条件ですが、それだけで十分ではありません。`verdict.failed_required` が空でも、`verdict.untested_required` が残る `incomplete` は「不合格なし・未検査あり」と報告し、合格へ読み替えません。参照engineの合格件数が増減しても、一定件数との一致を合格条件にせず、対象・規約・段階・必須項目の結果と判定を確認します。

load用fixtureで束やGSファイルを参照する場合は、規約提供者の `target.json` の `fixtures.files` にそれらを列挙します。ファイルはprepare文書のある場所を基準に配置されます。未列挙は検査開始前の入力エラーです。模擬engineでload試験が通っても、実TDDFTのGS同一性・終端電流・直接再開が検証されたという意味ではありません。実コードに合うfixtureと別の検証記録が必要です。

初期場は、場側の送信がEM-23、物質側で受信したt0の場を最初の更新の直前値として使うのがED-59
（規約0.16）です。0等へ置き換えません。ED-59の試験の有無は適合報告で確認し、対応済みと推測しません。

## 計算前に用意するもの

- 対応するSALMONpy wheel。FDTDと一括再開には、対応する電磁場計算ライブラリも必要です。[計算プログラムの準備](RUNTIME.md)を参照します。
- MDIのPythonパッケージ `pymdi==1.4.40`。MPIを使う場合は、その計算機のMPIと互換性があるmpi4pyも用意します。任意依存は `salmonpy[lmc]` です。現在PyPI未公開なので、対応wheelと必要な依存を明示的に導入します。
- 相手のプログラムが提供する、合意したCodec・MDIChannel・スキーマ検査器と物理条件の照合器。これらを `salmonpy.lmc.Protocol` に渡します。規約・参照部品の独立配布は調整中であり、SALMONpyだけを導入しても相手の接続実装まで揃うわけではありません。
- 保存したGS、準備報告、人が採用した記録。新しくGSを計算した場合は保存・残差図を示して一旦終了し、人の確認後に時間発展へ進みます。

MDIやMPIの導入が不要な通常のLD/SBE計算も、同じwheelで利用できます。`import salmonpy.lmc` はMPI初期化、通信、ダウンロード、コンパイルを行いません。

## Pythonの入口

`Protocol` は、相手の規約実装が提供する次の6つを受け取ります。

| 引数 | 役割 |
|---|---|
| `codec_factory` | 合意した形式でJSON・配列・状態番号を送受信する |
| `mdi_channel_factory` | 呼び出し元が受け付けたMDIハンドルを包む |
| `validate` | 宣言・準備・採用・SETUP・保存目録の構造と意味を検査する |
| `check_actual` | 準備要求と実際に使用したGS条件を照合する |
| `check_setup` | 返された境界番号・応答・対称性等を照合する |
| `check_drive` | 渡す場が採用した対称性の範囲にあることを確認する |

通信形式をSALMONpyが別に定義し直すことはしません。検査器を省略することはできませんが、任意の関数が科学的な正しさを保証するわけでもありません。相手の実装に対応した検査器と試験を用います。

初期化・実行の順は次のとおりです。

1. 計算機の起動コマンドで、ホストと相手を起動する。Pythonから入れ子のMPIランチャーを起動しない。
2. MPI方式では、呼び出し元がMPIを初期化してからMDIを初期化する。MDIが返す自分のプログラム専用コミュニケータを使う。
3. プログラム内rank 0だけがハンドルを受け付け、`protocol.mdi_connection(mdi, handle, owner_comm=comm)` で包む。この呼び出しは初期化・ハンドル受付・宣言送信を代行しない。
4. `connection.declare(sites=N)` → `prepare(request)`。新しいGSなら報告と図を保存して終了する。
5. 採用済みの同じGSをloadし、`accept(review, reviewed=original_preparation)` → `setup(request)`。初期電流J0を場の最初の更新へ渡す。
6. 各電子区間に `advance(A)` を1回呼ぶ。終了時は `finalize()`。呼び出し元MPIの終了は呼び出し元が管理する。

ここで `connection.advance` のAは規約の物理ベクトルポテンシャルです。SALMONpyの応答セッションは **A/c** を使い、`LMCConnectionOwner` が既存Fortran処理で変換します。返るjは物理電荷電流であり、利用者の値を背景電流として差し引きません。点・成分の対応、単位・ゲージ・光速・時刻は宣言とSETUPで確認します。今回の入口は終端値1個の `(1, N, 3)` の場を送り、終端電流 `(N, 3)` を受け取ります。格子上の分布、磁場・分子の長さゲージはこの入口の対象ではありません。

## 電磁場との一括保存と再開

`ProgramRootBroker` と `BrokerResponsePhase` を [応答セッション](DISTRIBUTED.md)へつなぎ、MDIハンドルを持つrank 0と各物質群の間を仲介します。各 `LMCConnectionOwner` は別々の時間発展状態を持ち、実際のMDI操作は点ごとのコールバック内では行いません。

- 外部状態だけ：`EndpointConnection.save_checkpoint(root, generation)` が保存記述子を返します。新しいACCEPTED接続で `restore_checkpoint(descriptor)` を呼びます。使用中のREADY接続へ直接上書きしません。
- 一括：`save_coupled_checkpoint(stepper, comm=comm, connections=owners, storage_root=root, generation=g)`。全ホストrankが呼び、`owners` はプログラム内rank 0だけが持ちます。
- 復元：`restore_coupled_checkpoint(stepper, descriptor, comm=comm, connections=owners, storage_root=root)`。元GSの新しいload報告と元の採用記録を使って別接続を準備し、場・電子・外挿履歴が揃ってから設置します。保存した番号kとJkを戻し、過去のステップをやり直しません。

一括保存の初版は、同じMPI配置・入力・計算ライブラリ、E/Hの一様格子FDTD、全応答点がLMCという条件です。FDTD内部のLD・PMLも保存します。共有ストレージの元GS・目録・構成ファイルと採用記録を保持してください。既存のSALMONpy内の別の保存形式とは区別し、[保存・再開](CHECKPOINTING.md)も参照します。

復元候補で検査に失敗したら候補を破棄し、使用中の状態と出力を保持します。一方、相手が更新途中で失敗してINVALIDになった場合、その接続の巻き戻し・再試行は約束しません。完成した保存世代から新しい接続で再開します。MPIプロセスの消失や、準備済みの状態を確定する処理自体の破綻は、通常の検査失敗と同じ保証には含みません。

## 検証済みの範囲

参照物質模型で実MDIのTCP／MPI方式を検証済みです。一括保存は実FDTD＋LD/PMLとMDI/TCPの複数模型を使い、ホスト3／4rank（場1／2rank）で、電子37／光148の境界から再開しました。新しいホストMPIジョブからの再開も連続実行と一致しています。これを実物質の精度、Elk／Octopusの接続、すべてのMPI配置や場の計算方法への保証とは扱いません。
