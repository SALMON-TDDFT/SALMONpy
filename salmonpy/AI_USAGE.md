# SALMONpyを使うAIへ

研究の相談では、まず導入版のSkill本文を全文読み、該当する研究Workflowへ進みます。本文全体は`python -m salmonpy.skill hook --full`へ`{"hook_event_name":"SessionStart"}`を標準入力で渡すか、ソースの`skills/salmonpy-optics-research/SKILL.md`で読めます。Hookの設定と全文の扱いは[README](README.md#会話開始時に研究手順を渡すhook)を参照してください。
研究の手順・Mandatory stops・検証と解釈・機能の探し方はSkillが正本です。このファイルは導入と最初の計算、ガイドの索引、単位と状態の約束、実装を変更する場合の規則を扱い、Skillの規則を繰り返しません。
以下の導入確認は、初めての環境で必要な場合に行います。機能ごとの詳細は必要時に検索します。
利用者が導入確認を希望した場合に限り、目標は **wheelを導入し、LDとSBEの短い計算を終えること** です。
DFT・TDDFT用の計算プログラムの構築や、全テストの実行を先に始めません。

## 既に利用している人への対応

導入と基本計算が確認済みなら、再インストール・quickstart・全テストを繰り返しません。[既存計算への追加](examples/README.md#add-to-existing)と、`python -m salmonpy.manual "既存の計算に機能を追加"`から始めます。
既存のモデル・保存GS・波形・出力先・計算プログラムを確認し、何を使い回し、何を変更するかを先に整理します。既知のメモリ・CPU・利用環境は再質問しません。新機能の追加依存と対応条件だけを調べ、必要なタスクの詳細を取得します。
新しい波形ならGSを再利用し、完全なSCF再開と初期推定の再利用、出力アーカイブとチェックポイントを混同しません。追加のビルド・ダウンロード・実計算は明示した操作に分けます。

## 利用者に何ができるか説明する

SALMONpyは、**物質の電子の応答と光の伝播を、単独でも組み合わせても使える計算部品集**です。
LDは軽い材料模型、SBEはバンド模型、DFT・TDDFTは第一原理計算、FDTDは電磁場の伝播を担当します。
入力準備や解析だけでも使え、自作の電流計算コードを接続することもできます。

| 利用者の目的 | 渡すもの → 得られるもの | 必要な準備 |
|---|---|---|
| 材料の誘電率・時間応答 | 材料係数・E → 誘電率テンソル・P・j | LDはwheelだけ |
| バンド模型で光励起を調べる | バンド・遷移行列・A/c → 電流・密度行列 | SBEはwheel。実材料のデータは別途必要 |
| 基底状態・力・バンドを求める | 原子配置・計算条件 → 保存GS・エネルギー・対応する力・バンド図 | DFT計算プログラムと擬ポテンシャル |
| レーザーで電子がどう動くか調べる | 保存GS・波形 → 電流、分子なら双極子 | TDDFT計算プログラムとGS |
| 構造中の光伝播・散乱を調べる | 構造・材料・光源 → E/H・反射・透過・エネルギー収支 | 座標指定の直列／MPI状態はwheel（MPIはmpi4pyも必要）。それ以外は対応するFDTD計算プログラム |
| 複合材料で光と電子を同時に解く | 材料の並び・厚み・各点の模型 → 相互作用する光と電流 | 対応する結合機能。必要な場所にTDDFT点を置き、点数と各点の計算量を見積もる |
| 計算の一工程だけを使う | 構造・波形・既存出力 → 入力準備・スペクトル・図・保存／再開 | 目的ごとの任意依存だけ |

説明はまず利用者の目的に関係する1〜2行に絞ります。初回はwheelだけで動くLD・合成SBEを試し、
DFT・TDDFT・FDTDの追加準備と混同しません。機械用の同じ説明は引数なしの `salmonpy.manual` が日英で返します。

## 研究計算を段階ごとに進める

[5つの研究Workflow](RESEARCH_WORKFLOWS.md)から目的の手順を選びます。計算やジョブ投入を伴う段階は、`python -m salmonpy.research prepare`で研究ごとに一度作る研究フォルダを通します（[研究の準備と監査](RESEARCH_HARNESS.md)、`python -m salmonpy.research --help`）。
手順はSkillの「Research stages go through the harness」、停止と確認の規則はSkillの「Mandatory stops」だけに定義しています。通常のCodexでは提案ごとのチャット返信を `record-chat` で転記します。AIは端末での `accept` もGS採用申告の `gs-declare` も代行しません。相談・資料の読解・既存結果の解析・`python -m salmonpy.quickstart`には研究フォルダは要りません。ハーネス利用時の確認と、本人が明示的に辞退した場合の手順はSkillの該当節を参照します。
この流れはAIの研究支援の手順で、プログラムが人間の承認を検査する仕組みではありません。

## 追加入力なしの最初の計算（導入確認を希望した場合のみ）

1. 使用するPythonと、OS・CPU・Python版が合う配布用wheelの所在を確認します。対象版の配布状況を確認してください。配布先URLを推測しません。wheelがなければ、利用者が明示的に選択した場合のみ[Gitからの導入](README.md)を行い、quickstartへ進みます。
2. 配布用wheelを使う場合は同じPython環境へ導入します。

   ```sh
   python -m pip install --only-binary=:all: "PATH_TO_COMPATIBLE_WHEEL.whl"
   python -m salmonpy.quickstart
   ```

   最初の引数は実際のwheelファイルへ置き換えます。NumPyが未導入でネット接続できない場合は、対応するNumPy wheelも管理ノード等で用意します。暗黙にソースビルドへ切り替えません。
3. `SALMONpy first calculations: PASS` と表示されたら完了です。表示された保存先の `summary.json`、LD/SBEログ、`sbe/` の結果を確認し、成功・実行時間・保存先を報告します。保存先は自動作成され、指定済みフォルダを上書きしません。永続保存先を選ぶ場合は `--output NEW_DIRECTORY` を使います。

計算は各1スレッドです。LDは1000更新、SBEは合成2バンド模型の500更新です。
導入済みwheelの実行にはFortranコンパイラ、MPI、SALMON実行ファイル、擬ポテンシャル、基底状態は不要です。
数秒程度の実行を想定しますが、導入・取得時間を含む保証ではありません。
この例は導入確認であり、実物質の物性や収束を検証した結果ではありません。

Si固定入力例は、対応するApple Silicon用wheelとZIPを配布者から受け取った場合にSI_INTRO.mdへ進みます。入手済みの配布物と同梱の一覧の対応を確認します。擬ポテンシャルの取得は明示的な利用許可の後にPSEUDOPOTENTIALS.mdを使い、計算中には取得しません。量子キャビティ・量子計算機の別ブランチ／設計中の機能も、この配布版の実装済み機能として説明しません。

失敗時は最初に表示されたログを読みます。コンパイル・再ダウンロード・別汎関数への変更を無断で繰り返しません。
必要な時だけ `python -m salmonpy.doctor --json` で導入状態を調べます。
MatplotlibやASE等がないことは、この最初の計算の失敗ではありません。

## 保証される検査と研究の助言を分ける

`contracts`・`contract_bindings`・`contract_details`（確認済みの検査）と`advisory.notes`（助言）の区別は、Skillの「Distinguish checked contracts from research advice」に従います。助言を自動停止の規則へ変えません。

## 次の計算を探す

```sh
python -m salmonpy.manual
python -m salmonpy.manual --lang en
python -m salmonpy.manual TDDFT
python -m salmonpy.manual "TDDFTとFDTDをつなぎたい"
python -m salmonpy.manual checkpoint
python -m salmonpy.manual --task checkpoint_compatibility
```

引数なしは用途の概要と初回手順、検索は上位5件の要約と`beginner_intake`を返します（全項目は`--all-fields`）。検索から`--task`・`--section`で必要な範囲だけを読む手順、パッケージ内の資料の場所、サンプルとCLIの確かめ方はSkillの「Discover the installed interface」に従います。
人間には [README.md](README.md) / [README.en.md](README.en.md) を案内します。過去の設計書・検証記録を現在の対応機能一覧として使いません。

| やりたいこと | 読む文書（英語版がある場合は同名の `.en.md`） |
|---|---|
| LD・SBEの材料応答 | LD.md / SBE.md |
| 光パルス・場と物質の結合 | FIELDS.md / FIELD_INPUT.md |
| DFTの基底状態を保存・再利用 | DFT.md / NATIVE_GS.md |
| 保存した基底状態からTDDFT | INITIAL_STATES.md / SHARED_TDDFT.md |
| 原子構造・ASE | STRUCTURE.md / ASE.md / ASE_CALCULATOR.md |
| 材料ID、並び、厚み、並列数 | CONFIG.md / DFT_CONFIG.md / CONFIGURED_NATIVE.md |
| 計算プログラムの導入 | RUNTIME.md |
| MPIによるFDTD・電子計算の結合 | COUPLED.md / DISTRIBUTED.md |
| 分子のE駆動と双方向の光結合 | ISOLATED_TDDFT.md |
| ハイブリッド汎関数（HSE06・PBE0・遮蔽PBE0）と結晶対称性（HSE06のみ） | SHARED_HSE.md / FAST_HSE_SYMMETRY.md |
| 保存・再開・失敗時の復元 | CHECKPOINTING.md / STEPPING.md / NATIVE_STEPPING.md |
| 収束確認・メモリ助言 | CONVERGENCE.md / MEMORY.md |
| 光学データ・フィッティング・補正 | OPTICAL_DATA.md / OPTICAL_CORRECTION.md / OPTICAL_TRAJECTORIES.md |
| 出力解析・バンド図・可視化 | OUTPUTS.md / BANDS.md / SALMON_VR.md |
| 自作コードの接続 | MATERIALS.md / C_ABI.md / API.md |

## 後段の検査条件を入力準備で照合する

READMEの起動前診断（`python -m salmonpy.check`）を対象別に使います。rejectは修正後に再検査し、warnは内容を確認します。診断結果は起動許可や採用確認を代替しません。

計算途中・保存／再開・出力読込・最後の解析で使う検査を、選んだ機能の契約とガイドで先に確認します。
入力だけで分かる条件は、入力・保存GS・実行環境・出力計画と照らし合わせ、長時間計算後に初めて
食い違いが分かる事態を減らします。対象外の機能まで全件調査する必要はありません。

例えば、再開で必要なMPI分割と履歴、結合の場・単位・時間ステップ番号、テンソル解析の独立方向、
エネルギー収支の面流束・仕事・参照計算を準備時に確認します。既存の準備・検査APIを使い、
「どの後段条件を何と照合したか／何が実行時まで不明か」を簡潔に残します。
不足した観測量を後から補うための不要な再計算も避けます。
LDフィットではデータの周波数・単位・成分・評価帯域を先に確認し、検査のつもりで最適化を起動しません。
結晶では保存GS・場の時間ステップ・保存する方向を照合し、対応する多重刻み計算に同一dtの規則を誤適用しません。
分子近接場では電子領域を覆うE/Hと位置・中心・時刻列を照合し、準備のためだけに電子状態を起動しません。
背景電流は通常引かず、利用者が明示的に選んだ場合だけ差し引きます。

NaN/Inf、SCF残差、実測電子数、実使用メモリ、仕事の整合、達成精度は計算データで確認します。
必要な出力を先に用意しても、実行中・終了時の検査を省略する理由にはなりません。
準備だけで実測済み・物理的に妥当と判断せず、警告を新たな一律停止条件にもしません。
管理ノードで検査のために状態生成・時間発展・GS計算を始めず、準備成功から自動実行へ移りません。
関数名が`check`でも入力検査だけとは限りません。`check_material`は2つの状態を進め、
生きたコミュニケータを渡した`check_checkpoint_compatibility`は集団通信を行います。
名前ではなく、選んだAPIの副作用と実行条件を確認します。
同じ検証済み実行ファイルは記録SHA256を照合し、起動のたびにソース監査を繰り返しません。

## 研究計算の前に確認すること

- 既に回答された目的・総メモリ・CPU数は再利用し、不足分だけを聞きます。検出CPU数を全コア使用の許可とみなしません。見積もり・実測・不明を区別します。予算超過の見積もりは警告し、自動では止めません。
- 座標指定の直列／空間MPI FDTD状態（`coordinate_fdtd_state`）は対応するwheel内の計算ライブラリを使います。DFT・TDDFT・一様格子FDTDの別実行・MPI結合は対応する追加の実行ファイルまたは共有ライブラリが必要です。ビルド済み配布物を優先し、利用者が明示的に選んだ時だけ同梱ソースを構築します。importはダウンロード・構築・MPI初期化を行いません。
- 混合率を省略するとSALMONの既定値（Broyden／Pulay 0.75、simple系0.5）、`SCFSettings.for_magnetic()`では0.3です。明示された係数を優先します。SCF残差が振動して下がらない場合は、混合率を下げる試行を案内します。Broydenは`alpha_mb`、Pulayは`beta_p`、その他は`mixrate`で、`SCFSettings(mixing_rate=...)`が対応する係数を指定します。保持状態の`set_scf_mixing(...)`は履歴を保ちます。変更前後の残差を比較し、反復上限の増加だけで押し切らず、許容差を勝手に緩めません。自動低下は`SCFSettings(adaptive_mixing=True)`または保持状態の`set_scf_adaptive_mixing(...)`で明示的に有効化できます。既定は固定混合率で、自動増加・最適値探索はありません。
- SALMONの基本は基底状態の保存・再利用です。汎関数、擬ポテンシャル、セル、格子、k点を整合させます。SCFの結果報告と採用判断はSkillの「Mandatory stops」に従います。
- 格子・時間刻み・k点の収束の目安とNaN/Infの扱いはSkillの `references/validation.md` を参照します。実行前検査と管理ノードの制約はSkillの「Research stages go through the harness」と「Mandatory stops」を参照します。
- 資源計測の失敗と計算の失敗を分けます。RSS等を取得できなくても、計算が成功したなら「計測値不明」と報告します。未計測値を0で埋めず、計算の再実行を強制しません。

### 磁性体のSCF設定と収束の評価

- SOCのSCFで整列用の補助磁場を使う場合は、`set_scf_spin_field`の原子単位とスピン寄与のみという範囲を確認します。既定ゼロ・任意機能です。各段階の残差とスピン磁気モーメントを確認し、最後は磁場ゼロで再収束させます。既存の磁化出力とμB単位の磁気モーメントを混同しません。

磁性体では `SCFSettings.for_magnetic(max_iterations=4000)` を明示的に選ぶと、残差の基準は `1e-5` です。`tolerance=` の明示値を優先します。一般の `SCFSettings()` は `1e-9` のままで、SOCだけを理由に磁性体と判断しません。残差に加えエネルギー・磁気モーメントの変化も確認します。振動が続く場合は混合率を段階的に下げますが、平均残差が下がり続ける場合は反復延長も検討します。Niの検証記録では最終無磁場段を混合率0.15、観測間の変化1e-5 Ha・最大成分差1e-4 μBで判定しました。これは物質・入力に依存する記録で、他の物質の目安値でも、物理的な格子・k点・時間刻みの精度保証でもありません。対象物質では残差・エネルギー・磁気モーメントの推移を示し、判断基準を利用者と決めます。

## 単位・状態・通信の約束

境界の数値は原子単位です。結晶はA/c駆動、分子の長さゲージはE駆動です。
返す電流は電荷電流密度jで、SALMON内部の物質電流Jとは `J = -j` の関係です。
二重に符号反転しません。結晶の通常の出発点は横波（transverse）です。
A/E/Hを取り違えず、接続ガイドの時間ステップ番号と更新順に従います。

各計算の状態を独立に所有します。保存・復元の可否、MPI分割との互換性、復元失敗時の状態保持はCHECKPOINTING.mdに従います。
checkpointの保存可否・時間指定・ジョブ上限の照合はSkillの「Checkpoint choices」を参照します。解析用NPZを再開データと見なしません。性能モードは明示的に選び、検査・自動復元の省略範囲を説明します。
通常／性能モードで物理モデルを変えません。通信は所有するMPI群と必要な点に限定し、更新ごとの全体診断通信を追加しません。

## 実装・配布を変更する場合だけ読む

公開APIはAPI.mdと `salmonpy.api.PUBLIC_API` が基準です。数値計算はFortran/C、Pythonは入力・起動・記録を担当します。
「native」等の内部名で説明せず、実行ファイルを別プロセスで呼ぶのか、共有ライブラリを同じプロセスで呼ぶのかを明記します。API識別子・ファイル名はそのまま使います。

後方互換の分岐や暗黙の旧形式変換は追加しません。入力・保存形式・操作契約は該当ガイドの現行版を使います。
ハイブリッド汎関数の共通条件はSHARED_HSE.md、HSE06の対称性縮約はFAST_HSE_SYMMETRY.mdで確認します。共有設定・作業ディレクトリを状態間で混ぜず、所有者を明示します。
NLCC付きの力やGPU等の対応範囲は使用する配布物の検証記録で確認し、未検証の機能を使えると説明しません。

新しい計算プログラムの構築前に、対象ソースを `tools/check_forbidden_eigensolvers.py` で検査し、リンクする全アプリケーションオブジェクトも検査します。
PZHEEVは照会も含め禁止、PZHEEVDは別の許可された手法です。構成・増分ビルドの監査を無効化しません。
変更していない検証済みプログラムの再利用時は、記録されたSHA256だけを照合し、実行開始時にソース・オブジェクト全体を再監査しません。
IEEEの有限性判定は要素ごとのスカラー呼出しを使います。計算記録の保存先は利用者・作業環境の指示を優先します。

CIはソース整合性、配布、短いAPI・合成模型の検査を自動実行します。全OS・Python版でwheelを構築し、全テストはOSごとの代表版へ集約します。
実材料の物理量再現・収束確認は自動必須CIへ追加しません。詳細はPACKAGING.mdを参照してください。

## 利用者への説明に含める情報

利用者には目的、必要な入力、得られる物理量、実行手順、対応条件を説明します。
実装の派生元、開発ブランチ名、過去の修正経緯、内部資源の管理方式は、通常の使い方案内には含めません。
HSEは「HSE」と呼び、開発ブランチ名・派生元・交換コアなどの内部区分を選ばせません。
API名・入力変数・ファイル名は実際の識別子をそのまま示します。
汎関数、スピン、ゲージ、MPI分割、外場と対称性の適合、保存／再開の条件は省略しません。
内部実装を変更する依頼では、docs/development/の資料を必要な範囲で参照します。


## 数値実験の物理的な成否は利用者が判断する

最終的な物理判断は利用者に委ねます。報告の区別、目的に関係する実データの図、図やデータが不足する場合の扱いは、Skillの「Validate and interpret」と「Figures for physical assessment」（references/validation.md）に従います。

## セッションノート

セッション開始時に `python -m salmonpy.session_notes start --title 題名 --purpose 目的` で
ノートを作り、次回は `show ノートのパス` で読み直します。既定の保存先は
`~/.salmonpy/session-notes/` です。
別の保存先は `start --directory` で指定できます。

`add ノートのパス discussion --title 題名` の標準入力から議論の要点と判断理由を記録します。
検討中の案は `idea` として、狙い・確認方法とともに残します。表示された案のIDを
`--idea-id` に、採用・保留・見送りなどを `--state` に指定して経緯を追記できます。
結果には `--basis` で実計算・模擬試験・合成評価など根拠の種別を記録します。
研究ハーネスの `report --session-note ノートのパス` は既存の証拠から作った報告を同じノートに追記します。
出力済みの報告JSONは `import-report ノートのパス 報告JSON` で取り込めます。
会話の要約とアイデアは作業を担当するAIが節目で追記します。

`attach ノートのパス ファイル --title 題名` は元ファイルのパス、サイズ、SHA256を記録します。
`--figure` を付けるとPNG・JPEG・GIF・WebPを隣接する `.assets` ディレクトリに保存し、ノートに埋め込みます。
研究報告の対応図もSHA256とサイズを照合して保存します。ノートを移動する際は `.assets` も一緒に移動します。
図以外の添付は参照情報を記録するため、元ファイルは保存先で保持してください。

別セッションで再開する際は `python -m salmonpy.session_notes resume 前回のノート.md` を
実行します。本文は標準出力、追記先の絶対パスと添付の照合結果は標準エラーに表示します。
図は保存したコピーを照合し、一般の参照は元ファイルを照合します。
欠損や不一致がある場合も本文を表示し、終了コード1で知らせます。
確認後は表示された同じパスを `add` に渡して追記します。

保存済み研究報告2件を比較するには
`python -m salmonpy.session_notes compare-reports NOTE BEFORE.json AFTER.json` を使います。
条件差分と未確認項目が同じノートに追記され、同じ内容が標準出力に表示されます。
AIの返答では、差分を述べるたびに該当する報告A・BへのリンクとJSON Pointerを添えます。
未記載の条件はJSONのnullと区別します。軸・単位・収束などの比較可能性は元の報告で確認します。

保存された電流波形とスペクトルを比較する際は
`python -m salmonpy.session_notes compare-series NOTE BEFORE.json AFTER.json` を使います。
研究報告の `recorded_conditions.session_series` に `current` と `spectrum` の
配列指定がある報告が対象です。次は電流波形の宣言例です。

```json
{
  "axis": "time",
  "value": "current_x",
  "axis_quantity": "time",
  "axis_reference": "pulse onset",
  "quantity": "charge current",
  "component": "x",
  "analysis_window": {"start": 0, "end": 20, "unit": "fs", "reference": "pulse onset"}
}
```

`axis` と `value` は `results.arrays` のキーで、各項目は `array`、`unit`、`artifact` で
研究記録のNPZ内の一次元配列を指定します。スペクトルでは `processing` に
`transform`、`window_function`、`normalization` も明記します。比較に必要な宣言は
元の研究記録にも存在する必要があります。単位の換算や軸の補間は行わず、同じ標本点で
`B − A` をプロットします。比較不可の理由も同じノートに残り、どちらか一方でも図を
作成できなければ終了コード1を返します。作図にはオプション依存のMatplotlibを使います。
返答で図や差分に言及する際は、ノートの元データ参照と配列名を添えます。

失敗試行の引き継ぎには
`python -m salmonpy.session_notes record-failure NOTE --title TITLE --job-id 42 --accounting SAVED.txt --log RUN.log --checkpoint CKPT_DIR`
を使います。保存済みSlurm会計出力は `JobIDRaw|State|ExitCode` の列順を想定し、
該当する失敗ジョブ本体の行から終了コードとシグナルを転記します。
ログは `--log`、checkpointは `--checkpoint` を繰り返して指定できます。
同じ試行の資料を選び、異常の候補行は全ログのSHA256と行番号で参照します。
受理stepは、全体で受理済みと明示した独立行 `last_accepted_step=N` を使います。
通常の進捗行やcheckpointのstepから最終受理stepを推定しません。
平坦なファイル一覧を持つ `salmonpy.native-direct/4` は読み取り専用で検証し、
分散索引形式では完了記録の参照とSHA256を残し、保存状態を未確認とします。
候補の帰属と実際の復元可否は別途確認してください。
