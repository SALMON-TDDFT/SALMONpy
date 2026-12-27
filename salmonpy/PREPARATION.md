# オフライン計算ノード向け入力の準備

[English](PREPARATION.en.md)

施設が許可する管理・ログインノード、または手元PCで準備します。
`prepare_inputs` は明示した**ローカルファイル**を集め、登録済み検証関数で
物質設定を確認し、照合用manifestを作ります。取得・導入・ビルド・ジョブ投入は行いません。

## Pythonからの利用

```python
from salmonpy.preparation import prepare_inputs, verify_inputs

# recipeとregistryはCONFIG.mdに従って用意する。
# 検証関数は元のcwdでなく、渡された作業用base_directoryを基準に参照を検証する。
bundle = prepare_inputs(
    recipe, "new-job-inputs", registry=registry, base_directory="downloaded",
    files={"structures/cell.cif": "my-supercell.cif"},
    provenance={"structures/cell.cif": {
        "source": "user-provided supercell", "license": "user-managed"}}
)
verify_inputs(bundle)
```

`files` は「転送先の相対パス→手元のファイルパス」です。手元の相対パスは
`base_directory`が基準で、絶対パスも指定できますが自動記録はしません。
物質パラメータには転送先の相対パスを指定します。構造・擬ポテンシャル・初期状態と
その参照先を含め、必要なファイルをすべて列挙してください。ディレクトリ、symlink、
上位パスへの脱出、予約メタデータ名、大文字小文字の衝突、既存保存先は拒否します。
欠損・非通常ファイルは検証関数や出力作成に入る前にまとめて報告します。依存の再帰探索は行いません。

`provenance`はファイルごとの任意JSONメタデータで、省略時は出典不明と記録します。
分かる範囲で提供元ID・版・ライセンスを記録します。記載内容の真偽を認証する機能ではありません。
認証情報を入れないでください。今回のヘルパー自身はCIF/ASE構造の読込や格子幅の解決を行わず、
専用アダプターは末尾のリンクを参照してください。自作検証関数で明示的に行うことはできますが、その仕様の検証が必要です。
任意パラメータに隠れたファイル依存を収集側が判定することはできません。

出力は`materials.json`（元レシピ）、`resolved.json`（採用設定カタログ）、指定位置のコピー、
および他の全ファイルのSHA256・バイト数・出典を記録した`manifest.json`です。
収集側がsymlinkや元機種のパスを挿入することはありません。コピー対象は内容で、実行権限や
仮想環境の保存ではありません。wheelや計算プログラムZIPも明示的に同梱できますが、依存解決や
OS/Python/MPIの適合確認は別です。[RUNTIME.md](RUNTIME.md)に従ってください。

信頼する検証関数は一時作業ディレクトリで動きます。一時的な絶対パスを戻り値に保持せず、
元ファイルのパスに依存せず、コピーを書き換えず、計算起動・データ取得をしないでください。
戻り値は移設可能な相対参照と採用値にします。関数の副作用の隔離・巻き戻しは行いません。
検証後にだけ保存先を作り、失敗時は一時領域を除去し、既存出力を上書きしません。

## 転送後の確認

名前を保ってディレクトリ全体を転送します。準備時に`manifest.json`のSHA256も別途記録してください。
計算ノードでは次を実行します。

```sh
python -m salmonpy.preparation transferred-inputs --manifest-sha256 RECORDED_SHA256
```

Pythonでは`verify_inputs(directory, manifest_sha256=...)`です。検証はローカルファイルだけを読み、
登録計算処理をimport・呼出ししません。ファイル・ディレクトリの欠損/余剰、symlink、
不正manifest、ハッシュ・サイズ不一致を拒否します。戻り値は独立したmanifest辞書で、
CLIは整合性確認だけの短い結果を表示します。内部整合性だけを調べる場合はhash指定を省略できます。
manifest自体も改変された場合、その内部hashだけでは認証できません。別途記録したhashは信頼する経路で保持します。
OSエラーはそのまま、不正な内容は`InputError`として報告します。

成功は科学入力・依存の完全性、物理的妥当性、ソルバー実行成功を保証しません。
選択計算処理で読み込み・検証し、計算先で小規模確認してください。
出力先は入力一式とは別の新規ディレクトリにします。入力内へ結果を追加すると全件照合で拒否します。
任意のユーザーコードの通信を遮断する機能ではありませんが、検証器自身は通信しません。

## 実行可能なサンプル

ローカルの`coefficient.json`へ`{"coefficient": 2.0}`を書いて実行します。

```sh
python -m salmonpy.examples.prepare_inputs coefficient.json new-inputs
python -m salmonpy.preparation new-inputs
```

自作検証関数を明示登録して、合成のスカラー応答ファイルをまとめる例です。
入力準備と整合性の例であり、Si/DFT計算ではありません。

構造・格子を事前検証する明示登録例は[STRUCTURE.md](STRUCTURE.md)と`examples.prepare_structure`です。汎用収集器が構造を自動解釈するわけではありません。

## 計算と分離したコード・入力検査（任意）

ユーザーが施設の規則に従い、管理・ログインノードなどで独自に実行します。

```sh
python -m salmonpy.preparation input.json --code calculation.py --report check.json
```

準備済み入力ディレクトリなら`input.json`の代わりにそのパスを渡し、必要に応じて
`--manifest-sha256 RECORDED_SHA256`を指定します。Pythonでは`check_job(code, inputs, manifest_sha256=None)`です。

このコマンドは**成功しても検査して終了するだけ**です。渡した計算コードのimport・実行、import先の追跡、
材料プラグインの呼び出し、MPI起動、ビルド、ソルバー実行、ジョブ投入は行いません。
レポートは新規ファイルに保存し、既存のものを上書きしません。計算は別途、スケジューラを通じて割り当てられた計算ノードで実行します。
検査済みレポートは計算の必須条件ではありません。各計算処理の通常の入力検証と異常処理は維持します。

### 対象を限定する

- Pythonコード：構文・コンパイル可否とファイルhashだけ。コンパイルしたコードを実行したり、import先を確認したりしません。
- JSONファイル：構文・重複キー・有限値だけ。科学パラメータのスキーマを推測しません。
- 準備済み入力一式：`verify_inputs`によるファイル一覧・サイズ・hashの照合。

レポートは`checks`、`errors`、`not_checked`を分けます。終了コード0／passedはこれらの検査だけが通った意味で、
管理ノードでの計算許可、実行成功、物理的妥当性を保証しません。コードがその入力を使うか、動的なパス、
任意の自作モデルの組合せ、計算処理 namelistの意味、計算プログラム・MPI・GSの互換性、収束・メモリ容量は保証しません。
成功後の自動修正・計算実行はありません。コードと入力の問題は独立に記録し、検出した問題があれば終了コード2を返します。

あらゆる組合せをこの検査器で覆うことは目指しません。今後の科学的検査は対応するスキーマ・計算処理と範囲を明示し、
未知の組合せは「禁止」ではなく「未確認」とします。既存の`preflight_inputs(..., registry=...)`は信頼する検証関数を明示実行する別の入口です。
`--code`と`--resolve-builtins`は併用せず、この検査経路から任意の検証コードが動くことを避けます。


## FDTDを準備だけで終了する（管理ノード向け）

`prepare_fdtd(calculation, new_directory, mpi=None)`は計算処理形式のinputfileと
材料ファイルを新しいディレクトリへ保存するだけです。実行ファイルは不要です。
サブプロセス、MPI初期化、ビルド、計算、ジョブ投入は行いません。戻り値はPathで、
実行メソッドはありません。検査に通った後も自動で計算へ進みません。

```python
from salmonpy.preparation import prepare_fdtd
from salmonpy.fdtd import FDTDMPI
from salmonpy.examples.prepare_fdtd import calculation  # 小さな接続確認用LD例

folder = prepare_fdtd(calculation(), "fdtd-input", mpi=FDTDMPI((2, 1, 1)))
# ここで終了。転送・投入・実行は別操作です。
```

```sh
python -m salmonpy.examples.prepare_fdtd NEW_DIRECTORY --mpi-grid 2 1 1
```

`salmonpy-prepared-fdtd.json`はstatus=prepared-not-run、MPI分割、ランク数、各入力の
SHA256とサイズを記録します。ランチャーや実行ファイルの環境依存パスは保存しません。
既存ディレクトリを上書きしません。これはSALMON用の入力ファイル群で、
prepare_inputsの物質アーカイブとは別形式です。verify_inputsをこの形式へ適用する
ものではありません。全入力の物理収束や、選んだ計算プログラムとの互換性の保証でもありません。

準備先を必要に応じて計算ノードへ転送し、施設のジョブスクリプトで、同じ機能を
持つ監査済みSALMONを明示的に起動してください。実行時は記録済みの実行ファイル
SHA256を照合し、ソース／オブジェクト監査を繰り返しません。計算先のディレクトリを
作業場所にし、stdinへinputfileを渡します。例えばSlurmの割当内での起動部分は
` srun --ntasks=2 "$SALMON_EXECUTABLE" < inputfile > stdout.log 2>&1 `です。
これはサイト依存の例で、管理ノードで直接実行する指示や自動投入ではありません。
キュー・課金先・時間・スレッド数などは施設の規則に従ってジョブスクリプトへ指定します。

## サイト固有のランチャー引数

FDTDMPIの既定rank_argumentsは('-n','{ranks}')で、従来の起動を維持します。
command(executable)は引数タプルを返すだけで、実行・ファイル確認をしません。

```python
from salmonpy.fdtd import FDTDMPI
mpi = FDTDMPI((2, 1, 1), launcher=("site-launch",),
              rank_arguments=("--tasks={ranks}",))
argv = mpi.command("/site/salmon")  # プレビューだけ
# ('site-launch', '--tasks=2', '/site/salmon')
```

rank_arguments=()ならランク数の引数を追加しません。割当から数を決めるサイト向けで、
実際の割当数は入力のMPI分割と一致させる必要があります。任意の引数を自動的に
推測・検査する機能ではありません。{ranks}以外は文字列のままで、シェル解釈や
環境変数展開を行いません。jsrunなどは、資源集合数・集合内タスク数とMPIランク数の
対応をサイトに合わせて指定してください。単にsrunへ名前を変えれば済むとは限りません。

SalmonExecutable.runは、直列Pythonが明示的に子プロセスを起動する従来入口です。
MPIランク内の二重起動拒否は残しています。Python自体をMPIアプリにする場合は、
COUPLED.mdのParallelContextと計算処理同じプロセス内での計算部品を集合的に使ってください。
DFT／TDDFTのバッチ投入経路をこの追加だけで共通化したとは扱わないでください。


## DFT／TDDFTも準備だけで終了する

`prepare_dft(model, new_directory, scf=None, save_restart=True, initial_guess=None)`は、DFT.input_textと
同じ入力・擬ポテンシャル・対称性ファイルを保存し、Pathを返します。SCFもプロセスも
起動しません。既定のsave_restart=Trueは将来実行するDFTでGSを保存・再利用する設定で、
準備時にGSを作る意味ではありません。Falseなら将来の再開データ出力を無効にします。
既存DFT.runとwarm startの数値処理は変えません。未収束時は結果を残し、残差確認のため
後続処理を一旦止めます。既定は新規入力で、initial_guessを明示した場合だけ初期推定を準備します。

```python
from salmonpy.preparation import prepare_dft
from salmonpy.dft import SCFSettings

folder = prepare_dft(model, "dft-input", scf=SCFSettings(max_iterations=300))
# modelはDFTまたはASE連携で作成済みのモデル。ここで終了します。
```

`prepare_tddft(rt_input_file, new_directory, files=None)`は、指定した計算処理 RT入力を
バイト単位で保持し、filesで明示したローカルファイルだけをコピーします。dt、波形、
ゲージ、並列分割、directory_read_dataなどを自動変更しません。GSや実行ファイルの
存在を管理ノードへ要求せず、GSを自動探索・読込・複製しません。

```python
from salmonpy.preparation import prepare_tddft

folder = prepare_tddft("rt.inp", "tddft-input",
                       files={"pseudo1_rps.dat": "Si_rps.dat"})
# GS参照はrt.inpに記述したまま。投入・計算は別操作です。
```

filesの名前は入力内の参照と合わせてください。依存ファイルを自動推定しません。
明示した大きなファイルもストリームコピー・ハッシュ計算し、GSを転送する場合は
利用者が対象ファイルを明示して管理します。入力内の既存GS参照は計算ノード側で
解決してください。設定、GS形式／XC／格子・擬ポテンシャルの整合性、実行計算プログラム、
サイトの並列条件や収束を認証する入口ではありません。

各ディレクトリにはsalmonpy-prepared-dft.json／salmonpy-prepared-tddft.jsonを保存し、
status=prepared-not-runとファイルのSHA256・サイズを記録します。これは
prepare_inputsの物質アーカイブとは別形式です。既存ディレクトリは上書きしません。

```sh
python -m salmonpy.examples.prepare_electrons dft Si_rps.dat NEW_DIRECTORY
python -m salmonpy.examples.prepare_electrons tddft rt.inp NEW_DIRECTORY --asset pseudo1_rps.dat Si_rps.dat
```

このサンプルも準備で終了します。runやsubmitの自動継続はありません。DFTの例は
小さなSi入力の作り方で、物理収束を保証しません。計算は割当済みジョブ内で、
同じ機能を持つ監査済みSALMONへgs.inpまたはrt.inpをstdinから渡して明示的に起動します。
実行ファイルの記録済みSHA256を照合し、ソース／オブジェクト監査を毎回繰り返しません。
HSEを使う場合はHSEのみで、prepare_dftはそのprovenance／capability検査を
置き換えません。従来のDFT.runからHSE batch実行を解禁する変更ではありません。

PythonのA→Jワーカーを使う場合も、準備とは別です。TDDFTInitialState.from_salmonは
既存GS束のsnapshot loaderで、new_stateはワーカーを起動します。管理ノードの
入力準備だけを意図した時に、これらを自動で続けて呼ばないでください。
caller-owned MPI内では既存の計算処理同じプロセス内での計算経路を使います。

### 初期推定を明示して準備だけ行う

`prepare_dft(model, "new-prepared", initial_guess=previous_result)` は、
DFT.runと同じ整合性検査と入力生成を使います。info.bin・occupation.bin・wfn.bin
の3ファイルだけをinitial_guess/へ複製し、公開前にコピーのハッシュを照合します。
元GSの記録とrequired_executable_sha256も残します。元GSは変更せず、実行ファイルを
読み込まず、SCFやジョブ投入にも進みません。計算ノードで記録された実行ファイルの
SHA256を選択・確認してから、別のジョブとして起動してください。

セル・格子・k点・元素・擬ポテンシャル・電子数・状態数・XCは一致が必要です。
原子位置は既存warm start同様に変更可能です。波動関数の初期推定であり、混合履歴を
含む厳密なSCF再開ではありません。他形式や自作バックエンド、HSEの生存状態間の
初期推定移行は別作業です。prepare_electronsの例には明示的な
`--initial-guess GS_DIRECTORY`を追加しました。例と同じ物質モデルのGSを指定します。

## 構造と擬ポテンシャルの取得準備

取得は、インターネットに接続できる手元PCや施設が許可する準備用ノードで行います。計算ノードで自動取得しません。まずSALMON-inputsとSALMON-KNOWLEDGEの同物質／類似物質の条件を確認し、構造の相・セル・磁性とPPのXC・相対論・セミコアを利用者が選びます。

Materials Projectは、採用する材料IDを明示して取得します。現在の公式クライアント用にはPython 3.12以上の準備環境で `python -m pip install "salmonpy[materials-project]"` を使います。Python3.10の計算環境は、保存した構造ファイルとPPを使え、MPクライアントを必要としません。APIキーは準備環境の `MP_API_KEY` に設定し、チャット・JSON・ジョブスクリプト・共有記録へ書きません。import時に取得や依存導入はしません。

```python
from salmonpy.structure import StructureInput
from salmonpy.pseudopotentials import candidates_for_elements
from salmonpy.preparation import prepare_material_sources, verify_material_sources

# 取得が許可され、材料IDとセル表現を確認した場合のみ実行します。
structure = StructureInput.from_materials_project(
    "mp-149", allow_download=True, conventional_cell=False,
)
# ローカルCIFなら上の代わりに次を使えます（APIキー不要）。
# structure = StructureInput.from_file("reviewed.cif", format="cif")
choices = candidates_for_elements(
    structure.atoms.get_chemical_symbols(), xc="PBE",
    relativity="scalar-relativistic",
)
print(choices)  # missingに候補のない元素が残ります。自動選択しません。
bundle = prepare_material_sources(
    structure, "NEW_SOURCE_DIRECTORY", material_id="sample",
    xc="PBE", relativity="scalar-relativistic",
)
checked = verify_material_sources(bundle)
print(checked["manifest_sha256"])
```

`conventional_cell=False` は取得した最終構造をそのまま扱う指定です。Trueは公式クライアントによる慣用セル化を明示的に選ぶ操作で、構造を黙って直交化するものではありません。セル表現によってk点の対称性や格子の指定方法が変わる点も確認します。部分占有・混合占有を代表元素へ置き換えません。

PPを選んだ後は、**別の新しい保存先**へ `selections={"Si": "pseudodojo-pbe-0.4-sr-standard-si"}, allow_download=True` を加えて `prepare_material_sources` を呼びます。選択済みでもallow_download=Falseならダウンロード予定だけを記録します。候補がない元素、未選択、取得待ちは分けて残し、別のXCやSOC条件のPPへ代替しません。候補検索は同梱した参照一覧に対するもので、提供サイト全体の検索ではありません。候補なしは提供元にPPが存在しないという意味ではありません。カタログ外は明示した出典・SHAで既存の取得／ローカル準備APIを利用します。

保存内容は、ASEで読める `structure.extxyz`、出典の `structure-source.json`、候補の `candidates.json`、選択したPPと取得記録、全参照ファイルを列挙した `material-sources.json` です。MP由来なら元のpymatgen構造表現も `source-structure.json` として保持し、材料ID・DB版（取得できた場合）・クライアント版・構造SHA・参照文献を記録します。APIキーは記録しません。権利情報が不明ならnullのまま残し、出典と利用条件を確認します。

転送後は `verify_material_sources(TRANSFERRED_DIRECTORY, manifest_sha256=記録した値)` で宣言ファイルを照合します。照合は取得・計算を開始しません。既存フォルダは上書きせず、取得失敗時に不完全な出力を公開しません。ここでのpreparedは**取得資料の準備**であり、DFT入力の完成ではありません。`DFT_input_ready` はfalseです。電子数・状態数・磁性・格子・Nk・dt・SCF条件を自動採用しません。

公式手順：[MP APIの導入](https://docs.materialsproject.org/downloading-data/using-the-api/getting-started)、[材料IDによる構造取得](https://docs.materialsproject.org/downloading-data/using-the-api/examples)、[PPの選択・取得](PSEUDOPOTENTIALS.md)。

## 多数構造の準備と実行

研究で新しいGSごとに確認を挟む場合は、`run_structure_batch(..., item_ids=[確認対象ID])` のように一項目だけ選んで実行します。GS・残差データと図を保存して停止し、人間の確認後に次の呼び出しへ進みます。汎用バッチは項目の失敗や `review-required` を記録した後でも残りのキューを続けるため、要確認表示だけで全体が待機するとは考えないでください。すでに動いている独立計算は自動で中止しません。


`prepare_structure_batch`で入力一式を作り、計算ノードへ移してから
`run_structure_batch`を明示的に呼びます。準備・照合だけでは計算しません。
項目IDは構造を区別し、物質IDは同じ物質の複数項目で共通にできます。

```python
from salmonpy.preparation import prepare_structure_batch, verify_structure_batch

items = {
    "original": {"material_id": "my-material", "structure": structure_a,
                 "conditions": conditions_a, "files": {"pseudo.upf": local_upf}},
    "displaced": {"material_id": "my-material", "structure": structure_b,
                  "conditions": conditions_b, "files": {"pseudo.upf": local_upf}},
}
bundle = prepare_structure_batch(items, "new-batch-inputs", structure_format="extxyz")
verified = verify_structure_batch(bundle)
```

`structure_a`等は`StructureInput`です。`conditions`には項目ごとのXC・格子・Nk・dt・
並列条件等をJSONで渡します。独自バックエンドの設定も保持し、この入口では解釈しません。
`files`は項目内の相対配置先から既存ローカルファイルへの対応です。相対の取得元は
`base_directory`を基準とします（既定は現在のディレクトリ）。依存ファイルは明示して
ください。設定内のパスを自動で検索・書換えせず、ダウンロードもしません。

`structure_format="extxyz"`はASEが表現できる情報を保存します。
pymatgen固有の属性を残す場合は`"pymatgen-json"`を選び、準備・実行の両環境に
pymatgenを用意してください。転送後は`verify_structure_batch`でSHA256とサイズを
照合できます。取得時に別途保存した値を`manifest_sha256`へ渡すと目録自体も照合します。
検査は物理的な入力の正しさや収束を保証しません。

外部JSONからの準備例：

```sh
python -m salmonpy.examples.structure_batch --write-input my-batch.json
# Edit my-batch.json and provide its local structure files first.
python -m salmonpy.examples.structure_batch my-batch.json new-batch-inputs
```

`examples/inputs/structure_batch.json`は書式のひな形です。構造ファイルと計算条件は
利用者が用意します。設定・構造・追加ファイルの相対パスはJSONのある場所を基準とします。
このコマンドは準備だけで終了し、計算開始のオプションは持ちません。

### 計算用コードを接続する

```python
from salmonpy.preparation import run_structure_batch

# run_oneは利用者が用意する関数。以下の呼出しが計算開始を意味します。
report = run_structure_batch("new-batch-inputs", "new-batch-results", runner=run_one)
# 失敗した項目だけを、新しい出力先で実行します。
retry_ids = [item["id"] for item in report["items"] if item["outcome"] == "failed"]
if retry_ids:
    retry = run_structure_batch("new-batch-inputs", "new-retry-results",
                                runner=run_one, item_ids=retry_ids)
```

`run_one(structure, conditions, *, item_id, material_id, input_directory,
output_directory)`という関数を用意してください。構造と条件は独立コピー、
`input_directory`はその項目の追加ファイルを置いた入力フォルダ、`output_directory`は
作成済みの専用出力フォルダです。DFT等を使う場合は、この関数内で対応する
計算APIを呼びます。入力は変更せず、計算状態と子プロセスは関数側で確実に解放します。

戻り値は`results`と、必要に応じて`convergence`・`cost`・`artifacts`・
`scientific_assessment`・`outcome`を持つ辞書です。[研究結果の記録](OUTPUTS.md#物質条件収束費用の記録)
と同じ内容を渡せます。`artifacts`の相対パスは専用出力フォルダが基準です。
数値配列や図は各計算の出力機能で保存し、この辞書から参照してください。
既存のGSや収束レポートを返す例：

```python
# run_oneの中で得た値と、実際に存在するファイルを指定します。
return {
    "results": {"energy": {"value": gs.energy_hartree, "unit": "hartree"}},
    "convergence": {"status": "SCF-converged", "grid_and_kmesh": "not-assessed"},
    "artifacts": {"gs_manifest": gs.directory / "ground-state.json",
                  "residual_report": scf_report / "report.json"},
}
```

上の例のように`comm`を渡さない場合は一つの制御プロセスで順番に実行します。
複数条件を同時に実行する場合は下のMPIグループ方式を明示指定します。
MPIランチャー・キュー投入は自動設定しません。各計算の並列設定とサイトの投入規則を守ってください。
既存結果の再利用は`run_one`で明示的に行います。返り値の既定は`completed`ですが、
外部ジョブの入力を作っただけなら`outcome="prepared"`を返し、完了したことにしません。
メモリは推定せず未測定とし、実行時間を渡さない場合だけ項目準備と関数呼出しの
ホスト側経過時間を記録します。費用の制約や予算警告は計算側の既存機能を使ってください。

`batch-results.json`は入力目録のSHA256、項目ごとの状態、研究結果記録のパスとSHA256を
保持します。入力・既存出力は上書きしません。一件の例外はその項目の`failed`として記録し、
後続を続けます。SCF未収束は`interrupted`／`review-required`と残差レポートを保存し、
その項目の自動継続は行いません。利用者の割込みは記録後に再送出します。
`finished`は一覧の処理が終了した意味で、全項目の成功や物理的妥当性を意味しません。
エラー本文も記録されるため、接続する独自コードは秘密情報を例外へ含めないでください。

### 保存GSの自動集約と自作コード

`runner`は辞書の代わりに`GroundStateResult`を返せます。例えば、利用者が用意した
`executable`と、項目ごとの明示的なDFT・SCF条件を使う場合：

```python
from salmonpy.ase import dft_from_atoms
from salmonpy.dft import Pseudopotential, SCFSettings

def run_one(structure, conditions, *, item_id, material_id, input_directory, output_directory):
    pseudos = tuple(
        Pseudopotential.from_file(input_directory / pp["file"],
                                 atomic_number=pp["atomic_number"], local_channel=pp["local_channel"])
        for pp in conditions["pseudopotentials"]
    )
    calculation = dft_from_atoms(structure.atoms, pseudopotentials=pseudos, **conditions["dft"])
    return calculation.run(executable, output_directory / "gs",
                           scf=SCFSettings(**conditions["scf"]),
                           threads=conditions["threads"], timeout=conditions["timeout"])
```

擬ポテンシャルは入力準備時に`files`で配置してください。この例の並列範囲やXC対応は
DFT入口の条件に従い、未対応の計算をこのラッパーで可能にするものではありません。
バッチは保存結果から条件・エネルギー・SCF残差・図を集約します。未収束で確認待ちになった
場合も、保存済みの結果と残差の根拠を残し、TDDFT等へ自動継続しません。

自作バックエンドは、同じ`research_record_data(*, report_directory=None)`を持つ結果
オブジェクトを返せます。戻り値は研究結果記録用の辞書で、`conditions`を含めれば実際の
計算条件として要求条件と併記します。フォルダを指定された場合は新規の診断出力先として
使い、`None`では既存情報のみを返してください。辞書を直接返す使い方も同じです。
結果集約に不備があればその情報を残します。物理的な合否は自動認定しません。

バッチの`runner`は、TDDFTの`finish()`や`save_arrays()`が返す`OutputArchive`も直接返せます。保存配列の索引と単位を取り出しますが、新しい解析や収束判定は行いません。詳細は[出力記録](OUTPUTS.md)を参照してください。

### 保存したバッチ結果を確認する

```python
from salmonpy.preparation import read_structure_batch_results

summary = read_structure_batch_results("saved-batch-results", verify=False)
print(summary["counts"])
for item in summary["report"]["items"]:
    print(item["id"], item["material_id"], item["outcome"])
# 参照ファイルまで確認するときだけ、verify=Trueで読み直します。
checked = read_structure_batch_results("saved-batch-results", verify=True)
```

読込だけならASE・計算プログラム・元の準備入力は不要です。計算・再試行・MPI・ジョブ照会は開始しません。`records`は項目IDから研究結果記録への対応で、未実行・選択外は`None`です。`counts`の完了数は保存された実行状態の集計で、物理的な合格数ではありません。確認待ちの理由は各記録の`convergence`を読んで判断します。

`verify=False`は一覧向けで、参照先の大きな配列や図を読みません。項目記録そのもののSHA256と、項目ID・物質ID・状態の対応は常に照合します。`verify=True`はさらに記録された証拠ファイルの存在・サイズ・SHA256を確認します。外部で保存した集約目録のSHA256があれば`manifest_sha256`へ渡せます。元の入力一式の照合は別の`verify_structure_batch`で行い、この読込の成功と混同しません。

失敗した項目のIDを一覧から選び、新しい出力先を指定して`run_structure_batch`を明示的に呼べます。読込時に自動再試行したり、SCF確認待ちの条件を勝手に変更したりはしません。

## 転送後の検査が示すもの

`verify_inputs()`は、入力一式の版・ファイル一覧・大きさ・SHA256を照合します。
`verify_material_sources()`は、構造・擬ポテンシャルの候補や選択の記録と、
参照ファイルの一覧・大きさ・SHA256を照合します。どちらも読込時に取得や計算を起動しません。
保存しておいた`manifest_sha256`を渡せば、目録自体の取り違えも確認できます。

ファイルの検査が通ることは、その擬ポテンシャルが目的に適すること、
計算条件が収束していること、計算機上ですべての依存関係が揃っていることの認定ではありません。
確認した入力を計算する操作は、管理ノードでの準備・検査と分けて明示的に実行します。

### バッチの照合が確認する範囲

入力の照合では、項目IDの重複、構造形式、目録にあるファイルへの参照とSHA256・サイズを調べます。`conditions`内の独自パラメータの意味や計算上の適性は、利用者が指定する`runner`で扱います。検査の成功から計算へ自動的には進みません。入力目録の固定SHA256を別途保管した場合は、照合時に明示指定できます。

結果の読込では、形式・項目ID・状態と研究記録の対応を確認します。`verify=False`でも研究記録そのもののハッシュと項目の対応は照合しますが、参照先の図や配列は検証しません。成功は物理的な収束や元の入力一式の照合を意味しません。自作コードの副作用や数値の妥当性も、この読込処理で保証するものではありません。


## 参照ファイルと構造の独立監査

```sh
python -m salmonpy.preparation input.json --code calculation.py \
  --file waveform.dat --file-sha256 Si.upf RECORDED_SHA256 \
  --structure extxyz Si.extxyz --report NEW_CHECK.json
```

各参照はJSONの場所（入力ディレクトリを渡した場合はその中）を基準に解決します。
`--file`は所在・サイズだけを確認し、波動関数などの中身を読みません。
`--file-sha256`は指定したファイルだけを読み、記録済みのハッシュと照合します。
構造は`cif`・`extxyz`・`pymatgen-json`を既存の読込機能で検査し、元素・原子数・
有限な座標・周期セルを確認します。CIFの対称操作による展開は読込機能の規約です。
期待する原子数まで照合する場合はPythonから指定します。

```python
from salmonpy.preparation import check_job
report = check_job(
    None, "input.json", files={"Si.upf": "RECORDED_SHA256"},
    structures=[{"path": "Si.extxyz", "format": "extxyz", "expected_atoms": 2}],
)
```

`--code`は省略できます。ユーザーコードはimportも実行もしません。自作の入力項目から
参照先を推測したり、動的に生成される構造を実行して調べたりしません。
未対応の独自構造形式や未導入の任意読込機能は`not-checked`です。
`status=passed`でも未検査の項目があり得るので、`not_checked`と各検査結果を確認します。
構造の長さの単位・物理的妥当性・計算条件との対応は、別に確認してください。

SALMON入力と選択した実行ファイルのLibxc対応は、計算前に次で照合できます。

```sh
python -m salmonpy.runtime check-input --executable SALMON_PATH \
  --sha256 RECORDED_BINARY_SHA256 --input gs.inp
```

このコマンドも検査だけで終了します。任意の自作バックエンドをSALMONとして検査するものではありません。

## 一つの投入ジョブで複数条件を並列実行する

材料・構造・パラメータが異なる条件を`prepare_structure_batch`で用意し、
投入ジョブ全体のMPIランクを条件ごとのグループに分けられます。
例えば16ランクで`group_sizes=[4, 4, 4, 4]`とすると4条件を同時に実行し、
各グループが担当する残りの条件を順に処理します。グループの大きさは異なっても構いません。
割り当ては準備した順の巡回分配です。早く終わった組が他の組の条件を引き取る方式ではありません。

管理ノードでは、利用者が次を別途実行します。計算・MPI初期化・自作コードのimportは行いません。

```sh
python -m salmonpy.examples.structure_batch_mpi run.json --check
```

`run.json`は`--write-input run.json`で作れます。`input_directory`、
`manifest_sha256`、`group_sizes`、`item_ids`、`runner`を外部JSONで指定します。
入力のファイル一覧・ハッシュ・構造形式と、条件の割り当てを検査します。
実行ファイルのLibxc対応などは、選んだ計算機能の監査も併せて行ってください。
独自パラメータや計算資源の十分さはこの検査では判断しません。

計算ノードでは、施設のランチャーから一度だけPythonを起動します。
4ランクの例は次です。`jobs/structure_batch.slurm`も施設向けに編集できます。

```sh
mpiexec -n 4 python -m salmonpy.examples.structure_batch_mpi run.json --run NEW_RESULTS
```

Pythonからの入口は既存バッチAPIです。

```python
from mpi4py import MPI
from salmonpy.preparation import run_structure_batch

report = run_structure_batch(
    "prepared-structures", "new-results",
    runner=my_collective_runner, comm=MPI.COMM_WORLD, group_sizes=[2, 2],
)
# reportは呼び出し元のrank 0だけに返ります。他はNoneです。
```

`my_collective_runner(structure, conditions, *, comm, item_id, material_id,
input_directory, output_directory)`はグループ全ランクから呼ばれます。
受け取った`comm`を内部並列に使い、`MPI.COMM_WORLD`を使いません。
結果はグループのrank 0が返す既存の研究記録形式だけを収集します。
各条件のファイル出力も担当ランクを決め、返す前に条件固有の状態を解放してください。
グループで共有する計算資源の保持・終了には下の`runner_factory`を使います。
`output_directory`は条件ごとに独立していますが、そのグループ内では共通です。

DFT・TDDFTには、コミュニケータを受け取る保持GS／電子状態の入口を使います。
例えば`NativeGSBackend.open(context)`では`context.solver_comm`にこの`comm`を渡します
（`retained_gs.py`に既存の利用例があります）。`DFT.run`などの外部実行ファイルを起動する
入口をグループ内から呼んで、さらに`mpiexec`を起動する使い方はできません。
対応するXC・MPI分割は各計算機能のガイドで確認してください。
このバッチ追加で全XC・全分割の実計算を新たに検証したわけではありません。

同梱の`ld_response`は軽い動作例です。各条件の`conditions`に`ld`（LD係数）、`dt`、
`field_file`（各行が原子単位のEx,Ey,Ez）を置き、波形をその条件の`files`へ収録します。
構造は記録しますが、この一様LD模型の式には使いません。LDはグループのrank 0だけで
計算するので、実用上は1ランクずつのグループを推奨します。自作計算は
`runner="my_package.jobs:run_case"`に差し替えられます。importは`--run`の時だけです。

条件ごとのPython例外は記録して残りを継続します。結果は全体の`batch-results.json`から
`read_structure_batch_results`で読めます。集約のために波動関数や出力配列を転送しません。
内部ソルバーの集団通信に入ったまま一部ランクだけが停止する異常は回復できません。
内部の異常合意・後始末は各runnerの責任です。プロセス消失やハングには施設の時間制限を使います。
計算中の全体通信は条件ごとの更新には追加せず、初期設定と最終結果集約に使います。

初期化時の入力全体のハッシュ照合は、呼び出し元のrank 0で一度だけ行い、その結果を各組へ渡します。各ランクや各条件で入力一式のハッシュを取り直しません。入力は実行中に変更しないでください。

### DFTのセッションをグループごとに保持する

DFTには`runner`の代わりに`runner_factory`を指定できます。同じグループで
計算ライブラリを一度だけ初期化し、各条件のGS状態を独立に作成・終了します。
`run.json`から`runner`を取り除き、次を指定します。

```json
{
  "input_directory": "prepared-structures",
  "manifest_sha256": null,
  "group_sizes": [2, 2],
  "item_ids": null,
  "runner_factory": "salmonpy.examples.structure_batch_mpi:dft_group",
  "runner_options": {
    "build_record": "build.json",
    "decomposition": "orbital"
  }
}
```

`build.json`は対応する計算ライブラリのビルド記録です。パスは実行JSONを基準にします。
`decomposition="orbital"`は各グループのランクを軌道に割り当てます。
明示する場合は`[k点, 軌道, 空間x, 空間y, 空間z]`の5整数を使います。
軌道分割を先に使い、広い空間や追加の並列性が必要なら空間分割を検討してください。
グループのランク数や各計算機能が対応する分割と一致する必要があります。

各構造の`conditions`は次の形です。数値はSi接続試験の例で、物性の収束値ではありません。

```json
{
  "pseudopotentials": [{
    "path": "Si.upf", "atomic_number": 14, "local_channel": 0,
    "sha256": "REPLACE_WITH_ACTUAL_SHA256"
  }],
  "dft_settings": {"states": 40, "grid": [32, 32, 32], "kmesh": [2, 2, 2], "xc": "libxc_pbe"},
  "scf": {"max_iterations": 1000, "mixing_rate": 0.1, "tolerance": 1e-9},
  "save_restart": true
}
```

擬ポテンシャルは構造バッチの`files`で各条件へ収録します。格子幅による指定などは
`dft_from_atoms`が受け付ける`dft_settings`を使えます。この例の構造入口は周期系です。
通常どおり、投入前に`--check`を実行してください。DFTを選んだ場合はPPのハッシュ、
構造からのモデル作成、SCF指定、軌道数と分割、ライブラリの同一性・Libxc対応も
検査します。ライブラリのロードやMPI初期化はせず、全ABI・全XCの動作保証ではありません。

計算ではエネルギー・残差・残差履歴のCSVと図を条件ごとの研究記録から参照できます。
`save_restart=true`なら直接SCFチェックポイントを保存し、対応する計算機能では通常のGS再開ファイルも出力します。
`false`はこの二つの保存を省きます。GSを再利用する通常の研究では`true`を選んでください。
未収束なら`review-required`／`interrupted`と警告を記録し、TDDFTへ自動で進めません。
独立した次の条件の計算は続けられます。残差図を確認してからその結果の利用を判断します。

自作コードには`runner_factory(comm=group, work_directory=...)`を使えます。
これは、グループの全条件を処理するcallableをyieldするコンテキストマネージャーを返します。
初期化・終了もグループ全ランクで呼ばれ、終了してからコミュニケータを解放します。
初期化途中の異常合意・資源解放もfactory側で扱い、他のグループや全体MPIは使いません。

## 保存GSから複数のTDDFT応答を一つのジョブで計算する

同じ結晶の保存GSから、偏光・強度・波形を変えた独立の電子状態を作れます。
GSを計算し直さず、各MPIグループが条件を順に処理します。

```sh
python -m salmonpy.examples.prepare_tddft_batch --write-input prepare.json
# prepare.jsonを編集：保存GS・記録したmanifest SHA256・波形・計算ライブラリを指定
python -m salmonpy.examples.prepare_tddft_batch prepare.json NEW_CAMPAIGN
python -m salmonpy.examples.structure_batch_mpi NEW_CAMPAIGN/run.json --check
# ここまで入力準備と監査のみ。以下は計算ノードで明示的に実行
mpiexec -n 4 python -m salmonpy.examples.structure_batch_mpi NEW_CAMPAIGN/run.json --run NEW_RESULTS
```

テンプレートの`group_sizes: [2, 2]`は、2ランクの電子計算を2組同時に動かします。
`cases`に条件IDと`drive_file`・`dt`を指定します。波形は4列の
「時刻、A/cのx、y、z成分」で、全て原子単位です。初期時刻と初期A/cは0、
サンプル間隔は`dt`に合わせます。向き・円偏光も3成分の波形で指定できます。

`gs.directory`は`GroundStateResult`として保存したGSのディレクトリ、
`manifest_sha256`はその`ground-state.json`の記録したSHA256です。
`runner_options.build_record`には使用するMPI対応の計算ライブラリのビルド記録を指定します。
`decomposition: "orbital"`は各組の軌道並列です。
明示する場合は`[nproc_k, nproc_ob, nproc_rgrid_x, nproc_rgrid_y, nproc_rgrid_z]`を使います。
全組から同じGSパスを読み出せる必要があります。準備では波形と構造だけを収集し、
波動関数や密度を複製しません。実行時もGSは変更しません。

この例は周期系・固定イオンのA/c駆動です。分子のE駆動は別のrunnerを使います。
標準では収束済みGSを使い、未収束GSは残差を確認して明示的に
`allow_unconverged_gs: true`とした場合だけ利用します。
グループは同時に一つのTDDFTモデルだけを保持し、条件ごとに独立の状態を作ります。
前の条件の励起や履歴は次の条件へ継承しません。

結果には時刻、入力A/c、電荷電流密度、`measure_electron_number: true`なら実測電子数を保存します。
背景電流は差し引きません。条件ID・物質ID・GSの識別値・実行条件・配列の索引は
各研究記録と`batch-results.json`からたどれます。
`read_structure_batch_results`で一覧を読み、配列は`OutputArchive`から取得します。
`--check`はファイル・構造・波形とコンパイル済みXCを検査しますが、
全ABI・MPI構成の動作や物理的収束を保証しません。短い動作確認の後、
必要な格子・k点・dt・計算時間の比較と図を用意してください。

### 保存したバッチ結果を図で確認する

```sh
python -m salmonpy.examples.plot_tddft_batch --write-input plot.json
# batch_directoryを結果フォルダへ変更。item_idsで条件を選び、title・dpiも指定可能
python -m salmonpy.examples.plot_tddft_batch plot.json NEW_FIGURES
```

Matplotlibが必要です。保存した電流のx/y/z成分と、記録があれば電子数を表示します。
元のGS・入力バンドル・計算ライブラリ・MPIは不要で、再計算しません。
背景電流・単位・時間軸は保存値のままです。単位が異なる結果を暗黙に変換して重ねません。
失敗・未実行・必要な配列がない条件は`report.json`に記録し、利用可能な条件を表示します。
電子数がない条件も明記します。完了件数や図の生成は物理的収束の判定ではありません。
`manifest_sha256`を指定すると、保存したバッチの識別値も照合します。
既存の図フォルダは上書きしません。

## 保存GSから分子のE応答をまとめて計算する

```sh
python -m salmonpy.examples.prepare_molecular_batch --write-input prepare-molecule.json
# GSフォルダ・入力ファイル・計算ライブラリ・E波形を指定
python -m salmonpy.examples.prepare_molecular_batch prepare-molecule.json NEW_CAMPAIGN
python -m salmonpy.examples.structure_batch_mpi NEW_CAMPAIGN/run.json --check
# 以下だけを計算ノードで実行
mpiexec -n 6 python -m salmonpy.examples.structure_batch_mpi NEW_CAMPAIGN/run.json --run NEW_RESULTS
```

この入口は孤立系・固定イオン・スカラーPZ／B3LYP／VWN3／VWN5の一様E、または準備済み格子E/H駆動です。
SOCはこのバッチの対象外です。PZでは、保存GSからの応答対応が記録された計算ライブラリを指定します。未対応のライブラリは入力準備で拒否します。単一応答用の経路の制限は変更しません。
`group_sizes: [3, 3]`は2組で、各組に制御1ランクと電子計算2ランクを割り当てます。
`decomposition: "orbital"`は電子2ランクの軌道並列です。
明示配置の5整数も、制御ランクを除いた電子群の大きさに合わせます。孤立系なのでk分割は1です。

空間並列では`decomposition: [1, 1, 2, 1, 1]`と`group_sizes: [3, 3]`、
軌道2×空間2の混合並列では`decomposition: [1, 2, 2, 1, 1]`と
`group_sizes: [5, 5]`を指定します。後者は合計10ランクです。まず軌道並列を使い、
空間が大きい場合や追加の並列数が必要な場合に空間並列を加えてください。
C₂H₂のPZ・B3LYPで、一様Eと保存済み近接場の格子E/Hについて、これらの配置と
軌道並列の応答が一致することを確認しています。格子E/Hの配置比較は短時間の接続確認です。
分子SOC、全時間での配置比較、物理収束、施設間の性能は別に確認してください。

`gs.directory`には既存の入力・擬ポテンシャル・`data_for_restart`を持つGSフォルダ、
`input_file`にはその相対入力名を指定します。準備時に内容の識別値を記録し、
実行前に照合します。GSは再計算・複製せず、電子群が読み出して保持します。
条件ごとの応答はGSの値から独立に作られます。元GSの収束・物理条件は利用者が確認してください。
波形は原子単位の4列「時刻、E_x、E_y、E_z」で、初期時刻・初期Eは0、間隔は`dt`です。
構造読込にはASEとf90nmlが必要です。

格子E/H用の外部JSONひな形は、計算を起動せずに次のコマンドで書き出せます。

```sh
python -m salmonpy.examples.prepare_molecular_batch --write-grid-input prepare-grid.json
```

保存GS・計算ライブラリ・格子ファイルの場所と、場の間隔に一致する`dt`を編集します。
ひな形の書出しは場ファイルを生成せず、GSも読みません。編集後の準備・`--check`・MPI実行は、
上の一様Eの場合と同じ別々のコマンドです。

空間依存の場では、各条件を次のように指定します。一様Eの`drive_file`と`grid_file`は同時に指定しません。

```json
{"grid_file": "molecule-grid-eh.dat", "dt": 0.003}
```

`grid_file`は`GridFieldSeries.write(...)`で作った完全な格子履歴
（`SALMONPY_NEAR_GRID_V1`）です。原子単位のE/H、成分ごとの格子原点、格子幅、
分子位置と経路積分の中心を保持します。Hは分子を置く真空領域のBと同じ量です。
時刻原点と初期E/Hは0、時間間隔は`dt`とします。N回更新するにはフレーム0～N+1を用意します。
電子ステップn−1→nにはフレームn・n+1を渡し、既存の経路積分でハミルトニアンへ接続します。
Yee格子からのHの時間合わせは格子履歴を作る側で行います。ここで暗黙の時間補間はしません。

保存済みFDTDの場を使う場合は、[格子E/H履歴の準備](ISOLATED_TDDFT.md)で
元の格子原点・間隔・分子位置とE/Hの時刻を保持して変換します。
同じ`grid_file`を複数条件で指定しても、電子状態は条件ごとに独立です。
FDTDを再実行する必要はありません。場の先頭を切り取る場合は、初期状態と時刻の対応を確認し、
時間原点を無断で置き換えません。

入力監査は、FDTD座標の積分中心`molecule_position`が、E/Hの全成分の格子範囲に
入るかも確認します。TDDFT座標では同じ点が`center`です。成分ごとの原点の違いと、
ソルバーと同じ境界丸め許容を使い、必ず範囲外になる入力は計算前に拒否します。
ただし、この確認だけで電子格子全体・差分用余白・非局所擬ポテンシャルの経路を
覆うとは保証しません。その範囲は`not_checked`に残し、場を準備する際に確認します。

準備時に格子ファイルを入力束へ保存し、各制御ランクだけが履歴を保持します。
電子ランクへ全履歴をMPI配信せず、既存の格子フレーム受け渡しを使います。
出力の`field_mode`は`grid_eh`です。一点のEを全空間の場の代わりには保存せず、
元の入力束に格子E/Hを保持し、応答には双極子・電子数などを保存します。
一様Eの場合の`field_mode`は`uniform_e`で、従来どおりEの時系列も保存します。
分子電流をFDTDへ返す双方向結合や、分子SOCをこのバッチが自動で有効にすることはありません。


出力は双極子・電子分極の変化・実測電子数で、背景を自動で差し引きません。
内部エネルギーは全サンプルで有効と報告された場合に保存します。
分子の双極子を結晶の電流密度と同じ量として扱いません。
保存結果の図は`plot_tddft_batch`のJSONで`observable: "dipole"`を選びます。
元GS・MPI・計算ライブラリは図の作成には不要です。

`--check`はファイル・構造・波形・コンパイル済みLibxcの検査で、全ABIや施設MPIの保証ではありません。
入力処理で全ランクが戻れるPython例外は条件ごとに記録します。
一方、電子計算の深部異常で相手が通信待ちになり得る場合はジョブを終了します。
この専用ランク方式では、そのような異常から他条件を継続できるとは保証しません。

### 検査合格と実行許可の違い

`check_job` の `passed` は、選択した静的検査でエラーがなかったという意味です。`not_checked` が残ることがあり、独自形式や未導入の読込機能を不合格と決めつけません。対象外の検査と、実行環境・Libxc等の対応・科学的条件は別途確認します。検査終了後に計算や投入を自動で始める機能はありません。
