# DFT・TDDFT・FDTDの計算プログラムを用意する

[導入手順（Linux・Windows・macOSのwheelとSi ZIP）](WHEEL.md)

[English](RUNTIME.en.md)

LD・SBEの最初のテストには追加の計算プログラムは不要です。対応wheelを導入し、
`python -m salmonpy.quickstart` を実行してください。
座標指定のFDTD状態も対応wheel内の計算ライブラリを使います。空間MPIには、同じMPIを使うmpi4pyが必要です。
DFT・TDDFT・バンド計算と、一様格子FDTDの別実行・電子計算との結合には、使用する入口に対応した追加の実行ファイルまたは共有ライブラリが必要です。

## 使い方に合うものを選ぶ

| 使い方 | 必要なもの | 案内 |
|---|---|---|
| LD・SBE・波形・構造・解析 | SALMONpy wheelと必要な任意依存 | [最初の手順](README.md) |
| 座標指定FDTDの直列／空間MPI状態 | 対応wheel。MPI時は互換性のあるmpi4pyとMPI | [FDTDの条件](FDTD_MATERIALS.md) |
| 別プロセスでDFT・TDDFT・FDTD・バンド計算 | 対応する実行ファイル | このページ |
| 同じMPIジョブ内で電子計算とFDTDを結合 | 呼び出し元とMPIが一致する共有ライブラリ | [結合手順](COUPLED.md) |
| HSEの基底状態・時間発展 | HSEに対応する計算ライブラリ | [保持GS](NATIVE_GS.md)・[HSE](SHARED_HSE.md) |

対応するビルド済み配布物を優先し、ない場合だけ明示的に構築します。
import・入力検査だけで、取得・構築・MPI初期化・計算実行は始まりません。
wheelが使えることと、追加の計算プログラムが同じ環境で使えることは別に確認します。

## スパコン・クラスターで用意する場合

最初に施設の利用案内を調べます。ログイン／転送方法、module環境、推奨コンパイラとMPI、
BLAS/LAPACK・Libxc・FFTW、ビルドを許可されたノードと場所、ジョブ投入・起動方法、
割当資源、外部ネットワークの制約を確認してください。ビルド場所と計算実行場所は施設の規則に従います。

ソースと必要な依存ファイルを対象施設へコピーし、その環境のコンパイラ・MPIでビルドします。
手元のMacなどで作った実行ファイルを、そのまま計算ノードへ持ち込む方針にはしません。
ネットワークを使えない環境では、必要なファイルを転送前に揃えます。

本計算用は最大最適化を基本とします。`Release`を出発点に、施設が推奨する最高の最適化レベルと
対象CPU向け設定を選び、実際に使われたFortran/Cのフラグを確認・記録します。
`Release`という名前だけで最大設定とは判断しません。コンパイラごとに指定方法が異なるため、
一律のオプションを全環境へ適用しません。NaN/Inf検出や浮動小数点の意味を変える
fast-math系設定は、単なる最適化レベルとは分けて確認します。
デバッグ用の低最適化ビルドは障害調査用に分けます。

新しいビルドでは所定のソース・オブジェクト監査を維持し、必要機能の確認と短い動作確認を行います。
ソース版、コンパイラ、依存ライブラリ、最適化フラグ、実行ファイルのSHA256を残し、
変更していない検証済み実行ファイルの再利用時は記録済みSHA256を確認します。
入力検査やビルドの成功を契機に計算ジョブを自動投入しません。

## 既存の配布物を使う

OS・CPU・必要な機能・Pythonパッケージとの対応が確認された配布物を選びます。
一般のSALMON実行ファイルに、SALMONpy用の逐次呼出しや状態管理の入口があるとは限りません。

導入済みの配布物を検証する例です。

```python
from salmonpy.runtime import load_runtime
engine = load_runtime('my-runtime', required=['tddft'])
```

`engine` をDFT・TDDFT・バンドの `executable=` に渡します。
Libxc-PZ/PBEが必要な場合は `required=['tddft', 'libxc']` とし、Libxcのない配布物へ置き換えません。
ハッシュ一致・機能宣言だけで、すべての入力や実行時プロトコルの互換性を保証するものではありません。

信頼できる配布元から取得したローカルカタログとZIPを使う例です。

```sh
python -m salmonpy.runtime status --catalog downloaded/catalog.json --require tddft
python -m salmonpy.runtime install my-runtime --catalog downloaded/catalog.json --archive downloaded/RUNTIME_ZIP --require tddft
python -m salmonpy.runtime verify my-runtime --require tddft
```

`RUNTIME_ZIP` はカタログに載る実際の計算プログラムZIPです。保存先は新しいフォルダにします。
カタログと全ファイルのハッシュ、ZIPの展開先を検査します。ハッシュは配布元の署名ではないため、カタログの入手元を確認してください。
公開されたHTTPSカタログも使えますが、privateリポジトリの資産はアクセス権のある方法で事前に取得します。

Actions成果物は外側のZIPを展開し、中の `catalog.json` と計算プログラムZIPを上記へ渡します。
[Si入門](SI_INTRO.md)の専用 `prepare` は外側ZIPを受け取る別の手順で、混同しません。
Si入門例は、同梱の配布物一覧に登録された対応ZIPを使います。提供環境と入手方法は[Si入門](SI_INTRO.md)で確認してください。

## 配布物を作る開発者向け

手動ワークフロー **Runtime bundles and TDDFT integration** の `scope=bundle` は、
Linux x86_64・Apple Silicon Macで構築・移設後の検証を行い、成功した配布物を保存します。
`scope=worker` はLinux一環境の短いワーカー検査で、配布物は作りません。
設定があることと、特定の版の実行成功を区別してください。通常のwheel CIが検査するのはLD/SBEの配布物です。
Windows用の本体配布物は現行のワークフローでは提供しません。

## 対応品がない場合に構築する

ソース一式・ファイル目録・監査ツールはwheelにも含まれます。別のSALMONリポジトリは不要です。
コンパイラ、CMake、BLAS/LAPACK、必要な場合のMPI・Libxcは構築環境に準備します。
以下はGNU Fortran/C・LP64 OpenBLASを使う例で、コンパイラ名とライブラリの場所は環境に合わせます。

```sh
python -m salmonpy.runtime build NEW_BUILD --jobs 2 \
  --cmake-arg=-DCMAKE_Fortran_COMPILER=gfortran \
  --cmake-arg=-DCMAKE_C_COMPILER=gcc \
  --cmake-arg=-DBLA_VENDOR=OpenBLAS \
  --cmake-arg=-DOPENMP_FLAGS=-fopenmp \
  --cmake-arg=-DCMAKE_BUILD_TYPE=Release \
  --cmake-arg='-DCMAKE_Fortran_FLAGS_RELEASE=-O2 -ffree-line-length-none -fallow-argument-mismatch'
```

`--jobs` は構築時の並列数です。計算時の並列数・メモリ上限ではありません。
macOSの `/usr/bin/gcc` は通常Apple Clangなので、OpenMPを使う場合は実際のGNU Cコンパイラを指定します。
Windows用の本体ビルドは、この手順で検証済みとは説明しません。

- Libxc：対応するFortranインターフェースを用意し、`--cmake-arg=-DUSE_LIBXC=ON` と `--cmake-arg=-DLIBXC_INSTALLDIR=LIBXC_PREFIX` を追加します。
- MPI：施設のMPIと一致する `mpifort`・`mpicc` を指定し、`--cmake-arg=-DUSE_MPI=ON` を追加します。MPI版の構築だけで、単一ランク用のPython入口が並列化されるわけではありません。
- HSE：`--cmake-arg=-DUSE_HSE=ON` を明示します。既定はOFFです。FFTWが必要で、用意されていなければ構築中に固定版を取得する経路があります。オフラインでは事前に用意し、`--cmake-arg=-DFFTW_INSTALLDIR=FFTW_PREFIX` を指定します。[詳細](../runtime/README.md)。

成功時は `build.json` に `built-and-audited`、実行ファイルの場所とSHA256を記録します。
失敗時も `build.log` と準備したソースを残します。既存の検証済みバイナリを上書きしません。
構築と監査の成功は、物性の収束や全機能の実行検証を意味しません。

```python
import json
from pathlib import Path
from salmonpy.fdtd import SalmonExecutable
record = json.loads(Path('NEW_BUILD/build.json').read_text())
if record['status'] != 'built-and-audited':
    raise RuntimeError('runtime build did not complete')
engine = SalmonExecutable(record['executable'], record['sha256'])
```

維持するソースは `runtime/sources/solver` の一系統です。変更はそこへ統合済みで、
過去の状態分離パッチを追加適用する手順は不要です。ソース・全アプリケーションオブジェクトの
禁止固有値ソルバー監査は構築時に維持します。変更していない検証済みプログラムの再利用時は、記録SHA256を照合します。

## インターネットに接続できない計算ノード

1. 計算先のOS・CPU・Python・MPI・施設モジュールを確認します。
2. 接続可能で許可された環境でwheelと依存、計算プログラム、入力・構造・擬ポテンシャル・初期状態を準備します。出典・ライセンス・ハッシュを記録し、認証情報を計算入力に含めません。
3. 相対参照を保って転送し、ローカルwheelは `pip --no-index --find-links`、計算プログラムはローカルのカタログとZIPで導入します。
4. 施設の計算資源へ投入して小規模例を確認します。管理ノードでの準備や検査が成功しても、そのまま計算へ移行しません。

不足するファイルは計算前に用意します。暗黙の取得・ソースビルドは行いません。
擬ポテンシャルはローカルに準備します。許可付きの取得は[専用の入口](PSEUDOPOTENTIALS.md)を使います。GS/2は参照・SHA256・出典を保持し、計算中の自動取得はしません。
[準備だけを行う入口](PREPARATION.md)・[構造ファイル](STRUCTURE.md)も参照してください。

## NLCCを含む力を使う

NLCC付き擬ポテンシャルの力には、バイナリと対象条件に結び付いた検証記録が必要です。
`load_runtime(..., required=['nlcc-forces'])` または検証したローカルビルドの
`load_validated_build(build_json, validation_json)` を使います。
検査・配布への収録方法は[ASE Calculator](ASE_CALCULATOR.md)を参照してください。
力の実装検証と、格子・k点・SCFの物理的収束は別に確認します。

## 同じジョブ内で検証結果を再利用する

多数の物質点を作る場合、最初の完全検証を明示的に再利用できます。

```python
import secrets
from salmonpy.runtime import prepare_runtime_job, load_runtime
validation = prepare_runtime_job(
    'my-runtime', 'new-job-validation.json',
    job_id='CURRENT_JOB_ID', job_token=secrets.token_urlsafe(32),
    required=['tddft', 'single-rank'],
)
engine = load_runtime('my-runtime', required=['tddft', 'single-rank'], validation=validation)
print(engine.runtime_validation_report)
```

計算・MPI初期化・取得・構築は始まりません。ジョブの代表が一度だけ準備し、必要なワーカーへ
そのジョブ内で配ります。秘密はログ・入力・チェックポイントへ書かず、次のジョブでは新しく作ります。
省略時は毎回完全検証です。対応する更新情報の高速経路はPOSIX用で、使えなければ警告して完全検証へ戻ります。
新しく配置したファイルでは、記録作成時にだけ時刻が安定するまで最大約1秒待ちます。
時刻を安全に比較できない場合も、警告して完全検証で続行します。ワーカーごとの読込みには待機を追加しません。
記録を使っている間は対象のファイル一式を変更しないでください。
再利用時も実行ファイルのSHA256は照合します。付随ファイルの再ハッシュと木の走査を省けますが、
ファイル数に比例する更新情報の検査は残ります。信頼できない更新情報を返す共有ファイルシステムでの安全性を保証する仕組みではありません。

別プロセス型TDDFTではproviderとbackendの両方へ `runtime_validation=validation` を渡します。
対応していない自作コードへ、この機能を強制しません。共有ライブラリの読込みとは別の機能です。
`mpi_runtime_receipt --help` の例は、明示的な `--run` まで計算もMPI初期化も行いません。
[メモリと計測](MEMORY.md)・[MPI配置](DISTRIBUTED.md)を参照してください。

## 状態の管理・保存について

| 目的 | 現在のガイド |
|---|---|
| 同じ物質の独立したTDDFT状態 | [SHARED_TDDFT.md](SHARED_TDDFT.md) |
| 異なる物質を同じMPI群で順に使う | [TDDFT_REGISTRY.md](TDDFT_REGISTRY.md) |
| HSE・対称性 | [SHARED_HSE.md](SHARED_HSE.md)・[FAST_HSE_SYMMETRY.md](FAST_HSE_SYMMETRY.md) |
| 基底状態・SCF途中状態 | [NATIVE_GS.md](NATIVE_GS.md) |
| 保存・再開と復元失敗時の扱い | [CHECKPOINTING.md](CHECKPOINTING.md) |
| 自作プログラムからの呼出し | [API.md](API.md)・[C_ABI.md](C_ABI.md) |

同一プロセスでの状態切替は、任意の並行スレッド実行とは別です。
対応するXC、MPI分割、保存形式、復帰できる異常の範囲を各ガイドで確認してください。

## 起動する計算プロセスのCPU設定

PythonからDFT・バンド・FDTDを実行する場合、およびTDDFTの計算用プロセスを起動する場合、`threads`は各プロセスのOpenMPスレッド数です。BLASなどの数値ライブラリは1スレッドに設定し、二重の並列化を避けます。MPIでは、ランク数×`threads`が確保したCPU数に収まるようにしてください。この設定は起動する子プロセスだけに適用され、呼び出し元Pythonの環境設定は変更しません。呼び出し元プロセス内で計算する場合は、起動前に利用者がスレッド数を設定してください。

## インストールした組合せの確認

`python -m salmonpy.doctor`はSALMONpyの版と、読み込める同梱ライブラリのSHA256を表示します。問い合わせや結果の再現では、この出力を残してください。同梱ライブラリとPython部分の版が異なる場合は、同じwheelを再インストールするか、ソースから明示的に作り直してください。importだけでビルドやダウンロードは行いません。

別途用意する計算プログラムは、インターフェース・必要な機能・対応OSとハッシュを確認して選びます。版番号の一致だけでは、計算可能な条件や物理精度は保証されません。

新しく配布する計算プログラムのZIPは、版と内容の識別子を含むファイル名になります。カタログにはZIP全体のSHA256も記録します。過去に検証されたZIPは元のファイル名・ハッシュのまま扱い、入門例では登録された配布物を指定してください。wheelと一緒に受け取った`.whl.sha256`は、wheel全体の照合用です。

Python 3.10.22でも、macOS 26・Apple Silicon上でSALMONpy 0.1.0a8のwheelを導入し、LD/SBEの入門例、波形・形状・LDフィットのサンプル、MPI 2並列FDTDの保存／再開を確認しています。外部のDFT／TDDFT計算プログラムや、別OSの動作確認とは区別してください。

Linuxでも、Debian 12のDocker環境でPython 3.10用wheelの導入を確認しています。ARM64とx86_64（このMac上でのエミュレーション）の両方で、追加機能入りの803件のテスト、入門例、波形・形状・LDフィットのサンプル、MPI 2並列FDTDの直接保存／再開が通りました。ネイティブx86機の性能や、他のLinux配布・外部DFT／TDDFT計算プログラムの検証とは区別してください。

## 配布一覧・ファイル検査・ジョブ記録の違い

配布一覧の検索は形式と候補の対応環境・機能を調べるだけで、候補すべてのファイルを取得・検証する操作ではありません。`load_runtime` の完全検証は、選んだ配布物の対応環境・必要機能・実行ファイル目録と実ファイルのハッシュを確認します。出所を認証する署名や物理精度の認定ではありません。

ジョブ記録を使えない場合は警告して完全検証へ戻ります。これは旧形式を読み替える動作ではありません。完全検証でも破損や必要機能の不足が見つかれば、その配布物は使用しません。検証に成功しても計算は開始しません。

### NLCC検証記録が確認する範囲

読込では、実行ファイル・検証時のソース・対象条件と、XC／コア力の試験および参照計算の記録を照合します。対象は記録されたCPU・非スピン分極・NC-UPF・XC条件です。試験の種類、ランク／スレッド条件、記録のハッシュ、有限で許容範囲内の誤差を確認します。MPI付きビルドには対応するMPIの検証記録も必要です。

これは信頼する検証手順から得た記録の整合性を調べる処理で、読込時に力を再計算したり、記録された測定を独立に認証したりするものではありません。正しい記録へ戻せば読み直せます。ある実行ファイルで確認した条件を、ソースや対象条件の違う計算へラベルだけで移しません。利用者の物質での格子・k点・SCF収束は別途確認します。


## ジョブを投入する前にXC対応を確認する

```sh
python -m salmonpy.runtime check-input --executable SALMON_PATH \
  --sha256 RECORDED_BINARY_SHA256 --input gs.inp
```

DFT・TDDFT・バンド用のSALMON入力に対し、要求XCと実行ファイルのコンパイル時Libxc対応を
照合します。計算・MPI・ジョブ投入は行いません。Libxcを必要とする入力で無効／不明な場合は拒否します。
ライブラリの存在やリンクだけで有効とは判断しません。ビルトインPZなどに不要なLibxcは要求しません。
全汎関数ID・共有ライブラリのABI・施設MPI・物理的収束まで検証するものではありません。
熱振動のジョブ作成は[検査付き入口](THERMAL_DISORDER.md#gs応答の投入前検査とジョブ作成)を使えます。

### ジョブ内検証の受領書と入力検査の違い

`prepare_runtime_job`／`load_runtime` はファイルを検証するだけで、MPI初期化やSALMONの実行をしません。受領書を使っても実行ファイルのSHA256は再確認し、補助ファイルだけを条件付きで再利用します。受領書が使えなければ警告して完全検証へ戻り、実際の破損や必要機能の欠落が見つかれば使用を拒否します。

これは投入前の入力検査や、ビルド時の禁止ソルバー監査、研究条件に対する人間の確認を代替しません。`check_job` と `runtime check-input` は別の明示的な検査であり、受領書だけで入力内容や実行許可まで確認したことにはなりません。
