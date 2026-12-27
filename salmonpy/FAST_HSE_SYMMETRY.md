# HSE計算でk点の対称性を使う

MPI配置を決める前に確認する項目は[ハイブリッドの対称性と交換方式の選択](RESEARCH_WORKFLOWS.md#hybrid-selection)を参照してください。

[English](FAST_HSE_SYMMETRY.en.md)

対称性で等価なk点をまとめ、計算量を減らせます。[SHARED_HSE](SHARED_HSE.md#対象とするハイブリッド汎関数)のハイブリッド汎関数のうち、この経路はHSE06が対象です。結晶の対称性だけでなく、時間発展に与える外場もその対称性を保つ必要があります。

## 対応条件

- 周期系・固定イオン・非スピン分極・CPUのHSE計算が対象です。SOCや分子への対応を意味しません。
- 電子計算のMPI群はk点分割を使い、ランク数は代表k点数以下です。検証済みは1・2ランクで、それより大きい群も受け付けますが未検証です。
- 時間発展はTaylor法とPT-CN法に対応します。`hse_taylor4`はfactor off／strict／learned、`hse_ptcn`はoff／learnedに対応します。
- 対称性付き計算に対応する計算ライブラリと、同じ入力から準備したGS、k点・対称性情報が必要です。
- 保存／再開では同じMPI分割を使います。再開時に受理済み時間ステップの再計算は行いません。

## Pythonから有効にする

対称性の利用は既定では無効です。次のように指定します。

```python
from salmonpy.fast_hse_mpi import NativeFastHSEBackend

backend = NativeFastHSEBackend(build_record, work_root, allow_symmetry=True)
```

`build_record`は対応する計算ライブラリの構築記録、`work_root`は新しい作業先です。
GSから複数の独立した計算を作る手順は[HSEの複数状態](SHARED_HSE.md)を参照してください。
対称性を無効にした計算への自動切り替えや、別のGSへの自動変換は行いません。

## 外場の方向と対称性

外場はCartesianの3成分A/cを渡します。x、y、z、円偏光を使えますが、保持する各対称操作がすべてのステップのA/cを変えないことが条件です。
例えば、z方向の場にはzを変えないC2z、xy面内の場や円偏光にはxyを変えないmirror-zが候補になります。実際の原子配置と格子にも適合する操作だけを使ってください。
単独のHSE状態に直接渡す外場は、対称性に合わない場合に更新前に拒否されます。
FDTD連成では、物質側のA/cを電流と同じ対称性射影行列で射影してから電子状態を更新します。
例えば [001] のみを保つ場合は x、y 成分をゼロにし、純並進のみなら全成分を保持します。
場と観測履歴は射影せず、再開時は電子状態のA/cと場から再計算した射影値を照合します。
物理的な偏光回転が起こり得る場合は、その成分を除去しない部分群を選んでください。
全k点を使う場合に、外場の方向をzに限定するものではありません。

## 入力と保存／再開

連成計算の保護付き復元では、反映前にFortran候補のstep・A/c・電流を保存記録と照合します。
不一致の場合は候補を破棄します。直接復元では読込後の不一致で実行を停止し、元の状態には戻せません。
候補照合用の関数がない旧MPIライブラリや、読込時にA/cを返さない旧ワーカーは再ビルドが必要です。


`sym.dat`と、入力の`yn_symmetry`で選ぶ対称操作を確認します。`sym.dat`は1操作につき3行、各行4個の実数を持つ形式です。入力値の補完や書き換えは行いません。
セル・原子配置・格子・代表k点の重みは、同じ物質を表す一式として準備してください。一般セルでも、格子と保持する対称操作の適合が必要です。入力単位は原子単位です。

通常混在サンプル`mpi_mixed_native`では、`--hse-symmetry`を明示します。この検査用サンプルは比較用の等価な全k点GSも必要とし、`--hse-reference-bundle FULL_K_BUNDLE`で指定します。`--hse-ranks 1`または`--hse-ranks 2`を使います。
結合計算の保存は、場・LD・SBE・電子状態を同じ完了ステップでまとめます。[保存／再開](CHECKPOINTING.md)を参照してください。

## 結果を確認する

小規模な試験では全k点と縮約k点、独立した状態、保存／再開後の結果を比較しています。任意の実材料について物理的収束を保証するものではありません。使用する物質・波形でk点、格子幅、時間刻みの収束を確認してください。



### 1台での起動前検査

合成試験と本番で同じ起動方法を使います。例は使用許可16コア、12ランクです。

```sh
python -m salmonpy.local_mpi --cores 16 -n 12 --threads 1 --blas 1 --check-only
python -m salmonpy.local_mpi --cores 16 -n 12 --threads 1 --blas 1 -- python -m mpi4py driver.py
```

1台のMPIランク数 × OpenMP × BLASを入れ子実行時の上限として検査します。
スレッド指定は子プロセスにだけ渡します。メモリ容量は参考値です。
外部からMPIを起動する場合、計算初期化前に再検査します。起動前に
OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、VECLIB_MAXIMUM_THREADS、
BLIS_NUM_THREADSを明示してください。追加の利用上限はSALMONPY_CPU_BUDGETで指定できます。

上限照合には指定したスレッド数を使います。OpenMP版OpenBLASでは
OPENBLAS_NUM_THREADS=1でもOMP_NUM_THREADSが使われる場合があります。
複数ホスト向けの独自ランチャーではホストごとの割り当ても確認してください。

### 密なACEの外側並列

通常のCPU版HSEで、同時呼び出しが安全と確認した逐次LP64版のLAPACKとBLASを
`-DSALMON_REENTRANT_SEQUENTIAL_LAPACK="/path/liblapack.a;/path/libblas.a"`
で指定すると、汎用のライブラリ探索より優先します。ベンダーの明示指定がある場合は
そちらを優先します。ScaLAPACKとEigenExaは対象外です。指定は両ライブラリの
再入可能性をビルド担当者が確認したことを意味します。未解決シンボルの検査だけでは
再入可能性は証明できません。

逐次版ではベンダーのスレッド制御APIを呼びません。OpenBLASを使う場合は
pthread版または共通のOpenMPランタイムを確認した対応ビルドで、呼び出し中だけ
1スレッドに制限します。空間集約のある場合はk点ループを直列に保ちます。
高速HSEのMPIライブラリビルドではLinuxとmacOSで動的ランタイムの混在を検査します。
静的に埋め込まれたランタイムや検査後に読み込むライブラリは別途確認してください。

最適化済みの逐次OpenBLASを使う場合は、上の汎用指定の代わりに
`tools/build_fast_hse_mpi.py` の `--sequential-openblas` に共有ライブラリの
パスを渡してください。LP64・LAPACK付きのOpenBLASを
`USE_THREAD=0 USE_LOCKING=1` でビルドします。OpenMP版とILP64版は対象外です。
実行時のスレッド数を1にしただけの版も受け付けません。ビルド時にロック、
逐次動作、ZGEMM・ZHEEVのリンク先を検査し、build.jsonのace_openblasに
パス・SHA256・構成を記録します。検証用の共有ライブラリは実行時にも必要です。

### 外側並列の自動選択

`salmonpy.local_mpi` では `--threads auto` が既定です。物理コア数、CPU割当、
`--cores` の最小値をローカルランク数で割り、小数点以下を切り捨てます。
Slurmのタスク上限も適用します。BLASは既定で1スレッドです。
`--blas` で2以上を明示した場合、外側は1に制限します。両方を2以上に
指定した場合は起動前に拒否します。以前の1スレッド固定は `--threads 1` です。

高速HSEビルドは明示指定を優先し、未指定時はCMakeの探索先とPythonの
インストール先でロック付き逐次OpenBLASを探します。各接頭辞の
`lib/openblas-serial`、`lib64`、`lib`、直下を順に検査します。
信頼する探索先だけを指定してください。該当版がなければ通常の探索を使います。

複数ノードのジョブは施設のランチャーで起動してください。local_mpi は単一ホスト用です。
割当が複数ノードで、ノード内ランク数が不明な場合は、ランクの配置をスケジューラに委ね、
タスクごとのスレッド数とCPU割当を検査します。この場合、分子の自動分割にはランクごとのメモリ予算を明示してください。

## 交換計算用の結晶テンプレート

光学材料の記号またはデータセットIDで検索できます。引数なしで全候補を表示します。
最後の例は通常胞Si8（原点選択1、体対角線上の0と¼に原子）用です。新しい準備用ディレクトリで実行してください。

```sh
python -m salmonpy.crystal_symmetry list TiO2
python -m salmonpy.crystal_symmetry list si-aspnes-1983
python -m salmonpy.crystal_symmetry prepare diamond rt.inp sym.dat --mode translations
```

- 実際の結晶相と原点を選びます。[一覧](symmetry_data/index.json)に[spglib](https://spglib.readthedocs.io/en/latest/api/autodoc/spglib.spg.html) 2.8.0のHall番号、操作数、ハッシュを記録しました。分率座標で符号付き置換となる操作を収録し、六方晶などでは一部の操作に限られます。
- TiO₂は構造に合わせてルチルやアナターゼを選択します。薄膜の光学モデルだけでは結晶相は決まりません。SiN・ITOには理想的なβ-Si₃N₄・In₂O₃の母結晶例を収録しました。構造不明時は対称性を無効にし、置換原子・磁気秩序・SOCも別途確認します。
- 準備用入力のyn_symmetryを明示的に有効化します。translationsは全k点を保つ純並進（Si8で4操作）、--mode retained は入力の軸指定で絞った点操作も含みます。群の閉性、原子種・位置、セル、実格子、k格子を検査し、恒等操作のみの場合や既存ファイルへの出力は拒否します。起動前には全時刻の実際の場、GSの重み、ライブラリ対応も確認してください。LD/CP単独ではsym.datは不要です。

[ソース構成と検証範囲](../docs/development/README.md)
