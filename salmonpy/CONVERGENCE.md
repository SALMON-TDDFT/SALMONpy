# 格子幅・時間刻みの診断

研究では各GSを別段階で計算し、GS・残差履歴を保存して残差図を示し、人間の確認まで停止します。収束済み・承認済み系列でも同じです。確認後に選択した保存GSから応答試験へ進みます。GSから応答まで続けるcompute経路は途中で停止できないため、この研究手順の入口には使いません。汎用APIは引き続き利用できます。

## 新しい物質の準備と調査順序

1. [SALMON-inputs](https://github.com/SALMON-TDDFT/SALMON-inputs/tree/master/inputfiles)で同じ物質、なければ似た物質の入力・READMEを確認します。コミット・ファイル・XC・擬ポテンシャル・格子・k点・混合条件・dtを記録し、転用できる根拠を説明します。適切な例がなければGSをゼロから試します。
2. Materials Projectや手元の構造ファイルから取得するか、ASEで構造を作成します。相・組成・セル・単位・磁性を確認します。PseudoDojo等から対応するノルム保存擬ポテンシャルを選び、XC・価電子／セミコア・相対論条件・版・利用条件・SHA256を記録します。必要な許可を得て接続可能な準備環境で取得し、計算中には取得しません。
3. 周期物質の標準手順では、調査する各方向の格子数Nrとk点分割Nkを偶数に限定します。SALMON本来のシフトしたk点生成を使用します。真空方向などのNk=1は利用者と明示的に決める例外です。Γ点だけの接続確認サンプルはこの収束手順と区別します。
4. speciesごとに確認した半径の最小値の約1/3を開始幅とし、Nrを偶数へ切り上げます。その後は選んだ方向のNrを**2ずつ**増やし、実際の幅L_i/Nr_iを記録します。少ない偶数Nkを固定して格子・dtを調査し、k点は別途偶数分割で確認します。MPIの必要倍数が+2刻みと両立しない場合は、分割を明示的に見直します。
5. 大きなスーパーセルは、適用できる場合、同じ物質の小さな結晶で格子・擬ポテンシャル・dtを先に調べます。欠陥・表面・真空・磁性・k点・目的の観測量など、対象系で再確認する項目を残します。小さい結晶の結果をスーパーセル全体の収束保証にはしません。

Nkの比較では、先にユーザーへ調べる方向・偶数分割の候補列・固定する条件・観測量・終了目安・必要資源を示します。格子・dt・物理時間・励起条件を揃え、各Nkに対応するGSから独立に応答を計算します。層状物質は面内方向など系に応じて方向を選びます。対応する計算プログラム・擬ポテンシャル・計算資源が揃い、実行が許可されていれば、そのまま比較を進めます。不足があれば入力とジョブの実行手順を準備して不足を明示します。助言だけで終える固定方針にはしません。電流・スペクトルの差を図で示し、最終判断はユーザーに委ねます。比較計画と実行の入口は下記のNk節を参照してください。

格子→電子時間刻み→k点の順で調査し、k点段階では採用した空間格子と時間刻みを固定します。各kメッシュに対応するGSを用い、励起・伝播時間・解析時間窓・スペクトル処理条件を共通にして、電流の全時間波形とスペクトルを重ねます。

Nkの採用は研究目的への依存が大きく、ある程度以上の分割では電流波形とスペクトル全体を見て判断します。格子幅の一般的な目安からNkの十分性を推定せず、対象の偏光・評価可能な成分、時間／周波数範囲、ピーク位置・線幅・弱い構造まで比較図で示します。窓・減衰・規格化などの解析条件は揃えます。単一の誤差や電子数保存だけを合否にせず、必要なNkと追加試験の範囲・費用はユーザーが選びます。承認された有限系列の全比較には `stop_when_converged=False` を指定し、最初の数値的一致で証拠収集を打ち切りません。未承認のメッシュを自動追加しません。

**計画の指定**：`plan_grid_scan(..., refinement="count-increment", multiples=(2,2,2), refine_axes=(True,True,True))` が偶数Nrから+2の試験列を作ります。選択した各方向は実際の幅が `lower_spacing` 以下になると増加を止め、非選択方向は固定します。`convergence_plan` の外部JSONでは `grid_scan` にこれらの条件を指定します。`spacing-ratio` は幅を一定比で縮める別の方式です。実計算には物質ごとのGS／RTを行う計算用関数が必要で、全自動の物質計算ではありません。


## どこから始めるか

AIからは `python -m salmonpy.manual --task convergence` で、この機能の対応条件と使い方を取得します。

- **計画だけ作る**：`python -m salmonpy.examples.convergence_plan NEW_PLAN.json --input YOUR_CONFIG.json`。入力例の半径・SHAは説明用なので、実際に確認した値へ置き換えます。GSや時間発展は始まりません。
- **格子幅を比較する**：`run_current_grid_scan(plan, evaluate_grid)`。物質ごとの確認済み保存GSを使ってdt試験を行う `evaluate_grid` を渡します。任意物質を自動計算するCLIではありません。
- **時間ステップを比較する**：`run_dt_scan(plan, state_factory)`。対応するA駆動状態を独立に作る関数を渡します。下記のSiサンプル `salmonpy.examples.tddft_convergence` は実計算です。研究では `gs_source.mode="saved"` にして確認済みの保存GSを指定します。`compute` はGSから応答まで続けるため、人間の確認で区切る研究入口として使いません。対応ライブラリ・mpi4py・指定した内部MPI分割という条件を確認して計算ノードで実行します。

結果は電流比較と電子数変化を図で示します。電子数保存だけを電流の収束と見なさず、k点の検討は別途行います。


`salmonpy.convergence` は計画と実行を分けます。計画だけならNumPyで作成でき、
計算・コンパイル・通信は始まりません。実行時の有限値検査、電子数の保存誤差、
応答の比較はwheelに同梱するFortran計算ルーチンが担当します。Pythonは試験の
呼び出しと結果の記録を担当します。古いwheelに必要ABIがなければ、明示的な更新を案内します。

まず少数のk点を固定し、物理的な擬ポテンシャル半径の1/3から格子幅を小さくします。
既定の調査下限は0.1 Åですが、そこへ到達する必要はありません。SCF収束済みの
隣接2格子で指定した誤差内なら、その時点で終了します。さらに細かい指定も可能です。半径はspeciesごとに
値・定義・PPのSHA256を明示します。UPF2の明示半径候補は `salmonpy.pseudopotentials.cutoff_radius_candidates` で取得できますが、採用する半径は自動選択しません。[半径候補の定義](PSEUDOPOTENTIALS.md)を確認してください。
動径表の末端や刻みをcutoff半径として代用しないでください。
既存の幅→ceiling格子変換を使い、同じ実効格子の重複は除きます。

```python
from salmonpy.convergence import plan_grid_scan, plan_dt_scan
spatial = plan_grid_scan(
    [[5.43,0,0],[0,5.43,0],[0,0,5.43]], material_id="silicon",
    radii={"Si": {"radius_angstrom": 1.2,
                  "definition": "利用者が選択したPPチャネルのcutoff半径",
                  "pp_sha256": pp.sha256}},
    metadata={"xc": "pz", "kpoints": [2,2,2], "ranks": 4})
temporal = plan_dt_scan(material_id="silicon", duration_fs=3,
                        impulse=[1e-4,0,0], expected_electrons=8)
```

格子の主判定は `run_current_grid_scan(plan, evaluate)` を使います。
各格子で、まず電子数保存1e-5を満たすdtを `run_dt_scan` で求め、そのdtの電流を
隣接する細かい格子の電流と比較します。許容する相対誤差は既定で **5%以下** です。

\[
\epsilon_J=\frac{\sqrt{\sum_{t,\alpha}(j^{\rm coarse}_{t,\alpha}-j^{\rm fine}_{t,\alpha})^2}}
{\sqrt{\sum_{t,\alpha}(j^{\rm fine}_{t,\alpha})^2}}\le0.05
\]

全時刻・全3成分を使う相対RMS（相対L2）誤差です。各時刻の電流で割らないため、
ゼロ交差で相対誤差が発散しません。細かい格子を基準にし、同じ物理時間のサンプルで
比較します。dtが異なる場合は入れ子の時刻列を間引いて揃え、補間はしません。
電流がゼロの基準波形では相対判定不能です。絶対許容値atolを明示した場合だけ
絶対RMS誤差で判定できます。

```python
from salmonpy.convergence import run_current_grid_scan
# evaluate_gridは各格子のGS/RTをFortran/C計算処理で計算する関数です。
# {"scf_converged": bool, "dt_report": run_dt_scanの結果} を返します。
report = run_current_grid_scan(spatial, evaluate_grid, rtol=0.05, atol=0.0)
```

セル・原子・PP・XC・k点・励起・物理時間を揃えます。dtが未解決の格子は
比較対象に使いません。汎用APIはSCF未収束の入力に警告を付け、比較結果を暫定とします。研究では、新しいSCF後に保存・残差図で一旦止まり、人間が暫定利用を確認した後に応答比較へ進みます。
両格子のSCFが収束し電流誤差5%以下なら、0.1Åより粗い段階でも終了します。
`stop_when_converged=False` なら予定した全格子を調べます。
一致する格子対がなければ選択値はNoneです。k点収束の証明にはなりません。
`run_grid_scan` によるエネルギー等のスカラー比較は補助診断として残しています。

格子とGSを固定した後、dtを0.2 auから半減します。物理時間は最初のdtの
整数ステップへ切り上げ、全試験で同じ終了時刻を使います。結晶では初期A/c=0から
一定のA/cへ跳ぶ弱いimpulseを使い、積分したEは `-impulse` です。
x・y・z・任意の偏光ベクトルを指定できます。

```python
from salmonpy.convergence import run_dt_scan
report = run_dt_scan(
    temporal, lambda dt: initial.new_state(dt=dt),
    rtol=1e-5, atol=0.0)
```

新しく明示ビルドした計算プログラムでは、プロセス分離 `TDDFTState` と通常XCの
計算処理／共有モデル／異種モデル登録の状態が `electron_number` を持ちます。
Fortranの密度積分（占有・k点重み・スピンを含む電子密度×格子体積）を返します。
入力のnelecで代用しません。`run_dt_scan` は省略時にこのプロパティを読みます。
自作Fortran/C計算処理は `electron_number=callback` でも接続できます。
計算処理の取得は全内部MPIランクが同じ順序で呼ぶ集団操作です。状態ハンドルごとに
取得し、時刻・電流・軌道は更新しません。保存／再開後も復元した密度から測定します。
対応範囲は結晶A駆動のPZ／TB-mBJ／Libxc-PZ/PBEです。このA/c走査ではHSEのノルム対応を宣言していません。孤立系E駆動の状態には
実測 `electron_number` がありますが、駆動と時計が異なるため、`run_dt_scan`へ
そのまま渡すことはできず、E駆動用の接続が必要です。既存計算プログラムや旧プロトコルは通常計算に使えますが、
実測値が取れなければ診断は具体的なエラーを返します。新wheelだけでは旧本体は更新されません。

```sh
python -m salmonpy.examples.tddft_convergence --write-input INPUT.json
python -m salmonpy.examples.tddft_convergence --input INPUT.json --prepare PLAN.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 mpiexec -n 2 python -m salmonpy.examples.tddft_convergence --input INPUT.json --run --build BUILD_JSON --output NEW_OUTPUT
```

この例はGSをメモリ内で保持し、GS再開データの保存を明示的に無効にします。
各dtは同じGSから独立した物質モデルを作ります。SCF未収束なら残差を確認してから進みます。暫定利用が許可された場合のみ、入力で `allow_unconverged=true` を明示し、結果をprovisionalとします。小さな低k格子での実行例は、光学物性の収束証明ではありません。
既存の電子数が10倍以上ずれた際の本体停止判定は、回復対応APIでは状態を戻して
その試験の数値エラーとして返します。1e-5の目安超過とは別の既存判定です。

主指標は初期電子数からの最大減少率で、基本の相対目安は **1/100000** です。
増加率と絶対ずれも併記し、許容値内判定には両側の最大ずれを使います。
`expected_electrons` を指定すると、それを基準にして初期値のずれも検出します。
目安を超えても試験は止めません。NaN／Inf・非正のノルム・数値例外だけ、その試験を
直ちに終え、細かいdtへ進みます。入力・実装の仕様違反を数値破綻と偽装しません。
外部処理・I/O失敗はruntime_failure、close失敗はcleanup_errorとして分けます。

- `nonbreaking_dt_au`: 試験時間を破綻せず完走した最大dt。
- `norm_acceptable_dt_au`: 電子数の保存誤差が目安内だった最大dt。該当なしはNone。
- `current_converged_dt_au`: オプションの電流比較で隣接する細かいdtと一致した最大dt。

これらは独立の診断値で、`current_converged_dt_au` の候補が電子数保存を満たすとは限りません。該当する試験行の `norm_within_tolerance` と電流比較を両方確認します。グリッド比較の5%相対RMSと、dtのオプション電流比較の判定量も同一ではありません。候補値だけで採用せず、失敗試験・比較波形・電子数変化を図で示し、利用者が判断します。

ノルム保存だけで位相・電流・光学応答の精度は保証されません。
`current_atol` と `current_rtol` を両方指定すれば、共通の物理時刻で電流も比較します。
最小dtを自動的に収束済みとは扱いません。最後にk点収束と本計算条件を別途確認します。
MD、HSE等で適用可能な診断かは各計算処理の測定定義も確認してください。

電流の相対RMS5%という既定値は格子のスクリーニング基準であり、誘電関数や高次高調波スペクトルの精度保証ではありません。
用途に応じて`rtol`／`atol`を厳しくし、目的のスペクトル自体の収束も確認してください。採用した許容値は結果に記録します。既定の数値基準は変更しません。


TDDFT＋FDTDの結合では、電子数保存に加え、電流・仕事量・六面流束を含む収支を比較します。[結合の時間刻み比較](COUPLED.md)を参照してください。通常の格子収束APIと、半ステップ配置を明示的に補間するこの手動監査は別です。


結合計算の吸収量は、実際にFDTDへ渡したJとEによる時間積分を基準にします。電子dt=0.04 au固定・光dt=0.01/0.005/0.0025 auの比較例と適用範囲は[結合ガイド](COUPLED.md)を参照してください。場の仕事と電子エネルギー増加の差は結合の時間精度の主要な指標です。電荷電流では両者が同じ符号になります。空間・伝播・観測の誤差も含まれるので、電子刻みと光刻みを別々に3段階以上変え、電子数の減少率とともに収束次数を報告します。

## Nkの比較計画と実行

`plan_k_scan` はユーザーに示した偶数Nk候補・調査方向・固定条件を計画へ保存します。k点座標は生成せず、実計算にはSALMON本来の生成を使います。計画だけなら計算プログラム・MPIは不要です。

```python
from salmonpy.convergence import plan_k_scan, run_current_k_scan
plan = plan_k_scan(
    [[2,2,2], [4,4,2], [6,6,2]], material_id="sample",
    directions=(True,True,False),
    fixed_settings={"grid": [16,16,16], "dt_au": 0.02,
                    "xc": "pz", "pp_sha256": confirmed_pp_hash},
)
# 環境・許可が揃ってから実行。evaluateは各NkのGS/RTを担当します。
# report = run_current_k_scan(plan, evaluate, rtol=user_current_tolerance, stop_when_converged=False)
```

`evaluate(trial)` は `kmesh`、`fixed_settings`、`scf_converged`、`run_dt_scan` の `dt_report` を返します。実際に使用した条件を報告し、計画をそのまま写して実条件の確認を省略しません。隣接試験は同じdt・励起・物理時間・ノルム判定条件で比較します。計画に `dt_au` がある場合はその値との一致も確認します。SCF未収束は暫定扱い、dtが未解決なら比較から除外します。許容誤差は明示し、判定の数値処理には既存のFortranルーチンを使います。`selected_kmesh` は数値条件を満たした隣接対の粗い側というスクリーニング候補で、採用済みNkではありません。有限時間の誤差だけで研究目的に応じたスペクトル収束とは判定しません。

真空方向を1点にする場合は `single_k_axes=(False,False,True)` のように明示し、その方向を調査対象から外します。サンプルの外部JSONの `k_scan` で候補と固定条件を編集できます。計画作成例はNk計画も書き出しますが、GS／RTを起動しません。図による最終判断材料の提示と、実物質に対応する計算用関数は別途必要です。


**k点比較の実装と研究手順の違い**：`run_current_k_scan` の汎用APIは、既定の `stop_when_converged=True` では最初の数値的一致で停止します。これはスクリーニング機能であり、研究でNkを自動採用する規則ではありません。承認した有限系列を俯瞰する研究では、API引数または実行例JSONの `current_comparison.stop_when_converged` をfalseにします。一般APIの既定値や格子・dtの判定処理は変更していません。`write_convergence_report` は、k点レポートでは保存電流から `current-spectra.png`（3成分の線形／対数重ね図）と `current-spectra.npz`（複素スペクトル）も作ります。`spectrum_window`、`spectrum_time_range_au`、`spectrum_frequency_range_au` で共通条件を指定できます。例の外部JSONでは `spectrum_options` の `window`・`time_range_au`・`frequency_range_au` に対応し、準備時に設定を検査します。時間格子の違いは自動補間しません。これは電流の信号スペクトルで、誘電関数・光学伝導率ではありません。各曲線のピーク規格化や背景の差し引きも行いません。

## GS／TDDFTの実行処理を接続する

研究では各GSを別段階で計算し、GS・残差履歴を保存して残差図を示し、人間の確認まで停止します。収束済み・承認済み系列でも同じです。確認後に選択した保存GSから応答試験へ進みます。GSから応答まで続けるcompute経路は途中で停止できないため、この研究手順の入口には使いません。汎用APIは引き続き利用できます。


`gs_response_evaluator(session, calculation, dt_plan, ...)` で、既に開いたGS実行環境とDFT設定から比較用の関数を作れます。関数を作るだけでは計算しません。`run_current_grid_scan`／`run_current_k_scan` がこの関数を呼ぶと、gs_sourceから確認済みの保存GSを開き、SCFを行わず各dtの独立したTDDFT状態を計算します。数値計算・電流比較は既存のFortran処理が担当します。

```python
from salmonpy.convergence import (
    gs_response_evaluator, plan_dt_scan, run_current_k_scan,
)
# saved_sourceは後述の、人間が確認した保存GSを開く関数です。
# sessionは対応するNativeGSBackendで既に開いたもの、calculationはDFT設定です。
# k_planは先にユーザーへ示した、同じ物質IDのNk比較計画です。
# Nk比較は単一dt。格子比較ではlevelsを増やしてdtも調査できます。
dt_plan = plan_dt_scan(material_id="sample", duration_fs=3,
                       initial_dt=0.02, levels=1,
                       expected_electrons=calculation.electrons)
evaluate = gs_response_evaluator(
    session, calculation, dt_plan, gs_source=saved_source,
)
# 保存GSと試験条件を人間が確認した後に、応答計算だけを実行します。
# report = run_current_k_scan(k_plan, evaluate, rtol=chosen_current_tolerance)
```

元のDFT設定は変更せず、試験の格子数かNkだけを差し替えます。試験で生成したGS・TDDFT状態・モデルは終了時に閉じ、渡したsessionは閉じません。GS作成が成功した後の異常でもGSを解放します。SCF未収束から先の実行は、ユーザーが暫定利用を許可した場合に `allow_unconverged=True` を明示します。結果は暫定扱いのままです。

Nk計画の `fixed_settings` で照合できるキーは `grid`、`kmesh`、`xc`、`pp_sha256`、`dt_au`、`duration_au`、`impulse_A_over_c` です。擬ポテンシャルが1種ならSHA文字列、複数ならDFT設定順のリストです。実入力と違う値や、この実行処理では確認できないキーを指定した場合は、GSを始める前に案内します。独自の観測量や条件は独自の実行関数を接続できます。

gs_sourceを省く汎用APIは試験ごとにGSと応答を続けて計算します。これは人間の確認を挟む研究手順の入口ではありません。保存GSを暗黙に検索・変換しません。同条件の保存GSがある場合は、既存のGS読み込みを利用する実行関数を渡して再利用してください。一般のHSE・SOC・分子の計算をこの入口が新たに対応させるわけではなく、選択したGS→TDDFT処理の対応条件が適用されます。

## 結果を図で判断する

```python
from salmonpy.convergence import write_convergence_report
# reportはrun_dt_scan / run_current_grid_scan / run_current_k_scanの結果です。
# MPIでは結果を報告するランクだけから呼びます。
output = write_convergence_report(report, "NEW_FIGURE_DIRECTORY")
```

計算済みの電流3成分の重ね描き `currents.png`、隣接条件の誤差 `current-errors.png`、実測電子数の変化 `electron-number.png` を保存します。`report.json` は元の結果、`trials.csv` は試験条件・成否・誤差の表、`summary.json` は描画状況と不明値を保持した一覧です。未測定・ゼロ基準で相対誤差を定義できない値はnullのまま残し、破綻した試験をゼロ誤差として描きません。図は保存された統計値を表示するだけで、収束判定の再計算や計算の再実行は行いません。

Matplotlibは描画時だけ必要です。未導入・描画失敗は警告し、JSON／CSVを保存した状態で返します。既存の出力先は上書きしません。図と試験条件・暫定結果・目的の観測量を合わせて利用者に示し、物理的な採用判断は利用者に委ねます。


## 外部JSONで操作する計算例

`tddft_convergence` の `mode` は `dt`・`grid`・`k` です。まず入力を書き出して編集します。構造（セルはBohr）・PPとSHA・Nr/Nk・XC・SCF混合と閾値・MPI分割・励起・時間長・dt段階数・比較許容値をJSONから指定します。PPのローカルパスは入力JSONの場所が基準です。`example_file` は同梱Siデータの明示選択です。ダウンロード・コンパイルはしません。

`--prepare` は新しい計画ファイルを保存して終了し、MPI・計算ライブラリを読み込まず、GS／RTも開始しません。`--run --build ... --output ...` の明示指定だけが計算を実行します。MPIランク数はJSONの5因子分割に合わせ、スレッド数はジョブの環境変数で指定します。上の2ランク例は既定入力用です。確認後に計算用の割当内で実行し、準備完了から自動実行へは進みません。

Si既定値のNr=12³・Nk=2³・0.2 fsは接続確認用であり、物理的な収束値ではありません。gridモードには確認済み半径のレコードが必要です。KY Siから半径を推測しません。kモードは `dt_scan.initial_dt` を固定して1回のdt試験を使い、`levels` はdt/gridモードに適用します。computeでは格子・NkごとにGSをメモリ内で計算し、savedでは指定した対応GSを読みます。この例では波動関数・密度・GS再開アーカイブを保存しません。XC／MPIの組合せは選択する計算ライブラリの対応範囲に従います。

結果と図は報告ランクがNEW_OUTPUT/reportへ保存します。描画失敗は計算失敗と区別し、ファイルの存在だけで成功とせず、失敗・暫定・未解決の試験も確認します。

dt試験の電流の補助判定は `atol + rtol * abs(reference)` による点ごとの比較です。誤差図のピーク規格化最大差とは異なり、ゼロ交差付近で判定が厳しくなる場合があります。図の小さな値だけで採用せず、CSVの判定と絶対許容値の必要性も確認します。格子／Nkの相対RMS判定とは区別します。

## 実行時間とメモリの実測

dt試験ごとの `resources.elapsed_seconds` は、状態の準備・伝播・観測・比較・解放を含む実測時間です。GS用の実行関数は `gs_elapsed_seconds` と、GSから解放までの総時間も返します。`process_peak_rss_bytes` は**そのプロセスが起動してからの最大RSS**です。試験単独の増分・現在値・全ランクの同時最大値ではなく、子プロセスも含みません。測れない環境ではnullと理由を残し、試験失敗やゼロメモリにはしません。

実行例は最後に一度だけMPIランク別の記録を集め、`resources_by_rank` に保存します。時間更新ごとの通信は追加しません。`resource_environment` にOS・計算ライブラリSHA・電子数／状態数・MPI分割・スレッド環境を記録します。各ランクの最大RSSを足して、ジョブの実測同時最大値と呼ばないでください。報告ランクだけが図・JSON／CSVを保存します。

これらは同じ環境・条件で次の計画を立てる基準点です。別の格子・k点・汎関数・計算機での所要量は推定または不明として区別し、値を単純転用しません。この記録追加だけで資源予測や予算制限を実装したわけではありません。

## 保存済み・保持中のGSを明示的に再利用する

`gs_response_evaluator` の `gs_source` に、試験ごとのGSを返すコンテキストマネージャーの作成関数を渡せます。指定した場合、実行処理はSCFを呼ばず、見つからない／不一致でもSCFへ自動的に切り替えません。候補を探して採用する判断は利用者が行います。

```python
from contextlib import contextmanager, nullcontext
from salmonpy.convergence import gs_response_evaluator

# 保持中のGSを借りる：元のGSはこの処理では閉じません。
evaluate = gs_response_evaluator(
    session, calculation, dt_plan,
    gs_source=lambda trial, expected: nullcontext(existing_gs),
)

# 保存GSを明示的に読む：対応する格子・Nkの保存先を利用者が指定します。
@contextmanager
def saved_source(trial, expected):
    key = (tuple(expected.grid), tuple(expected.kmesh))
    directory = saved_directories[key]  # 見つからなければエラー。SCFへの切替なし。
    gs = session.load(directory, input_file="gs.inp", material_id=trial["material_id"])
    try:
        yield gs
    finally:
        gs.close()

# evaluate = gs_response_evaluator(session, calculation, dt_plan, gs_source=saved_source)
```

読み出しは `session.load` の対応条件に従います。物質ID・格子・Nk・セル・原子配置・XC・電子数／状態数・PP等を照合してから独立したTDDFT状態を作ります。元のDFT設定を持つGSはその設定を、ファイル読込みGSは捕捉した入力宣言・参照データのハッシュを照合します。後者には `f90nml` が必要です。電子温度や対称性の宣言も確認します。入力が同じことは、由来不明のバイナリの物理的正当性の証明にはなりません。

異なる単位表現・補助ファイル・不十分な宣言など、この照合で同一性を確認できないGSは、独自の実行関数で明示的に扱います。暗黙の補間や互換変換はしません。未収束／収束状況不明のGSから進む場合は確認後に `allow_unconverged=True` を明示し、結果を暫定とします。MPIでは提供元GSのコミュニケータ内で照合エラーを合意し、他ランクを状態照会待ちに残さないようにします。自作の読込み関数自体の通信・寿命管理は提供側の責任です。

資源記録には `evaluator_started_scf=False` と読込み準備時間を残し、SCF時間は0ではなくnullにします。CLIでも `gs_source.mode` で明示選択できます。保存先の自動探索はしません。

保存先が通常のDFT出力なら、既存の `gs.inp` を `input_file="gs.inp"` として指定できます。RT用入力を新しく元フォルダへ書く必要はありません。参照用のシンボリックリンク構成ではなく、GS本体・入力・PPが入った実体フォルダを明示します。今回の実検証では16³・Nk=2³の既存Si GSを独立に2回読み、SCF呼出し禁止の状態で電流・電子数・判定が完全一致し、元ファイルのSHA256も前後で一致しました。新しいGSファイルや波動関数のコピーは作成していません。

## JSONから保存GSを選ぶ

この研究手順では、別段階のGS保存・残差図・人間の確認後に、次の保存GS指定を使います。汎用APIのcomputeモードはGSと応答を続けるため、この確認を省く入口には使いません。

```json
"gs_source": {
  "mode": "saved",
  "entries": [
    {
      "grid": [16, 16, 16],
      "kmesh": [2, 2, 2],
      "directory": "PATH_TO_ACTUAL_GS_DIRECTORY",
      "input_file": "gs.inp"
    }
  ]
}
```

`directory` の相対パスは入力JSONの場所が基準です。格子・Nkごとに対応する保存GSを列挙します。共通のセル・原子配置・PP・XC等は実行時に照合します。同じキーを二重に指定しません。

`--prepare` は対応表と `missing_trial_sources` を書き、GSデータを開きません。ファイルの存在や互換性の確認済みという意味ではなく、`saved_data_opened`／`compatibility_checked` はfalseです。実行可能な候補が一つもない場合は、`--run` がMPIを始める前に入力不足を告知します。一部だけ未指定の場合は用意した範囲を進め、必要になった未指定試験は `runtime_failure` として残します。未指定部分を飛び越えて隣接比較をしたり、ゼロ誤差にしたりはしません。早く収束して不要になった候補の未指定だけで実行全体を禁止しません。

保存GSの不足・不一致を理由にSCFへ自動で切り替えることはありません。宣言した実フォルダ内のファイルが欠ける／互換性を検証できない場合は、既存loaderの入力エラーを確認して修正します。再計算が必要ならユーザーがcomputeを選び直します。収束状況が不明なGSの暫定利用は、確認後に `allow_unconverged=true` を明示します。

実SiではこのCLI経路とPythonの読込み経路で電流・電子数・判定が完全一致しました。元GSのSHA256は不変で、SCFは呼んでいません。これは読込みと接続の確認で、物理的収束の保証ではありません。

## 計画形式の検査と診断の意味

格子・dt・Nkの計画は、それぞれ`plan_grid_scan`・`plan_dt_scan`・`plan_k_scan`で作成するか、文書化した外部JSONの準備入口を使います。計画作成では計算を開始しません。実行入口は異なる計画形式を、状態生成や試験関数の呼出し前に拒否します。ただし、同じ形式名を付けた手作業の辞書の全項目を検査する汎用JSON検証器ではありません。設定を変更した場合は計画を作り直して内容を確認してください。

k点比較は、試験関数が返すk点・固定条件・物質・選択dt・電流の時間範囲を照合します。これは申告と比較データの整合性の確認です。自作の試験関数や状態生成関数が、指定したGS・波形・時刻原点で本当に計算したかは、その実装と保存記録でも確認します。判定値の変更だけで物理的収束を証明するものではありません。

電子数の目安超過は有限な試験を中断する条件ではなく、結果に残す診断です。数値破綻はその試験を止めて原因を保持し、資源計測や後片付けの失敗とは分けます。未解決・暫定・未収束をゼロ誤差へ置き換えず、比較図と条件を利用者へ示してください。

k点レポートでは、同じ保存電流からスペクトル重ね図（線形／対数）と複素配列も生成します。共通の時間範囲・窓・角周波数範囲を記録します。時間格子が異なる場合やデータが不足する場合は、補間やゼロの曲線で補わず未作成理由を示します。
