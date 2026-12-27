# Si入門例：基底状態から電流へ

[English](SI_INTRO.en.md)

固定Si入力でSCFを計算し、A/cで駆動した21時刻の電荷電流を期待値と比べます。

## 必要な配布物

- OS・CPU・Python版に合う、更新済みSALMONpy wheel。Python依存はNumPyです。
- `provenance.json` の現在の `runtime_artifacts` に登録された外側ZIP。

この入門例には対応するApple Silicon用ZIPが必要です。Apple Silicon（macOS 26以降・単一ランク）用の[Siランタイム](https://github.com/SALMON-TDDFT/SALMONpy/releases/download/v0.1.0a10/salmonpy-runtime-macos-arm64-0.1.0a10.zip)を使用します。`runtime_artifacts`に登録されたファイル名・ハッシュと環境条件を確認します。対応ZIPがない場合は、まずwheelだけの[LD/SBEテスト](README.md)を使えます。

Intel Mac・Linuxでこの入門例を使うには、対応する検証済み配布物が必要です。Windows用のDFT/TDDFT配布物は提供していません。

## 導入・準備・実行

SALMONpy 0.1.0a10を使用します。内側ZIPの0.1.0a9は作成時の版です。0.1.0a9の入門例ではこのZIPを読み込めません。macOS 26.7.3の1スレッドで検証しました。実行ファイルはアドホック署名で、Appleの公証は受けていません。

SHA256 (ZIP) `480474ac180e1a95f6bb5c29945fddc58b259c6db001b15c37483f63b42801ec`

```sh
python -m pip install --only-binary=:all: ./SALMONPY_WHEEL.whl
python -m salmonpy.quickstart
python -m salmonpy.examples.si_intro prepare new-si --runtime-artifact salmonpy-runtime-macos-arm64-0.1.0a10.zip
python -m salmonpy.examples.si_intro run new-si --threads 1 --memory-budget-gib 4
```

仮名のwheelを受け取った実ファイル名に置き換えます。外側ZIPは自動展開せず、そのまま渡します。`prepare` はZIP・実行ファイル・依存ライブラリ・入力を検査して配置するだけで、計算を始めません。管理ノードでここまで実行し、`run` は割当済み計算資源で実行します。暗黙の通信・ビルドはありません。既存フォルダを上書きしません。

`--threads` は1〜4。メモリ4 GiBはジョブ全体の申告予算で、OSによるハード上限ではありません。計測不能を計算失敗とは扱わず、未計測値で予算内とも判定しません。

## 確認する結果

`new-si/result/report.json` の `calculation` と `validation` が共に `passed` なら成功です。資源計測は `resources` で別に報告します。

- GSと再開データ：`result/gs/`、ログ：`result/gs/native/stdout.log`
- 電流：`result/current.csv`、`result/current.npz`、応答アーカイブ：`result/rt/`
- CSV列：`time_au,Ac_x_au,Ac_y_au,Ac_z_au,j_x_au,j_y_au,j_z_au`

原子単位の**電荷電流密度j**です。ソルバーの電子物質電流Jとは `J = -j` の関係で、返値を再度反転しません。

期待GSエネルギーは約−31.7465390575 Hartree。エネルギー絶対誤差1e−7 Hartree、電流各成分は `atol=1e-9, rtol=1e-5`、時刻は丸め誤差だけを許します。反復数は診断値で完全一致を要求しません。端点A/cで評価した非局所射影子に合わせて電流の参照値を更新しました。Apple SiliconではSCFが54反復で収束し、エネルギー差はゼロ、提供されたLinux参照値との全21時刻の電流差は最大9.83e−18 a.u.でした。

## この例が検証する範囲

立方Si 8原子、セル長10.26 bohr、32電子・32状態、16³格子、2³ k点、PZ、SCF基準1e−10です。dt=0.02 a.u.で20ステップ（0.4 a.u.）だけ進めます。これは導入・接続の確認で、実際のレーザーパルスや収束した光学物性ではありません。

次の実計算では波形を数周期、観測を目的に必要な時間へ伸ばし、[収束診断](CONVERGENCE.md)で格子・k点・dtを調べます。格子はdtを収束させた電流の相対RMS差5%をスクリーニング基準とし、dtは電子数減少率1e−5を目安にします。誘電率や高次高調波の精度保証とは区別します。

擬ポテンシャルは既にwheel内に同梱されています。個別取得や他の参照データの準備は[擬ポテンシャル取得](PSEUDOPOTENTIALS.md)を参照してください。

固定入門例の `input.json` と `preparation.json` は、同梱の条件をそのまま使った再現確認用です。準備記録の形式・完了状態・入力の目録・計算プログラムが一致しなければGS計算前に拒否します。任意のSi計算条件をこの固定例へ上書きして実行する入口ではありません。条件を変えて研究計算へ進む場合は、通常のDFT／TDDFT入口と格子・dt・k点の収束確認を使います。入門例の一致を光学物性の収束と解釈しません。
