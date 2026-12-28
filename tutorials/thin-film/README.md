# 真空中の単層薄膜を検証する

[English](README.en.md) · [導入](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a12/salmonpy/WHEEL.md)

無限に広い等方性薄膜に垂直入射する平面波を扱います。合成した単一極のLorentz–Drude（LD）応答です。実材料の光学定数ではありません。

## 1. 同じ入力で比較する

CPython 3.12の仮想環境でa12 wheelを導入し、上記の手順の `prepare` まで実行します。Siの計算は不要です。下記はソースのルートで実行します。intro/runtime は準備した実際の場所に置き換えます。各出力先は新しい名前にしてください。

```sh
python -m pip install matplotlib pillow
python -I tutorials/thin-film/film.py intro/runtime tutorials/thin-film/film.json trial
python -I tutorials/thin-film/film.py intro/runtime tutorials/thin-film/film.json timing --benchmark
```

最初のコマンドで描画用パッケージを導入します。通常実行と速度測定はそれぞれ5条件×真空・薄膜の10実行です。単一ランク、1スレッドで、各実行の上限は600秒です。速度測定は観測点を2点に固定し描画を省きます。comparison.jsonのfilm_s、vacuum_sは起動・入出力を含む秒数です。速度比較では同じ機種・入力・観測数で複数回測ってください。

## 2. 自分の膜に置き換える

film.jsonをコピーし、1項目ずつ変更します。

|項目|既定|変更例|
|---|---:|---:|
|thickness_nm（膜厚）|120|160|
|material（modelsのキー）|demo|weak|
|wavelength_nm（真空波長）|600|700|
|pulse_fs（A/cのcos²包絡線全幅、半値幅ではない）|8|10|

modelsに独自のキーを追加できます。plasma_eV、resonance_eV、damping_eVはすべて正のエネルギーで、強度と高周波比誘電率は1です。複数極、自由電子極、異方性、斜入射にはこの例をそのまま使えません。波長帯全体でフィットの有効性を確認してください。

## 3. 図と誤差を読む

x方向に±1200 nm、両端PML、横方向4×4セル周期。膜中心は0、光源は−900 nmで+x伝播、z偏光、振幅指定0.0001原子単位です。前後の約±400 nmで4 stepごとに観測します。膜厚の半分と主要位置は各格子幅で割り切る必要があります。時間刻みは3次元の真空CFL制限内にします。既定は36 fsまでで、材料を変更したら遅い減衰・多重反射に合わせて時間窓を延ばし、結果の安定性を確認します。

前方の薄膜ありEzから真空Ezを引き、複素フーリエ変換後に同じ位置の真空成分で割り絶対値の二乗をRとします。後方は差し引かずに同じ手順でTを得ます。A=1−R−Tは残差で、独立した吸収測定ではありません。真空信号が各ポートの走査帯域最大振幅の10%以上となる全条件共通点を採用します。弱信号、有限時間、境界反射の影響に注意し、負値を切り捨てません。

- spectra.pngとspectrum-*.csvで連続LD誘電率から独立に計算した伝達行列と比較します。上段は最細条件、下段は各波長でR・T・Aの絶対差の最大値です。
- fields.pngとfields.gifは5 nm・0.008 fs条件のEz・Hyのx方向線断面です。帯は薄膜です。ネイティブ出力の観測時刻を使います。瞬時のエネルギー流束ではありません。
- comparison.jsonのchangeは前の条件からの最大変化です。0〜2は刻み0.008 fs固定、格子20→10→5 nm。2〜4は格子5 nm固定、刻み0.008→0.004→0.002 fsです。input.json、version.json、各npz、各実行ディレクトリも保存します。

Apple Siliconでの既定例では600 nmで最細条件のR/T/Aは0.169724/0.734478/0.095798、伝達行列は0.169511/0.734767/0.095722です。420〜780 nmでの最大絶対差は0.002025未満。時間刻みだけを縮めても空間離散化などの差は残ります。これは既定入力の回帰値です。

## 4. 実行記録からの再現

元のrun-input.jsonだけをreceivedに置き、作成者が別途記録したファイル全体のSHA256を使います。対応wheelと検証済みランタイムを導入してから次を実行します。

```sh
python -I -m salmonpy.tutorials.thin_film.replay received intro/runtime recovered.json --sha256 TRUSTED_SHA256
python -I -m salmonpy.tutorials.thin_film.film intro/runtime recovered.json repeated
```

1行目は照合と新規入力作成だけです。出力のbenchmarkがtrueなら2行目に --benchmark を追加します。既定ではドライバー、SALMONpy、Python、NumPy、実行ファイルの一致を求めます。別OSなどで再現する場合に限り1行目に --portable を追加すると、登録済み実行ファイル間での切り替えとPython・NumPyの版の違いを許します。元の記録は変わりません。入力JSONの書式に依存しないinput_sha256、観測時刻とE/H、各spectrum CSVの波長とR/T/Aを比較してください。異なる環境でのビット一致は保証しません。
