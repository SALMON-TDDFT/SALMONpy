# 分子・ナノ構造の計算入力 / Molecular nanostructure inputs

`molecular-feedback-gold-800nm.json` または `molecular-feedback-drude.json` と、参照先JSONをまとめてコピーしてください。計算条件はJSONで設定します。Pythonの編集は不要です。`molecular-runtime.example.json` は `runtime.json` にコピーし、手元のライブラリ・既存GSの場所を指定します。

Copy either main input together with its referenced JSON files. Edit conditions in JSON; copy the runtime template and supply local library/GS paths. Preparation does not start propagation.

使い方と全項目 / Complete instructions:
- [日本語](../../salmonpy/FDTD_MATERIALS.md#molecular-feedback-mpi8)
- [English](../../salmonpy/FDTD_MATERIALS.en.md#molecular-feedback-mpi8)

メイン入力の変更後は新しい出力フォルダへprepareしてください。描画だけ変更する場合はrenderの `--render-input` に外部JSONを指定でき、再計算は不要です。
