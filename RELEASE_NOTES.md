# SALMONpy 0.1.0a13 · Alpha candidate

- Added TF/SF plane waves on uniform and coordinate grids and vacuum-reference checks for incident fields. Existing sheet sources remain available.
- Added direct CG ground-state support and reduced repeated work in field updates, material response and MPI exchanges.
- Research plans can bind approved actions to evidence and attempt limits. Scheduler capacity warnings do not authorize execution.
- Linux now rechecks cloned checkpoint history bytes even if timestamps match. This can increase read I/O for long histories.
- 通常・座標格子にTF/SF平面波源と入射場の真空参照検査を追加しました。従来の面電流源も利用できます。
- 基底状態の直接CG法に対応し、場の更新・物質応答・MPI通信の重複処理を削減しました。
- 研究計画で承認済み操作の必須証拠と回数上限を指定できます。スケジューラの資源警告は実行許可を与えません。
- Linuxでは時刻情報が一致しても複製したcheckpoint履歴を再照合します。長い履歴では読み取り量が増える場合があります。

## SALMONpy 0.1.0a12

- Added a bilingual package description, project links and license metadata.
- The installed tutorial uses `salmonpy.tutorials.thin_film`. Use the a11 wheel for a11 records. Replay requires a matching package version.
- 日英の配布説明、プロジェクトへのリンク、ライセンス情報を追加しました。
- wheelの薄膜モジュール名を `salmonpy.tutorials.thin_film` に変更しました。再現には同じ版が必要です。a11の記録にはa11のwheelを使ってください。

# SALMONpy 0.1.0a11 · Alpha

## English

- Install a CPython 3.12 wheel on Linux x86_64 (glibc 2.35+), Windows x64 or macOS 26 Apple Silicon. See [Installation](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/salmonpy/WHEEL.en.md). NumPy is required. The Si workflow also installs ASE and f90nml.
- Use the matching, unchanged 0.1.0a10 outer runtime ZIP. The Linux and Windows registrations are new. The Mac inner archive retains its a9 build identifier. Verify SHA256SUMS before installation.
- Separate clean runners passed LD/SBE quickstart and all three single-rank Si regressions on Ubuntu 22.04, Windows Server 2022 and macOS 26. The largest absolute GS and current discrepancies were 1.43e-14 Ha and 1.18e-17 a.u. or less. This regression does not establish physical convergence.
- The [slab tutorial](tutorials/thin-film/README.en.md) is included in the wheel. Use salmonpy.check for preflight and replay the saved run-input.json in a fresh directory. The modified synthetic film was reproduced on Apple Silicon, emulated Linux x86_64 and Windows Server 2022. No solver or reference changes.
- Retain [notices](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/NOTICE), [third-party terms](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/LICENSE.THIRD-PARTY) and separate wheel and runtime source kits. Cite this version using [CITATION.cff](CITATION.cff).

## 日本語

- CPython 3.12用wheelはLinux x86_64（glibc 2.35以上）、Windows x64、macOS 26 Apple Silicon向けです。[導入手順](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/salmonpy/WHEEL.md)を参照してください。NumPyを使用し、Siの手順ではASEとf90nmlも導入します。
- 同じOSの0.1.0a10外側ZIPを変更せず使います。Linux・Windows用を新規登録し、Macの内側ZIPはa9のビルド識別情報を維持しました。導入前にSHA256SUMSと照合してください。
- Ubuntu 22.04、Windows Server 2022、macOS 26の独立環境でLD/SBE quickstartと単一ランクSiの3例に合格。GS・電流の最大絶対差は各1.43e-14 Ha以下、1.18e-17原子単位以下です。物理的な収束とは別の回帰試験です。
- [薄膜例](tutorials/thin-film/README.md)をwheelに同梱しました。salmonpy.checkで起動前に診断し、保存したrun-input.jsonから新しい作業領域で入力を復元できます。変更した合成薄膜の結果をApple Silicon、Linux x86_64（エミュレーション）、Windows Server 2022で再現しました。ソルバーと参照値の変更はありません。
- [謝辞](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/NOTICE)、[第三者条件](https://github.com/SALMON-TDDFT/SALMONpy/blob/v0.1.0a11/LICENSE.THIRD-PARTY)、wheel用とランタイム用の対応ソースを保持してください。引用は[CITATION.cff](CITATION.cff)を参照してください。
