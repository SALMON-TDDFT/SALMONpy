# 研究の入力・比較案・監査をまとめる

`python -m salmonpy.research`は、研究フォルダへ導入版のSkill、比較提案、
入力のコピー、静的監査の結果を保存する入口です。計算プログラムを起動しません。
**準備と、チャット返信・端末での操作者による確認申告の記録に対応します。人間由来を検証するホスト連携と計算実行は未接続です。**
`execute`はエラーで終了します。監査成功・表示記録・手動申告はいずれも計算の実行許可ではありません。

研究の計算段階では、これが入口です。手順はSkillの「Research stages go through the harness」、
停止と確認の規則はSkillの「Mandatory stops」に従います。このページは各命令と記録の仕様を説明します。

## 準備

使用するPython環境で、まずSkill全文と目的のWorkflowを読みます。
この機能がSkillをコピーしたことは、AIが読んだ証明にはなりません。

```sh
python -m salmonpy.research prepare NEW_RESEARCH --task research_crystal_workflow --purpose "調べたい観測量と比較目的" --lang ja
python -m salmonpy.manual --task research_crystal_workflow --lang ja
```

ほかのタスクは`research_gs_workflow`、`research_optical_fdtd_workflow`、
`research_mixed_workflow`、`research_molecular_workflow`です。
5つのWorkflowの準備を案内しますが、その計算経路を実行する機能ではありません。
研究フォルダには、Skill、選んだWorkflow（`workflow.md`）、手順の`README.md`、記入用の`comparison-plan.md`・
`progress.md`・`site.md`、未採用の入力ひな型（`inputs/`）と研究記録`research.json`を置きます。
新しいフォルダを指定し、既存の研究を上書きしません。同じ研究では既存のフォルダを再利用します。
以前の`skill prepare`サブコマンドはこの命令に統合し、削除しました。

## 入力と比較提案

利用するJSON入力と、必要ならPythonコードを用意します。比較提案は別のJSONに記します。
次は形式の説明用であり、採用済みの計算条件ではありません。

```json
{
  "conditions": {"description": "物質、格子、波形、時間刻み等の具体的条件"},
  "cases": ["比較する計算の識別名"],
  "resources": {"description": "許可する並列数、メモリ、時間とその根拠"},
  "endpoint": "保存するものと、一旦終了する段階",
  "comparison": {
    "accuracy": {
      "fixed_and_changed": "固定条件と変更条件",
      "benefits": "精度上の利点",
      "risks": "欠点や残る誤差",
      "applicability": "適用できる条件",
      "cost": {"kind": "unknown", "basis": "未計測の理由と確認方法", "source": "根拠資料または未取得"},
      "figures": [{"quantity": "観測量", "x": "横軸", "y": "縦軸", "reference": "比較対象"}],
      "criteria": {"status": "undecided", "description": "人間に提案する判定基準"}
    },
    "lower_cost": {
      "status": "not_applicable",
      "reason": "軽量化案が不適切なら、その具体的な理由",
      "applicability": "この判断の対象範囲",
      "uncertainty": "未確認の点"
    }
  }
}
```

通常の軽量化案は`accuracy`と同じ欄を持たせます。費用の`kind`は
`measured`／`estimated`／`unknown`、判定基準の`status`は
`proposed`／`accepted`／`undecided`です。`accepted`は提案者が記す説明であり、
人間の採用を検証した記録ではありません。空欄を定型文で埋めても内容の妥当性は保証されません。
現段階では比較の省略を人間から受け取る機能も未接続です。

```sh
python -m salmonpy.research propose NEW_RESEARCH --plan comparison.json --inputs input.json --code calculation.py
python -m salmonpy.research inspect NEW_RESEARCH
python -m salmonpy.research display NEW_RESEARCH
python -m salmonpy.research status NEW_RESEARCH
```

`plan-attempt`で直接予約した場合、Codexでは同じ会話で他の確認条件も満たしたときだけ
`launch_or_release`を案内します。台帳には`CODEX_THREAD_ID`のSHA256を記録します。
会話IDが不明・変更済みの場合や旧記録では、人間が起動の有無を照合してください。
Claude Code（`CLAUDECODE`あり）で直接予約した段階は、確認済みでも人間が起動・記録します。
提案に例として `"launch_argv":{"reference":{"initial":["/path/to/launcher","input.json"]}}`
のようにケース別・試行種別別の引数列を含めて表示し、確認してください。
`launch_and_record` の `command` は人間用です。起動済みなら繰り返さず、不明なら停止します。
コマンドが空なら確認済み手順を参照し、推測で補いません。開始を確認したら同じ予約の
`record_started_command` の REF を証拠に置換して実行し、終了時にも人間が `record-attempt`
で結果を記録します。`not_started` は実際に未起動のまま取り消す場合だけです。
GS専用フォルダでは完了後に `gs-record` へ進み、採用判断の前に停止します。

指定する `launch_argv` は、宣言済みケース名から試行種別（`initial`、`resume`、`retry`）を経て
表示可能な文字列の配列を指す空でない辞書です。先頭には空白だけでない実行名が必要です。
確認直前に指定したコマンドを省略せず表示します。固定した `runtime.executable` の正規化済み絶対パスを
そのまま指定すると直接一致、mpiexec、mpiexec.hydra、mpirun、srun、orterun の引数にあると
引数一致を表示します。その他は「照合なし」です。PATH は検索せず、ランチャーが実際に何を
起動するかは保証しません。固定ファイルの変更は引き続き確認を妨げます。

結晶フォルダでGSを含む場合は提案または `conditions` に `"stage":"gs"` または
`"stages":["gs","response"]` と明記してください。このとき `propose` は `gs-record`
を利用できない旨を警告します。説明文からは推定しません。採用を伴うGS段階は別の
`research_gs_workflow` フォルダで準備してください。

`status`の`summary`は、記録から次の一手を短くまとめた助言用の欄です（`advisory: true`）。
最新の提案のID・SHA256・監査状態・比較案の欠落（`latest_proposal`）、表示中の内容が最新か（`displayed_current`）、
確認の有無、未解決の試行、GS保存ごとの状態と申告の有無（`gs_saves`）、注意事項（`attention`）、
次の操作`next_actions`（`actor`は`ai`か`human`、`action`、コマンド例、理由）を返します。
未解決の試行と採用待ちのGSを最優先し、その後はpropose → inspect → display → record-chat / accept → plan-attempt --confirmedの順に、
最初に欠けている記録を示します。`human`の操作（`accept`・`gs-declare`・試行の照合）はAIが実行しません。
この欄は何も検査・強制しません。確認・予約・記録の可否は各コマンドが判定し、停止の規則はSkillの「Mandatory stops」に従います。
コピーした研究フォルダでは元のフォルダを使うよう示すだけです。
予約済みでも、現行の表示・確認がそろうまで起動は案内しません。古い表示資料に紐付く予約は人間が照合します。
GSの保存記録・確認申告や試行の照合が残っている間も、未開始ケースの起動案内は保留します。旧提案に保存したGSの未確認分も、元の提案ID・SHA256を使って案内します。確認申告はGSの採用や実行の許可を意味しません。
`solver_started` はハーネス自身の起動有無を示し、外部ソルバーの状態は台帳と実際の実行記録を照合して確認します。

Pythonコードを使わない場合は`--code`を省きます。`propose`は指定したファイルだけを
新しい提案ごとにコピーし、そのハッシュを保存します。元ファイルの変更はコピーへ伝わりません。
提案を変更する場合は再度`propose`して監査します。古い提案は保持します。

入力JSON以外のファイルは次の2通りで固定できます。どちらも繰り返し指定できます。

```sh
python -m salmonpy.research propose NEW_RESEARCH --plan comparison.json --inputs input.json --file Si_rps.dat --file structure.cif --pin /scratch/gs/ground-state.json
```

- `--file PATH`：擬ポテンシャル・構造・独自形式の入力などを提案の`files/`へコピーし、ハッシュを記録します。同じファイル名や隠しファイルは拒否します。
- `--pin PATH`：大きなファイルをコピーせず、解決済みのパス・バイト数・SHA256で固定します。保存GSは`ground-state.json`や`manifest.json`のように、中身のハッシュを持つ目録ファイルを固定します。`inspect`・`display`・`accept`のたびに照合し、変わっていれば監査は失敗し、表示は拒否されます。その場合は提案し直します。

`--inputs`・`--code`・`--file`の少なくとも一つが必要です。`--inputs`を省いた独自形式だけの提案も、
`--file`の内容は監査せず「未検査」として扱い、表示と確認まで進めます。確認資料には`files`と`pins`が表示され、
ケースの照合キーにも含まれるので、内容の違うファイルは別のケースとして数えます。
固定するのは列挙したファイルだけで、計算が読むほかのファイルは固定も検査もしません。

#### 実行ファイルの用意を計画に書く

SALMONなどの実行ファイルを起動する段階では、計画JSONに`runtime`を書きます。形は次の二つだけで、
ほかの形は`propose`が拒否し、提案を記録しません（検査：`research._check_runtime`）。

- `{"executable": "/path/to/salmon"}`：同じファイルを`--pin`でも固定します。固定していなければ拒否します。
  固定したので、ファイルが変わったり消えたりすれば`display`と`plan-attempt`は拒否されます。
- `{"status": "unavailable", "reason": "まだビルドしていない。ビルドは人間が後で判断する"}`：まだ用意がないことを記録します。
  表示資料の`launch_blockers`に`runtime_unavailable`が入り、`plan-attempt`は予約を拒否します。
  `status`の要約は確認の代わりに、人間が実行ファイルを用意する（`provide_runtime`）を次の操作に示します。
  用意できたら、`runtime.executable`と`--pin`を付けて提案し直します。提案が変わるので、確認もし直します。

`runtime`を書かない計画は従来どおりで、実行ファイルの有無は検査しません。実行ファイルの監査
（`python -m salmonpy.runtime check-input`など）は別に行います。

`inspect`は`preparation.check_job`でPythonの構文・直接のMPI分岐・明示的なGSコンテキストと
JSONの構文・有限値を静的検査します。依存ファイル・構造・計算プログラムの機能・
保存GSの互換性を監査しません。動的参照も推測しません。必要な専用監査は
[入力準備](PREPARATION.md)と該当Workflowから選びます。
検査器の識別にはPythonの実装名とメジャー・マイナー版、監査前後に読み込まれたSALMONpyの
ソース、同梱の光学材料・擬ポテンシャル目録のハッシュを使います。パッチ版は除外します。
再監査時には `reaudit.changes` に変更前後の項目を示します。対象、検査内容、エラー、
未検査事項、助言などが同等なら、元の確認資料を保ち、`reaudit_links` に新しい監査への参照を追記します。
内容が変わると以前の確認は使えません。監査が古い場合も、既存結果の報告には監査状態を併記できます。

`display`は比較説明の不足、監査失敗・古い監査、コピーの改変を検出します。
成功時は正確な提案と監査の識別を含む表示用データを返します。
これは画面表示・読了・承認のホスト側確認ではありません。
`not_checked`を読んで、未確認事項とともに人間へ提示してください。
科学的な収束、費用、判定基準の正しさは自動判定しません。

## 通常の計算をチャットで確認する

Codexでスレッド識別子を利用できる場合、`display` 後の `status` の
`summary.next_actions` に `confirm_in_chat` が出たら、提案内容と `reply` の行を人間に提示します。
人間が同じ会話でその行だけを返信した場合に限り、AIは実際の返信を
`python -m salmonpy.research record-chat DIR --reply "EXACT_REPLY"` で記録します。
提案・入力・監査内容・確認待ちの試行一覧が変わった場合は再表示し、新しい返信を待ちます。
再表示でチャット・端末双方の計算確認は失効します。確認後は `current_chat_confirmation` と次の操作を確認し、
`plan-attempt --confirmed` で予約します。新規予約の `reservation_created=true` を確認し、再送時は起動しません。
通常の `plan-attempt` は試算用です。
転記は本人認証ではなく、記録だけでは計算は始まりません。端末確認が必要な場合は以下の手順を使います。
自動Slurm投入には端末確認が必要です。GS採用はRUNと別に申告します。

未解決の試行、記録前のGS、保存失敗、採用待ちは旧提案分も確認します。回数枠は引き続き現提案のケースに対して集計します。
標準では人間の明示返信を転記し、本人性の検証は行いません。AIによる自己承認を技術的には防げません。
提案JSONの最上位で `"require_host_receipt": true` を指定すると、チャット確認には独立ホストの返信記録が必須です。
発行元は同梱されません。必須の証跡が得られないときは人間自身が端末で確認します。
チャット・端末のどちらも、予約の `confirmation_method` と `confirmation_id` が現在の確認と一致する場合だけ起動を案内します。
作業フォルダ内のファイルは返信の証明に使えません。発行元の仕様は[英語版](RESEARCH_HARNESS.en.md#host-receipt-contract)を参照してください。

## GS保存失敗の解決

旧提案も含め、`status` の `resolve_gs_save` で提案・試行・失敗IDを照合し、エラーを示して利用者に選択と理由を確認します。
`retry-save` は保存の再試行を希望する記録で、新しい `gs-record` を待ちます。SCFや保存は起動しません。
`discard` は失敗を解決済みにし、`stop` は対象提案を中止します。再開には新しい提案が必要です。
実行中ジョブの停止、ファイルの削除、試行枠の返却、GSの採用は行いません。
解決後は現在の提案を再表示して確認を取り直します。再保存に成功したGSは本人の採用申告を待ちます。

利用者に `reply_prefixes` の3候補を示し、選んだ接頭辞に理由を1行で続けて同じ会話で返信してもらいます。
返信全文を引用して1引数として渡し、理由もそのまま指定します。AIによる返信の生成は禁止です。
台帳更新後は再確認し、会話IDが不明なら停止します。転記は本人認証や実行許可、GS採用申告を兼ねません。

## 保存GSのチャット採用

同一のCodex会話で status の gs-declare 項目にある gs-chat-display を実行し、保存条件・収束図・保存先・binding.reply を本人に示します。
本人が新たにその ADOPT GS 行だけを返信したら、gs-record-chat の EXACT_REPLY を実際の返信で引用置換します。
一括採用の過去発言を転用せず、保存ごとに確認します。表示後に台帳が変われば再表示します。
current_gs_declaration は端末またはチャット申告の一致です。本人認証・RT実行承認ではありません。
require_host_receipt が必要な場合は kind=adopt_gs の独立した受領証と表示時の binding が必要です。利用できなければ本人の端末申告に戻ります。
旧フォルダでは prepare を繰り返さず、旧 skill と作成時の記録を保持します。新版の全文を読み、版とSHA256の違いを本人に伝え、progress.md の Skill receipt に追記します。
最新提案を inspect し、監査結果と差分を確認してからGSを表示します。inspect だけで旧版のSkillや過去のGSを更新することはありません。
RTコード変更時は新提案を作成し、再監査・表示・実行確認を別途行います。
旧提案のGSは summary.gs_saves に現れないため、research_gs_review.declaration_status に元の proposal_id、proposal_sha256、request_id、completion_id を渡し、current_gs_declaration を確認します。

保存成功後に別の保存が失敗しても、未確認の成功記録ごとに `gs-declare --completion` の端末案内が残ります。
計算許可の独立ホスト証跡が未着・不正なら、`terminal_fallback` のコマンドを本人の端末用に案内し、AIは代行しません。

`python -m salmonpy.research gs-resolve DIR --proposal ID --sha256 SHA --request REQ --completion FAILURE_ID --decision DECISION --reason REASON --reply REPLY`

再保存を選ぶと、要求ごとに `retry_id` が発行されます。再保存の結果を記録するときは
`gs-record` に `--retry-id ID` を追加します。Pythonでは `retry_id=...` を指定します。
元の記録の再送は再保存待ちを解除しません。IDは要求との対応を示すもので、実際の書き込みの証明にはなりません。

ネイティブ保存・DFT診断出力は、書き込み前に再保存IDを排他的に確保します。
`saving` 中は出力先を変えても再使用できません。プロセス強制終了でこの状態が残る場合も自動解除しません。
`unknown` は結果未確定です。出力先と書き手の終了を確認してから、必要なら新しい判断を求めてください。
除外済みの成功記録の完全一致再送は `state=excluded`、`replayed=true`、`eligible_for_adoption=false`
を返します。元の状態は `recorded_state` で確認でき、台帳の原記録は変わりません。

保存中やロックを確認できない間は、中断確認コードと解決コマンドを表示しません。
強制終了後は、全ランクの書き手が終了したことと `target` の出力状況を本人が確認します。
`status` の `interruption_prefix` に本人が確認内容を1行で続けて同じ会話で返信した場合だけ、
`interruption_command` に返信全文と理由を別々の引数として渡します。AIによる返信の生成は禁止です。
同一プロジェクトの書き手がロックを保持している間は拒否します。ロックの解放だけでは終了確認になりません。
結果は `unknown` で、保存・削除・採用は行いません。次の再保存には改めて利用者の判断と新しいIDが必要です。

`python -m salmonpy.research gs-interrupted DIR --proposal ID --sha256 SHA --request REQ --completion FAILURE_ID --retry-id RETRY_ID --reason REASON --reply REPLY`

既存の記録を読むときは次のコマンドを使います。対象の保存先が欠損・破損していても台帳内の記録を照合して返します。
元の提案と入力スナップショットも照合するため、スナップショットが欠損・変更されている場合は取得できません。
保存先のGSファイル自体の検証は行いません。新しい保存結果を登録する `gs-record` は再取得には使いません。

`python -m salmonpy.research gs-fetch DIR --proposal ID --sha256 SHA --request REQ --completion COMPLETION_ID`

過去の保存成功記録で目録や診断資料を照合できない場合、`exclude_unavailable_gs` の理由と対象を確認してください。
まずファイルの所在を確認し、採用対象から外す場合のみ、本人が `reply_prefixes.exclude` に理由を続けて返信します。
`gs-resolve` の `--decision exclude` で記録する直前にも再照合します。照合可能な記録は除外できません。
除外後は資料が戻ってもその記録を採用できません。元の記録・ファイル・試行回数は保持されます。

## 人間自身の端末で確認を記録する

AIはこの操作を代行しません。人間自身が端末から次を呼びます。

```sh
python -m salmonpy.research accept NEW_RESEARCH
```

提案と監査を照合し、目的・ケース・終了条件、計算条件・資源、起動を妨げる項目・未検査事項、比較案の順に表示します。試行履歴と照合用のファイル・ハッシュは詳細欄に表示します。末尾の承認行の直前に、対象ケース、確認後の動作、起動を妨げる項目、残り試行枠を要約します。変更が必要なら Ctrl+C で中止できます。
画面の`CONFIRM 提案ID 表示用データのハッシュ`を、そのまま入力すると、その版への
確認申告を保存します。確認文を引数・JSON・パイプから渡す入口はありません。
入力または出力が非対話なら拒否します。確認待ちの間はロックを保持せず、
別の操作で提案・監査・表示が変わった場合は記録しません。

AIのツールが実行するシェルから呼ばれた場合は、端末であっても拒否します。判定には、
AIのツールがシェルに設定する環境変数（`CLAUDECODE`、`AI_AGENT`、`CODEX_SANDBOX`、
`CODEX_SANDBOX_NETWORK_DISABLED`）を使い、どれかが空でなければ何も記録せず終了します。
`script`や`expect`で疑似端末を作っても環境変数は引き継がれるので、この経路も止まります。
Claude Codeの`!`のように、AIツールの中から人間が打つ場合も拒否されるので、自分の端末で実行してください。
`gs-declare`も同じです。環境変数は消せるため、これは使い勝手のための防護で、本人確認ではありません。

これはTTYや操作者の申告に基づく記録で、本人確認ではありません。AIもPTYを作れるため、
端末で入力されたことだけで人間由来と保証しません。ホスト側のAIツール呼び出し拒否設定も
未検証です。記録には`source=manual_operator_declaration`、
`human_identity_verified=false`、`execution_authorized=false`を残します。
`current_manual_confirmation=true`は現在の版に対応する申告があるという意味で、
`human_approved`と`approval_available`は引き続きfalseです。
提案を更新すると現在の申告としては使えなくなり、過去の記録として保持します。

計算の開始、GSの採用、比較案の省略、予算の追加をこの申告から自動承認しません。
検証済みのホスト連携と実行制御は今後の段階です。

## AIの確認代行を制限する設定案を出す

次のコマンドは、ツール実行前の保護部品を呼ぶ設定案を出力するだけです。
既存設定へ書き込まず、ホストを起動せず、保護が有効だとも記録しません。

```sh
python -m salmonpy.research_host --host codex --print-config
python -m salmonpy.research_host --host claude --print-config
```

設定案は現在のPythonの絶対パスを使います。一時環境ならそのまま常用せず、
継続利用する導入先のPythonを`--python`に指定してください。
既存のHookを置き換えず、設定の統合・ホストの信頼・実際の拒否動作を別に確認します。

この部品は、Bashの要求データを読み、直接の`python -m salmonpy.research accept`・`gs-declare`、
単純なshell／env経由、直接のPython API呼び出し等を認識して拒否情報を返します。
疑似端末を作る、または文字列でコマンドを実行する包み込み（`script`、`expect`、`unbuffer`、
`tmux`、`screen`、`socat`等）の中身と、Pythonの`pty`・`pexpect`・`subprocess`・`os`に渡す
リテラルのコマンドも調べます。`nohup`・`timeout`・`nice`・`sudo`・`xargs`等の前置きも外して調べます。
包み込みの中身は、`salmonpy.research`と`accept`等の両方を含むかで保守的に判定します。
入力されたコマンド自体は実行しません。通常のstatusや文書検索は止めず、
不透明なスクリプト・別のツールは未検査です。無出力はホストの元の方針へ委ねる意味で、
許可を与えたことではありません。

任意の別名・動的import・変数で組み立てたコマンド・既存PTYへの入力・全ツール経路を覆うものではなく、
Hook失敗時のホスト動作も未検証です。本人確認や完全な実行制限には使いません。
設定案の生成や、規則評価器の成功だけで`host_tool_restrictions_verified`をtrueにしません。
UserPromptSubmit等のイベント名だけで人間の承認とも判定しません。

## 起動回数の予約を扱う部品

`salmonpy.research_attempts`は、JSONで保存可能な回数管理のデータを返す部品です。
プロセスの起動・照会・人間の確認・ファイルの保存は行いません。

- `new_ledger(cases, resume_limit=0, retry_limit=0)`：初回はケースごとに1回。
  再開と失敗後再起動は別枠で、上限はこの台帳の全ケース合計です。
- `reserve_attempt(..., request_id=..., case_id=..., kind=...)`：
  kindはinitial／resume／retry。同じ要求IDと条件は再び消費しません。
  同じケースの実行有無が不明なら、別IDでの重複予約も拒否します。
- `transition_attempt(..., evidence=...)`：呼び出し側の観測を記録します。
  未起動を確認した予約だけを戻し、一度開始を観測したものは戻せません。
- `budget_usage(...)`：予約中・開始済み・不明な起動も枠を使用したものとして数えます。

失敗後でもチェックポイントから続きを進めるならresumeとして分類します。
この分類と実際の未起動の確認は呼び出し側の責任で、evidenceの文字列だけでは証明しません。
返り値は元データから分離されます。同時更新には呼び出し側のロックと確定保存が必要です。
計画用の台帳は下記の操作で研究フォルダと一括保存できます。実際の起動との接続は未実装で、
execution_authorizedは常にfalseです。手動申告をこの部品へ渡して実行許可にはできません。

### MPI資源の診断（SSH・Open OnDemand共通）

```sh
python -m salmonpy.check mpi 4 --threads 2 --cores 8
python -m salmonpy.check mpi 4800 --threads 2 --context login
python -m salmonpy.check mpi 4800 --threads 2 --context allocated
```

接続方法で実行権や割り当てを推定しません。上からローカル、投入前、割り当て後の読み取り専用診断です。
ローカルでは `--cores` が必須で、資源超過を拒否します。`salmonpy.local_mpi` は単一ホスト用です。
研究計画の `resources` に `context`（`local`、`login`、`allocated`）、`mpi_ranks`、`threads`、任意で `blas_threads` を指定します。
`slurm` または `scheduler` 付きの計画は既定で `login`。ログイン機の容量は使わず、直接起動を禁止し、計算ノードで再照合します。
バッチでは任意の `--cores`（ジョブ全体）やCPU枠の超過、容量未確認（`allocation_checked=false`）、OpenMPとBLASの併用は警告です。
SlurmはBLAS既定1で、タスクごとに `threads × blas_threads` CPUを要求します。MPI各ランクでも配置を検査します。
`resources` の `memory_mib_per_node` と `walltime_seconds` は各々 `estimated_` と `limit_` の両方を付けたキーがあれば比較し、超過を警告します。割り当ては変更しません。
警告は起動許可を与えず、再承認も不要です。不正な並列数、割り当て後のジョブID欠損・矛盾、二重起動は拒否します。

## 予約計画を研究記録とまとめて保存する

必要なら比較提案JSONへ`"execution_budget": {"resume_limit": 1, "retry_limit": 0}`のように
再開・再試行の上限を明記します。これは例で、値を推奨・採用するものではありません。
未指定の追加枠は0です。変更する場合は新しい提案を作り監査します。
負数・真偽値・小数・未知の項目は提案表示または予約時に拒否します。

任意の `execution_scope[CASE_ID][initial|resume|retry]` は承認対象の限定列挙です。
各操作に `launch_argv` と、例えば `{"max_attempts":1,"after":["failed"],"evidence_required":{"exit_code":75,"restored":true}}` を指定します。
初回は上限1、`after: []`。後続は同じ提案の直前の消費済み試行が `after` の状態にあり、ケース別・全体の両枠が必要です。
範囲内では有効な確認を再利用し、`plan-attempt --confirmed` で予約します。未指定の操作やケースは対象外です。

証拠なしは `{}`。失敗後だけは非ゼロの `exit_code` が必須です。自由文から条件を推測しません。
検証側で `proposal_sha256, case_id, kind, source_request`（初回はnull）のJSONオブジェクトを作り、
そのSHA256を使って研究フォルダの `evidence-<SHA256>.json` に同じ4項目と実測 `checks` を保存します。
失敗後は前回の `request_id, exit_code` を含む終了記録を `outcome` に入れ、そのSHA256を前回の終了参照に使います。
成功後は失敗用の `exit_code` を除外します。ハッシュはUTF-8、キー昇順、2空白字下げ、非ASCII非エスケープ、末尾改行なし。
証拠は通常ファイルで64 KiB以内。内容照合は検証元の真正性や実行許可を保証しません。
信頼する検証側が記録を管理し、終了状態が不明、または照合不能なら停止します。

次の操作はすべて**計画用**です。計算は起動せず、実プロセスの状態を確認した記録にもなりません。
PROPOSAL_IDとPROPOSAL_SHA256はproposeの出力のidとsha256、CASE_IDはcases内の識別名です。
新規予約は最新の監査済み提案に限ります。過去の版で予約した試行には、元の版を指定して遅着した記録を追加できます。

```sh
python -m salmonpy.research plan-attempt RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID --case CASE_ID --kind initial
python -m salmonpy.research attempt-plan RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256
```

`plan-attempt`は監査済み入力の識別を確かめ、提案・台帳・世代番号を同じロック下で
research.jsonへまとめて保存します。同じ要求ID／条件の再呼び出しでは再び枠を使わず、
同じケースへ別の未解決な要求を重ねることもできません。`attempt-plan`は読み取りだけです。
保存前ならpersisted=falseのプレビューを返します。複製先は読み取り専用です。

`propose` と `status` の `unresolved_attempts` は、同じ計算ケースで未解決の試行を示します。
`display` と端末の `accept` には、予約元の提案版を含む試行一覧 `attempt_history` と、
未解決・旧台帳重複による予約拒否理由 `launch_blockers` も表示されます。
表示時点の要約は `attempt_summary_sha256` で記録し、提案の `packet_sha256` から除外します。
試行の状態更新だけでは確認は失効しません。予約時には最新の台帳で未解決状態と残り枠を再検査します。
拒否理由が空でも実行許可は付与されません。

手動で起動した後に観測した状態や、障害時の予定を調べるための仮定の遷移は、`record-attempt`で記録します。
`--reference`にはログの場所・ジョブID・メモ等を書きます。記録は操作者の申告で、
実プロセスのstarted／completed等を検証したことにはなりません。

```sh
python -m salmonpy.research record-attempt RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID --state started --reference "ジョブ12345"
python -m salmonpy.research record-attempt RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID --state unknown --reference "仮定した応答喪失"
```

以前の名前`simulate-attempt`は削除しました。`record-attempt`を使います。

この遷移は計画上の枠を保持します。未起動として解放するnot_startedへの遷移も、
実際の未起動の証明には使いません。実起動へ移行するときは、別途検証した確認・観測経路が必要です。
保存の応答を失った場合は同じ要求IDで照会／再試行し、別IDを安易に発行しません。
プロジェクト台帳の初回枠は同じ計算ケースにつき1回です。入力・コードの内容、条件、終了点、ケースIDが同じなら、
説明文・資源・上限を変更しても使用回数を引き継ぎます。再開と再試行の上限は、それぞれ提案に含まれる全ケースの合計に適用します。
対象ケースについて過去の版で使った枠も数え、未起動が確定した試行は除きます。
確認資料の `attempt_budget` に種類別の上限・使用数・残数とケース別の使用数を表示します。
`ledger` は指定版で予約した試行、`usage` は指定版に含まれる各ケースの全版にわたる使用回数の合計です。
旧形式の読み取りではファイルを書き換えず、次の保存時に形式2へ移行します。
重複した初回枠や未解決試行は残し、該当ケースの新規予約を `legacy_conflict` で拒否します。

Pythonの対応する入口は`research_attempts.reserve_planned_attempt`、
`record_planned_transition`（旧名`simulate_planned_transition`は削除しました）、`planned_attempts`です。すべて正確な提案IDとハッシュを要求し、
mode=planning_only、execution_authorized=false、process_observations_verified=falseを返します。

## スケジューラの試行記録（第1段階）

`research_scheduler.prepare_attempt` は予約済みの試行に、既存のスタブ、入力コピー、
共有領域の専用ディレクトリを結び付けます。スクリプトの生成・投入・取り消しは行いません。
ジョブ側の `begin(ticket, script)` は `started/` を排他的に作り、開始記録を同期してから
入力とスクリプトを照合します。スタブへ進むのは戻り値0の場合だけです。
80は重複、81は記録等の異常、82は照合不一致、83は返却済みの枠です。
`finish` は終了コード、保存成否、成果物参照、該当時の残差資料参照を記録します。

新規試行では `started/` の外に `launch-claim.json` を排他的に保存します。
Slurm直接投入では `.started` とは別に `.launch-claim` を作ります。
ジョブ側は起動前に研究台帳にも排他的に起動権を記録します。計算ノードから台帳への書き込みと共有ロックが必要です。開始印と起動権記録が両方消失しても再起動できません。Slurmの完了通知は両方の記録と台帳が一致した場合だけ受理し、欠損や不一致は `unknown` として照合を求めます。旧ジョブで証拠がない場合も同様です。完了後の再照会でも証拠を検査し、失敗・取消し等の矛盾は再度の完了通知でも自動解除しません。開始確認中（checking）は障害記録がなくても未確定です。台帳の記録障害や最終照合の失敗は81で停止し、起動の有無を確認するまで再実行しません。

Slurmの起動許可は台帳と開始記録を読み戻した後に `.started/verified.json` で確定します。キューと会計情報の矛盾や枠返却後の実行通知は `unknown` として保持し、同じケースの代替ジョブも起動前に停止します。
Slurmのステップ・資源割当・経過時間の証拠は後の照会で消えても台帳に残し、取消し時の枠返却を禁止します。同一ジョブの照会中の実行から完了への進行は、起動許可を照合して受理します。
会計情報はジョブとステップの全10項目を照合します。IDや割当数の欠損、実在しない日時、時刻の逆転などは未確定として台帳に残し、その後の取消し通知だけでは枠を返しません。
別ジョブと特定できる行は検査対象から外します。対象を識別できない欠損行は枠返却を止めます。完了の受理には開始・終了時刻と正の割当ノード数・CPU数が必要です。
親ジョブの識別前に届いたステップはジョブID・クラスタ別に最新の時刻を保持し、親の投入時刻以降のものだけを実行証拠にします。照会時刻より2分を超えて未来の実行時刻は照合が必要です。キューだけの完了通知は完了の証明には使わず、枠返却後なら返却を保留します。
キューと会計の状態を照会元ごとに台帳へ記録します。終了通知後の実行中通知や異なる終了結果は未確定として扱います。異常終了・タイムアウト時に対象の部分出力が残った場合も、起動・完了確定・枠返却を保留します。
異常終了時の末尾に改行がない場合は別ジョブと断定しません。STOPPED は実行済みとして扱い、未分類や再キューの状態は照合が済むまで起動と枠返却を禁止します。
直前の状態は台帳に保存し、同じ照会内でも照会をまたいでも同じ遷移規則を適用します。照会不能時も直前の状態を維持します。STOPPED・SUSPENDED から RUNNING への復帰は許可しますが、実行中から待機中への逆戻りは照合が必要です。
COMPLETING・STAGE_OUT は終了処理中として扱い、実行中への逆戻りを拒否します。キューの取消し通知だけでは確定せず、会計情報と起動証拠の照合後に確定状態を更新します。

起動直前に同じケースの終了・取消し済みの試行を再照合します。汎用ジョブは保存記録を読み、Slurmでは過去の投入済みジョブと起動対象自身を起動側から再照会します。`squeue`・`sacct` のいずれかが失敗した場合や、両方とも対象の情報を返さない場合は起動を保留します。取消し中の開始印との競合は、印が消えても未確定のまま保持します。未実行申告を拒否した場合も、検出した重複などの証拠は台帳に残ります。

Slurmの起動許可は `RUNNING` に限定します。会計情報が `RUNNING` なら開始時刻があり、終了時刻は未確定で、割当ノード数・CPU数がともに正であることを確認します。照会障害中は未実行取消しの枠を返却しません。
汎用ジョブは status の `ingest-scheduler` で記録を取り込み、直接起動や `record-attempt` は行いません。`unknown` で開始記録の作成中だけが理由なら再照会し、未確定のままなら人間に確認します。二重起動や会計情報の矛盾で `reconcile_attempt` が出たら自動照会を止め、人間が確認するまで再起動・枠返却を行いません。

汎用ジョブは開始印を作る前に、起動ごとの識別値を含む開始記録のハッシュを台帳に保存し、読み戻して照合します。起動許可確定前の競合では両方を止め、確定後は後続の起動を拒否します。どちらも台帳は unknown になります。これは起動許可ではありません。元の処理だけが記録作成を続行できます。記録消失後は同じジョブIDでも再取得や枠返却はできません。
汎用ジョブの `verified.json` は仮のハードリンクです。作成後に入力と開始証拠を再照合し、台帳に許可を保存して読み戻してから起動します。終了記録と取り込み時もリンクの同一性を確認します。許可の読み戻し後に `authorized.json` を同じ開始記録にリンクします。台帳の `started` は予約枠を消費した段階です。実行開始は別に `scheduler.execution` で確認します。

実行開始の確認に成功すると `token = record_execution(ticket)` が試行固有の値を返します。メモリ内だけに保持し、終了時に `finish(ticket, execution_token=token, ...)` へ渡してください。台帳・確認ファイルにはハッシュだけを残します。値が返らなかった場合や紛失時は自動で再実行せず、人間が実行状況を照合してください。

新しい汎用スタブは `begin` が0を返した後、処理本体に入った時点で `record_execution(ticket)` を1回だけ呼びます。生成する模擬ジョブではカウンターを排他的に開いた直後です。記録失敗時は停止してください。`finish` と取り込み時は、開始記録のハッシュ・ジョブIDに結び付いた実行開始記録を要求します。台帳に障害や矛盾が残る場合は終了を受理しません。開始を報告できない旧生成スクリプトの新規起動は拒否します。

実行開始は台帳を読み戻した後に `started/execution.json` で確認します。確認が欠けた場合は `unknown` とし、手動で補わず調査してください。旧形式の汎用記録には、当時保存していない証拠を遡って要求しません。

開始記録を台帳だけに保存していた中間形式は、終了記録の到着前でも旧チケットと開始証拠から判別します。終了記録はジョブIDと開始記録のハッシュを照合し、当時の汎用成果物の参照名はファイルパスとして解釈しません。新しい試行の確認記録を省略する用途には使えません。中間形式で一度でも `execution.json` を確認した場合は台帳にその事実を残し、以後の欠損は `unknown` として扱います。ファイルが再出現しても自動解除しません。初回の照合結果を台帳に保存・再確認できない場合は、試行ディレクトリの `handoff-error.json` に障害を記録し、旧形式での完了判定を禁止します。過去に保存していない成果物ハッシュとの比較はできません。新たな重大異常の台帳保存・読み戻しに失敗した場合も、同じ障害記録で自動完了を止めます。開始記録の作成途中だけなら対象外です。障害記録は研究フォルダ直下の `.scheduler-stop-<ticket_sha256>.json` にも保存します。試行ディレクトリを復旧しても、この記録があれば状態は `unknown` となり、起動・完了確定・予約枠返却を拒否します。

成果物パスでは各階層の `.pending-*` を大文字・小文字にかかわらず管理用に予約します。全件のハッシュ計算後、ファイルの実体・サイズ・時刻・リンク数を再確認します。これはファイルシステムの原子的なスナップショットではないため、照合中も外部からの変更を禁止してください。

正常完了を報告する前に、成果物を試行ディレクトリ内に保存し、書き込みを終えてください。`artifacts` は重複しない相対パスの一覧です。空ファイル、シンボリックリンク、ハードリンク数が複数のファイル、親ディレクトリへの移動、ハーネスの管理記録は使えません。試行ディレクトリ直下の管理名は大文字・小文字を区別せず予約し、管理ファイルや管理ディレクトリの別名も拒否します。終了記録はハッシュを含め64 KiBまでです。超過時は台帳に終了を記録する前に拒否するため、同じ値を保持したまま成果物をまとめて終了記録だけを再提出できます。終了時に各ファイルのSHA256を記録し、終了記録全体のハッシュを台帳に保存します。取り込みのたびに再照合するため、成果物は移動・変更せず保管してください。模擬ジョブでは `counter` の内容を改行込みの `once\n` と照合します。汎用の照合はファイルの一致を確認するもので、計算結果の科学的な妥当性は判定しません。

**アクセス制御は運用者の責任です。** 予約から結果取り込みまで、入力・スクリプト・台帳・ロック・試行記録とその親ディレクトリを、専用アカウントや権限設定で保護してください。入力は可能な限り読み取り専用にし、記録の書き込みは信頼する処理に限定します。ハーネスは協調する処理を排他制御し、照合時の不一致を検出します。同一権限での外部書き換え、検査後の差し替え、虚偽の開始報告を防ぐ認証機能はありません。

制御側は `ingest(directory, request_id=...)` で記録を取り込みます。
人間が端末で `manual_record` に記録する区分は、投入済みの `queued`、
終了記録がなく終了を確認した `ended`、取り消して一度も実行されなかったと確認した
`never_ran` です。ジョブIDだけでは開始扱いになりません。未実行の確認と開始印・起動権記録の両方の不在が
そろった場合だけ枠を返し、古いスタブの開始を防ぎます。重複・ID不一致は `unknown` として
新規予約を止めます。申告やファイルは未認証です。実サイトでのmkdirの排他性、
ハードリンク、ディレクトリ同期は未検証です。

### 単一区間のスタブ生成（第2段階）

`research_scheduler.generate_script(directory, shared_directory, proposal_id=…,
proposal_sha256=…, request_id=…, case_id=…, kind=…)` は現行版で予約済みの
1ケース・1区間に対応する `counter_job.py` を作り、絶対パスとSHA256を返します。
区間は試行IDで識別し、終了点は提案から取得します。依存ジョブ、ジョブ配列、
複数区間の指定は拒否します。再開・再試行は全版の対象ケースで合計し、
当該予約を二重に消費しません。台帳への保存後にスクリプトを公開し、同じ予約で
再要求しても変更済みファイルは上書きしません。

生成物は入力を照合して起動回数だけを記録する合成試験用です。
`synthetic_counter` の完了はスタブの終了を示します。保存GSや計算コードの実行、
実ジョブの投入は行いません。

### 再投入防止と予約IDの表示（第3段階）

提案の `scheduler` を省くと、サイト固有の指示を付けません。初版のSlurm用の例です。

```json
{"scheduler": {"system": "slurm", "job_name_limit": 64, "no_requeue": true}}
```

`no_requeue` の既定値はtrueで、先頭のシバン直後に `#SBATCH --no-requeue` を出力します。
非対応ならfalseとし、指示を省きます。`job_name_limit` は生成側の文字数上限
（既定64、0ならジョブ名を省略）です。先頭が英数字で、全体が半角英数字と
`._-` のみの予約IDをジョブ名に使います。上限超過時は先頭部分のみを使い、
照合には常に完全なIDを使います。

予約の `scheduler.ticket.site` と確認資料の `attempt_history[].scheduler.site` に
実際に記載した `job_name`、IDの記載状況（full、partial、unsafe、unavailable）、
再投入無効化の指定状況を残します。`verified=false` は実サイト未検証を示します。
`SLURM_RESTART_COUNT` が存在し、0以外または不正な値なら開始印を作る前に
終了コード84で止まります。未設定時も開始印による二重起動防止は有効です。
サイトでの再投入抑止、ジョブ名の保存・照会、共有領域の排他動作は別途確認が必要です。

## 保存と適用範囲

`research.json`が提案と監査の現在の確定記録です。`proposals/`に入力コピー、
`skill/`に資料を保存します。書き込みは単一ホストのPOSIX環境のロックと
原子的なファイル置換を使います。Windowsでは、研究フォルダを作成する前に書き込みを拒否します。
セッションノート（`python -m salmonpy.session_notes`）も、ノートをロックできるPOSIX環境で使います。
共有ファイルシステムでは排他動作の確認が必要です。研究フォルダは解決済みのパスとディレクトリのinodeで識別します。
別の場所へコピー・移動した記録は読み取り専用となります。ホスト名と装置番号は参考として記録するだけで、
ネットワークで変わるホスト名や、共有ファイルシステムでノードごとに異なる装置番号では読み取り専用になりません。
異なる場合は`status`の`identity_notes`に表示します。
OneDriveのローカル保存はクラウド同期確認ではありません。

書き込み失敗で、参照されない提案用ディレクトリが残る場合があります。
`research.json`にないものを確定済み提案として使わず、元記録を保持してください。
この記録は計算のチェックポイントではなく、電子状態を復元できません。
実行時の回数管理、GS採用、プロセスの開始・終了照合は今後の接続対象です。計画台帳の保存は、実起動の記録ではありません。

新しいSCFを計算する段階では、従来どおりGS・残差データ／図を保存して一旦終了し、
人間の判断後に次へ進みます。この準備機能の利用で、その手順は省略されません。

## 固定プロセスの観測試験

`python -m salmonpy.research_process run NEW_DIR --request ID` は、固定のPython確認用プロセスだけを実行します。任意依存の `psutil` が必要です（導入済み環境なら再導入不要）。科学計算・MPI・ジョブ投入は行わず、任意のコマンドも受け付けません。既存フォルダでの再起動は拒否します。

`python -m salmonpy.research_process inspect DIR` で記録を照会します。子のPID・開始時刻・処理完了と、親が実際に待って得た終了コードを区別します。子の完了だけでは成功とせず、欠落した終了記録から再起動もしません。PIDが再利用された別プロセスを元の子として扱いません。

これは人間の承認や科学計算の実行記録ではありません。計画用台帳との接続・実行許可の受け取りは別途必要で、`research execute` は無効のままです。同じOS利用者による記録の偽造は防ぎません。

### 観測記録を計画に対応付ける

`research_observations.probe_context` へ現在の提案ID・SHA256・予約済みの試行IDを渡し、その戻り値を `research_process.run_probe(..., planning_context=context)` に渡せます。終了後、同じ識別情報で `record_probe_observation` を呼ぶと、固定プロセスの終了記録を準備記録にまとめます。

これは計画の実行を証明するものではありません。計画用台帳は変更せず、実行許可も付与しません。旧版での新規ラベル発行、紐付けのないプロセス、親の終了確認が欠けた記録、別のプロセスによる既存記録の置き換えは拒否します。同じ記録の再送は二重登録しません。科学計算への接続はまだありません。

## ホストの表示・確認候補を照合する

`research_review.record_host_presentation` は、`display` で準備した現在の提案と一致する、完了した表示の申告を記録します。`record_host_confirmation` は、その表示への返信として提案ID・ハッシュ・会話・確認文を照合します。`review_status` は、その対応が今の提案でも有効か調べます。古い版への返信、別会話、途中の表示、一般的な「進めて」、GS採用を実行確認へ使う指定は受け付けません。

ここで使うデータは照合用に正規化した確認候補であり、Codex／Claudeの生Hook形式ではありません。`origin="human"` も呼び出し元の申告です。完全一致しても `binding_matched=true` になるだけで、`human_source_verified` と `execution_authorized` はfalseのままです。生の `UserPromptSubmit`、モデルが代筆した確認、表示内容の返却だけを、人間の採用記録にしません。

実ホストの人間入力と表示イベントを独立に受け取る接続はまだありません。既存Hook設定も変更しません。この機能の成功を、人間確認や計算起動の成功と解釈しないでください。`research execute` は引き続き拒否します。

### 生のHook入力を調べる

`research_host.inspect_host_event(host, event)` は、生の入力イベントと表示断片を計算なしで調べます。入力本文は実行せず、表示や本人の確認を証明したとは返しません。`UserPromptSubmit` に人間と書かれていても、`MessageDisplay` の `final` がtrueでも、それだけで承認へ変換しません。未知のイベントは未検査として返します。

使えるイベントはホストの導入版に依存します。この入口はHookの設定・有効化を行わず、会話の取得だけで人間由来を認証するものでもありません。表示版の照合、人間確認の受け取り、計算の起動許可は別々に確認します。

## 保存済み結果の報告

`report` は `outputs.save_research_record` で作成した既存の研究記録を読み、計画の比較図と成果物を対応付けます。研究記録の正確なSHA256と、対象版の提案ID・SHA256が必要です。計算・解析条件の変更・作図・承認は行いません。

```sh
python -m salmonpy.research report RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --evidence RECORD.json --manifest-sha256 RECORD_SHA256
```

最初は `--figures` を省略して、計画した図のIDと不足を確認できます。`--figures FIGURES.json` を加える場合は、例えば `{"accuracy/0":"comparison_plot"}` と、図のIDから研究記録内の成果物名への対応を書きます。実際のIDと成果物名を使い、存在しない図を指定しないでください。Python入口は `research_report.report` です。

成果物のバイト整合性は既存の読み込み機能で検査します。対応は呼出元の申告であり、図の内容・描画成功・科学条件の一致を証明しません。`missing_figures` が空でも物理的な採用・人間の確認済みとは扱いません。元記録の条件・数値結果・収束・費用・判断は保持して示し、最終判断は図を確認した利用者に委ねます。

同じ報告の再送は二重登録しません。報告の保存に失敗しても計算を再起動せず、保存済み結果から報告だけを再試行します。GS採用待ちを含む手順の状態や計画台帳も変更しません。

## GS保存の成否と採用待ち

外部GSの場合は `external_gs` の固定目録を `gs-record --archive-format external` で記録します。条件、生成元runtime、ソルバー版、保存ファイルのSHA256を確認し、実際の採用確認は既存の手順に従います。外部接続のJSONとruntime目録を結合用の別研究フォルダに固定し、既存の `report` で保存済み観測を関連付けます。模擬経路は `python -m salmonpy.examples.external_solver_sample --mock-harness NEW_STUDY` です。実機の実行や採用申告を伴いません。

`research_gs.record_completion` は、GS専用Workflowの予約元の提案・試行に、呼出元が渡した計算終了情報と保存結果を記録します。SCFを起動・継続する機能ではありません。保存物を指定する場合はGS/2アーカイブの場所と正確なmanifest SHA256を渡し、既存の `GroundStateArchive.open` で保存内容を検査します。保存失敗は `save_error` で明示します。エラーがある場合、同じ場所に古い正常なGSが残っていても保存成功にはしません。

収束の有無にかかわらず、保存が確認できたGSは `gs_adoption_pending`、保存に失敗した場合は `gs_save_failed` と区別します。どちらも応答計算には進みません。残差や図は、既存の研究記録を `diagnostics_record` とそのSHA256で渡せます。成果物名 `residuals` と `residual_plot` の不足を示し、診断や図に不備があっても保存済みGSの記録は消しません。図の描画内容や収束の物理的な妥当性を検証したとは扱いません。

`completion_status` は保存時点の記録を読み、GS全配列を再走査しません。現在のファイルが再検証済みという保証ではありません。`require_adopted_gs` は独立した人間の採用経路が接続されるまで応答入口を拒否します。収束フラグ、端末の申告、未検証のホスト確認やJSONの採用フラグで解除できません。

保存失敗・保存完了の両方の記録を保持し、同じ記録の再送は二重登録しません。後から元のメモリ状態を取得して保存を再試行したり、SCFを自動でやり直す機能ではありません。実SCFの終了・保存との接続はまだ行っていません。

### 終了したDFT結果を接続する

`research_gs.record_dft_result` は、既存の `DFT.run` が返した `GroundStateResult`、または未収束で停止した `SCFReviewRequired` を受け取ります。現在のDFT保存形式をそのまま検査し、`research_record_data` と `write_scf_report` で条件・保存物・残差CSVと図を集めます。GS/2への変換や波動関数のコピー、SCFの再実行は行いません。

終了済みの結果を `record_dft_result(PROJECT, result, output_directory=NEW_DIAGNOSTICS, material_id=MATERIAL, proposal_id=ID, proposal_sha256=SHA, request_id=REQUEST)` に渡します。診断先はGSの外側の新しいディレクトリです。未収束の例外が保持する結果もそのまま使用でき、`allow_unconverged` を変更する必要はありません。再開データ未保存や保存物破損は保存失敗、診断だけの失敗は保存GSを保持した採用待ちに分けます。

これは既に終了した通常のDFT結果の接続です。内部MPIの状態は下の別入口を使います。人間の採用後の応答起動はまだ対象外です。`record_completion` で現在のDFT保存物を直接渡す場合は `archive_format='dft-result'` を明示します。既定はGS/2です。

### 端末からGSの保存を記録する（gs-record）

施設の起動方法など別プロセスで終わったGSは、`gs-record` で記録します。計算・SCFの再実行・保存の修復は行わず、記録後は人間の採用判断を待ちます。

```sh
# DFT.runの保存先（ground-state.json）
python -m salmonpy.research gs-record DIR --proposal ID --sha256 SHA --request REQ --result GS_DIR --material-id MATERIAL --output NEW_DIAGNOSTICS
# GS/2の保存先（manifest.json）
python -m salmonpy.research gs-record DIR --proposal ID --sha256 SHA --request REQ --archive GS2_DIR --manifest-sha256 SHA --converged yes|no [--diagnostics RECORD --diagnostics-sha256 SHA]
# 保存に失敗した場合
python -m salmonpy.research gs-record DIR --proposal ID --sha256 SHA --request REQ --save-error "理由" --converged yes|no
```

`--result` は `research_gs.record_saved_result` を使い、検査に通る結果は `record_dft_result` と同じく条件・残差CSVと図を集めます。保存物が検査に通らない場合は、その結果自身の保存記録にある収束フラグで保存失敗として記録し、診断先は作りません。保存記録が読めない場合は何も記録せずエラーで終了するので、`--save-error` で失敗を明示します。`--archive` と `--save-error` は `record_completion` へそのまま渡し、収束は `--converged` で明示します。各形式で使わない引数を指定するとエラーです。予約していない要求は記録しません。内部MPIで保持している状態は、Pythonの `record_native_state` を使います。


### 内部MPIで保持しているGSを保存する

すでに計算した `NativeGSState`、またはそれを保持する `SCFReviewRequired` を、
`research_gs.record_native_state(PROJECT, state, output_directory=NEW_CHECKPOINT, proposal_id=ID, proposal_sha256=SHA, request_id=REQUEST)` に渡します。
状態を所有するMPI群の全ランクから、同じ引数で呼びます。保存先は新規で、研究の制御ディレクトリの外に置きます。
`save_scf` を1回だけ呼び、各ランクが自分の保存ファイルを既存の読み込み検査で確認します。
残差CSVと図は `save_scf` の出力を再利用し、再度集めません。代表ランクだけが研究記録を保存して返し、ほかは `None` を返します。

SCF・応答の起動、GS/2への変換、自動再試行、状態やMPIの終了は行いません。
保存成功は収束の有無にかかわらず採用待ち、保存失敗は保存失敗として記録します。
図がなければ欠落を示し、保存済みGSは保持します。研究記録の書き込みに失敗した場合は全員へエラーを返し、保存物と保持状態を残します。
再試行のためにSCFをやり直してはいけません。保存の再試行は同じ保持状態が生きているプロセス内で、利用者が選んだ新規保存先へ明示的に行います。

合成保存データに加え、既存Si・PZの実状態でも4軌道MPIランク×1スレッドで確認しました。同じライブラリ・16³格子・2×2×2 k点の保存GSを読み込み、SCF反復なしで保存・再読み込みを行い、密度・軌道・占有数・固有値・残差履歴とエネルギー・残差が全要素一致しました。保存失敗と、保存後の研究記録失敗でも保持状態は変わらず、明示的な再保存も一致しました。新しくSCFを完了させてからの通し実行や、他の材料・分割の組合せまで検証したものではありません。
人間の採用を検証する入口と応答起動は未接続のため、保存成功だけで次の計算へ進めません。


## 保存GSを人間が確認するための資料と返答の照合

`research_gs_review.prepare_review(PROJECT, proposal_id=ID, proposal_sha256=SHA, request_id=REQUEST)`
は、予約元の提案への参照、最新のGS保存結果、その目録と残差資料をまとめた表示用データを返します。
保存が完了していない場合は作れません。目録と残差CSV・図のファイル識別を読み直しますが、
波動関数全体の再検査や計算は行いません。`archive_revalidated_on_read=False` はこの範囲を示します。
残差図がなければ欠落として示し、図を作ったことにはしません。確認用資料の準備だけでは、表示や採用の証明になりません。

ホスト接続を実装するための候補照合は、同じモジュールの `record_presentation`、
`record_candidate`、`review_status` で行います。引数は上と同じ提案・試行の識別です。
表示記録は `host`、`conversation_id`、`event_id`、`complete`、`packet` を持ちます。
候補は表示と同じホスト・会話、表示を指す `reply_to`、別の `event_id`、
`kind='adopt_gs'`、申告としての `origin='human'`、`proposal_id`、`completion_id`、
`packet_sha256`、`text` を持ちます。文字列は `ADOPT GS COMPLETION_ID PACKET_SHA256` と一致させます。
これは接続側の試験用の形であり、利用者がJSONで承認を代用するための入口ではありません。

GS、提案、監査、残差資料、表示先や返信先が違えば候補を拒否します。
一般的な「進めて」や、実行への確認はGS採用の候補として扱いません。
**形が一致しても、人間由来を検証できていないため `human_adopted=False`、応答起動不可です。**
候補の保存は採用待ち状態を変えず、元の確認記録へ追加しません。ホストでの独立した人間確認の接続は未実装です。


### 人間が自分の端末からGSの確認申告を残す

表示資料の取得だけなら、AIや非対話環境から次を使えます。

```sh
python -m salmonpy.research gs-review RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID
```

人間自身の端末で申告を残す場合は、同じ識別情報で次を使います。

```sh
python -m salmonpy.research gs-declare RESEARCH_DIR --proposal PROPOSAL_ID --sha256 PROPOSAL_SHA256 --request REQUEST_ID
```

表示されたGS条件・残差CSVと図の場所を確認し、端末に表示された `DECLARE GS ...` を入力します。
AIが利用者の代わりに実行してはいけません。非対話入力は拒否します。
提案・GS・残差資料が入力待ちの間に変わった場合や、別の端末が表示を更新した場合は申告を受け付けません。
入力待ちの間は研究フォルダをロックせず、バッチジョブの中で返答を待つ用途にも使いません。

これは **操作者による確認申告** です。TTYは人間の証明ではなく、実際に図を開いたことも検証しません。
`research_gs_review.declaration_status` は、現在の保存GSと申告が一致するかを返します。
一致しても人間由来とホストでの抑止は未検証のため、GSは採用待ちのままで応答・自動実行を許可しません。
既存の一般提案への確認や、ホストからの候補とは別に記録します。

`research_host` の限定的な検査は、上の申告コマンドと対応する単純なPython呼び出しをAIから実行しようとした場合に拒否します。
設定の出力だけではHookは有効になりません。任意のスクリプト・別名・PTYまで防ぐ保証ではありません。


### 複数行コマンドの検査範囲

通常のhere-document（<< / <<-）は、コマンド部分と本文を分けて扱います。ファイルに書く引用付き本文の説明文や引用符だけで拒否しません。直接Pythonの標準入力へ渡すコードと、単純なcatパイプでPythonへ渡すコードは、既存の申告呼び出し検査を使います。本文の後に続くGS申告、直接CLIや単純なshell/env経由のGS申告も拒否します。コメント・行継続・算術のシフト演算子を本文の区切りと混同しないようにしています。

これはshell全体の意味解析ではありません。複雑な置換・動的なスクリプト等は引き続き未検証で、対応外の構文は拒否になる場合もあります。通常コマンドへの無出力は元のホスト方針へ委ねるだけで、実行許可ではありません。

引用文字列とエスケープを連結したshellの単語も、一続きの引数として検査します。たとえば複数行のPythonコード内のアポストロフィだけでは拒否せず、同じ形式で呼び出されるGS確認申告は拒否します。これは任意のshell構文や動的な呼び出しを完全に解釈する保証ではありません。


### Hook異常・タイムアウトの扱い

入力を受け取った検査器が明示的に拒否することと、検査器が起動できない・異常終了する・時間切れになる場合のホストの処理は別です。Hookの異常をツール実行の禁止とは限らず、単独のタイムアウト試験だけでは実ホストの停止を確認できません。導入ホストの版で対応する設定を確認してください。未対応の異常時ブロック指定を追加したり、Hookだけを人間の採用・実行許可の根拠にしないでください。

Hookが時間切れ・異常終了すると、その呼び出しが通常の実行手順へ進むことがあります。Hookによる明示拒否と、Hookから判断が返らなかった場合を区別してください。確認できないまま採用記録や実行許可へ昇格させず、拒否された呼び出しを別経路で迂回しないでください。

対応するshell・Python構文の解析がメモリや再帰の上限で失敗した場合も、検査器は明示的な拒否を返します。JSONの読み取りにも同じ扱いを適用します。複数行ヘッダーは終端を一度探してから解析し、各行の追加ごとに先頭から読み直しません。この処理は、検査器の起動不能やホストの時間切れ方針を変更するものではありません。

## SSH端末の確認を待ってSlurmに投入する

利用者が自動投入を依頼した場合は、接続先のログインホストで
`inspect` と `display` の後に、Codex の同じセッションで待機コマンドを起動します。
「確認待ちの準備ができました」と表示されたら、表示された `accept` コマンドを利用者自身のSSH端末で実行します。
確認画面には、待機中の自動投入が確認後に進むことと、照合対象の監査 SHA256 が表示されます。
研究フォルダは本人が管理するアカウントで所有し、他ユーザーからの書き込みを許可しないでください。
提案・実際の監査版・試行一覧が変わった場合は新しい内容を表示し、本人の確認を取り直します。

```sh
python -m salmonpy.research_slurm wait-submit RESEARCH_DIR --validated-sha256 RECORDED_SHA256
python -m salmonpy.research_slurm status RESEARCH_DIR REQUEST_ID
```

一提案一ケースです。提案に `runtime.executable`、`resources.mpi_ranks`、
`resources.threads` と `slurm.input`、`slurm.time` を記録します。
必要なサイトでは `slurm.partition` と `slurm.account` を指定します。MPIプラグインを
明示する場合は `slurm.mpi` を提案に含めます。省略時はサイト既定の方式を使います。
端末から引き継ぐSlurm関連の設定は接続用の `SLURM_CONF` と `SLURM_CONF_SERVER` です。
実行ファイルを `--pin` し、ネイティブ入力と必要なローカルデータを `--file` で固定します。
ジョブ専用フォルダに実行ファイルを複製し、検証記録のSHA256と照合して、その複製を起動します。
複製先でも共有ライブラリを解決できる実行ファイルを使ってください。入力の相対パスは
ジョブ専用フォルダから解決します。

投入前に予約を保存します。投入応答が失われた場合は同じ要求IDで照会し、再投入しません。
Slurm管理の試行は状態照会で更新します。投入前に待機期限が切れた場合は
投入せず、保存済みの予約があれば未開始として記録します。同じ提案で待機を
やり直す場合は、新しい `accept` が必要です。`sbatch` 自体の起動失敗が確定した場合も
未送信として扱い、エラーを表示します。
ジョブ側では再キュー無効化と排他的な開始印を使い、固定ファイルを照合してから
計算ノードで実行します。状態照会はSlurmのジョブIDと状態を返し、取得したIDと
クラスタ・ジョブ名・投入時刻を照合し、結果に矛盾がなければ試行状態を台帳に保存します。
初回照合はホスト間の時刻差を2分まで許容し、以後は保存したSlurmの投入時刻で照合します。
ローカルで見つけたジョブはローカル照会で追跡します。取消は、ジョブIDで照会した
会計記録に割当・経過時間・実行ステップがなく、開始時刻が不明か終了時刻と同一で、
ジョブ専用フォルダに開始印もない場合に未開始として記録します。
開始の有無を確定できない場合は未解決のまま保持します。
GSの保存と本人確認は既存の手順に従います。

### 旧形式の保存GS/2を主HSE地点で再利用する場合

条件が文字列で再開ファイルの診断記録がない旧提案では、主系の
`tddft_gs["hse-point"]` に保存時の物質IDを `legacy_material_id` として指定します。
採用・完了・manifest・入力固定の検査を維持します。単一元素・直交セル・
スカラーHSE06、追加シフトなしの生成全k点、対称性削減なしに限定します。
構造・k点・擬ポテンシャル・局所チャネルを照合し、GS/2から再開用の情報・
占有数・波動関数のハッシュをk点ごとに検証します。GSの更新やRT実行許可は行いません。

混合計算の直接起動では、launch-mixed が審査済みコマンドの起動成功時に PID と started を記録します。MPI 初期化や計算完了は別途確認し、成果物の検査後に終了状態を記録してください。unknown は再起動せず本人が照合してください。
