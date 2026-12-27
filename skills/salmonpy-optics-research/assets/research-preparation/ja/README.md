# 研究フォルダ：{task}

SALMONpy：{package_version}

準備だけを行いました。計算・ダウンロード・コンパイル・MPI初期化・ジョブ投入はしていません。
数値はひな型の例で、推奨値や人間が採用した条件ではありません。相対パスも入力例のままです。
コピーすれば参照先が解決すると考えず、利用するファイルを明示してください。

{note_ja}

`skill/SKILL.md`（「Research stages go through the harness」と「Mandatory stops」）、`workflow.md`、
`comparison-plan.md`を読み、導入版の入口を確認します。

```sh
python -m salmonpy.manual --task {task} --lang ja
```

計算の各段階はこのフォルダを通します。

1. `inputs/{filename}`の写しを編集し、比較案を含む計画JSONを書いて
   `python -m salmonpy.research propose {directory} --plan PLAN.json --inputs INPUT.json`。
2. `python -m salmonpy.research inspect {directory}`と、適用される他の読取専用監査の後、
   `python -m salmonpy.research display {directory}`。
3. 通常のCodexでは提案内容と `status` の `confirm_in_chat` の返信文を提示します。人間の返信を受けてから
   `python -m salmonpy.research record-chat {directory} --reply "EXACT_REPLY"` にそのまま記録します。
   端末確認が必要な場合は人間が自分の端末で`python -m salmonpy.research accept {directory}`を実行します。AIは実行しません。
4. `plan-attempt --confirmed`で予約し、確認された段階だけを施設の起動方法でPythonの外から起動し、観測した状態を
   `python -m salmonpy.research record-attempt {directory} ...`で記録します。
5. 新規／変更SCFの後はGSと残差図を保存し、`python -m salmonpy.research gs-record {directory} ...`（`--help`参照）で記録して止まります。
   採用は本人の`gs-declare`または gs-chat-display 後の本人の正確な返信を gs-record-chat で記録します。
   採用済みの保存GSには不要なSCF・再採用を要求しません。

`site.md`と`progress.md`も編集してください。不明な値は不明のまま残します。
会話を始めるたびに、受け取ったSkillの版とSHA256を`progress.md`の「Skillの受領」に記録します。
SessionStart Hookを使う場合は、このフォルダにだけ設定します（SALMONpyのREADMEの「会話開始時に研究手順を渡すHook」）。
このフォルダは計算プログラムを提供しません。監査の成功やフォルダ作成を実行許可と解釈しません。
これらの記録は操作者の申告で、ソルバーの実行ロックや人間の承認の証明ではありません。
