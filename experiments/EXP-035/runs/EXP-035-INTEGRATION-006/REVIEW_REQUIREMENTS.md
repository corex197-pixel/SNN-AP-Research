# 训练独立审核记录要求（当前尚未通过）

此文是字段说明，不是审核通过记录。`independent_training_review.json` 当前不存在；仅在理论研究员真正审阅通过、科研负责人认可后由有权限的人创建并提交至该分支。必须包含：

- `status`: `INDEPENDENT_REVIEW_PASSED`。
- `scope`: `EXP-035 A2 B2 B3 training entry`。
- `training_source_sha256`: `e917faba489459fce8b08325f51be8e4f8963e8d616ed64deb54e495125cfde8`。
- `config_sha256`: `6a5d2ff909cb09a789d2c1a384fc4fb4356f4f59502e634d482fd2faf00c3d00`。
- `candidate_sha256`: `9170eb99829aeed0f43aad9d1563144c3cb104d426cc051d4ea14e324ff5e522`。
- `audit_sha256`: `e46982c7dbeee3890d7e3434e3bd8404b0ca92c80840237aeffc10c289886cdf`。
- `archive_manifest_sha256`: `37d055eb146d5aa3c45e8df6dba7f685d85eb15ab5916809b4a998cdb7ba9120`。
- `reviewer_statement`: 真实独立审查范围与结论；`review_date_utc`: 真实审查日期。

审核文件 commit 的完整 SHA 即训练入口的 REVIEW_COMMIT；真实入口要求归档提交为祖先、分支远程 HEAD 一致，逐文件重新检查原始预检证据，挑战内容绑定审核文件哈希、模型、预算和 GPU UUID。审核文件和人工输入不构成对理论研究员身份的密码学认证，必须由科研负责人确认。原候选锁无需也不得改写。新的 GPU 预算仍须科研负责人另行批准。

## ROUND-045 有限收尾后的 v9 身份（覆盖本说明上方旧源码身份）

修正后的独立审核必须使用 `training_source_sha256`：`ad838763ef575f364861d6d7d3a65a57432aa5f8bf56eff33287d140b57e0649`。监督器还将真实 CPU 证据 SHA256 `09c2b7b44722d7a84a115fd0fbc45847308467059f631f10af8002a23efa3de1` 纳入人工挑战。上述配置、原候选锁、audit、archive manifest 的 SHA256 和审核字段语义不变。之前的 v7 身份是历史记录，不能用于审核修正后的源码。

这仍不是审核通过记录；`independent_training_review.json` 不存在。审核提交必须包含该真实审核文件并位于已归档预检的历史之后，远程 HEAD 和人工挑战在未来启动时重新核验。
