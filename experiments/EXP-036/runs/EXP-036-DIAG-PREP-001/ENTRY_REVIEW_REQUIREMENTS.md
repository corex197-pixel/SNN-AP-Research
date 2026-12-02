# 专项诊断审核和未来授权

未生成独立审核通过文件；本轮 GPU 未运行。请先审查报告、原始失败证据、固定合同、实际源码及 CPU 覆盖不足。未来审核文件 `independent_review.json` 必须由真实独立审核产生：status=INDEPENDENT_REVIEW_PASSED，contract_sha256=6370301d1b0dc67690351db6973197a9cf422b1d96a64a7977e81ddc59cc19dc，source_sha256=2ec1ea7d1264aecf4373c19f50889cc8e3b4f1fbec87844a286e039dccbc1b8b，cpu_sha256=0d29140c348d5fd8e1a69ff8c2f9c1dd5bf4a785dadb7596638c33a377df19a1，prior_ledger_sha256=a2c68e45c9ba6cfaa1c75bd1a947461101f8e3aa6a33afc079ca7db3ea0a4279，非空 reviewer_statement、review_date_utc。必须同步所有证据与审核文件；最终 REVIEW_COMMIT 应为包含审核文件的远程分支头。

获得新的单独预算授权后，由科研负责人在交互终端手动启动（示例 60/300 不构成批准）：

```
.local/round014-venv/bin/python experiments/ROUND-058/supervisor.py EXP-036-DIAG-001 "$REVIEW_COMMIT" "$GPU_UUID" 60 300
```

确认文本顺序：`APPROVE EXP-036 DIAG <REVIEW_COMMIT> <CONTRACT_SHA256> <SOURCE_SHA256> <CPU_SHA256> <PRIOR_LEDGER_SHA256> <AUDIT_SHA256> <REVIEW_SHA256> <GPU_UUID> <GPU_SECONDS> <CPU_SECONDS>`；审计 SHA256 59dbaa887a00e935cfe3a27e0b022e616415410189917766047989dda1d81aba。复用原 worker Landlock，但 GPU 对象、输出容量、执行时长和隔离链未实际检验；审查时须评估记录大型逐层张量和时限的可行性。可选单次连续卷积对照未实现，若所留证据不足必须报告 INCONCLUSIVE。
