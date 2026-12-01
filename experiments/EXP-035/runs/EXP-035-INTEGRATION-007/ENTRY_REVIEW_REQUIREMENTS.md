# 后续独立审核与启动要求

现不存在通过的 entry_review.json；不能自行伪造。理论研究员审查真实代码与结果后，真实审核者可在本目录写入 entry_review.json，字段：status=INDEPENDENT_REVIEW_PASSED，source_sha256=97908a6575ed1f30b91f81adcb1d513c96a124e70fcff0259ab6678a72f6b85d，contract_sha256=7215195be3ea0267abef5890d6a1570bd24d4b4b6e3ccb29ad211fb5f38fa4c3，cpu_sha256=7130e67fbddfc0e8cab72d77fdd4bcb1a75d9b9eea76bf335fe83e0994f4bed4，非空 reviewer_statement 和真实 review_date_utc。审核文件提交到本分支后，REVIEW_COMMIT 必须是包含该文件的真实远程分支头，不能使用本次准备提交代替。

未来终点准入命令（待单独 GPU 授权；UUID 与预算由科研负责人确定，实际执行前核查共享状态）：

```
.local/round014-venv/bin/python experiments/ROUND-047/supervisor.py endpoint EXP-035-ENDPOINT-001 "$REVIEW_COMMIT" "$GPU_UUID" "$GPU_SECONDS" "$CPU_SECONDS"
```

监督器要求终端真实输入它显示的完整挑战：`APPROVE EXP-035 ENDPOINT <REVIEW_COMMIT> <SOURCE_SHA256> <CONTRACT_SHA256> <MODELS_SHA256> <CPU_SHA256> <SOURCE_REVIEW_SHA256> <GPU_UUID> <GPU_SECONDS> <CPU_SECONDS>`。启动条件包括单张 RTX 4090、至少 16384 MiB 空闲显存、利用率低于 20%、至少 3 GiB 磁盘空间。GPU 及 CPU 实际预算须单独批准；入口硬上限分别为 1800 秒和 5400 秒。不可复用先前阶段未使用额度。

实际终点完成后先归档、同步并独立审核真实对象结果、候选锁、监督进程真实结束状态和账本。另需真实 endpoint_review.json：status=INDEPENDENT_REVIEW_PASSED，endpoint_lock_sha256 为实际候选锁哈希，contract_sha256 为上述合同哈希，reviewer_statement 和 review_date_utc 非空；不得篡改候选锁。评价是独立阶段，需新的真实人工授权和预算，命令：

```
.local/round014-venv/bin/python experiments/ROUND-047/supervisor.py evaluate EXP-035-EVAL-001 "$REVIEW_COMMIT" "$GPU_UUID" "$GPU_SECONDS" "$CPU_SECONDS"
```

评价挑战在上述格式中使用 EVALUATE，并在 GPU UUID 之前另绑定 endpoint_lock_sha256 和 endpoint_review_sha256。监督器要求所给 commit 是包含真实源码审核、终点审核及全部指定证据的远程分支头。不要以本轮 CPU 测试替代真实终点证据。两阶段若失败，保留账本和文件，不自动重试。

继承 v6 实际入口回归证据和 v8 针对性 CPU 证据；v7 生产证据门槛曾因模式名称不一致拒绝，已保留错误并修复。建议未来终点预算 GPU 600 秒、CPU 1200 秒，正式七组评价 GPU 1800 秒、CPU 5400 秒；仅为审查和单独授权的建议，非实测承诺。实时总体负载无法区分本任务及其他用户，不能单凭利用率认定共享竞争。
