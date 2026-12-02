# EXP-036 真实阶段执行与独立审核要求

当前无独立审核文件，以下是未来审核字段要求，不能自行伪造通过记录。源入口审核文件路径 `experiments/EXP-036/runs/EXP-036-INTEGRATION-001/entry_review.json`，要求 `status=INDEPENDENT_REVIEW_PASSED`，`source_sha256=e35b5412e71841d3867d44c6f5ab51b09035a9fc477a0560640c7ad654fa40e1`，`contract_sha256=1694f9ee22594feaf5fb6b5d41df313fb530cdee3d35ee8ddf915ffd6411a73d`，`cpu_sha256=8838fce13f0ef98f71854c90c6065657d929dd5880f5e4972c95f84ec41b2eef`，非空 `reviewer_statement`、`review_date_utc`。理论研究员需审查真实源码、CPU 测试与覆盖边界。真实审查文件须纳入远程分支 HEAD；本轮提交不包含该文件。

仅在新资源授权和真实审核文件远程同步后，由科研负责人在服务器交互终端启动对象阶段（数值参数必须使用实际批准的预算）：

```
.local/round014-venv/bin/python experiments/ROUND-054/supervisor.py objects EXP-036-OBJECTS-001 "$REVIEW_COMMIT" "$GPU_UUID" "$GPU_SECONDS" "$CPU_SECONDS"
```

实际挑战顺序为 `APPROVE EXP-036 OBJECTS <REVIEW_COMMIT> <SOURCE_SHA256> <CONTRACT_SHA256> <CONFIG_SHA256> <DATA_PLAN_SHA256> <C1_SHA256> <CPU_SHA256> <ENTRY_REVIEW_SHA256> <GPU_UUID> <GPU_SECONDS> <CPU_SECONDS>`，以监督器实际提示为准。对象阶段生成 C2 与候选锁但不进行 4096 样本筛选。真实对象工作负载的数值、隔离、资源与监督退出须完整归档和独立审查；C2 权重保存在服务器，不放入 Git，远程同步其身份清单与哈希。失败、超时或预算不足不自动重试。

之后需真实 `object_review.json`，字段 `status=INDEPENDENT_REVIEW_PASSED`、`lock_sha256`（实际候选锁 SHA256）、`contract_sha256`（上述合同）、非空 `reviewer_statement` 和真实 `review_date_utc`。该文件和锁、授权、逐项证据、监督账本等均须纳入远程分支头。筛选需另行资源批准与新的交互确认：

```
.local/round014-venv/bin/python experiments/ROUND-054/supervisor.py screen EXP-036-SCREEN-001 "$REVIEW_COMMIT" "$GPU_UUID" "$GPU_SECONDS" "$CPU_SECONDS"
```

筛选挑战在上述顺序的 ENTRY_REVIEW_SHA256 之后追加 `<OBJECT_LOCK_SHA256> <OBJECT_REVIEW_SHA256> <C2_SHA256>`，再跟 GPU UUID 和预算。对象和筛选实际 GPU 墙钟加各自批准上限不得超原建议总计 300 秒，CPU 计量加各自批准上限不得超 900 秒；未使用预算不因重新连接重置。监督器同时要求 RTX4090、至少 16 GiB 空闲显存、利用率低于 20% 和 3 GiB 磁盘。

建议审核时可考虑对象阶段 GPU 180 秒/CPU 540 秒、筛选阶段 GPU 120 秒/CPU 360 秒作为两阶段合计 300/900 的分配示例；尚无真实 GPU 基准，尤其 84 样本逐层 SOP 独立整数参考和 512 样本重复前向的成本未知，不能保证足够，须新授权及资源审查；失败不自动扩大。预算例子不构成授权。CPU 计量可能漏短进程及已回收后代，需继续披露。

ROUND-055：审核上述 v5 清单、20 项合成 CPU 证据及数据适配、B0/B1/B2 清单绑定和 SOP 后状态保护；前述 SHA 更新不构成独立审核通过。原合同及历史证据未改。

ROUND-056：审核 v7 实际生产数据分支连续合成测试及最小变量修复；其替身范围见 ROUND-056-REPORT.md。审核身份更新不构成独立审核通过。
