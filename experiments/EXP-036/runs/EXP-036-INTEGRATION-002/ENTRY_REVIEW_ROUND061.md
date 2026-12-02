# ROUND-061 对象入口审核与未来人工启动

当前 CPU_OBJECT_ENTRY_READY_PENDING_REVIEW 仅指对象入口的限定范围 CPU 工程准备，不代表真实GPU对象通过。请独立审核真实代码、合同、CPU测试及其替身局限后，才由授权流程归档真实 `entry_review_round061.json`。生产入口要求 status=INDEPENDENT_REVIEW_PASSED、contract_sha256=412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b、source_sha256=ac1f20962951d242d27414a2ad46c7ac606eca6de8321d068cddf6c93dda8848、cpu_sha256=f55ecf3536af22465f4cd8b791a004ced660551491726847f043c34c0b6cc7fd，以及非空 reviewer_statement、review_date_utc。不得伪造该记录。该审核文件、源码、原失败证据和本轮CPU证据须位于真实远程分支头，REVIEW_COMMIT 为包含该审核文件的远程头。

未来若获得负责人单独 GPU 资源批准，由负责人交互式启动：

```
.local/round014-venv/bin/python experiments/ROUND-061/supervisor.py EXP-036-OBJECTS-002 "$REVIEW_COMMIT" "$GPU_UUID" 180 540
```

180秒GPU/540秒CPU仅为尚未批准的建议，实际成本未知。监督器实际挑战顺序：`APPROVE EXP-036 OBJECTS <REVIEW_COMMIT> <SOURCE_SHA256> <CONTRACT_SHA256> <CONFIG_SHA256> <DATA_PLAN_SHA256> <C1_SHA256> <CPU_SHA256> <ENTRY_REVIEW_SHA256> <GPU_UUID> <GPU_SECONDS> <CPU_SECONDS>`。合同身份绑定固定 C2；候选锁额外绑定 C2、活动、历史证据和实际文件。请以程序实际提示为准，不自动重试。

SCREEN 入口没有在本轮集成，仍 BLOCKED；即便对象成功，锁仅为待审核候选，不能自动筛选。Landlock只管读取，不承诺写隔离。若真实资源不足或严格同形状检查失败，保留结果停止。
