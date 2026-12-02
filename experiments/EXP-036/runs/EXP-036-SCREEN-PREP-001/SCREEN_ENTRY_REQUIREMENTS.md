# ROUND-063 对象结果与筛选入口独立审核要求

真实 OBJECTS-002 完成且经CPU归档复核，原候选锁 SHA256 4f13fc2b041072c6b83ee50e91b52f513a77a2b4275091105e29da54290e90a5 不可修改；该锁不授权筛选。尚无对象结果独立审核文件 `object_review.json`，应由真实理论审核产生并在本目录归档：status=INDEPENDENT_REVIEW_PASSED，lock_sha256=4f13fc2b041072c6b83ee50e91b52f513a77a2b4275091105e29da54290e90a5，contract_sha256=412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b，object_source_sha256=ac1f20962951d242d27414a2ad46c7ac606eca6de8321d068cddf6c93dda8848，evidence_scope=REVISED_OBJECT_PROTOCOL，非空 reviewer_statement 与 review_date_utc。

还须真实独立审核筛选入口，单独归档 `screen_entry_review.json`：status=INDEPENDENT_REVIEW_PASSED，contract_sha256同上，source_sha256=7a83be1f9d1e629024cc28648bc92d8eb95e333fcdc4b12c045ed0635e36c56e，cpu_sha256=12fe3ddc74d4452e3b2f72ee72c0cd9bf0ff6e83d4d853009c81fbef4eb129b7，object_lock_sha256=4f13fc2b041072c6b83ee50e91b52f513a77a2b4275091105e29da54290e90a5，object_review_sha256为真实对象审核文件哈希，以及非空 reviewer_statement、review_date_utc。两份审核和原始证据须同步远程，禁止伪造通过。

两项真实审核及科研负责人新的 GPU 授权之后，负责人可在交互终端使用以下格式，REVIEW_COMMIT须为包含两份审核记录的远程分支头：

```
.local/round014-venv/bin/python experiments/ROUND-063/supervisor.py EXP-036-SCREEN-001 "$REVIEW_COMMIT" "$GPU_UUID" 120 360
```

120秒 GPU / 360秒 CPU 是尚未授权的建议，也是当前入口强制上限；耗时尚无真实测量。人工挑战顺序：`APPROVE EXP-036 SCREEN <REVIEW_COMMIT> <SCREEN_SOURCE_SHA256> <CONTRACT_SHA256> <CONFIG_SHA256> <DATA_PLAN_SHA256> <C1_SHA256> <SCREEN_CPU_SHA256> <SCREEN_ENTRY_REVIEW_SHA256> <OBJECT_LOCK_SHA256> <OBJECT_REVIEW_SHA256> <C2_SHA256> <GPU_UUID> <GPU_SECONDS> <CPU_SECONDS>`。以程序实际提示为准。

CPU 17/17 是限定范围合成测试，不代表真实筛选已执行；固定4096样本为训练来源探索性筛选，不是独立未见测试。输出容量、实际GPU时间、共享资源竞争和后端数值尚未验证；失败/超时保留真实部分结果，不自动重试。保留原失败、原科学门槛及历史账本。
