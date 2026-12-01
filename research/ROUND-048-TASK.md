# Codex科研执行任务：ROUND-048

# EXP-035独立源码审核归档及真实固定终点准入启动准备

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-048
- 继承实验：EXP-035
- 拟议科研决策：DEC-048，CONTINUE + EXECUTE ENDPOINT
- 理论版本：v0.3.3
- 科学问题：Q-017
- 科研假设：H-033/H-034/H-035
- Controlled Baseline：UniSparse
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 当前分支：research/round-047-endpoint-evaluation-preparation
- 最新已审核源码Commit：a33beeb8c3fce3c6cd3923c7db3c65fefb30042a
- 实际正式训练Run：EXP-035-TRAIN-001
- 实际正式训练Commit：3eddece8aad5f4674b9f4c17e31ea6c57256be1b
- 工程Run：EXP-035-INTEGRATION-007
- 固定终点合同：ROUND047-1
- 拟执行终点Run：EXP-035-ENDPOINT-001

使用前核查Run ID及资源账本冲突。

保持当前科研分支，不新增分支，因为实际监督器绑定该分支。

本轮不新增科学性能实验编号。

## 2. 理论研究员真实独立审核声明

理论研究员ChatGPT已实际访问GitHub，核验固定提交a33beeb8c3fce3c6cd3923c7db3c65fefb30042a及真实远程分支。

实际核查：

- 相对6354d22版本的24个变更文件。
- FOLLOWUP_REPORT.md。
- ENTRY_REVIEW_REQUIREMENTS.md。
- evaluate.py。
- evaluation_core.py。
- supervisor.py。
- cpu_followup_tests.py。
- v7实际生产证据门槛失败记录。
- v8专项CPU测试原始证据。
- 继承v6 CPU测试证据。
- 最新资源账本。
- v6及v8完整源码清单变化。

独立重新计算了17个关键文件SHA256，包括6个关键身份文件、ROUND-047全部10个源码文件及ROUND-047-TASK.md，全部匹配。

确认：

1. 完整验证阶段与30次推理计时阶段的峰值显存已分别记录。
2. 保持5次warmup、30次正式测量及原前向计时范围。
3. 推理计时阶段起止时间、原始耗时和总体设备负载已实现记录。
4. 每组完成后立即独立保存实际结果，禁止覆盖。
5. 仅七组全部完成且配对通过后才生成完整科学性能门槛结果。
6. 原终点合同、固定模型和终点计算源码未改变。
7. 原worker及Landlock隔离策略未改变。
8. 接受v6的16项CPU入口测试证据及v8的4项针对性测试证据。
9. v7模式名称不一致的真实失败记录得到保留，v8已修复。
10. 全部正式训练成果和历史证据继续保留。

正式审核结论：

INDEPENDENT_REVIEW_PASSED

审核范围：

EXP-035 endpoint and seven-group evaluation source and CPU entry readiness.

接受ROUND047-1固定终点合同及当前生产入口的源码、CPU工程准备成果。

不要求继续修改源码、重复CPU回归或重新GPU预检。

本审核未在服务器重新执行测试，未独立读取服务器二进制检查点内容，未实际执行GPU终点前向或正式评价。

113项源码清单中未被逐文件独立复算的依赖文件仍须由实际生产入口核验。

CPU测试不能替代真实GPU对象检查。

设备总体负载不能独立识别其他用户造成的资源竞争，实际资源及性能局限须继续披露。

仅允许在真实审核归档、科研负责人单独批准资源、实际入口身份核验和交互式人工确认通过后，执行一次固定GPU终点准入。

不授权正式验证集性能评价。

## 3. 真实独立审核文件归档

按照最新：

experiments/EXP-035/runs/EXP-035-INTEGRATION-007/ENTRY_REVIEW_REQUIREMENTS.md

在科研负责人明确认可上述独立审核结论后，创建：

experiments/EXP-035/runs/EXP-035-INTEGRATION-007/entry_review.json

字段使用以下真实固定身份。

status:

INDEPENDENT_REVIEW_PASSED

source_sha256:

97908a6575ed1f30b91f81adcb1d513c96a124e70fcff0259ab6678a72f6b85d

contract_sha256:

7215195be3ea0267abef5890d6a1570bd24d4b4b6e3ccb29ad211fb5f38fa4c3

cpu_sha256:

7130e67fbddfc0e8cab72d77fdd4bcb1a75d9b9eea76bf335fe83e0994f4bed4

固定模型清单SHA256：

b97d0050415160a42ad22e8240c73f0d43f7d03c409bb413258554f339c49871

reviewer_statement:

真实记录本任务第2节理论研究员审核声明及其限制，不扩大审核范围。

review_date_utc:

记录真实审核日期2026-12-01；如需时间戳，使用可确认的真实记录，不虚构精确时间。

保持原supervisor.py要求的字段格式。

禁止提前创建endpoint_review.json。

禁止伪造真实终点通过记录或候选评价准入锁。

## 4. 固定GPU终点任务

实际执行入口：

experiments/ROUND-047/supervisor.py

阶段：

endpoint

Run ID：

EXP-035-ENDPOINT-001

严格继承ROUND047-1合同的10项必要检查：

- training_identity
- load_all_fixed_models
- reload_exact_A2
- reload_exact_B2
- reload_exact_B3
- frozen_feature_A2
- frozen_feature_B2
- finite_logits_spikes
- state_and_file_protection
- train_only_isolation

保持原512张固定训练来源样本。

固定样本ID SHA256：

a20db5f227cb08ce106b055c48b6508e94fde95ed5b238c40ab7fe600fec2c28

8个64样本批次。

严格FP32。

关闭AMP、cuDNN TF32、matmul TF32及cuDNN benchmark。

eval/no_grad，正确神经元reset。

保持原恢复模型与推理模型精确等价检查。

A2与A1冻结特征脉冲一致。

B2与B1冻结特征脉冲一致。

B3不要求与B1脉冲一致。

保持原模型文件及持久状态保护检查。

仅允许读取物理隔离的train.npz。

禁止访问validation.npz、diagnostic.npz、原始混合批次及官方测试集。

禁止任何反向传播、优化器更新、训练或模型选择。

## 5. 固定三组第5轮推理模型身份

A2：

fa9df3492d4057af3087481a53010df2aeef9b24fe7671cf88ca1035522b546a

B2：

f2786fe5c54dda5f8deeb32fdd2e93c93ab2e96621421ef3d107e80c9b62782a

B3：

4972a6870da8f6ea3b59d2e1ec3cf94d1a8ca50a13eedecbd83eecd62b94428d

所有父模型、推理模型及恢复模型实际路径、SHA256以固定fixed_models.json为准。

保持原15个恢复检查点及3个纯推理检查点。

不重新保存、修改或替换任何模型。

## 6. 资源与人工启动

实际资源以科研负责人附加的明确授权为准。

拟议：

- 单张符合实验室共享规定的RTX4090。
- GPU墙钟上限600秒。
- CPU计算上限1200秒。
- 最低空闲显存16384 MiB。
- GPU利用率低于20%。
- 最低可用磁盘空间3 GiB。
- 新增训练0轮。
- 正式开发验证评价0次。

禁止Codex自行选择GPU并启动终点准入。

禁止Codex代替科研负责人输入真实人工授权。

真实终点准入须由科研负责人在实验室服务器交互式终端亲自启动。

入口格式：

.local/round014-venv/bin/python experiments/ROUND-047/supervisor.py endpoint EXP-035-ENDPOINT-001 "$REVIEW_COMMIT" "$GPU_UUID" 600 1200

REVIEW_COMMIT必须是包含真实entry_review.json的最终远程分支提交。

不能使用当前尚无审核文件的a33beeb8提交代替。

## 7. 本次Codex实际执行范围

本次只执行：

1. 核验当前分支及固定已审核源码Commit。
2. 核验原合同、固定模型清单及v8证据身份。
3. 保存真实entry_review.json。
4. 记录科研负责人实际批准的DEC-048范围。
5. 更新必要科研状态。
6. 提交并Push到当前科研分支。
7. 核验包含真实审核文件的最终远程Commit。
8. 提供真实终点启动命令及精确人工确认格式。

不修改生产源码、固定配置、合同、训练结果、模型或历史测试证据。

不重复CPU回归。

不重复GPU预检。

本次不执行任何GPU任务，不执行真实模型前向。

若固定身份不一致，保存实际异常并停止，不擅自替换审核内容。

## 8. 未来真实终点结果保护

真实终点准入执行后，必须保留全部真实检查记录、worker_result.json、授权记录、隔离记录、budget_finished.json、监督资源账本及运行日志。

只有全部10项实际检查通过且监督器成功退出后，才允许生成等待独立审核的候选评价准入锁。

不得将候选锁描述为正式评价授权。

如任何检查失败、超时或实际资源不足，保留全部部分结果，不自动重试，不调整原容差。

正式评价须等待终点归档、真实独立审核及科研负责人新授权。

## 9. GitHub科研状态更新

新增或更新：

research/ROUND-048-TASK.md

research/RESEARCH_STATE.md

research/DECISION_LOG.md

research/EXPERIMENT_PLAN.md

research/RESEARCH_HANDOVER.md

按现有规范更新必要实验状态。

明确：

- ROUND-047最终源码审核通过。
- EXP-035-TRAIN-001保持TRAINING_COMPLETED。
- 真实终点尚未执行。
- 正式评价尚未执行。
- EXP-035整体尚未完成。
- H-033/H-034/H-035保持UNTESTED。
- 理论版本v0.3.3不变。
- PD-TKD保持STOPPED。

不修改历史失败和已完成GPU预检证据。

## 10. 最终返回

- 实际科研分支。
- entry_review.json路径。
- 独立审核文件SHA256。
- 包含真实独立审核文件的最终远程Commit SHA。
- 最新v8固定源码、合同、CPU证据和模型清单身份。
- 实际修改文件清单。
- 实际科研负责人批准范围。
- 真实GPU终点准入启动命令。
- 精确人工挑战确认格式。
- 全部异常和阻塞。

完成审核归档和启动准备后立即停止。

不自动运行GPU终点准入。

不自动执行正式评价。

等待科研负责人亲自在服务器终端启动。

## 科研负责人实际授权

认可上述限定范围的独立审核并批准归档。批准一次负责人亲自交互启动的固定 GPU 终点准入：1 张符合共享管理规定的 RTX 4090，GPU 墙钟上限 600 秒，CPU 计算上限 1200 秒；显存至少 16384 MiB 空闲、GPU 利用率低于 20%、磁盘至少 3 GiB。Codex 本次只归档与准备，不启动 GPU；不批准正式验证评价。
