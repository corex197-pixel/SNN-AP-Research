# Codex科研执行任务：ROUND-050

# EXP-035最终终点审核归档及七组正式评价启动准备

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-050
- 继承实验：EXP-035
- 拟议科研决策：DEC-050，CONTINUE + EXECUTE FINAL EVALUATION
- 理论版本：v0.3.3
- 科学问题：Q-017
- 科研假设：H-033/H-034/H-035
- Controlled Baseline：UniSparse
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 当前分支：research/round-047-endpoint-evaluation-preparation
- 最新已审核归档Commit：116f7fca702fcf714c9a1bb78dce2f2c8eba10ce
- 实际终点运行Commit：de3a6d7e6484864cb781b25c6523f91b64c943dc
- 已审核生产源码Commit：a33beeb8c3fce3c6cd3923c7db3c65fefb30042a
- 正式训练Run：EXP-035-TRAIN-001
- 真实终点Run：EXP-035-ENDPOINT-001
- 工程Run：EXP-035-INTEGRATION-007
- 固定终点合同：ROUND047-1
- 拟执行正式评价Run：EXP-035-EVAL-001

使用前核查实际Run ID及资源账本冲突。

保持当前科研分支，不创建新分支，不新增科学性能实验编号。

## 2. 理论研究员真实独立审核声明

科研负责人已在服务器终端成功推送ROUND-049归档提交。

理论研究员ChatGPT已实际访问GitHub，确认远程分支头为：

116f7fca702fcf714c9a1bb78dce2f2c8eba10ce

比较相对de3a6d7e版本的26个变更文件，确认本轮仅增加原始证据、审计报告、资源账本及科研状态记录，未修改已审核生产源码。

实际读取了：

- ENDPOINT_ARCHIVE_REPORT.md。
- endpoint_archive_audit.json。
- endpoint_raw_evidence_manifest.json。
- endpoint_live_ledger.json。
- endpoint_archive_resource_ledger.json。
- 全部10个独立检查JSON。
- worker_result.json。
- worker_isolation.json。
- authorization.json。
- budget_finished.json。
- candidate_evaluation_admission_lock.json。
- endpoint.log。
- ROUND047-1原合同。
- fixed_models.json。
- ENTRY_REVIEW_REQUIREMENTS.md。
- 实际监督器check_endpoint_evidence准入逻辑。
- 原EXP-035配置。

独立重新计算全部17个终点原始证据文件的SHA256并核对文件大小，全部匹配。

全部10项独立检查文件与worker_result对应记录逐项一致。

实际worker结果backend=run，synthetic=false，10项必要检查全部PASSED，合同覆盖完整，无重复记录。

候选锁引用的授权、worker结果、预算及监督账本文件哈希一致。

监督器最终账本FINISHED，stage=endpoint，exit_code=0，timeout=null。

实际GPU墙钟33.921216558199376秒，已计量CPU46.559881秒，记录值均低于批准上限。

A2/B2/B3各512张固定训练来源样本、8个批次，样本ID哈希与合同一致。

三个恢复检查点和纯推理模型的实际身份与固定清单一致。

三组logits_exact=true、spikes_exact=true、all_finite=true、persistent_state_unchanged=true。

A2对A1、B2对B1的activation_fc1冻结特征差异数量均为0。

B3未执行与B1冻结特征一致性比较。

真实主进程及4个DataLoader worker各有8项受保护路径拒绝记录，errno=13。

正式独立审核结论：

INDEPENDENT_REVIEW_PASSED

审核范围：

EXP-035-ENDPOINT-001 fixed endpoint evidence and readiness for seven-group evaluation.

接受实际GPU终点证据、固定七组模型身份、原候选评价锁及监督器成功结束记录。

不要求重复训练、GPU预检、终点计算或CPU回归。

本审核仅针对GitHub真实归档证据及已审核源码，未重新执行服务器程序或独立读取服务器二进制模型。

原始证据未保存完整Logits和脉冲张量，精确相等为实际布尔检查结果。

activation_fc1脉冲检查不代表全部网络层。

批次大小由源码按照固定批次生成记录，未逐批独立保存。

Landlock证据覆盖读取及目录枚举，不代表写入隔离。

CPU计量可能遗漏短生命周期子进程。

原运行时精度证据存在已披露的记录范围限制。

仅允许在真实审核归档、科研负责人新资源批准、实际入口身份核验及交互式人工确认通过后执行一次固定七组开发验证评价。

本声明不代表正式评价已经执行或科学假设成立。

## 3. 真实终点审核文件归档

按照：

experiments/EXP-035/runs/EXP-035-INTEGRATION-007/ENTRY_REVIEW_REQUIREMENTS.md

在科研负责人明确认可上述审核结论后创建：

experiments/EXP-035/runs/EXP-035-INTEGRATION-007/endpoint_review.json

字段：

status:

INDEPENDENT_REVIEW_PASSED

endpoint_lock_sha256:

08e00f98bb717654c4eb0bf5bbd7d38e8618fe25d5f6fedfa599fb6cde507253

contract_sha256:

7215195be3ea0267abef5890d6a1570bd24d4b4b6e3ccb29ad211fb5f38fa4c3

reviewer_statement:

完整记录本任务第2节真实审核声明及证据限制，不扩大审核范围。

review_date_utc:

记录本次真实审核日期2026-12-02。如需精确时间，使用可确认的真实记录，不虚构时间戳。

保持supervisor.py规定字段及格式。

原候选评价准入锁不得修改。

原valid_evaluation_admission=false、formal_evaluation_authorized=false、PENDING及PENDING_EXTERNAL_AUDIT字段保持原样。

新的独立审核文件是独立证据，不是事后改写历史候选锁。

## 4. 固定身份核验

v8完整源码清单SHA256：

97908a6575ed1f30b91f81adcb1d513c96a124e70fcff0259ab6678a72f6b85d

ROUND047-1合同SHA256：

7215195be3ea0267abef5890d6a1570bd24d4b4b6e3ccb29ad211fb5f38fa4c3

固定七组模型清单SHA256：

b97d0050415160a42ad22e8240c73f0d43f7d03c409bb413258554f339c49871

v8 CPU证据SHA256：

7130e67fbddfc0e8cab72d77fdd4bcb1a75d9b9eea76bf335fe83e0994f4bed4

原源码独立审核文件SHA256：

6d3d17cca3058faf3f68dee1a95ff7dbed133ae51477121685d699648aff2bb9

原终点候选评价锁SHA256：

08e00f98bb717654c4eb0bf5bbd7d38e8618fe25d5f6fedfa599fb6cde507253

新的endpoint_review.json SHA256必须从实际文件计算，不得编造。

确认真实文件与已审核身份一致。

禁止修改生产源码、实验配置、合同、模型及历史证据。

## 5. 固定正式评价任务

严格继承原ROUND-035、ROUND-043、ROUND-047及ROUND047-1合同。

七组：

A0、A1、A2、B0、B1、B2、B3。

全部使用fixed_models.json绑定的实际固定模型。

A2/B2/B3仅使用第5轮固定推理模型。

固定配置：

- CIFAR-10。
- CifarNet。
- T=4。
- 固定4500张物理隔离开发验证样本。
- 严格FP32。
- AMP关闭。
- cuDNN TF32关闭。
- matmul TF32关闭。
- cuDNN benchmark关闭。
- Batch Size=64。
- workers=4。
- shuffle=False。
- drop_last=False。
- 70个完整64样本批次及20张尾批。
- eval/no_grad/reset。
- 七组使用完全一致的样本及批次边界。
- 保持原确定性输入转换和归一化。

验证数据仅允许在真实评价授权、Landlock建立之后读取。

验证文件固定SHA256：

a66be8c1c9c0b52154fa9be71bed249df4e1bac4c37d03ab5fc5fd1d2e6cb545

不得在本次启动准备阶段读取验证文件内容或计算其实际文件哈希。

禁止访问训练、诊断、混合原始训练批次及官方测试数据用于正式评价。

禁止优化器更新、反向传播、训练、重新剪枝、模型选择及修改任何持久化状态。

## 6. 固定评价指标与统计

保持原实现及口径：

- Accuracy。
- CE。
- FR_global及逐层FR。
- SOP_sample_weighted。
- SOP_author。
- 逐层SOP。
- 物理参数量及压缩率。
- 有效非零权重及其统计范围。
- 模型文件大小。
- 实际训练恢复成本。
- 完整评价峰值显存。
- 独立推理计时及峰值显存。

保存全部逐样本ID、label、prediction、correct、CE。

采用固定2000次配对Bootstrap。

seed=20261128。

NumPy default_rng PCG64。

95%百分位置信区间。

固定9项比较：

A1−A0。

A2−A1。

A2−A0。

B1−B0。

B2−B1。

B2−B0。

B3−B1。

B2−B3。

B2−A2。

保持原统计及门槛计算实现。

首64张固定验证样本进行5次预热、30次正式推理计时。

保存全部30次原始耗时、独立计时阶段峰值显存及总体设备负载。

SOP为理论活动运算计数，不等于实测硬件能耗。

单训练种子的样本Bootstrap不能解释为跨种子稳定性。

## 7. 原科学假设判定要求

H-033：

B2相对B0物理参数压缩率≥45%。

Acc_B0−Acc_B2≤0.2个百分点。

H-034：

Acc_B3−Acc_B2≤0.3个百分点。

1−t_B2/t_B3≥30%。

SOP_B2≤1.01×SOP_B1。

H-035：

在相同物理参数预算下报告：

Acc_B2−Acc_A2。

1−SOP_B2/SOP_A2。

保持原方向性探索标准，不新增数值门槛。

现有45.97%参数压缩、53.20%恢复耗时下降、76.94%训练峰值allocated显存下降证据保持不变。

正式评价完成后仅记录原数值性能门槛是否达到。

完整科学假设最终状态由理论研究员独立审查决定。

不得将点估计达到界值直接宣称为统计非劣效证明。

## 8. 正式评价资源及人工授权

实际资源以科研负责人明确批准为准。

拟议：

- 单张符合实验室共享规定的RTX4090。
- GPU墙钟上限1800秒。
- CPU计算上限5400秒。
- 最低空闲显存16384 MiB。
- GPU利用率低于20%。
- 至少3 GiB可用磁盘空间。
- 新增训练0轮。
- 固定七组评价一次。

不得由Codex自行选择GPU或启动正式评价。

不得自行输入真实人工授权。

由科研负责人在服务器交互式终端亲自启动并确认。

真实入口：

.local/round014-venv/bin/python experiments/ROUND-047/supervisor.py evaluate EXP-035-EVAL-001 "$REVIEW_COMMIT" "$GPU_UUID" 1800 5400

REVIEW_COMMIT必须为包含真实endpoint_review.json及全部指定证据的最终远程分支头。

不得使用尚无终点审核文件的116f7fca提交替代。

真实人工挑战使用APPROVE EXP-035 EVALUATE，绑定实际远程提交、源码、合同、模型、CPU证据、源码审核、终点候选锁、终点独立审核、GPU UUID及资源预算。

实际顺序和格式严格以当前监督器源码及真实提示为准。

## 9. 本次Codex实际执行范围

本次仅完成正式评价启动准备：

1. 核验本地及远程分支头。
2. 核验固定已审核身份。
3. 创建真实endpoint_review.json。
4. 保存科研负责人真实DEC-050批准范围。
5. 更新必要科研记录。
6. 提交并Push当前科研分支。
7. 核验最终远程分支头及审核文件身份。
8. 提供实际正式评价启动命令及完整人工确认格式。

仅进行必要CPU只读身份核验及Git归档工作。

建议使用独立300秒CPU准备预算，以科研负责人实际授权为准。

不重复CPU测试。

不修改源码。

本次GPU调用0次、真实模型前向0次。

禁止读取真实验证数据。

若实际固定身份冲突，保存异常并停止。

不允许Codex自动启动正式评价。

## 10. 未来正式评价结果保护

严格使用已通过源码审核的v8生产入口。

每完成一个组即独立保存真实评价结果。

全部七组完成并通过样本配对检查后，才能生成完整汇总、Bootstrap及性能门槛。

部分完成、失败、超时及资源不足均保留实际状态。

不得自动重试、覆盖原始结果或修改任何模型。

完成正式评价后停止，不自动启动新实验。

## 11. 科研状态及GitHub记录

更新：

research/ROUND-050-TASK.md

research/RESEARCH_STATE.md

research/EXPERIMENT_PLAN.md

research/DECISION_LOG.md

research/EXPERIMENT_REGISTRY.csv

research/RESEARCH_HANDOVER.md

明确记录：

- ROUND-049真实归档已同步GitHub。
- EXP-035-ENDPOINT-001独立审核通过。
- 原候选评价锁保持不变。
- 正式评价启动准备完成。
- 正式评价尚未实际执行。
- EXP-035整体尚未完成。
- H-033/H-034/H-035保持UNTESTED。
- 理论版本v0.3.3。
- PD-TKD保持STOPPED。

保留首次GPU预检失败及历史跨批次1e-5数值失败记录，不作事后追认。

## 12. 最终返回

1. 实际科研分支。
2. endpoint_review.json路径。
3. 实际终点独立审核文件SHA256。
4. 包含真实审核文件的最终远程Commit SHA。
5. 全部固定身份核验结果。
6. 实际修改文件清单。
7. 已批准评价资源范围。
8. 正式评价准确启动命令。
9. 精确人工挑战确认格式。
10. 本次实际CPU资源及全部异常。

完成独立审核归档及启动准备后立即停止。

不再开展任何额外工程开发。

不启动任何GPU计算或验证集评价。

等待科研负责人亲自在服务器执行正式评价。

## 科研负责人实际授权

认可上述限定范围的真实独立终点审核。批准一次负责人亲自交互启动的固定七组开发验证评价：一张符合共享规定的 RTX4090，GPU 墙钟上限 1800 秒，CPU 计算上限 5400 秒，启动时至少 16384 MiB 空闲显存、GPU 利用率低于 20% 和 3 GiB 可用磁盘。Codex 本次仅归档和准备，不执行 GPU 计算，不读取验证数据。
