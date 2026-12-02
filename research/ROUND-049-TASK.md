# Codex科研执行任务：ROUND-049

# EXP-035真实GPU终点准入归档及最终七组评价准备

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-049
- 继承实验：EXP-035
- 拟议科研决策：DEC-049，ARCHIVE + PREPARE FINAL EVALUATION
- 理论版本：v0.3.3
- 科学问题：Q-017
- 科研假设：H-033/H-034/H-035
- Controlled Baseline：UniSparse
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 当前分支：research/round-047-endpoint-evaluation-preparation
- 实际终点运行Commit：de3a6d7e6484864cb781b25c6523f91b64c943dc
- 已审核生产源码Commit：a33beeb8c3fce3c6cd3923c7db3c65fefb30042a
- 正式训练Run：EXP-035-TRAIN-001
- 真实终点Run：EXP-035-ENDPOINT-001
- 工程Run：EXP-035-INTEGRATION-007
- 固定终点合同：ROUND047-1
- 未来正式评价Run：EXP-035-EVAL-001

保持当前科研分支，不创建新分支，不新增科学性能实验编号。

## 2. 实际终点运行背景

科研负责人已在实验室服务器交互式终端亲自授权并执行真实GPU终点准入。

实际使用RTX4090 GPU UUID：

GPU-e682cddd-e16f-7159-1b78-45e674c55ea6

实际授权：

GPU墙钟600秒。

CPU计算1200秒。

根据终端真实输出：

- exit_code=0。
- timeout=null。
- gpu_wall_seconds=33.921216558199376。
- measured_cpu_seconds=46.559881。
- check-01.json至check-10.json全部存在。
- worker_result.json中10项检查全部显示PASSED。
- candidate_evaluation_admission_lock.json已经生成。

截图中实际检查顺序：

1. train_only_isolation。
2. training_identity。
3. load_all_fixed_models。
4. reload_exact_A2。
5. frozen_feature_A2。
6. reload_exact_B2。
7. frozen_feature_B2。
8. reload_exact_B3。
9. finite_logits_spikes。
10. state_and_file_protection。

候选锁仍为：

valid_evaluation_admission=false。

formal_evaluation_authorized=false。

independent_review=PENDING。

remote_sync=PENDING。

supervisor_exit_confirmation=PENDING_EXTERNAL_AUDIT。

上述历史候选锁状态正确，不得修改。

截图仅为辅助证据，最终结论必须依据服务器真实原始文件。

## 3. 理论研究员当前审查结论

ChatGPT已实际访问GitHub，重新读取固定运行版本中的：

- ROUND047-1合同。
- ENTRY_REVIEW_REQUIREMENTS.md。
- endpoint.py。
- worker.py。
- supervisor.py。
- evaluate.py。
- 原EXP-035/config.json。

截图中的10项检查名称与合同必要检查集合一致。

候选锁显示的源码、合同及固定模型清单身份与此前独立审核记录一致。

实际终点源码使用512张固定训练来源样本、8个64样本批次、严格FP32、eval/no_grad及正确reset。

恢复模型与推理模型的Logits及捕获的activation_fc1脉冲使用torch.equal进行精确比较。

A2/B2与各自紧凑父模型比较冻结的activation_fc1输出。

B3不要求与B1保持特征一致。

当前接受真实终点成功运行记录，但尚未独立读取全部实际对象级数值及原始文件。

最终endpoint_review.json必须等待理论研究员对归档结果完成真实独立审核。

本轮不提前签发最终正式评价准入。

## 4. 本轮唯一核心目标

完整归档EXP-035-ENDPOINT-001真实结果，核查终点合同覆盖、对象级证据、固定身份、资源账本及原候选锁。

将实际证据同步GitHub，供理论研究员独立审核。

本轮不修改任何生产源码。

不重新进行GPU预检、训练、终点前向或正式验证评价。

不重新执行历史CPU测试。

## 5. 原始证据归档

读取服务器实际目录：

experiments/EXP-035/runs/EXP-035-ENDPOINT-001/

保存和提交：

- authorization.json。
- budget_finished.json。
- candidate_evaluation_admission_lock.json。
- check-01.json至check-10.json。
- endpoint.log。
- worker_isolation.json。
- worker_result.json。

读取并归档实际持久监督账本：

experiments/EXP-035/runs/EXP-035-INTEGRATION-007/endpoint_live_ledger.json

计算上述全部原始文件SHA256。

保存独立原始证据清单。

禁止修改、覆盖、重新序列化原始JSON或调整其状态字段。

不修改任何训练检查点或固定父模型。

## 6. 完整性及固定身份审计

核查：

1. 实际交互式人工授权。
2. 实际运行Commit与远程审核身份。
3. 固定生产源码、CPU证据、合同及模型清单身份。
4. 原始worker_result.json中backend=run。
5. synthetic=false。
6. 合同10项必要检查全部具有唯一对应记录。
7. 所有实际检查均为PASSED，且actual字段完整。
8. check-01至check-10与worker_result记录逐项一致。
9. 候选锁引用的授权、结果、预算及监督账本哈希全部匹配。
10. 监督器账本state=FINISHED、stage=endpoint。
11. 实际exit_code=0且timeout=null。
12. 监督账本与budget_finished.json实际资源数值一致。
13. 实际GPU/CPU计量未超过各自批准上限。
14. 实际终点result中无验证访问声明及其对应隔离证据。
15. 全部异常和实际警告记录。

严格依据真实数据审计，不能只重复PASSED状态。

若存在缺失、身份冲突、合成记录或实际计算证据不完整，保存真实异常并停止。

不自动补测或重试。

## 7. 关键固定身份

v8源码清单SHA256：

97908a6575ed1f30b91f81adcb1d513c96a124e70fcff0259ab6678a72f6b85d

ROUND047-1合同SHA256：

7215195be3ea0267abef5890d6a1570bd24d4b4b6e3ccb29ad211fb5f38fa4c3

固定模型清单SHA256：

b97d0050415160a42ad22e8240c73f0d43f7d03c409bb413258554f339c49871

v8 CPU证据SHA256：

7130e67fbddfc0e8cab72d77fdd4bcb1a75d9b9eea76bf335fe83e0994f4bed4

entry_review.json此前归档SHA256：

6d3d17cca3058faf3f68dee1a95ff7dbed133ae51477121685d699648aff2bb9

以实际固定文件重新核验。

新的candidate_evaluation_admission_lock.json SHA256必须从服务器真实文件计算，不得编造。

## 8. 实际对象级终点证据审计

对A2/B2/B3逐组报告：

- 实际第5轮恢复检查点SHA256。
- 实际第5轮推理模型SHA256。
- 实际检查样本数量。
- 实际样本ID哈希。
- 实际批次数量及各批次大小。
- logits_exact。
- spikes_exact。
- all_finite。
- persistent_state_unchanged。
- A2/B2实际冻结特征feature_mismatch。

固定样本ID SHA256：

a20db5f227cb08ce106b055c48b6508e94fde95ed5b238c40ab7fe600fec2c28

每组必须为512张样本、8个64样本批次。

严格继承原合同要求。

不能将B3记录中的feature_mismatch默认值解释为已经执行了B3与B1的冻结特征比较。

不能将activation_fc1脉冲一致性扩大解释为全部网络层脉冲一致。

原源码通过torch.equal验证精确相等；如果未独立保存最大绝对误差及完整原始张量，则如实报告布尔等价证据，不反向伪造张量或数值记录。

核查七个固定模型实际加载记录及参数、结构身份。

区分七组模型加载与三组实际恢复/推理前向检查，不将其混淆。

## 9. 数据隔离及精度审核

读取真实worker_isolation.json。

核查实际：

- Landlock隔离阶段为endpoint。
- 主进程隔离前后线程数及受保护文件描述符检查。
- 主进程8项受保护路径拒绝记录。
- 4个真实DataLoader worker各8项拒绝记录。
- 实际拒绝errno=13。
- 原始混合训练批次、验证、诊断及官方测试文件受保护。
- train.npz实际身份核验。
- worker真实调用范围。

保存原始精度配置及模型身份记录：

严格FP32。

AMP关闭。

cuDNN TF32关闭。

matmul TF32关闭。

cuDNN benchmark关闭。

CPU线程数2。

明确当前证据范围及没有独立保存的运行时信息。

本次归档禁止读取validation.npz内容，包括禁止为了提前核验而计算其实际文件哈希。

真实验证文件身份核验只能在未来独立评价授权及Landlock建立之后进行。

## 10. 训练成果及历史证据保护

保留：

EXP-035-TRAIN-001。

A2/B2/B3全部15个恢复检查点。

三个固定第5轮推理模型。

此前四个固定父模型。

EXP-035-PREFLIGHT-001真实失败记录。

EXP-035-PREFLIGHT-002真实通过记录。

原跨批次1e-5数值失败及其专项诊断。

原ROUND047-1合同。

原v6和v8 CPU测试证据及历史失败记录。

不得事后追认原跨批次数值门槛通过。

不得根据本次终点成功修改任何科学性能门槛。

## 11. 未来正式评价启动准备

读取：

experiments/EXP-035/runs/EXP-035-INTEGRATION-007/ENTRY_REVIEW_REQUIREMENTS.md

核查未来真实评价必须存在：

endpoint_review.json

其规定字段包括：

- status。
- endpoint_lock_sha256。
- contract_sha256。
- reviewer_statement。
- review_date_utc。

本轮不得自行生成INDEPENDENT_REVIEW_PASSED记录。

仅返回实际候选锁SHA256和需要理论研究员独立审核的原始证据。

未来评价入口保持：

.local/round014-venv/bin/python experiments/ROUND-047/supervisor.py evaluate EXP-035-EVAL-001 "$REVIEW_COMMIT" "$GPU_UUID" "$GPU_SECONDS" "$CPU_SECONDS"

REVIEW_COMMIT必须是未来包含真实endpoint_review.json及全部指定原始证据的远程分支头。

本次不得提供虚构的最终审核Commit。

本轮不修改评价生产源码。

## 12. 固定未来七组正式评价方案

保持：

A0、A1、A2、B0、B1、B2、B3。

固定4500张物理隔离开发验证样本。

T=4。

严格FP32。

AMP和TF32关闭。

Batch Size=64。

workers=4。

shuffle=False。

drop_last=False。

70个64样本批次及20张尾批。

eval/no_grad/reset。

固定第5轮模型。

统一样本ID及标签顺序。

2000次配对Bootstrap。

seed=20261128。

NumPy default_rng PCG64。

95%百分位置信区间。

保持原9项主要配对比较。

同时保持原首64张样本、5次预热、30次正式推理计时的方案。

不增加评价模型、指标门槛、训练轮数或超参数搜索。

本轮只确认未来配置身份，不执行真实评价。

## 13. 原科学假设

H-033：

B2相对B0物理参数压缩率≥45%。

Acc_B0−Acc_B2≤0.2个百分点。

H-034：

Acc_B3−Acc_B2≤0.3个百分点。

1−t_B2/t_B3≥30%。

SOP_B2≤1.01×SOP_B1。

H-035：

在相同物理参数预算下比较B2与A2的准确率差及SOP下降比例。

保持原方向性探索标准。

三个完整科学假设继续保持UNTESTED。

已有45.97%物理参数压缩、53.20%恢复耗时下降和76.94%训练峰值allocated显存下降证据保持不变。

显存结果继续作为辅助描述性证据。

不新增科学门槛。

## 14. 资源及停止条件

拟议新增CPU归档预算300秒，以科研负责人真实批准为准。

新增GPU预算0秒。

不重新使用先前未使用的GPU额度。

真实模型前向0次。

真实模型反向0次。

优化器更新0次。

新增训练0轮。

真实验证评价0次。

只允许读取现有证据、计算哈希、进行必要CPU统计复核及GitHub归档。

禁止重新加载验证、诊断、原混合训练批次及官方测试数据。

保留历史CPU统计不完整的限制。

若发现阻塞性证据问题或预算不足，保存真实状态并停止。

## 15. GitHub科研交付

提交完整真实终点原始证据。

新增独立终点归档审计报告、必要检查覆盖映射及原始文件SHA256清单。

实际审计文件名称按仓库已有规范确定。

更新：

- research/ROUND-049-TASK.md。
- research/RESEARCH_STATE.md。
- research/DECISION_LOG.md。
- research/EXPERIMENT_PLAN.md。
- research/EXPERIMENT_REGISTRY.csv。
- research/RESEARCH_HANDOVER.md。

记录实际DEC-048终点执行及科研负责人批准的DEC-049归档范围。

终点原始证据核验成功后，记录终点实际执行完成、10项通过及等待独立审核。

不能将候选锁标记为正式评价授权。

EXP-035整体仍未完成正式验证评价。

保持H-033/H-034/H-035为UNTESTED。

保持理论版本v0.3.3。

PD-TKD保持STOPPED。

## 16. 最终返回

1. 实际科研分支及最终远程Commit SHA。
2. 真实终点原始证据路径。
3. 10项实际检查覆盖及对象级详细结果。
4. A2/B2/B3真实恢复与推理等价证据。
5. A2/B2真实冻结特征比较。
6. 实际数据隔离记录。
7. 真实候选评价准入锁SHA256。
8. 真实监督器账本及资源核验结果。
9. 全部实际异常及证据限制。
10. 独立终点审核报告。
11. 未来endpoint_review.json所需身份字段。
12. 未来正式评价资源预算建议。

此前正式评价预算建议为单张RTX4090、GPU墙钟1800秒、CPU计算5400秒，本轮保持为待审建议，不视为已经批准。

完成归档后立即停止。

不开展任何额外工程开发。

不修改已经审核的生产源码。

不自动生成最终独立审核通过记录。

不自动启动GPU评价。

等待理论研究员独立审核及科研负责人最终正式评价授权。

## 科研负责人实际授权

批准 DEC-049，只开展真实终点证据归档与 CPU 审计，新增 CPU 上限 300 秒，GPU 使用 0；禁止重复终点、生产源码修改、正式验证评价及官方测试。
