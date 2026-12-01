# Codex科研执行任务：ROUND-043

# EXP-035前瞻性固定批次准入协议修订与剩余GPU预检准备

## 1. 任务身份

- 项目：SNN-AP Research
- 轮次：ROUND-043
- 继承实验：EXP-035
- 拟议科研决策：DEC-043，REFINE + RESUME PREFLIGHT
- 理论版本：v0.3.3
- 科学问题：Q-017
- 科研假设：H-033/H-034/H-035
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-042-batch-diagnosis-review
- 固定起始提交：39ef5487e52acad8a111eed2693f8578a18ad937
- 原GPU预检：EXP-035-PREFLIGHT-001
- 原预检执行提交：fe5ac60f3eaa66a04c247dd7aea9841c627e30df
- 已完成专项诊断：EXP-035-BATCH-DIAG-001
- 专项诊断执行提交：00bafa03d374ccf5b0e2eefd7e83668c2d07456f
- 建议分支：research/round-043-fixed-batch-preflight
- 后续真实GPU预检建议Run ID：EXP-035-PREFLIGHT-002

实际编号使用前核查冲突。

不新增正式科学性能实验编号。

## 2. 理论研究员独立审查结论

ChatGPT已实际访问GitHub并核查ROUND-042完整诊断报告、D2原始JSON、25项逐层CSV、CPU复算源码、真实授权、环境、模型保护及原预检合同。

接受EXP-035-BATCH-DIAG-001限定范围的执行完整性及已归档结果。

真实证据：

- 时间平均Logits最大绝对误差0.07625126838684082。
- 归一化误差0.0066268290131786915。
- 逐时间步最大绝对误差0.30500566959381104。
- 原1e-5容差失败。
- 同批次重复推理逐元素一致。
- 七个LIF模块reset记录正常。
- conv3.conv首次可观察连续值误差5.173683166503906e-05。
- conv3.activation脉冲差异0。
- conv4.activation在样本ID 0、第4时间步出现1个脉冲差异。
- activation5对应9个脉冲差异。
- activation_fc1对应4个脉冲差异。
- 三个样本最终预测和正确性均不变。
- D3按照固定条件未执行。

该现象符合浮点路径差异及脉冲阈值敏感性解释，但根本原因未被直接证实。

不能宣称结构化剪枝导致了该现象。

不能宣称完整验证集结果不受影响。

结束当前批次差异专项研究，不再开展额外膜电位或后端实验。

## 3. 本轮核心目标

在保留原历史合同与失败证据的前提下，建立新版本的前瞻性固定批次GPU准入合同。

对现有ROUND-038生产预检程序进行有限修改，使其能够在后续独立授权后完成真实GPU预检。

本轮只执行CPU实现与必要回归测试。

不得启动真实GPU计算。

不重新开发工程框架。

## 4. 必须读取的固定资料

- AGENTS.md
- research/ROUND-035-TASK.md
- research/ROUND-038-TASK.md
- research/ROUND-039-TASK.md
- research/ROUND-040-TASK.md
- research/ROUND-042-TASK.md
- experiments/EXP-035/config.json
- experiments/EXP-035/runs/EXP-035-INTEGRATION-004/preflight_contract.json
- experiments/EXP-035/runs/EXP-035-DIAG-AUDIT-001/REPORT.md
- experiments/EXP-035/runs/EXP-035-DIAG-AUDIT-001/ADMISSION_DRAFT.md
- experiments/EXP-035/runs/EXP-035-DIAG-AUDIT-001/D2_layers.csv
- experiments/EXP-035/runs/EXP-035-BATCH-DIAG-001/下的真实诊断证据

重点复用：

- experiments/ROUND-038/supervisor.py
- experiments/ROUND-038/worker.py
- experiments/ROUND-038/policy.py
- experiments/ROUND-038/workload.py
- experiments/ROUND-038/finalizer.py
- experiments/ROUND-038/recovery_utils.py
- experiments/ROUND-040/下的诊断及资源历史绑定实现
- experiments/ROUND-037/evaluation.py
- vendor/UniSparse/utils/utils.py中的SOPMonitor

不修改vendor官方源码。

## 5. 历史证据保护

必须保留：

EXP-035-PREFLIGHT-001=PREFLIGHT_FAILED。

EXP-035-BATCH-DIAG-001=COMPLETED，限定训练来源专项诊断。

原ROUND039-1合同、SHA256及其1e-5跨批次门槛保持原样。

原失败账本与专项诊断账本保持原样。

不得删除历史账本以允许新运行。

不将未完成的SOP、AMP、冻结、恢复和溢出检查标记PASSED。

不追认原预检通过。

不改变H-033/H-034/H-035科学性能门槛。

如用户批准DEC-043，明确记录这是基于真实诊断证据批准的新前瞻性工程准入合同，而不是原合同被证明已经满足。

## 6. 新预检合同的唯一实质性变更

继承原ROUND039-1全部适用对象级要求。

将原复合检查：

fp32_reset_tail_and_sop

拆分为以下独立检查：

A. fp32_same_batch_repeatability_and_reset。

B. fixed_partition_sample_coverage_and_weighted_aggregation。

C. sop_fixed_activity_counting_correctness。

D. cross_batch_sensitivity_disclosure。

A/B/C为必须实际通过的准入条件。

D要求保留跨批次真实误差、脉冲差异及原1e-5判定，不再要求该数值门槛通过才允许未来固定批次实验。

D的完成表示诊断证据真实、完整且已披露，不得将数值失败字段改为PASSED。

D可以继承已归档的EXP-035-BATCH-DIAG-001，绑定实际源码、合同、运行及原始证据SHA256，无须重复专项诊断。

新旧合同必须分别记录，明确映射关系及修改理由。

原结构等价、冻结、AMP、恢复、身份及数据隔离要求不变。

不得继续增加与当前科研问题无关的工程检查。

## 7. 固定批次及同批重复性

保持未来正式评价配置：

- 固定4500张开发验证样本及原顺序。
- Batch Size=64。
- 70个完整批次及最后20张尾批。
- shuffle=False。
- drop_last=False。
- 七组模型批次边界完全一致。
- T=4。
- eval/no_grad。
- 严格FP32。
- AMP关闭。
- cuDNN及matmul TF32关闭。
- 相同实际后端及软件配置。

未来GPU预检仅使用训练来源数据。

固定train.npz前84个有序训练ID，构成64+20两个批次，作为真实评价边界工程检查样例。

对A0/A1/B0/B1分别核查：

- 固定输入身份。
- 相同模型、相同批次划分的重复前向。
- 时间步及平均Logits逐元素重复性。
- 有限性。
- 全部神经元reset状态。
- 持久化模型状态不变。
- 固定样本ID无缺失、重复或错序。

同批次重复比较与跨批次形状比较必须分开。

如果同批次重复性、有限性或reset异常，保留真实失败记录并停止，不自动放宽要求。

预检样本只用于工程正确性，不能作为分类性能评价。

## 8. 尾批统计正确性

独立实现或复用实际未来评价使用的聚合函数。

定义：

Accuracy = total_correct / total_samples。

CE = total_per_sample_CE / total_samples。

SOP_sample_weighted = total_SOP / total_samples。

SOP_author继续按原历史定义单独报告。

使用可解析的合成样例测试：

- 完整批次与不等大小尾批。
- 样本漏计和重复拒绝。
- 正确性与CE逐样本聚合。
- 错误的批次均值平均方法能够被识别。

未来真实GPU预检使用固定64+20训练样本，核查实际样本顺序、数量、最后20个样本的计入及独立CPU统计复算。

不要求不同Batch Size重新前向后的Logits相等来证明统计正确性。

不得改变未来实际4500样本评价协议。

## 9. SOP统计正确性

读取UniSparse真实SOPMonitor源码及历史指标口径。

固定已经产生的脉冲张量、有效连接掩码及卷积参数后，单独测试理论计数的正确性与按样本划分可加性。

对小型可精确计数的合成脉冲及掩码样例，使用独立枚举或其他独立精确计数实现核查实际SOP函数。

覆盖当前实际使用的稀疏卷积与普通卷积计数路径、padding、stride、dilation、groups以及适用的跳过层规则。

不额外测试与CifarNet无关的模块。

未来真实GPU检查记录固定批次下的：

- 实际被监控层集合。
- 层级脉冲及计数单位。
- 真实SOP记录。
- 固定输入脉冲与权重掩码的独立参考计数。
- 层级计数与总量聚合。
- 样本数归一化。

真实张量的浮点求和误差检查应在执行之前明确依据及容差，不使用根据本次新GPU结果反向确定的标准。

如参考计数发现实际统计实现存在错误，保留失败并停止，不强行匹配历史数值。

不将重新执行不同批次形状导致的真实脉冲变化误判为SOP聚合错误。

SOP仍为理论活动运算量，不代表实测能耗。

## 10. 补足原结构等价有限性证据

建议复用原结构检查，重新核查A1/B1各512张固定训练来源样本。

原8批、每批64、固定确定性转换保持不变。

在任何误差最大值计算之前，显式核查：

- 门控父模型完整逐时间步Logits。
- 紧凑模型完整逐时间步Logits。
- 时间平均Logits。
- 用于结构比较的脉冲张量。

全部应为有限数值。

原平均Logits最大绝对误差≤1e-5及保留神经元脉冲差异为0的必要门槛保持不变。

保存有限性及实际误差证据，避免NaN被最大值聚合掩盖。

不重新剪枝或重新保存固定模型。

## 11. 其余对象级检查完全继承

直接复用ROUND-039修正后的真实GPU工作负载。

完整保留：

- 实际CUDA/CuPy及Landlock隔离。
- 真实DataLoader workers和训练ID核查。
- A2/B2仅fc2优化器范围。
- B3全模型CE优化器范围。
- 三组真实AMP有限梯度及正常更新。
- A2/B2全步骤冻结保护。
- B3 BN适应及固定软阈值。
- 手动稀疏更新次数为0。
- 独立临时对象AMP溢出跳步。
- 真实磁盘恢复。
- 非初始调度器状态恢复。
- 磁盘读取的Python/NumPy/Torch/CUDA RNG恢复。
- 连续与恢复分支下一步完全一致。
- 最终固定模型哈希及状态保护。

原首256张训练样本、增强随机控制、两次连续更新及第二次更新的磁盘重放不变。

全部更新仅作用于临时对象。

不产生正式训练Epoch或正式训练终点模型。

未实际运行的检查保持PENDING。

## 12. 资源账本及新Run ID

不得通过删除原preflight_live_ledger.json解除旧运行阻塞。

为新版本预检建立独立的持久化账本位置。

新入口必须绑定并核验：

- 原失败预检账本。
- 已完成专项诊断账本。
- 新准入合同。
- 实际源码清单。
- 原固定实验配置。
- 新CPU回归证据。
- 独立审查Commit。
- 未来单独批准的GPU及CPU额度。

原失败预算和专项诊断预算不得自动转移。

保留成熟监督器及一次性人工控制机制。

新合同路径、运行身份及候选锁绑定应最小化参数适配，不重新开发监督器。

合成测试不能生成真实训练候选锁。

只有后续真实预检全部新必要条件满足、监督器成功退出且资源没有超限时，才可形成等待独立审核的候选锁。

候选锁不等于正式训练授权。

## 13. 本轮CPU验收

仅针对新合同及有限修改执行：

- 新旧合同差异与覆盖映射核查。
- 原失败记录不可变检查。
- 尾批聚合合成测试。
- SOP独立参考计数合成测试。
- 非有限值拒绝测试。
- 新必要检查与历史诊断证据绑定测试。
- 新账本继承及原账本保护测试。
- 受影响生产入口的必要CPU回归测试。
- 合成运行不得形成真实训练授权的检查。

不重新运行无关历史探针。

不要求本轮实现正式训练、终点准入及正式评价生产入口。

不得再次进入大范围工程开发。

## 14. 资源授权范围

本轮拟议追加CPU计算预算600秒，以用户实际批准为准。

允许已有证据读取、有限源码修改、合同生成及必要CPU测试。

禁止：

- GPU运行。
- 真实模型前向及反向。
- 优化器更新。
- 正式训练。
- 真实验证图像及标签读取。
- 原始混合数据或官方测试集访问。
- 重新分割数据。
- 重新构建A1/B1。
- 新剪枝方法或蒸馏方法。
- 新超参数搜索。

后续一次真实GPU预检拟议预算为GPU墙钟600秒、CPU计算1200秒，尚未获得授权。

本轮不得自动执行GPU预检。

## 15. GitHub交付

新增ROUND-043任务、独立工程Run记录及新预检合同。

提供：

1. 新旧合同逐项差异及继承映射。
2. 原历史失败证据保护记录。
3. 固定批次及SOP验证实现。
4. 结构等价有限性补充实现。
5. 必要CPU测试真实结果。
6. 全部待执行真实GPU检查。
7. 新源码、配置、合同及CPU证据SHA256。
8. 原失败及专项诊断资源账本身份。
9. 最新远程Commit SHA。
10. 后续真实GPU预检的准确启动命令及人工确认格式。
11. 实际CPU资源消耗与计量局限。

更新RESEARCH_STATE、DECISION_LOG、EXPERIMENT_PLAN、EXPERIMENT_REGISTRY及RESEARCH_HANDOVER。

记录真实用户批准的DEC-043范围。

保留DEC-041实际诊断人工授权记录；不得虚构缺失的独立批准文本。

理论版本v0.3.3不变。

H-033/H-034/H-035保持UNTESTED。

EXP-035保持BLOCKED，直到未来真实对象检查及独立准入完成。

PD-TKD保持STOPPED。

提交并Push至独立科研分支。

完成有限修改和CPU验收后停止。

等待理论研究员审核及科研负责人真实GPU预检新授权。