# Codex科研执行任务：ROUND-037

# EXP-035实际执行入口最终集成

## 1. 任务身份

- 项目：SNN-AP Research
- 轮次：ROUND-037
- 实验：继续EXP-035
- 科研决策：DEC-037，REPAIR + FINALIZE
- 理论版本：v0.3.3
- 科学问题：Q-017
- 科研假设：H-033、H-034、H-035
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-036-structured-baseline-integration
- 固定起始提交：f662966fe29284497f5a8212d674185c543062b7
- 建议分支：research/round-037-structured-baseline-final-integration
- 建议工程Run ID：EXP-035-INTEGRATION-002

实际编号使用前核查冲突。

本轮不新增科学性能实验编号，不修改理论或科研假设。

## 2. 最重要的执行要求

ROUND-035及ROUND-036连续两轮未完成真实训练与评价入口。

本轮不再开展独立静态可行性研究、重复数据准备、重复A1构建或独立Landlock原型研究。

本轮唯一核心交付是：

**实现完整、能够在未来真实准入及人工授权通过后运行的四阶段科研执行程序，并通过当前授权范围内的CPU集成测试。**

任务优先级：

P0：实际四阶段入口及调度。

P0：真实模型加载、训练、评价和数据隔离集成。

P0：检查点恢复、资源监督、远程身份及人工授权。

P1：实际入口CPU正负向测试。

P2：实验报告及科研文档归档。

不要先完成大量文档，再将核心程序作为未完成事项留给下一轮。

除非出现真实技术阻塞或资源限制，否则持续完成核心实现，而不是提交新的部分草稿后提前结束。

不因追求完成率而伪造结果或绕过科研检查。

## 3. 继承原协议

完整读取：

- AGENTS.md
- research/ROUND-035-TASK.md
- research/ROUND-036-TASK.md
- research/RESEARCH_STATE.md
- research/RESEARCH_HANDOVER.md
- experiments/EXP-035/config.json
- experiments/EXP-035/admission_contract.json
- experiments/EXP-035/runs/EXP-035-INTEGRATION-001/REPORT.md
- experiments/EXP-035/runs/EXP-035-INTEGRATION-001/implementation_audit.json
- experiments/EXP-035/runs/EXP-035-INTEGRATION-001/admission_contract.json
- experiments/EXP-035/runs/EXP-035-INTEGRATION-001/gpu_checklist.json

上述固定提交中的任务文件包含完整模型身份、数据身份、公式、实验配置及评价条件，全部继续有效。

不得因本轮提示词缩短而忽略任何原科学要求。

## 4. 直接复用已有成果

保留U0、U2、A1、B1全部固定模型。

保留已生成train.npz、validation.npz、diagnostic.npz。

不重新构建A1，不重新剪枝，不重新分割数据。

继承ROUND-036独立CPU路径的真实DataLoader四worker隔离证据。

该证据仅适用于已测试路径，不能代替未来GPU真实训练入口隔离检查。

保留所有历史失败记录和原始文件。

## 5. 优先复用成熟代码

重点读取：

- experiments/ROUND-026/run.py
- experiments/ROUND-026/gate.py
- experiments/ROUND-030/下的优化器恢复及远程身份实现
- experiments/ROUND-031/train.py
- experiments/ROUND-031/endpoint_admission.py
- experiments/ROUND-031/launch_guard.py
- experiments/ROUND-031/io_utils.py
- experiments/ROUND-032/entry.py
- experiments/ROUND-032/supervisor.py
- experiments/ROUND-032/evaluation.py
- experiments/ROUND-036/train_engine.py
- experiments/ROUND-036/eval_engine.py
- experiments/ROUND-036/confinement.py
- experiments/ROUND-036/worker_probe.py
- experiments/ROUND-036/sampling.py
- experiments/ROUND-036/statistics.py

优先适配此前真正运行成功的ROUND-026、031、032实现，不重新编写通用科研管理框架。

不得直接执行具有历史实验目录写入副作用的旧入口。

保持vendor官方代码不变。

## 6. 核心交付一：实际四阶段入口

必须实现四个真实独立进程阶段：

1. GPU对象级预检。
2. 正式训练。
3. 固定终点准入。
4. 正式评价。

每个入口具有完整的实际执行分支，而不是TODO、无条件拒绝占位符或未连接的计算函数。

实现统一资源监督及实际启动命令。

预检、训练、终点准入及评价必须遵守原独立准入合同。

不同阶段的授权不得互相替代。

默认拒绝未经授权的真实执行。

本轮可以通过合成依赖替身执行实际入口测试，但不得进入真实模型计算路径。

## 7. 核心交付二：完整训练实现

固定三组：

A2：从A1独立加载，仅fc2 CE微调。

B2：从B1独立加载，仅fc2 CE微调。

B3：从B1独立加载，全模型CE微调。

每组5轮，合计15个正式Epoch，全部保持ROUND-035原配置。

本轮训练代码必须完成：

- 固定模型加载与实际结构验证。
- 1024个隐藏神经元及19839844参数检查。
- 真实优化器参数范围绑定。
- AMP成功更新和跳步记录。
- 训练CE及准确率。
- 固定采样顺序及每轮44800样本核查。
- 冻结状态、BN及软阈值保护。
- 手动稀疏更新禁止及计数。
- 原子恢复检查点。
- 优化器、调度器、GradScaler及RNG恢复。
- 第5轮纯推理检查点。
- 模型身份、实际训练耗时及峰值显存。
- 失败、部分完成和资源停止记录。

ROUND-036草稿中的计算逻辑可继承，但须完成上述未集成部分。

继承历史采样公式12450+epoch及worker种子99912450+epoch，严格核查原train索引顺序。

保留原训练行为，不新增任何损失函数、剪枝策略或调参。

## 8. 核心交付三：完整评价实现

固定A0、A1、A2、B0、B1、B2、B3七组。

严格继承ROUND-035固定评价配置及指标。

必须实现：

- 固定父模型及实际第5轮终点加载。
- 独立评价准入锁主动核验。
- 实际人工授权。
- validation.npz专用加载器。
- 4500个固定验证ID和顺序严格核验。
- 真实尾批20张检查。
- FP32、AMP和TF32控制。
- Logits及CE有限性检查。
- 神经元reset。
- Accuracy、CE、FR、SOP及参数指标。
- 评价前后模型状态及文件哈希保护。
- 完整逐样本结果。
- 固定2000次配对Bootstrap及原九项比较。
- 原推理计时协议。
- H-033/H-034数值门槛及H-035方向性结果。
- 全部原交付文件。

不修改原SOP计算口径和统计定义。

不将点估计通过解释为统计非劣效成立。

本轮只实现及合成测试，不执行真实评价。

## 9. 核心交付四：Landlock正式入口集成

复用已通过CPU测试的Landlock机制。

确保未来真实训练、训练预检和训练来源终点检查均运行于受限进程。

不能只将Landlock留在独立worker_probe脚本中。

必须将限制绑定至实际入口，并在构造数据加载器前施加限制。

核查已有文件描述符、受保护内存继承、线程及子进程范围。

禁止科研根目录、整个HOME或数据根目录宽泛白名单。

允许必要运行时、代码、指定模型、train.npz及专用输出路径。

注意Landlock现有READ_FILE/READ_DIR规则不是写入防护。历史实验输出保护须独立实现。

使用实际入口的CPU测试模式确认：

- 真实train.npz正常加载。
- 四个实际DataLoader worker正常获取训练样本。
- 主进程和worker均无法打开受保护文件。
- 不调用真实模型前向。
- 与未来正式训练使用相同的隔离启动和数据加载路径。

此前独立CPU探针无需机械重复；本轮验证重点是实际入口是否已经接通。

CUDA/CuPy实际运行时隔离仍保留为未来GPU预检必要项目。

## 10. 核心交付五：准入与监督

遵守AGENTS.md第17至22节。

复用历史经过验证的远程身份、人工授权及准入锁逻辑。

绑定：

- 实际模型身份。
- 数据身份。
- 代码与配置身份。
- 预先确定的必需测试合同。
- 实际对象证据。
- 远程Commit。
- 独立审核及人工授权。
- 累计资源账本。

不从实际通过的测试反向定义必需检查集合。

正式训练和评价分别建立准入锁。

实现实际入口正负向测试，使用合成测试对象及执行调用计数。

所有拒绝路径不得构造受影响的数据加载器或启动被禁止的模型执行。

合成正向测试必须能够进入预期替身执行路径，以排除无条件拒绝占位符。

## 11. 本轮CPU验收清单

只有以下项目全部实现并获得相应证据，才能标记本轮工程准备通过：

- 四阶段实际入口已经实现。
- 实际模型加载逻辑已经接通。
- 三组完整训练逻辑已经接通。
- 七组完整评价逻辑已经接通。
- Landlock真实入口集成已经完成。
- 实际入口CPU worker隔离测试通过。
- 检查点保存与恢复执行路径已经实现。
- 远程身份、人工授权和资源监督已经实现。
- 实际入口CPU负面及合成正向测试通过。
- 输出文件及科研门槛计算逻辑已经实现。
- 未执行GPU检查明确保持PENDING。

静态语法检查不能替代集成测试。

合成测试不能替代真实GPU对象级证据。

阶段A工程准备通过不等价于EXP-035正式实验完成。

## 12. 资源与禁止事项

拟议本轮追加CPU计算预算1800秒，以用户实际批准为准。

保留历史资源账本，不清零。

允许：

- 代码实现。
- 固定文件只读身份核验。
- 训练数据读取。
- 必要真实DataLoader CPU迭代。
- 合成依赖替身及数值测试。

禁止：

- GPU调用。
- 真实模型前向和反向。
- 优化器更新。
- 正式训练。
- 真实验证图像及标签读取。
- 原始混合训练数据读取。
- 官方测试集访问。
- 重新生成数据。
- 重新剪枝或替换固定模型。
- 新算法及超参数搜索。

若发生具体技术阻塞，先在授权预算内进行有针对性的修复。

若仍无法解决，提交具体错误、最小复现、已经尝试的修复及未完成的验收项。

不允许伪造通过或擅自扩大资源授权。

## 13. 交付与科研状态

保存独立工程Run ID下的全部实际测试和审计记录。

更新RESEARCH_STATE、DECISION_LOG、EXPERIMENT_PLAN、EXPERIMENT_REGISTRY及RESEARCH_HANDOVER。

保留原ROUND-035和ROUND-036的BLOCKED/PARTIAL记录。

保持H-033/H-034/H-035为UNTESTED。

保持DEC-033及PD-TKD停止状态。

提交并推送至独立研究分支。

最终返回：

1. 实际分支及最终Commit SHA。
2. 四阶段实际执行入口路径及启动命令。
3. 完整实现与验收清单逐项结果。
4. 实际入口Landlock及worker测试证据。
5. 实际入口正负向测试记录。
6. 固定源码、配置、模型及合同身份。
7. 未来真实GPU预检精简任务及预算估计。
8. 累计资源记录。
9. 全部异常及真实未完成事项。

完成本轮CPU集成后停止。

等待理论研究员独立审查及科研负责人GPU预检新授权。

不得自动执行任何真实模型实验。