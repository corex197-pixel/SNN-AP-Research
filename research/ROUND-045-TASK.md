# Codex科研执行任务：ROUND-045

# EXP-035成功GPU预检归档及正式训练生产入口集成

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-045
- 继承实验：EXP-035
- 拟议科研决策：DEC-045，ARCHIVE + IMPLEMENT TRAINING
- 理论版本：v0.3.3
- 科学问题：Q-017
- 科研假设：H-033、H-034、H-035
- Controlled Baseline：UniSparse
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-043-fixed-batch-preflight
- 实际GPU预检运行Commit：d66648a6905be9299a0b2f34fbf77041e8d59113
- 实际预检Run ID：EXP-035-PREFLIGHT-002
- 实际合同：ROUND043-1
- 建议分支：research/round-045-formal-training-entry

实际工程Run ID按仓库规范分配，不新增科学性能实验编号。

## 2. 真实运行背景

科研负责人已经在实验室服务器交互式终端亲自授权并完成第二次真实GPU预检。

实际GPU：

GPU-87b60eb0-0457-a0e2-2b3f-78cb0c68ceff

实际授权上限：

GPU墙钟600秒，CPU计算1200秒。

终端输出显示：

- Supervisor exit code=0。
- 子进程exit_code=0。
- timeout=null。
- GPU阶段墙钟48.11239032773301秒。
- 已计量CPU时间80.386991秒。
- check-01.json至check-20.json全部显示PASSED。
- candidate_training_admission_lock.json已经生成。

截图仅为辅助证据，必须以服务器真实原始文件为最终依据。

理论研究员已实际读取固定版本的新预检合同、finalizer.py、supervisor.py及历史训练候选源码。

目前候选锁仍等待独立审查和远程同步，不代表正式训练已获授权。

## 3. 本轮核心任务

P0：完整归档第二次真实GPU预检结果及实际准入证据。

P0：核验全部真实对象级数值、模型身份和监督成功状态。

P1：在归档核验未发现阻塞性异常的前提下，接通A2/B2/B3正式训练生产入口。

P1：完成正式训练入口必要CPU集成测试。

本轮不执行任何新的GPU计算、真实模型前向、反向、优化器更新或正式训练。

不要求同时完成正式终点评价生产入口。

不重新实现预检程序，不重新执行已经通过的GPU预检。

## 4. 必须读取的原科研协议及源码

- AGENTS.md
- research/ROUND-035-TASK.md
- research/ROUND-036-TASK.md
- research/ROUND-037-TASK.md
- research/ROUND-039-TASK.md
- research/ROUND-043-TASK.md
- research/RESEARCH_STATE.md
- experiments/EXP-035/config.json
- experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_contract.json
- experiments/ROUND-043/supervisor.py
- experiments/ROUND-043/worker.py
- experiments/ROUND-043/workload.py
- experiments/ROUND-043/finalizer.py
- experiments/ROUND-037/train_stage.py
- experiments/ROUND-037/training.py
- experiments/ROUND-037/checkpoint.py

按实际依赖读取ROUND-026、031及038成熟实现。

不得直接执行具有历史实验输出副作用的旧入口。

## 5. 完整归档实际GPU预检证据

读取服务器真实目录：

experiments/EXP-035/runs/EXP-035-PREFLIGHT-002/

包括：

- budget_started.json
- budget_finished.json
- preflight_authorization.json
- preflight.log
- check-01.json至check-20.json
- worker_isolation.json
- worker_result.json
- provisional_preflight_evidence.json
- candidate_training_admission_lock.json

核查实际持久账本：

experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_live_ledger.json

保存真实文件SHA256清单及完整检查覆盖映射。

核查：

1. 实际运行Commit与授权身份。
2. 真实监督器及子进程成功退出。
3. 实际资源预算和无超时记录。
4. 新合同16项要求与20个检查记录的映射。
5. worker_result与provisional evidence是否一致。
6. 候选锁引用文件哈希是否全部正确。
7. 四个固定模型运行前后身份。
8. 真实数据隔离及Worker拒绝记录。
9. 本次实际精度、神经元后端及峰值显存。
10. 是否存在未披露异常或未完成检查。

不修改原候选锁。

原始证据文件保持只读；归档审计单独保存。

临时检查点等大型文件保留服务器，提供实际路径、哈希及用途，不将不必要的大型二进制文件提交GitHub。

## 6. 真实对象级数值审计

不得仅核查PASSED状态。

必须提取实际数值及证据：

- A1/B1各512张结构等价检查的实际Logits误差、有限性和脉冲差异。
- A0/A1/B0/B1同批次重复性、reset及64+20样本覆盖。
- 实际尾批聚合及独立复算结果。
- 各模型、各层SOP实际值、参考值、绝对误差、相对误差及固定容差。
- 三组优化器参数范围。
- AMP正常更新次数、有限梯度及跳步计数。
- A2/B2全部非目标参数和持久状态保护。
- B3 BN适应及固定软阈值。
- 手动稀疏更新次数。
- 真实磁盘恢复及下一步梯度、模型、优化器、调度器、GradScaler、RNG状态比较。
- AMP溢出测试参数保护、缩放值和跳步记录。

保留原跨批次1e-5历史失败状态。

cross_batch_sensitivity_disclosure通过只表示历史差异披露完成。

不得将历史数值失败改为PASSED。

如发现原始证据缺失、身份冲突或实质性数值检查不成立，先保存真实审计结果并停止对应正式训练准备，不自动执行任何补测。

## 7. 正式训练入口集成

归档核验没有发现阻塞性异常后，复用已有实际训练代码和生产监督器。

实现真实调用链：

正式训练监督器
→ 固定预检候选证据及后续独立审查核验
→ 真实训练源码、配置、模型及远程身份核验
→ 单独训练人工授权
→ 单GPU及资源检查
→ Landlock受限训练进程
→ A2/B2/B3正式训练
→ 固定第5轮恢复及推理检查点
→ 实际训练记录和资源账本。

本轮只实现程序及CPU测试，不进入真实模型计算边界。

不得保留无条件异常、TODO或未接通的真实执行函数作为完成交付。

不得修改已经成功运行的预检源码来适应正式训练。

如需复用相关函数，保持已审核计算实现身份，独立记录训练适配差异。

如果实际训练实现与通过预检的优化器、AMP、冻结或恢复路径存在实质差异，必须明确列出证据适用性限制，不默认预检已覆盖新的行为。

## 8. 固定正式训练协议

A2：独立从A1加载，仅fc2.weight及fc2.bias进行CE微调。

B2：独立从B1加载，仅fc2.weight及fc2.bias进行CE微调。

B3：独立从B1加载，全模型CE微调，遵守历史F1训练模式。

固定：

- CIFAR-10。
- CifarNet。
- 保留隐藏神经元1024。
- 紧凑模型物理参数19839844。
- T=4。
- seed=12450。
- 每组5 Epochs。
- Batch Size=256。
- workers=4。
- SGD。
- momentum=0.9。
- 初始lr=0.01。
- weight_decay=0。
- CosineAnnealingLR，T_max=5，eta_min=0。
- AMP开启。
- accumulation_steps=1。
- 每轮175个Batch。
- 每轮44800张训练样本，丢弃200张尾部样本。
- 手动稀疏更新次数=0。
- 全部软阈值固定。
- 固定第5轮终点。

继承原采样、增强和worker种子控制。

A2/B2冻结所有非目标参数和非目标持久状态。

B3允许原合同规定的BN适应。

三组使用相同的训练采样及增强控制，不通过额外模型选择或超参数调整改善结果。

严格继承原训练成功更新及AMP异常处理标准。

不得修改科学配置。

## 9. 实际训练成本及检查点交付

实现并记录：

- 每轮CE与训练准确率。
- 每轮实际样本及采样顺序证据。
- 优化器成功更新次数。
- AMP跳步次数。
- 冻结状态及阈值保护。
- 统一边界的各组训练耗时。
- 峰值显存。
- 五个逐轮原子恢复检查点。
- 固定第5轮纯推理检查点。
- 模型、优化器、调度器、GradScaler及RNG恢复状态。
- 真实模型状态及文件SHA256。
- 独立资源监督及失败停止记录。

H-034涉及训练耗时，因此三组计时边界必须统一。

区分训练计算耗时、数据加载耗时、检查点写盘和外部监督开销。

不得采用事后选择的计时口径证明成本优势。

未来终点准入仍需独立执行，本轮不将训练输出逻辑视为已经完成终点验证。

## 10. 正式训练独立准入

当前原候选训练准入锁：

valid_training_admission=false。

formal_training_authorized=false。

independent_review=PENDING。

remote_sync=PENDING。

不得修改上述历史字段以伪造正式训练授权。

真实训练入口必须要求：

- 原候选锁及全部GPU证据真实完整。
- 归档证据已同步固定GitHub提交。
- 理论研究员独立审核通过。
- 新训练源码及配置身份已审核。
- 科研负责人单独批准正式训练预算及范围。
- 实际交互式人工确认。
- 实际GPU及数据隔离检查通过。

未来人工授权必须绑定具体运行Commit、训练源码清单、原配置、预检证据及训练预算。

本轮只实现准入验证，不伪造独立审核或真实用户训练授权。

## 11. 必要CPU集成测试

重点测试实际训练生产入口，不重新开展通用工程研究。

至少覆盖：

- 原预检证据缺失或篡改。
- 原候选锁未经独立审查。
- 缺少真实训练人工授权。
- 训练源码或配置身份错误。
- 固定模型或训练数据身份错误。
- 数据隔离失败。
- 真实worker直接启动绕过监督器。
- 预算不足或历史账本冲突。
- 合成放行路径达到实际训练计算边界。
- 合成运行不能产生真实训练结果或授权。

允许在真实训练数据隔离路径中执行必要CPU DataLoader测试。

禁止真实模型前向、反向和优化器更新。

不允许通过替换整个生产上下文来证明真实训练入口已经接通。

保存独立测试路径，禁止覆盖历史输出。

## 12. 固定科研判定

H-033：

B2相对B0参数压缩率≥45%，准确率下降≤0.2个百分点。

H-034：

B2相对B3准确率下降≤0.3个百分点，统一边界训练耗时下降≥30%，B2理论SOP≤B1的101%。

H-035：

相同物理参数预算下比较A2与B2的准确率和理论SOP，保持原方向性探索要求。

本轮不产生正式科学性能数据。

三个假设继续保持UNTESTED。

不修改任何原科学门槛。

## 13. 资源预算与停止条件

拟议新增CPU计算预算1200秒，以科研负责人实际批准为准。

新增GPU预算0。

真实模型前向0次。

反向0次。

优化器更新0次。

正式训练0轮。

真实验证性能评价0次。

禁止读取开发验证、诊断池、原始混合数据及官方测试集内容。

禁止重新生成数据、重新剪枝或重新训练父模型。

只允许读取实际GPU预检产物、必要模型身份核验、CPU实现及合成集成测试。

保留全部历史资源账本。

优先完成核心训练生产入口，再整理报告。

若因实际技术、预算或权限问题无法完成，报告具体阻塞、错误和剩余验收项。

不得以增加无关原型或文档替代生产入口交付。

## 14. 未来正式训练资源估计

依据真实预检的峰值显存、实际计算耗时及历史F0/F1训练数据，估算三组共15轮训练的GPU、CPU及存储需求。

此前ROUND-034的预算估计仅供参考，不能自动视为已批准。

给出符合共享规定的单卡RTX4090资源建议。

明确估算依据及不确定性。

本轮不得自动启动训练。

## 15. GitHub及科研状态交付

提交：

- 完整真实GPU预检原始证据。
- GPU预检完整性审核报告。
- 实际合同覆盖与关键数值汇总。
- 固定模型及资源审计。
- 正式训练生产入口源码。
- 实际训练入口CPU回归证据。
- 新训练源码清单及配置身份。
- 待独立审核的正式训练启动命令。
- 建议训练资源预算。
- 全部真实异常及限制。

更新：

- research/ROUND-045-TASK.md
- research/RESEARCH_STATE.md
- research/DECISION_LOG.md
- research/EXPERIMENT_PLAN.md
- research/EXPERIMENT_REGISTRY.csv
- research/RESEARCH_HANDOVER.md

记录实际DEC-044交互式授权及运行结果，不虚构缺失授权文本。

保留EXP-035-PREFLIGHT-001失败状态及历史诊断结果。

EXP-035-PREFLIGHT-002在原始证据核验成功后记录执行完成及检查结果，独立科学准入仍等待理论研究员审查。

EXP-035尚未完成正式训练及评价。

保持理论v0.3.3。

H-033/H-034/H-035保持UNTESTED。

PD-TKD保持STOPPED。

最终返回真实远程分支、Commit SHA、预检报告、各项真实数值、原候选锁SHA256、训练入口实现与测试状态、未来训练启动命令及预算。

完成后停止。

等待理论研究员独立审核和科研负责人正式训练新授权。