# Codex科研执行任务：ROUND-038

# EXP-035生产预检入口专项集成

## 1. 任务身份

- 项目：SNN-AP Research
- 科研轮次：ROUND-038
- 继承实验：EXP-035
- 拟议科研决策：DEC-038，REPAIR
- 理论版本：v0.3.3
- 科学问题：Q-017
- 科研假设：H-033、H-034、H-035
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-037-structured-baseline-final-integration
- 固定起始提交：85d0c4c2018a066d2e6da858599fc9c897345a04
- 建议分支：research/round-038-production-preflight
- 建议工程Run ID：EXP-035-INTEGRATION-003

实际编号使用前核查冲突。

不新增科学性能实验编号。

## 2. 理论研究员审查结论

ChatGPT已实际访问GitHub并核查ROUND-037完整报告、实际入口、训练评价函数、模型加载、数据隔离、检查点和资源监督源码。

ROUND-037为PARTIAL，EXP-035仍BLOCKED。

主要直接阻塞：

experiments/ROUND-037/entry.py中：

- RealContext.establish_isolation仍无条件抛出未集成错误。
- RealContext.execute仍无条件抛出未集成错误。

33个合成拒绝测试和4个合成放行测试不能证明生产上下文已经接通。

此前已经获得：

- 固定数据物理分割。
- A1真实CPU紧凑结构。
- 四个固定模型CPU加载。
- 真实DataLoader四worker隔离证据。
- 固定采样及配对统计。
- 原子检查点IO原语。
- 三组训练及七组评价计算函数草稿。

本轮不再重复上述已有工作。

## 3. 本轮唯一核心目标

完成GPU对象级预检的真实生产入口及其CPU集成验收。

采用纵向集成策略。

本轮不要求同时完成正式训练、终点准入及正式评价的生产工作流。

上述三个阶段继续保持默认拒绝，不得绕过原科研准入合同。

本轮不得将整个EXP-035标记为准备完成或解除全部BLOCKED状态。

优先完成一个真正可执行、可审查、可在未来新授权后运行的预检程序。

## 4. 必须继承的协议

读取固定提交中的：

- AGENTS.md
- research/ROUND-035-TASK.md
- research/ROUND-036-TASK.md
- research/ROUND-037-TASK.md
- research/RESEARCH_STATE.md
- experiments/EXP-035/config.json
- experiments/EXP-035/admission_contract.json
- experiments/EXP-035/runs/EXP-035-INTEGRATION-001/admission_contract.json
- experiments/EXP-035/runs/EXP-035-INTEGRATION-002/admission_contract.json
- experiments/EXP-035/runs/EXP-035-INTEGRATION-002/acceptance_status.json

保持原固定模型、数据划分、训练配置、科学门槛及全部历史证据不变。

H-033/H-034/H-035保持UNTESTED。

PD-TKD保持STOPPED。

## 5. 优先复用的实际代码

重点复用：

- ROUND-037/model_loader.py
- ROUND-037/data_policy.py
- ROUND-037/checkpoint.py
- ROUND-037/entry.py
- ROUND-037/training.py
- ROUND-037/train_stage.py
- ROUND-036/confinement.py
- ROUND-026/run.py中的真实CE对象预检逻辑
- ROUND-030真实远程身份核验及恢复逻辑
- ROUND-031/launch_guard.py
- ROUND-031/io_utils.py
- ROUND-032/supervisor.py

以上目录位于experiments/下。

核查实际函数和模块依赖，不编造接口。

只迁移当前预检所需的成熟逻辑。

不要重新开发通用训练框架或四阶段完整管理系统。

不得直接运行具有历史输出副作用的旧入口。

## 6. 实现生产预检执行路径

优先完成如下真实调用链：

独立监督进程
→ 固定源码、配置、模型及CPU证据核验
→ 真实远程身份核验
→ 独立人工预检授权
→ 启动全新受限子进程
→ 建立Landlock
→ 构造真实train-only数据加载器
→ 执行真实GPU对象级预检函数
→ 保存实际预检证据
→ 生成等待独立审核的训练候选准入锁。

本轮只实现该调用链及当前授权范围内的CPU测试，不执行真实GPU对象计算。

正式训练、终点准入和评价入口继续拒绝执行。

不得仅以新增接口、TODO、pass、无条件异常或替身返回代替生产预检实现。

## 7. 预检准入与训练准入的依赖关系

明确区分：

A. 本轮CPU预检准备证据。

B. 未来GPU对象级预检证据。

C. GPU预检结束后生成的训练候选准入锁。

CPU准备证据用于决定是否具备启动真实GPU预检的条件。

不得要求GPU预检在自身启动之前已经完成。

正式训练必须等待GPU预检全部必要检查通过、远程同步、理论研究员审核及科研负责人独立授权。

不得通过合成证据生成可供真实训练使用的准入锁。

原合同中属于未来训练、终点及评价的必要项目保持PENDING。

## 8. 固定未来GPU预检内容

依据原ROUND-035至037协议，在正式测试之前固定独立预检合同。

至少包含：

1. 实际Landlock生产入口及CUDA/CuPy运行时。
2. U0/U2与A1/B1固定对象加载和结构身份。
3. A1/B1相对于对应门控父模型的真实前向及保留脉冲等价。
4. A2/B2仅fc2优化器范围。
5. B3全模型CE微调范围。
6. 三组实际AMP更新、梯度和数值有限性。
7. A2/B2非目标状态冻结。
8. B3正常BN适应及固定软阈值。
9. 手动稀疏惩罚调用禁止及计数。
10. 真实磁盘恢复、优化器、调度器、GradScaler及RNG恢复后的下一步比较。
11. 固定训练采样与实际worker隔离。
12. 训练来源样本上的FP32、reset、非等批次及SOP统计检查。

实际样本、分批、容差、检查范围与计算预算必须在未来GPU授权之前明确冻结。

已有合同要求不得被未经批准的修改删除。

所有未来预检更新只能作用于临时副本，不能修改固定父模型或成为正式训练结果。

本轮上述GPU项目全部保持PENDING。

## 9. 真实入口CPU测试

本轮允许：

- 固定对象只读身份核验。
- 训练来源数据访问。
- 真实DataLoader有限CPU迭代。
- 合成测试对象及必要替身计算。
- 生产预检入口CPU集成测试。

必须测试生产预检实际调用路径，而不是重新实现独立worker_probe。

测试模式只能替代当前禁止执行的GPU计算边界。

尽可能保留真实生产上下文的身份核验、路径检查、隔离建立、DataLoader构造、输出保护及资源逻辑。

合成授权、合成锁和测试模式必须与未来真实授权明确隔离，不得被真实GPU运行接受。

记录拒绝情况下实际加载器、预检计算及受保护数据读取调用次数。

使用明确合成测试路径证明可到达真正的预检计算调用边界。

不能仅测试通用run_entry函数的全替身上下文后宣布生产入口已接通。

## 10. 数据隔离

复用已生成的train.npz和既有Landlock机制。

训练预检只允许读取训练来源数据。

禁止读取validation.npz、diagnostic.npz、五个原始混合训练批次及官方测试集。

确保生产受限进程在数据加载前完成隔离。

检查实际额外白名单是否覆盖受保护文件所在目录，不能仅检查目录字符串是否完全相同。

不得宽泛允许科研根目录、整个HOME或原始数据目录。

保留真实worker继承隔离的证据。

CPU通过不代表CUDA/CuPy运行时已经通过。

## 11. 真实身份、人工授权及资源监督

复用ROUND-030、031、032成熟实现。

人工预检授权应明确绑定：

- EXP-035及预检阶段。
- 审核Commit。
- 源码清单SHA256。
- 配置SHA256。
- 独立预检合同身份。
- 实际CPU准备证据身份。
- 批准的GPU及CPU预算。

不得只根据非空evidence_sha256或预填PASSED字段判定证据有效。

核验实际证据内容、覆盖及适用范围。

区分不可变审核身份与可更新累计资源账本。

独立监督进程负责资源超限停止、失败记录及子进程管理。

历史资源账本不得清零。

明确实际CPU统计局限。

不开展通用安全系统重构。

## 12. 本轮验收标准

本轮只对生产预检入口进行验收。

必要交付：

1. 实际预检生产入口。
2. 完整预检工作负载实现。
3. 实际启动器与Landlock联动。
4. 独立监督及资源停止路径。
5. CPU实际入口集成测试。
6. 合成授权、真实授权严格隔离。
7. 必需正负向检查证据。
8. 固定预检合同及源文件身份。
9. 未来实际GPU预检的资源估算。
10. 真实GPU预检启动命令及人工授权格式。

不得因静态语法检查通过而宣布预检生产入口验收成功。

不得将GPU未执行项目标记为PASSED。

如果本轮目标通过，最多记录：

CPU_PREFLIGHT_ENTRY_READY_PENDING_REVIEW。

EXP-035整体仍未完成；正式训练及评价入口仍未授权。

## 13. 本轮资源与停止条件

拟议新增CPU计算预算1800秒，以用户真实批准为准。

新增GPU资源0。

新增真实模型前向0。

新增真实模型反向0。

新增优化器更新0。

新增训练Epoch 0。

新增真实验证性能评价0。

禁止重新生成数据、重新剪枝、重新训练Baseline或读取受保护数据。

若无法完成实际预检入口，必须返回：

- 最小可复现错误。
- 明确未实现的函数及调用链。
- 实际失败原因。
- 已经尝试的解决方式。
- 具体资源或权限阻塞。
- 是否需要外部工程协助。

不再以重复合成测试和新增文档替代核心交付。

## 14. 科研状态及GitHub交付

保存新的独立工程Run ID及实际证据。

保留ROUND-035、036、037全部历史状态与结果。

更新：

- research/ROUND-038-TASK.md
- research/RESEARCH_STATE.md
- research/DECISION_LOG.md
- research/EXPERIMENT_PLAN.md
- research/EXPERIMENT_REGISTRY.csv
- research/RESEARCH_HANDOVER.md

提交实际源码、固定合同、CPU测试及审计报告。

不修改main，不覆盖历史文件。

最终返回：

- 实际分支与Commit SHA。
- 生产预检入口路径。
- 预检调用链及具体实现。
- CPU验收结果。
- 未执行的GPU检查。
- 固定源码、配置及合同SHA256。
- 未来真实GPU预检启动命令。
- 建议GPU及CPU预算。
- 全部实际异常和阻塞。

完成本轮后停止。

不自动执行GPU预检、正式训练、终点准入或正式评价。

等待理论研究员审核及科研负责人新的明确授权。