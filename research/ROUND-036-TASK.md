# Codex科研执行任务：ROUND-036

# EXP-035阶段A续修复——完整训练评价实现及真实进程隔离集成

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-036
- 继承实验：EXP-035
- 拟议科研决策：DEC-036，REPAIR + INTEGRATE
- 理论版本：v0.3.3
- 科学问题：Q-017
- 科研假设：H-033、H-034、H-035
- Controlled Baseline：UniSparse
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-035-structured-compression-baseline
- 固定起始提交：4c1898138a0ed5f0d5c36f81481b5e16bd472c5d
- 建议分支：research/round-036-structured-baseline-integration

本轮仍属于EXP-035的工程准备阶段。

分配新的独立工程Run ID，不新增科学性能实验编号，不覆盖ROUND-035历史失败或部分完成记录。

## 2. 理论研究员审查结论

ChatGPT已实际读取GitHub中的EXP-035 REPORT、status、数据准备清单、隔离审计、结构审计、准入合同、CPU测试和实际入口源码。

独立审查结论：

- 已生成45000/4500/500固定物理分割数据。
- 三文件总大小154052244字节。
- 原始图像字节、标签及ID全量一致性证据已建立。
- 数据增强固定RNG抽样一致性已获得支持。
- A1已完成真实CPU物理构建，参数量19839844。
- A1的68个持久状态张量与预期切片或原值一致。
- Landlock ABI4基础子进程隔离通过。
- 受限实际TrainDataset构造及fork子进程继承验证通过。
- 真实PyTorch DataLoader worker及完整训练入口隔离尚未建立。
- 当前entry.py为无条件拒绝占位符，不是完整训练或评价实现。

EXP-035保持BLOCKED / A_PARTIAL，等待本轮修复。

本轮目标是一次性完成剩余工程实现，而不是再开展独立静态审查或重复基础探针。

## 3. 历史科研状态保护

DEC-034和DEC-035已经获得用户批准。

DEC-033及PD-TKD STOPPED保持不变。

H-033/H-034/H-035保持UNTESTED。

EXP-026、029、030等历史失败及无效记录保持不变。

EXP-033历史数据访问偏差不得追认有效。

EXP-034仍为披露历史偏差后的探索性证据。

不得恢复PD-TKD或其他历史停止方法。

保留原ROUND-035合同及全部失败探针文件，不通过覆盖原记录消除历史异常。

## 4. 必须读取的文件

- AGENTS.md
- research/RESEARCH_STATE.md
- research/RESEARCH_HANDOVER.md
- research/THEORY.md
- research/HYPOTHESES.md
- research/ROUND-035-TASK.md
- experiments/EXP-035/TASK.md
- experiments/EXP-035/REPORT.md
- experiments/EXP-035/config.json
- experiments/EXP-035/status.json
- experiments/EXP-035/admission_contract.json
- experiments/EXP-035/data_preparation_manifest.json
- experiments/EXP-035/data_integrity_audit.json
- experiments/EXP-035/data_access_isolation_audit.json
- experiments/EXP-035/landlock_loader_audit.json
- experiments/EXP-035/fixed_parent_manifest.json
- experiments/EXP-035/A1_selection_manifest.json
- experiments/EXP-035/candidate_structure_audit.json
- experiments/EXP-035/cpu_test_results.json
- experiments/EXP-035/resource_ledger.json
- experiments/ROUND-035/下实际源码

复用ROUND-026、031、032已经验证的训练、评价、统计及对象保护逻辑。

禁止直接调用具有历史输出目录副作用的旧入口。

## 5. 固定数据身份

训练数据：

experiments/EXP-035/data/train.npz

SHA256：

adc25cc0aa6e14ade6e1900573f96fa8e28da0cf8d9475f3f17234b0290be69d

验证数据：

experiments/EXP-035/data/validation.npz

SHA256：

a66be8c1c9c0b52154fa9be71bed249df4e1bac4c37d03ab5fc5fd1d2e6cb545

诊断数据：

experiments/EXP-035/data/diagnostic.npz

SHA256：

27bee7c3e87c7e0a4401552b6bc2e60bda502b9b7924b61a0f4903e13ac0e8fe

路径均相对仓库根目录。

本轮直接复用已生成文件，不重新分割。

允许读取并核验train.npz。

验证及诊断文件身份继承已保存数据准备证据，本轮不得重新读取其图像、标签或文件内容。

通过尝试打开文件并确认被内核拒绝的测试，不属于实际读取受保护数据；若意外成功，应立即关闭文件、记录失败并停止，不读取内容。

禁止读取原始混合训练批次和官方测试文件。

## 6. 固定模型身份

U0 epoch300：

experiments/EXP-018/runs/EXP-018-CONTINUE-001/U0/epoch-300.pth

SHA256：

be8d16ba6580ee069fae964686c6989fd737fcbdb369da238c12e68deb6a013f

U2 epoch300：

experiments/EXP-018/runs/EXP-018-CONTINUE-001/U2/epoch-300.pth

SHA256：

19b1312cbaae49ad95a7d001270c4357d7ea23b2584d19698b0084b3da4b094f

A1：

experiments/EXP-035/models/A1.pth

SHA256：

5105f95524fa50e5a58b1d0b6ffbf64306ecda688ab4fed5a2a063e4642d8f92

A1删除索引紧凑JSON SHA256：

65476b6e9b642c072efde49d01cf3a9058c5282db8da5c573cd78ca576117bfb

B1：

experiments/EXP-026/models/50-R1.pth

SHA256：

21ad97345e5e738417dd4d0d43439e4cf437c8d171fc4a7acdeec5f827200c3c

A1/B1真实结构均为：

- fc1：16384→1024。
- fc2：1024→100。
- 物理参数量：19839844。

保持全部固定模型只读。

不重新剪枝或重新保存A1替换其身份。

## 7. Landlock实际集成

继承现有ABI4基础探针证据。

优先使用当前服务器已支持的Landlock，不擅自sudo、不修改共享目录权限、不研究新的容器体系。

建立可复用的正式实验受限进程启动器。

必须保证：

1. 实际训练、训练预检、训练来源终点准入在全新受限进程中运行。
2. 在读取数据、构造训练加载器及创建工作线程之前建立限制。
3. 不继承此前打开的验证、诊断、原始混合或官方测试文件描述符。
4. 不继承已加载的受保护图像或标签内存。
5. 不通过父进程、未受限线程或辅助进程代读受保护数据。
6. DataLoader worker继承相同的文件访问约束。
7. 必要模型、代码、运行时库及输出目录正常可用。

根据实际环境建立最小读取白名单。

核查Python、PyTorch、NumPy、PIL、CuPy及CUDA运行时所需路径。

禁止直接将包含受保护数据的科研根目录、数据目录或用户HOME整体加入允许读取的白名单。

区分文件读取隔离与历史输出写入保护，不能将只限制READ_FILE的策略描述为已经限制所有写入操作。

确认实际ABI及架构支持，不盲目假设系统调用编号在所有环境中一致。

Landlock进程隔离不要求同UID下所有不相关的进程都失去文件读取权限。

本任务目标是受控科研进程的数据访问隔离，不扩展为通用恶意攻击者安全系统。

## 8. 实际DataLoader隔离CPU测试

使用未来训练入口的实际隔离启动路径。

允许读取train.npz，构造真实TrainDataset及DataLoader。

固定workers=4。

实际从DataLoader取出必要训练批次，记录：

- 实际worker PID及worker ID。
- 实际样本数量。
- 样本全局ID。
- 图像与标签张量形状。
- 实际随机增强可正常运行。
- 各worker对验证、诊断、全部五个原始混合批次及官方测试文件的打开拒绝结果。
- 实际训练主进程对应拒绝结果。

拒绝测试不得读取受保护文件内容。

必须通过实际PyTorch worker验证，不得再以普通os.fork子进程替代。

无需执行完整训练Epoch。

可以基于固定索引完成全轮采样和尾批数值复核，但不得执行模型前向。

CPU验证成功仅证明当前CPU运行路径；未来GPU运行时及实际训练路径仍需对应复核。

## 9. 完整实现真实训练代码

本轮必须完成A2/B2/B3实际训练实现，而不是再次仅返回占位符。

固定组别：

A2：从A1独立加载，仅fc2 CE微调。

B2：从B1独立加载，仅fc2 CE微调。

B3：从B1独立加载，全模型CE微调。

严格继承ROUND-035训练配置：

- CIFAR-10，CifarNet，base_channels=256。
- T=4。
- seed=12450。
- 每组5轮。
- SGD momentum=0.9。
- 初始lr=0.01。
- weight_decay=0。
- cosine T_max=5，eta_min=0。
- batch256，workers4。
- AMP=True。
- accumulation_steps=1。
- 每轮175个batch、44800样本、丢弃200个尾部样本。
- 相同训练采样、增强随机控制及历史种子公式。
- 固定全部软阈值。
- 手动稀疏更新次数=0。
- 固定第5轮终点。

A2/B2只允许fc2.weight和fc2.bias进入优化器，其余模型保持eval并冻结非目标参数及持久状态。

B3按历史F1全模型CE模式执行，允许正常BN更新，软阈值仍固定。

实现：

- 训练状态及实际更新次数统计。
- AMP跳步审计。
- 每轮固定采样审计。
- 冻结参数、阈值及状态保护。
- 真实磁盘恢复检查点。
- 固定终点推理检查点。
- 实际成本测量。
- 资源累计与停止机制。

本轮只编写及静态检查相关代码，禁止执行真实训练前向、反向和optimizer.step。

## 10. 完整实现真实评价代码

固定评价七组：

A0、A1、A2、B0、B1、B2、B3。

固定4500张开发验证样本。

未来评价只读取validation.npz。

严格FP32，关闭AMP及全部TF32。

eval、no_grad、正确reset。

batch64、workers4、shuffle=False、drop_last=False。

保留20张尾批。

实现Accuracy、CE、FR_global、逐层FR、理论SOP/sample、SOP_author、逐层SOP、物理参数量、有效非零连接及模型文件大小。

保存逐样本ID、标签、预测、正确性与CE。

配对Bootstrap：

2000次，seed=20261128，numpy.default_rng PCG64，95%百分位区间。

主要比较：

A1−A0、A2−A1、A2−A0、B1−B0、B2−B1、B2−B0、B3−B1、B2−B3、B2−A2。

保存错误纠正、错误引入和预测不一致数量。

真实推理计时按ROUND-035已有候选配置实现：固定首64个验证ID，5次预热、30次重复、统一严格FP32及CUDA同步，仅计模型前向时间，明确不含加载、reset和指标计算。

本轮只允许实现和合成数据测试，不读取真实验证文件，不执行真实模型评价或计时前向。

## 11. 固定科学判定标准

H-033：

B2相对B0的全模型物理参数压缩率≥45%，准确率下降≤0.2 pp。

H-034：

B2相对B3准确率下降≤0.3 pp，统一边界训练耗时下降≥30%，B2理论SOP≤B1的101%。

H-035：

在A2/B2同物理参数预算下，报告准确率差及理论SOP下降比例；保持方向性探索，不增加事后数值门槛。

不得将点估计通过解释为统计非劣效成立。

不得修改任何ROUND-035科学条件。

## 12. 实际阶段入口与准入实现

保留以下独立阶段：

- GPU对象级预检。
- 正式训练。
- 固定终点准入。
- 正式评价。

本轮需要完成对应实际入口与执行逻辑。

正式训练和评价入口必须默认拒绝，只有真实准入合同、对象证据、远程身份及人工授权完整时才允许执行。

使用合成替身测试真正未来执行入口。

至少覆盖：

- 缺少任意必要对象证据。
- 模型、配置或源码身份不一致。
- 实际准入锁未同步远程。
- 缺少真实人工授权。
- 数据隔离策略建立失败。
- 必要检查结果缺失。
- 训练尝试加载验证数据。
- 评价缺少固定终点检查点。
- 资源额度不足。

每个拒绝场景记录实际入口、触发条件、退出状态及真实加载/执行调用次数。

正常合成正向路径也必须测试。

不得通过无条件拒绝所有输入伪造负面测试完成。

本轮未执行的真实对象GPU检查保持PENDING。

保留原独立准入合同，新增集成版本及明确差异说明；不得从本轮实际测试记录反向定义必要检查集合。

## 13. 最小工程范围

优先修改experiments/ROUND-035/相关新模块，或新增必要独立集成模块。

复用现有纯函数及训练、评价逻辑。

不得无关重构vendor。

不得移植完整PD-TKD蒸馏体系。

不再重复编写数据分割工具或重新生成A1。

不要求重新验证历史95项PD-TKD检查。

只保留适用于当前三训练组和七评价组的真实必要检查。

本轮交付必须区分：

- 已完整实现但未真实运行。
- CPU实际验证通过。
- GPU真实对象检查待执行。
- 尚未实现或存在阻塞。

不能仅以新增接口、TODO或无条件拒绝函数作为完整实现交付。

## 14. 本轮资源及授权

拟议追加CPU计算预算1800秒。

这是本轮新的拟议额度，必须获得用户批准；历史资源账本不得清零。

不重新进行数据准备。

新增数据存储预算0。

GPU占用0秒。

真实模型前向0次。

真实模型反向0次。

优化器更新0次。

正式训练0轮。

验证性能评价0次。

允许实际训练数据读取及有限DataLoader CPU迭代。

尽可能计量主进程与子进程CPU资源，明确计量边界及未覆盖开销。

如实际权限无法支持完整训练进程隔离、预算不足或发现固定文件身份异常，保留结果并停止，提供具体阻塞及最小复现。

不得无限扩大工程范围或自行申请系统权限。

## 15. 科研交付

新增research/ROUND-036-TASK.md。

在EXP-035中保存本轮独立Run ID对应的：

- 完整入口实现审计。
- 真实DataLoader worker隔离结果。
- 实际隔离白名单及作用范围。
- CPU集成测试。
- 真实入口负面测试及合成正向测试。
- 适用准入合同及变更说明。
- 待执行GPU检查清单。
- 训练与评价完整实现清单。
- 源码身份清单。
- 资源账本。
- 本轮REPORT及limitations。

保留阶段A原始BLOCKED记录。

如果本轮CPU目标全部通过，追加当前集成准备完成、等待真实GPU预检的状态。

如果未全部通过，继续保持真实BLOCKED或PARTIAL状态。

不宣称EXP-035正式实验COMPLETED。

## 16. GitHub及科研状态更新

更新：

- research/RESEARCH_STATE.md
- research/DECISION_LOG.md
- research/EXPERIMENT_PLAN.md
- research/EXPERIMENT_REGISTRY.csv
- research/RESEARCH_HANDOVER.md

记录用户实际批准DEC-036及本轮边界。

保持理论版本v0.3.3。

H-033/H-034/H-035保持UNTESTED。

禁止覆盖历史失败、原始指标、固定模型和候选锁。

提交并Push至独立研究分支。

最终返回：

- 实际分支与Commit SHA。
- 本轮独立Run ID。
- 完整训练及评价代码实现情况。
- 实际Landlock入口和worker隔离验证。
- 已通过的CPU检查。
- 仍待执行的GPU检查。
- 固定模型及数据身份保护。
- 真实资源消耗。
- 全部异常及未完成事项。
- 下一步最小GPU预检计划。

完成本轮后停止。

不自动启动GPU预检、正式训练或验证评价。