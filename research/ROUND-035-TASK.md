# Codex科研执行任务：ROUND-035

# 50%结构化剪枝组合强基线——阶段A数据隔离与最小工程实现

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-035
- 拟议实验编号：EXP-035
- 科研决策：DEC-035，IMPLEMENT STRONG BASELINE
- 当前任务：阶段A，独立数据准备与CPU工程实现
- 理论版本：v0.3.3，保持不变
- 拟议科学问题：Q-017
- 拟议科研假设：H-033、H-034、H-035
- Controlled Baseline：UniSparse
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-034-structured-compression-reassessment
- 固定起始提交：bd7ccff0ac2c45cdea8c1898de8762b71049c6e9
- 建议新分支：research/round-035-structured-compression-baseline
- UniSparse官方固定提交：b5b3da4fcd2e7abcd2c20c93d41cf63ef3201daa

编号使用前核查实际仓库是否存在冲突。

本轮不是新的剪枝算法实验。

本轮完成可直接服务于下一阶段实际实验的工程准备，不再重复ROUND-034静态审查。

## 2. 理论研究员审核结论

ChatGPT已实际访问GitHub，核查ROUND-034远程提交、静态报告、下一阶段候选方案、AGENTS.md及历史文件变更。

ROUND-034阶段A静态审查通过。

U0/U2固定父模型及25%、50%、75%紧凑模型的历史身份已由服务器文件哈希审计支持。

当前主要阻塞为：

1. 数据物理隔离尚未实际建立。
2. U0 50%紧凑候选A1尚未构造。
3. 历史微调入口绑定75%模型及固定历史路径。
4. 新训练与终点评价入口尚未实现。

本轮优先解决实际工程阻塞，不开展新算法设计。

## 3. 科研负责人授权同步

科研负责人此前已明确批准：

“我批准DEC-034：REASSESS + IMPLEMENT STRONG BASELINE。我将ROUND-034阶段A提示词交给Codex执行，暂不批准GPU实验、模型前向或新训练，继续按照科研闭环推进。”

ROUND-034当前仓库中的PROPOSED / NOT_APPROVED是待同步的历史记录。

保留该记录，通过追加真实批准说明更新DEC-034状态，不覆盖历史提交。

DEC-035及本轮资源以用户附加的真实批准文本为准。

未获得批准不得开始数据读取、实现或后续阶段。

## 4. 必须继承的历史状态

DEC-033及PD-TKD停止状态保持不变。

H-030/H-031/H-032历史判定不变。

EXP-026 INVALID。

EXP-029 PARTIAL / INVALID_EVIDENCE。

EXP-030 PREFLIGHT_FAILED / BLOCKED。

EXP-033原候选锁及物理访问偏差继续保留。

EXP-034 COMPLETED，证据范围仍为EXPLORATORY_WITH_DISCLOSED_TRAINING_ACCESS_DEVIATION。

不恢复岭回归、M5、PD-TKD及其他已停止候选。

不修改历史实验结果或理论公式。

## 5. 必须读取的文件

- AGENTS.md
- research/RESEARCH_STATE.md
- research/RESEARCH_HANDOVER.md
- research/THEORY.md
- research/HYPOTHESES.md
- research/EXPERIMENT_REGISTRY.csv
- research/DECISION_LOG.md
- research/ROUND-026-TASK.md
- research/ROUND-034-TASK.md
- research/STRUCTURED-COMPRESSION-REASSESSMENT.md
- research/ROUND-034-NEXT-STAGE-PROPOSAL.md

重点复用EXP-018、024、027、028已有模型、配置、训练和评价代码。

读取实际源码，不虚构函数名称。

## 6. 固定父对象

U0 epoch300：

路径：
experiments/EXP-018/runs/EXP-018-CONTINUE-001/U0/epoch-300.pth

SHA256：
be8d16ba6580ee069fae964686c6989fd737fcbdb369da238c12e68deb6a013f

U2 epoch300：

路径：
experiments/EXP-018/runs/EXP-018-CONTINUE-001/U2/epoch-300.pth

SHA256：
19b1312cbaae49ad95a7d001270c4357d7ea23b2584d19698b0084b3da4b094f

U2 50-R1：

路径：
experiments/EXP-026/models/50-R1.pth

SHA256：
21ad97345e5e738417dd4d0d43439e4cf437c8d171fc4a7acdeec5f827200c3c

上述路径相对科研仓库根目录。

所有实际文件必须与历史清单交叉核验。

父检查点只读。

发现不一致立即停止对应任务，不重新训练或替换。

## 7. 科学问题及预注册假设

Q-017：

在固定结构压缩预算下，UniSparse + 有效L1结构化剪枝 + 低成本CE读出恢复是否能够兼顾分类性能、模型尺寸、理论SOP与微调成本？

H-033：

B2相对于B0实现：

- 全模型物理参数压缩率≥45%。
- 开发验证准确率下降≤0.2个百分点。

H-034：

B2相对于B3实现：

- 准确率下降≤0.3个百分点。
- 相同测量边界下训练耗时下降≥30%。

同时要求：

- B2理论SOP≤B1的101%。

H-035：

在A2和B2具有相同物理参数预算、固定训练配置的情况下，考察UniSparse派生模型是否具有额外理论计算效率优势。

主要报告B2−A2准确率差和1−SOP_B2/SOP_A2。

该项为方向性探索，不新增缺乏依据的数值增益门槛。

若B2准确率较低，必须明确报告性能—效率折中，不只凭SOP下降宣布联合优势。

所有假设初始状态UNTESTED。

上述条件为当前单种子探索性筛选标准，不是确认性统计非劣效检验。

不得改变历史假设和门槛。

## 8. 固定七组实验矩阵

A0：U0 epoch300，不剪枝、不训练。

A1：U0有效权重L1删除50% fc1隐藏神经元，不训练。

A2：从A1独立加载，仅fc2 CE微调5轮。

B0：U2 epoch300，不剪枝、不训练。

B1：已保存且通过EXP-027独立准入的U2 50-R1，不训练。

B2：从B1独立加载，仅fc2 CE微调5轮。

B3：从B1独立加载，全模型CE微调5轮。

三组新增训练总量15个正式Epoch。

本轮只实现代码及必要准备，正式训练授权为0。

不增加25%或75%新训练组。

## 9. L1结构化剪枝定义

有效权重：

W_eff=sign(W_raw)*max(abs(W_raw)−d,0)。

神经元重要性：

I_i=sum_j abs(W_eff_fc1[i,j])。

对2048个原始fc1输出神经元按照重要性升序排序。

同分按原始神经元ID升序。

固定删除1024个神经元。

同步实际缩小fc1输出维、关联参数、fc2输入维及必要模块注册引用。

保留原有100维fc2输出、Boost、神经元类型及时间平均方式。

不修改其他层。

R114：

P(r)=36720484−2048*r*16485。

50%剪枝期望物理参数量19,839,844。

A1/B1结构必须一致，但其实际删除索引分别由各自父模型确定。

禁止使用U2的删除集合替代U0 L1选择。

本轮允许在CPU构建A1固定候选及保存其结构和哈希。

禁止实际模型前向、反向或优化器更新。

A1尚未获得GPU实际对象准入，不得标记为已验证候选。

## 10. 独立授权的数据准备阶段

固定数据划分：

experiments/EXP-004/splits/indices.json

SHA256：
69dccfe992236766aea575a0a66495802ca889ca329d61f51e8de3c1ab7f3165

保持：

- 训练45000张。
- 开发验证4500张。
- 旧诊断池500张。

独立数据准备进程在本轮用户明确授权下，允许读取原CIFAR-10五个训练批次，且仅用于生成和核验物理隔离文件。

禁止打开official test_batch。

分别生成train-only、validation-only、diagnostic-only存储。

保留原始uint8图像字节、标签和全局样本ID。

核查：

1. 原始数据文件身份。
2. 固定划分哈希。
3. 三个集合ID唯一性及两两无交集。
4. 三集合并集与50000原始记录一致。
5. 每条样本的原始字节和标签一致性。
6. 写入后重新加载的一致性。
7. 各分割文件SHA256。
8. 文件数量、字节数及实际存储路径。

原始数据及新分割数据不提交GitHub。

只提交生成源码、清单、审计、哈希与路径。

不得计算验证集预测、准确率、损失或使用其内容选择方法。

不得使用旧诊断池进行新研究。

## 11. 实际数据访问隔离

训练、训练预检、终点准入只能读取train-only数据。

不得打开或计算包含验证数据的原始混合批次文件哈希。

不得打开validation-only和diagnostic-only图像及标签文件。

D_grad/D_cal使用原训练来源ID，从train-only文件获取。

未来评价阶段需单独远程准入及人工授权后，才可读取validation-only文件。

核查实际服务器权限与运行环境是否支持独立账户、受限容器挂载或其他有效隔离方案。

必须区分：

- 数据文件分割。
- 应用层访问限制。
- 操作系统级实际访问隔离。

同一账户有全部文件访问权限时，不得仅凭不同目录或Python白名单宣称已实现强制访问隔离。

禁止擅自使用sudo、变更共享数据权限或影响其他用户。

若无法建立满足严格协议的实际隔离，应如实报告阻塞，并停止正式运行准备，不降低科研标准。

本阶段可以在独立数据准备权限范围内核验原始数据与分割文件的语义一致性。

普通训练权限下禁止此类混合数据访问。

## 12. 数据加载语义保护

实际读取：

experiments/ROUND-014/controlled_data.py

原增强及归一化顺序保持：

RandomCrop(32,padding=4)。

RandomHorizontalFlip。

CIFAR10Policy。

ToTensor。

Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))。

Cutout(n_holes=1,length=16)。

确定性评价仅ToTensor和相同Normalize。

保持原PIL图像构造方式及全局ID返回方式。

在数据准备授权范围内验证新旧加载器原始数据、确定性转换及固定RNG增强输出一致。

保留Python random、NumPy、PyTorch和worker随机控制。

训练入口不得调用旧TrainFileOnly。

## 13. 固定未来训练配置

沿用EXP-028已核查协议：

- CIFAR-10。
- CifarNet，base_channels=256。
- T=4。
- LIF tau=2，v_threshold=1，v_reset=0。
- detach_reset=True。
- ATan替代梯度。
- CuPy实际GPU后端。
- seed=12450。
- SGD momentum=0.9。
- weight_decay=0。
- 初始lr=0.01。
- 5轮CosineAnnealingLR，T_max=5，eta_min=0。
- 每Epoch结束执行一次调度。
- batch_size=256。
- workers=4。
- 训练AMP=True。
- accumulation_steps=1。
- shuffle顺序及worker种子继承原EXP-028。
- 每轮44800张训练样本、175个完整batch、丢弃200张。
- 固定第5轮终点。
- 三组共享同轮采样和增强随机控制。
- 固定全部原软阈值。
- 手动稀疏惩罚更新次数=0。
- 不添加蒸馏或其他损失。

A2/B2：

仅fc2.weight和fc2.bias进入优化器。

其余网络保持eval模式。

冻结全部非目标参数与持久化buffer。

F0/K0原有效权重参数化保持不变。

B3：

全模型正常任务微调，使用历史F1模式。

允许BN正常适应。

固定软阈值，不增加手动稀疏惩罚。

B2/B3比较属于完整恢复策略比较，不能将差异归因于唯一单一机制。

## 14. 未来评价及统计

固定七组、4500张开发验证样本。

严格FP32，关闭AMP、cuDNN TF32和matmul TF32。

eval、no_grad、正确reset。

batch64、workers4、shuffle=False、drop_last=False。

保留最后20张尾批。

全部七组重新实际评价，不复制历史准确率。

报告：

Accuracy、CE、FR_global、逐层FR、理论SOP/sample、逐层SOP、SOP_author、物理参数量、压缩率、有效非零权重、文件大小、恢复耗时和峰值显存。

保存逐样本ID、标签、预测、正确性及CE。

固定2000次配对Bootstrap，seed=20261128，NumPy PCG64，95%百分位区间。

主要比较：

- A1−A0。
- A2−A1。
- A2−A0。
- B1−B0。
- B2−B1。
- B2−B0。
- B3−B1。
- B2−B3。
- B2−A2。

统一百分点口径，严格按样本ID配对。

报告纠正错误、引入错误及预测不一致数量。

样本Bootstrap不能解释为跨训练种子稳定性。

没有逐样本SOP时，其配对区间记NA。

不宣称单种子点估计达到非劣效界值等于统计非劣效成立。

## 15. 成本测量

明确区分：

- 物理参数量。
- 有效非零权重。
- 理论SOP。
- GPU实际推理耗时。
- 训练墙钟。
- 峰值显存。

未来训练耗时必须具有相同测量边界。

记录CUDA同步方式、数据加载是否计入、warmup、日志和检查点写入影响、共享GPU负载。

训练峰值显存采用统一reset_peak_memory_stats及测量边界，分别记录allocated和reserved。

真实推理耗时方案在本轮预先固定，包含相同输入、batch、精度、预热、同步、重复次数及测量范围。

计时前向必须计入未来GPU预算，并获得评价权限。

不使用理论SOP声称实际加速或实测能耗。

## 16. 最小工程实现范围

新增独立目录：

experiments/ROUND-035/

复用历史ROUND-022、024、025、026已经验证的纯函数和科学逻辑。

优先适配：

- U0/U2父模型加载。
- A1紧凑模型CPU构建。
- 50%紧凑结构身份。
- 隔离数据加载器。
- 仅fc2和全模型微调入口。
- 固定训练配置。
- 七组评价入口。
- 资源监督及历史输出保护。

历史512个隐藏神经元、11,399,524参数量等75%专属断言必须正确参数化。

本轮50%对应1024个隐藏神经元及19,839,844参数。

禁止直接执行带历史写入副作用的旧入口。

不修改vendor官方源码。

不迁移无关PD-TKD工程体系。

## 17. 独立准入合同

在真实测试前固定本轮必要检查集合。

区分CPU合成测试、CPU实际模型结构检查和未来GPU对象级检查。

必须覆盖：

- 父模型与候选文件身份。
- A1/B1结构和实际索引。
- 数据隔离、索引及增强一致性。
- 输出路径隔离。
- 优化器范围。
- 冻结状态保护。
- 数值及损失公式。
- 真实前向与紧凑结构等价。
- AMP及真实磁盘恢复。
- 尾批统计。
- 采样顺序。
- 实际训练和评价入口拒绝测试。
- 最终检查点完整性。

本轮仅执行已授权CPU检查。

需要模型前向、反向或GPU的项目全部保留PENDING，不得伪造PASSED。

独立合成测试不得替代真实对象证据。

训练准入与评价准入分别建立。

阶段A通过不等价于阶段B或正式训练获得批准。

## 18. 文献审查记录

理论研究员已实际核查：

SPEAR：
https://arxiv.org/abs/2507.02945

强化学习结构搜索、微调后SynOps预测和目标感知奖励。

SLAMP：
https://arxiv.org/abs/2603.14946

时间失真约束和层自适应权重稀疏分配。

BASC：
https://arxiv.org/abs/2608.19239

时序量化修正和剪枝边界附近通道相关性修正。

不宣称参数与SOP联合约束、L1、选择性冻结或多粒度组合本身为首创。

后续可能研究低成本恢复与剪枝后SOP预算保持的关系，目前只是候选研究方向，不新增算法。

## 19. 本轮资源及授权

本轮拟授权：

- GPU使用0秒。
- 正式训练0轮。
- 真实模型前向0次。
- 真实模型反向0次。
- 优化器更新0次。
- 独立数据准备CPU累计上限600秒。
- 其他CPU工程实现及测试计算上限1800秒。
- 新数据存储上限1 GiB。

以上资源为本轮拟议预算，以用户实际批准为准。

分别计量数据准备与工程测试资源。

不将未完整测量的CPU时间描述为完整精确累计值。

未来GPU 30分钟及CPU 90分钟仍仅为待审核预算，不自动获得授权。

发现资源超限、权限不足、模型身份冲突、数据不一致或必要检查失败时，保存真实记录并停止。

## 20. 科研交付

新增：

- research/ROUND-035-TASK.md
- experiments/ROUND-035/
- experiments/EXP-035/

保存：

- TASK.md
- config.json
- status.json
- data_preparation_manifest.json
- data_integrity_audit.json
- data_access_isolation_audit.json
- fixed_parent_manifest.json
- A1_selection_manifest.json
- candidate_structure_audit.json
- admission_contract.json
- cpu_test_results.json
- source_identity_manifest.json
- resource_ledger.json
- REPORT.md
- limitations.md

实际文件名可遵循仓库规范，但必须包含相应证据。

尚未执行的训练和评价指标保持NA或未生成，说明真实原因。

当前状态应为IMPLEMENTED_NOT_RUN或真实BLOCKED等状态，不能宣称正式实验已经完成。

## 21. 科研状态更新

更新：

- research/RESEARCH_STATE.md
- research/DECISION_LOG.md
- research/EXPERIMENT_PLAN.md
- research/HYPOTHESES.md
- research/EXPERIMENT_REGISTRY.csv
- research/LITERATURE.md
- research/RESEARCH_HANDOVER.md

同步DEC-034真实批准状态。

根据用户实际批准追加DEC-035。

新H-033/H-034/H-035保持UNTESTED。

保留全部旧科研状态及失败实验。

不升级理论版本，不新增未经理论研究员审核的理论公式。

## 22. GitHub交付

从指定ROUND-034固定提交创建独立分支。

提交实际数据准备代码、工程源码、固定实验计划、独立准入合同及CPU测试记录。

大型模型、数据及张量只保留在服务器，提交其身份清单。

禁止修改main、force push或覆盖历史原始结果。

最终返回：

- 实际分支与最终Commit SHA。
- DEC-034授权同步记录。
- 数据准备及物理隔离实际结果。
- 三个数据文件的路径、SHA256和样本数量。
- U0/U2及B1身份核验。
- A1实际删除索引及固定模型身份。
- A1结构和物理参数量。
- 代码适配范围。
- CPU测试结果及待执行GPU检查。
- 真实隔离权限验证结果。
- 实际资源消耗。
- 全部异常与阻塞。
- 下一阶段最小GPU预检方案。
- 是否发生GPU调用、模型前向、反向及训练。

完成阶段A后停止。

不得自动执行GPU预检、正式训练、终点评价或任何额外科研实验。

等待理论研究员独立审核及科研负责人新授权。