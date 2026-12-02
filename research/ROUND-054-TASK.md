# Codex科研执行任务：ROUND-054

# EXP-036受控对象准入与性能筛选入口最小集成

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-054
- 拟议科研决策：DEC-054，REPAIR + INTEGRATE
- 继承实验：EXP-036
- 科学问题：Q-018
- 科研假设：H-036
- 理论版本：v0.3.3
- Controlled Baseline：UniSparse
- 组合强基线：B2
- 候选：C1、C2
- GitHub：https://github.com/corex197-pixel/SNN-AP-Research
- 当前分支：research/round-053-conv5-structured-screening
- 固定起始Commit：a65da4ae137996b04ee3d2773e48deb33ce143db

保持当前科研分支。

新增独立工程Run ID，实际编号按仓库规范核查。

本轮性质为最小必要CPU工程集成，不开展新GPU实验，不新增正式科学实验编号。

## 2. 理论研究员独立审查结论

ChatGPT已实际访问GitHub并核查ROUND-053远程身份、提交差异、实验报告、候选合同、配置、C1原始分数、CPU切片记录、数据ID计划及相关源码。

确认：

1. C1实际参数量18754372。
2. 相对B1额外减少1085472个物理参数。
3. C1记录中的256个有效L1分数全部有限。
4. 独立排序所得最低16个通道与原选择记录一致。
5. 剪枝边界不存在平局。
6. CPU审计记录显示68个状态张量全部符合预期切片。
7. 真实C1检查点CPU回读通过。
8. D_cal与D_screen符合原训练ID排序切分规则。
9. 两集合共4608个不同ID，与验证和诊断池无交集。
10. C2合成统计及结构构建不构成真实候选证据。
11. 当前screen_entry.py仍为fail-closed占位。
12. 现有ROUND-047入口不能直接用于EXP-036。

接受ROUND-053已经取得的限定范围CPU证据。

ROUND-053保持PARTIAL。

EXP-036真实性能筛选未完成。

H-036保持UNTESTED。

理论研究员未直接读取服务器大型模型文件，实际权重身份继承Codex哈希及CPU切片证据，后续仍须实际核查。

## 3. 本轮核心原则

不得重复此前EXP-035的长期工程开发过程。

优先复用现有成熟模块。

本轮一次性完成：

A. 真实候选构建及对象准入生产入口。

B. 独立审核后固定五组筛选生产入口。

两个入口均须完成必要CPU集成测试。

不需要实现正式训练入口。

不需要实现恢复检查点训练流程。

不需要实现新的优化器、AMP训练、学习率调度器或训练状态恢复检查。

本轮没有任何训练行为。

既有对象级验证、独立审核、数据隔离、资源监督及实际入口拒绝要求不得取消。

## 4. 必须读取的历史文件

优先读取：

AGENTS.md

research/ROUND-053-TASK.md

experiments/EXP-036/REPORT.md

experiments/EXP-036/config.json

experiments/EXP-036/candidate_contract.json

experiments/EXP-036/C1_manifest.json

experiments/EXP-036/C1_cpu_slice_audit.json

experiments/EXP-036/data_id_plan.json

experiments/EXP-036/data_id_manifest.json

experiments/EXP-036/source_manifest_v2.json

experiments/ROUND-053/compact.py

experiments/ROUND-053/activity.py

experiments/ROUND-053/candidate_loader.py

experiments/ROUND-053/screen_entry.py

优先复用以下历史模块：

experiments/ROUND-047/supervisor.py

experiments/ROUND-047/worker.py

experiments/ROUND-047/policy.py

experiments/ROUND-047/model_access.py

experiments/ROUND-047/evaluation_core.py

experiments/ROUND-043/prospective.py

experiments/ROUND-043/aggregate.py

experiments/ROUND-043/sop_reference.py

experiments/ROUND-036/confinement.py

实际导入关系以仓库源码为准。

不得直接调用会写入旧EXP-035目录的历史入口。

## 5. 固定模型身份

B0：

19b1312cbaae49ad95a7d001270c4357d7ea23b2584d19698b0084b3da4b094f

B1：

21ad97345e5e738417dd4d0d43439e4cf437c8d171fc4a7acdeec5f827200c3c

B2：

f2786fe5c54dda5f8deeb32fdd2e93c93ab2e96621421ef3d107e80c9b62782a

C1：

experiments/EXP-036/models/C1.pth

SHA256：

3d99b1e2006c3abcf8339218bc6233930f7f004e4e82850749b363a2e3a9462b

C1固定删除通道：

[0,32,38,39,45,56,65,83,96,108,173,197,211,213,221,227]

保持C1原权重及选择清单不变。

不得重新构建或替换已保存C1。

允许为实际对象加载及验证在内存中恢复模型结构。

C2必须在未来授权阶段由固定B1和实际D_cal活动生成。

本轮禁止生成伪真实C2。

## 6. 固定数据与配置

复用EXP-035物理隔离训练文件：

experiments/EXP-035/data/train.npz

SHA256：

adc25cc0aa6e14ade6e1900573f96fa8e28da0cf8d9475f3f17234b0290be69d

D_cal：

512个样本。

ID SHA256：

a20db5f227cb08ce106b055c48b6508e94fde95ed5b238c40ab7fe600fec2c28

D_screen：

4096个样本。

ID SHA256：

2336400fe0118c89fe03c803a8ea661ecb346cdca82cca48545c766d32c6aad3

使用原data_id_plan.json。

不得重新选择或改变顺序。

未来真实运行须在受限worker内核查train.npz哈希、全部训练ID和固定子集映射。

必须按原始ID映射样本，不能直接假定ID等于NPZ数组位置。

采用原确定性推理transform(False)。

不要直接使用含随机训练增强的TrainDataset.__getitem__作为筛选输入。

T=4。

严格FP32。

关闭AMP、两项TF32和cuDNN benchmark。

batch_size=64。

workers=4。

shuffle=False。

drop_last=False。

模型eval模式，无梯度计算。

D_cal固定8个64样本批次。

D_screen固定64个64样本批次。

全部模型每批正确reset。

禁止访问validation.npz、diagnostic.npz、原混合批次及官方测试集。

## 7. 对象准入生产入口

新模块建议放在experiments/ROUND-054/。

实际路径以工程实现为准。

未来GPU阶段B1必须实现：

1. 独立监督器核验固定源码、合同、配置、C1及数据计划身份。
2. 核查真实远程审核提交。
3. 获取用户真实交互授权。
4. 检查共享GPU及资源预算。
5. 启动受Landlock约束的独立worker。
6. 核查主进程及4个实际DataLoader worker的数据隔离。
7. 真实加载B1和C1。
8. 使用固定D_cal生成C2活动计数、分数及删除索引。
9. 真实构建并保存C2。
10. 对两个真实候选执行全部必要对象级检查。
11. 保存真实对象证据、模型清单及资源记录。
12. 监督器正常退出后生成待审核候选筛选锁。

阶段B1不得执行完整D_screen五组性能筛选。

不得根据任何准入样本的准确率调整候选。

C2生成后必须真实持久化，并按文件SHA256固定身份。

若C1与C2删除集合完全相同，保持真实选择结果，允许按原合同复用经核验完全相同的模型对象和证据。

## 8. C2计算及结构核验

保持ROUND-053原公式。

score_FR[c] = sum(s[t,n,c,h,w]) / sum(T × N_batch × H × W)。

对固定D_cal全部脉冲计数进行样本加权。

禁止使用不同批大小均值的简单平均。

严格核查脉冲形状、有限性、二值性及实际样本顺序。

保存256个原始计数、分母、分数及删除排序。

分数最低的16个通道删除，平局按原始ID升序。

CPU构建路径复用ROUND-053/compact.py。

保持原结构：

conv5输出240。

bn5通道240。

fc1输入15360。

fc1输出1024。

fc2不变。

实际参数量必须为18754372。

保存全部预期切片、模块引用及检查点回读证据。

## 9. 对象级正确性合同

原candidate_contract.json中的10项检查全部保留。

不得根据已通过的测试反向定义必需检查。

在GPU运行前固定具体检查合同、样本、批次及断言。

门控等价采用固定512张D_cal样本、8个相同64样本批次。

在B1的activation5输出处将待删除通道置零，与真实紧凑模型比较。

保存：

实际逐时间步及时间平均logits最大绝对误差。

对应保留activation5脉冲差异数量。

下游activation_fc1脉冲差异数量。

样本ID及实际批次大小。

有限性结果。

适用原1e-5容差及保留脉冲精确一致要求不放宽。

比较相同批次、相同输入、相同精度。

不将跨批切分数值差异与同批次结构等价混为一谈。

独立执行同批重复性、reset及SOP参考核验。

SOP参考核验复用ROUND-043已有参考计算逻辑。

对新的实际候选验证监测层覆盖、有效权重mask、输入脉冲、卷积参数及样本加权。

必要时使用D_cal内固定84张样本组成64+20批次，检查不等尾批聚合；该检查不替代D_screen固定64批评价。

对于门控比较和重复性检查，原始观测应在断言失败之前持久化。

失败时保留实际误差及相应记录，不只保存AssertionError。

不得因结果失败自动放宽容差或切换候选。

## 10. 性能筛选生产入口

未来GPU阶段B2必须是独立的受控入口。

启动前核验：

真实对象级候选筛选锁。

实际监督器正常退出记录。

真实对象级全部检查及其内容。

C1、C2固定文件SHA256。

源码及配置身份。

独立理论研究员审核文件。

真实远程同步。

科研负责人新的实际交互授权。

拒绝合成证据、缺失检查、未审核候选、直接启动worker及未经授权GPU运行。

阶段B2必须重新施加训练来源数据访问隔离。

按原固定顺序评价：

B0、B1、B2、C1、C2。

每组4096张D_screen样本。

所有模型使用完全一致的ID、标签顺序及输入转换。

不得复制历史开发验证准确率或SOP作为本轮结果。

复用ROUND-047/evaluation_core.py计算逻辑，注意其中硬编码4500个样本和64+20尾批的限制。

仅将必要样本数量、批次计划、输出目录和模型清单显式参数化，或者建立最小独立适配版本。

不得改变EXP-035历史源码行为。

不得把原七组评价统计或H-033/H-034/H-035门槛直接套用于本实验。

每组独立保存原始逐样本数据及指标。

若后续组失败，保留已完成组，不覆盖或伪造完整结果。

## 11. 固定评价指标及筛选规则

保持原ROUND-053任务：

Accuracy。

CE。

FR_global及逐层FR。

SOP_sample_weighted。

SOP_author。

逐层SOP。

物理参数量。

有效非零权重数量。

运行时间及显存。

逐样本ID、标签、预测、正确性及CE。

SOP仍使用原统计范围，不包含原SOPMonitor跳过的static_conv。

不宣称理论SOP等于实测能耗或加速。

C1/C2额外报告删除集合交集、Jaccard及相对B1的参数、准确率和SOP差。

候选原推进条件：

参数量=18754372。

相对B1 SOP下降≥1%。

相对B1筛选准确率下降≤0.5个百分点。

全部必要对象及数据隔离检查通过。

保持原条件。

4096个样本上允许的净正确分类数减少最多为20个，采用真实整数正确数核查准确率门槛。

若两组均通过，按照原协议依次比较准确率、SOP，仍相同时优先C1。

不自动执行下一轮恢复训练。

## 12. 最小CPU集成测试

本轮只进行CPU工程测试。

允许合成模型、合成活动、合成输入及实际受限DataLoader worker测试。

必须覆盖真实未来入口，而非仅测试孤立validator。

必要负面测试至少包括：

- 缺少用户授权。
- 远程身份不一致。
- 源码、合同、配置、模型或数据计划被篡改。
- 对象检查缺失或失败。
- 合成证据被冒充真实证据。
- 筛选入口缺少独立审核。
- 未经监督器直接启动worker。
- 受保护数据路径访问。
- 运行预算冲突或监督器失败。
- 输出目录覆盖或历史目录越界写入。

拒绝情况下不得构造真实数据加载器或调用真实GPU工作负载。

使用明确标记的合成正向路径验证两个入口能够到达预定计算边界。

合成正向测试不得生成真实可授权筛选锁。

实际隔离测试应使用合成允许数据及真实禁止路径的拒绝尝试。

本轮不得读取真实训练图像或标签。

不要重复已经通过、且与新增结构和入口无关的历史测试。

## 13. 资源及停止条件

本轮拟议追加CPU预算900秒，以科研负责人授权为准。

GPU预算0秒。

真实模型前向0次。

反向传播0次。

优化器更新0次。

正式训练0轮。

真实筛选0次。

不读取真实图像及标签。

不重新构建固定C1文件。

不重新生成历史数据。

原ROUND-053资源账本保持不变，不重置累计预算。

尽可能从进程启动前开始计量CPU及wall time，记录子进程计量范围。

无法完整计量时如实披露。

若预算达到上限，保存实际进度并停止。

禁止通过继续运行、隐瞒资源消耗或减少必要测试绕过预算。

未来阶段B1与B2建议分别提供资源估计，并说明原建议GPU总预算300秒、CPU900秒是否足够。

本轮不得将这些建议视为GPU授权。

## 14. 工程验收标准

本轮完成必须同时满足：

A. 真实对象准入入口已接通。

B. 真实筛选入口已接通。

C. 两个入口均有实际CPU集成证据。

D. 独立审核及人工授权默认拒绝机制有效。

E. 真实GPU工作负载已实现但尚未运行。

F. 不修改历史模型、实验及证据。

G. 能提供真实入口命令格式和实际身份绑定方式。

任何一项缺失，不得声称完整CPU工程准备通过。

不要将仅有占位符的入口标记READY。

若只完成部分，明确剩余具体文件、函数及阻塞，不再扩展无关工程需求。

## 15. GitHub交付

新增或更新本轮独立工程Run记录。

至少交付：

完整任务文件。

固定对象准入合同及覆盖清单。

两个实际生产入口。

受限worker及工作负载。

CPU测试原始证据。

最新源码清单及SHA256。

配置及合同SHA256。

固定C1与父模型身份核查。

数据ID计划身份。

未来GPU阶段启动格式。

审核记录要求。

资源账本。

完整REPORT.md和limitations.md。

保留ROUND-053全部原始记录。

更新：

research/RESEARCH_STATE.md

research/EXPERIMENT_PLAN.md

research/EXPERIMENT_REGISTRY.csv

research/DECISION_LOG.md

research/RESEARCH_HANDOVER.md

H-036保持UNTESTED。

原H-033/H-034/H-035科学判定不变。

理论版本保持v0.3.3。

PD-TKD保持STOPPED。

提交并Push当前科研分支，核验实际远程身份。

返回全部CPU验收结果、源码及固定身份、实际提交、异常、资源消耗，以及未来两个GPU阶段的真实入口格式。

完成后停止。

不得自行生成理论研究员通过声明，不得执行GPU阶段，不得训练或读取验证集。

等待理论研究员独立审核及科研负责人授权。

## 科研负责人实际授权

批准 DEC-054：REPAIR + INTEGRATE；CPU 900 秒，GPU 0，不读取真实图像或标签，不执行真实模型前向、训练或筛选。两次未来 GPU 阶段均须独立审核和新的人工授权。
