# Codex科研执行任务：ROUND-034

# 基于已有正面证据的多粒度SNN结构化压缩路线重新评估

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-034
- 拟议科研决策：DEC-034，REASSESS + IMPLEMENT STRONG BASELINE
- 当前任务阶段：阶段A，静态科研证据与工程可行性审查
- 理论版本：v0.3.3，保持不变
- Controlled Baseline：UniSparse
- 已停止候选：PD-TKD
- 新候选研究方向：面向参数与SOP双预算、低成本性能恢复的多粒度SNN结构化压缩
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-033-pdtkd-closure
- 固定上轮最终提交：0745298a89bc37cff84eb8fb48c5ebe301e931fa
- UniSparse官方固定版本：b5b3da4fcd2e7abcd2c20c93d41cf63ef3201daa
- 建议新分支：research/round-034-structured-compression-reassessment

本轮暂不新增正式科学问题、假设和训练实验编号。

不自动启动任何新实验。

## 2. 科研背景与方向调整

科研负责人已向导师汇报此前实验结果。

导师允许在正确引用已有方法的前提下，采用具有合理动机的技术组合、针对性改进及增量创新。

项目不要求方法的每个组件均为首创。

优先保留具有真实正面证据的传统方法，不因其形式简单而直接放弃。

本轮重新评估以下已有技术组合：

UniSparse + 有效权重L1结构化剪枝 + 标准CE轻量化恢复。

当前该组合属于已有技术构成的受控压缩框架，不是已经证明的新原创算法。

未来拟研究：

1. 参数密集层与计算密集层之间的互补式结构化压缩。
2. 同时约束物理参数量与理论SOP的剪枝预算分配。
3. 面向精度目标的低成本选择性微调。

本轮不得直接实现上述新算法。

## 3. 必须继承的科研状态

DEC-033 STOP + REASSESS 保持有效。

PD-TKD固定候选保持STOPPED。

H-030/H-031/H-032保持此前限定范围CURRENT_EVIDENCE_AGAINST，仓库枚举映射保持不变。

EXP-026保持INVALID。

EXP-029保持PARTIAL / INVALID_EVIDENCE。

EXP-030保持PREFLIGHT_FAILED / BLOCKED。

EXP-033原候选锁与历史数据物理访问偏差保持不变。

EXP-034保持COMPLETED及EXPLORATORY_WITH_DISCLOSED_TRAINING_ACCESS_DEVIATION。

不得恢复已停止的PD-TKD、岭回归重构、M5及其他历史失败算法。

不得修改R127—R134。

## 4. 必须读取的历史证据

优先实际读取：

- AGENTS.md
- research/RESEARCH_HANDOVER.md
- research/PD-TKD-CLOSURE.md
- research/THEORY.md
- research/HYPOTHESES.md
- research/RESEARCH_STATE.md
- research/EXPERIMENT_REGISTRY.csv
- research/DECISION_LOG.md
- research/UNISPARSE_BASELINE.md
- research/BASELINE_CANDIDATES.md
- research/LITERATURE.md
- research/ROUND-026-TASK.md

重点读取：

EXP-018、EXP-024、EXP-027、EXP-028的REPORT、config、checkpoint_manifest、validation_summary、layer_sops及实际代码。

核查实际文件名，不得因文件名与提示词不一致而编造内容。

## 5. 固定历史正面证据

基于已审核EXP-024、027、028：

原始UniSparse B0：

- Accuracy=94.222222%
- Parameters=36720484
- SOP/sample=86009551.08977778

25% fc1有效权重L1结构化剪枝：

- Accuracy=94.333333%
- Parameters=28280164

50%：

- Accuracy=93.933333%
- Parameters=19839844
- SOP/sample=78340358.21466666

75%：

- Accuracy=92.511111%
- Parameters=11399524
- SOP/sample=74488295.33955556

75% + F0/K0读出层CE微调：

- Accuracy=93.288889%
- Parameters=11399524
- CE=0.23999141862657336
- SOP/sample=74488282.94244444

75% + F1全模型微调：

- Accuracy=93.244444%

EXP-028实际训练耗时：

- F0=69.73秒
- F1=145.30秒

以上结果用于历史证据复核，不是本轮新运行结果。

全部结果仍受单训练种子和重复使用开发验证集限制。

不宣称F0统计显著优于F1，不宣称其已建立严格非劣效性。

## 6. 数学与源码核查

实际核查历史L1选择：

I_i = sum_j abs(W_eff_fc1[i,j])。

其中：

W_eff = sign(W_raw) * max(abs(W_raw)-d,0)。

确认使用有效权重而不是未经软阈值处理的潜在权重。

核查同分数稳定排序、实际删除索引及关联模块同步缩小。

保留原R114：

P(r)=36720484−2048*r*16485。

核查该公式的各项参数来源及适用结构。

根据现有逐层SOP文件重新计算：

1. fc1/fc2相关部分的可删除物理参数量。
2. fc1/fc2占总SOP比例。
3. 各卷积层占总SOP比例。
4. 25%、50%、75%结构化剪枝的物理参数压缩率及SOP下降率。
5. 剪枝前后未受影响卷积层的SOP一致性。

区分已有真实记录与基于结构公式的推导。

不得声称理论SOP等于实际硬件能耗或推理加速。

## 7. 可复用父模型及紧凑模型核查

核查EXP-018：

- U0固定epoch300检查点。
- U2固定epoch300检查点。
- 原始训练配置。
- 固定模型构建方式。
- 真实检查点路径与SHA256。

核查已保存25%、50%、75%剪枝模型。

25%候选参考EXP-024 S1。

50%候选参考EXP-027固定清单中的50-R1：

SHA256：
21ad97345e5e738417dd4d0d43439e4cf437c8d171fc4a7acdeec5f827200c3c

75%候选参考EXP-027固定清单中的75-R1。

核查全部实际本地模型文件是否仍存在、是否匹配历史身份。

允许CPU文件哈希计算及必要只读元数据核查。

禁止真实模型前向、反向、优化器更新及重新剪枝。

任何缺失模型必须标记MISSING，不得自行重新训练或替换。

## 8. 数据物理隔离设计

本轮必须制定下一次正式训练的数据物理隔离方案。

沿用原固定划分：

experiments/EXP-004/splits/indices.json。

保持45000张训练、4500张开发验证及500张旧诊断池的原样本ID划分。

设计由独立授权数据准备过程生成训练专用与验证专用存储文件的方案。

训练及训练准入进程不得加载或计算包含开发验证图像及标签的原始混合数据文件哈希。

评价进程只能在独立准入及人工授权后访问固定验证文件。

保持原始样本字节、标签、全局ID、增强和归一化语义。

训练来源D_grad/D_cal保留原训练归属。

本轮仅制定设计方案，不打开原始图像、标签或官方测试文件，不实际生成数据分割文件。

未来真实数据准备需另行授权。

不得宣称现有历史验证集是独立最终测试集。

## 9. 下一轮候选实验设计审查

拟在50% fc1隐藏神经元结构化剪枝条件下设置：

A0：U0原始模型，无训练。

A1：U0有效权重L1结构化50%，无训练。

A2：A1，仅fc2标准CE微调5轮。

B0：U2原始模型，无训练。

B1：U2固定50-R1，无训练。

B2：B1，仅fc2标准CE微调5轮。

B3：B1，全模型标准CE微调5轮。

新增正式训练总预算为拟议15个Epoch，但本轮授权为0，不得执行。

拟沿用EXP-028：

- CIFAR-10。
- CifarNet。
- T=4。
- SGD momentum=0.9。
- 初始学习率0.01。
- weight decay=0。
- 五轮cosine调度。
- batch256。
- workers=4。
- 训练AMP。
- seed=12450。
- 175个训练batch/轮。
- 统一样本顺序、增强随机控制及尾批处理。
- 固定软阈值。
- 手动稀疏更新为0。
- 固定第5轮终点。
- 严格FP32评价，关闭AMP及TF32。
- batch64，保留评价尾批。

实际配置以历史固定源码和配置核查为准。

如发现不一致，仅报告，不得擅自修改。

## 10. 拟议科研评价标准

以下属于待理论研究员最终确认的新研究筛选门槛，不得执行或事后调整：

B2：

- 全模型物理参数压缩率至少45%。
- 相对B0的准确率下降不超过0.2 pp。
- 相对B3的准确率下降不超过0.3 pp。
- 相对B3的实际训练耗时下降至少30%。
- 理论SOP不超过B1的101%。

同时评估B2与A2在相同物理参数预算下的准确率、理论SOP、实际推理耗时、训练耗时及峰值显存。

分别报告点估计与配对置信区间。

不得将点估计达到0.3 pp非劣效界值自动解释为统计非劣效成立。

若未来开展确认性研究，需多独立训练种子及未用于选择方法的评价数据。

## 11. 工程可行性审查

静态核查现有ROUND-022、024、025、026相关模块。

确定：

- U0/U2是否可使用同一紧凑结构构建代码。
- 是否能够直接复用已有50-R1。
- F0/F1训练模块是否能够适配不同隐藏层维度。
- 原实现是否硬编码512、11399524等75%剪枝专属数值。
- 哪些检查可以直接复用。
- 哪些检查需要根据实际新对象重新执行。
- 原有数据加载器需要修改的最小范围。

不直接修改训练代码。

不复制无关的PD-TKD五组工程准入体系。

未来仍需遵守AGENTS.md规定的训练及评价独立准入、实际入口拒绝测试、历史输出保护及用户授权要求。

## 12. 文献创新风险

记录理论研究员初步识别的相关研究：

- UniSparse，ICML 2026。
- SCA，ICML 2024。
- C-DPSS，2026。
- SLAMP，arXiv:2603.14946。
- SPEAR，arXiv:2507.02945。
- BASC，arXiv:2608.19239。

特别注意SPEAR已经研究SynOps约束结构化剪枝。

不将多粒度剪枝、层间预算分配、选择性冻结等已有概念直接宣称为原创。

本轮不要求Codex独立设计新论文方法，最终创新性由理论研究员结合文献进一步审查。

## 13. 资源与停止条件

本轮GPU预算=0。

新增训练Epoch=0。

新增模型前向次数=0。

新增模型反向次数=0。

建议CPU累计工作计算预算不超过15分钟，记录真实计量及其局限。

禁止访问真实验证图像及标签。

禁止官方测试集访问。

禁止启动任何下一阶段实验。

发现模型缺失、代码冲突、历史身份不一致或数据隔离方案无法实现时，记录具体阻塞并停止相关工作。

## 14. 科研交付

新增：

- research/ROUND-034-TASK.md
- research/STRUCTURED-COMPRESSION-REASSESSMENT.md
- research/ROUND-034-NEXT-STAGE-PROPOSAL.md

建议交付内容：

- 历史正面证据复核。
- 已有U0/U2及紧凑模型身份表。
- 参数/SOP逐层分析。
- L1和F0/F1实际代码分析。
- 数据物理隔离设计。
- 下一轮七组候选实验矩阵。
- 最小代码修改范围。
- 预期必要准入检查。
- 工程成本估计。
- 已有证据限制。
- 实际阻塞及待确认事项。

更新：

- research/RESEARCH_STATE.md
- research/DECISION_LOG.md
- research/EXPERIMENT_PLAN.md
- research/BASELINE_CANDIDATES.md
- research/LITERATURE.md
- research/RESEARCH_HANDOVER.md

用户批准DEC-034后方可记录其正式生效。

不修改历史H-030至H-032及PD-TKD结项状态。

本轮没有正式运行，不制造新实验结果，不虚构实验注册。

## 15. GitHub最终交付

从固定ROUND-033最终提交创建独立分支。

保留全部历史文件及用户未提交工作。

提交并推送本轮静态审查及科研方案。

禁止修改main或force push。

最终返回：

- 实际分支及Commit SHA。
- 已核验模型及缺失模型。
- 真实参数/SOP复算结果。
- 数据隔离设计结论。
- 七组候选实验可行性。
- 最小代码修改需求。
- 拟议资源预算。
- 全部阻塞、限制及未完成项。
- 是否发生GPU调用、模型前向或训练。
- 科研报告与交付文件路径。

完成静态审查后停止。

等待理论研究员审核下一轮正式实验方案及科研负责人新的资源授权。