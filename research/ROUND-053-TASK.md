# Codex科研执行任务：ROUND-053

# 基于组合强基线的conv5真实结构化压缩候选实现与低成本筛选准备

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-053
- 拟议科研决策：DEC-053，IMPLEMENT + SCREEN
- 拟议实验：EXP-036
- 拟议科学问题：Q-018
- 拟议科研假设：H-036
- 理论版本：v0.3.3，继承现有理论，新增候选公式单独记录
- Controlled Baseline：UniSparse
- 当前组合强基线：B2
- 候选方法：C1、C2
- 仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-047-endpoint-evaluation-preparation
- 固定起始Commit：3bf48304a46d79b4575846fbf0311556b223d733
- 建议新分支：research/round-053-conv5-structured-screening

执行前核查所有拟议编号是否已经占用。不得覆盖历史编号、实验目录或运行记录。

本轮仅批准范围以科研负责人实际授权为准。

## 2. 科研背景

EXP-035已完成限定范围科学结项。

B0原UniSparse：

Accuracy=94.222222%。

物理参数量36720484。

SOP_sample_weighted=86009551.08977778。

B2组合强基线：

Accuracy=94.000000%。

物理参数量19839844。

SOP_sample_weighted=78340355.88511111。

相对B0物理参数减少45.9706%，理论SOP下降8.9167%。

相对全模型微调B3，恢复训练耗时下降53.2024%。

H-033 CONTRADICTED。

H-034 SUPPORTED，限定范围。

H-035 SUPPORTED，仅限方向性观察。

PD-TKD保持STOPPED。

科研目标为继承有效成熟技术，并通过针对性适配与组合提高最终综合性能，不要求每个方法组件原创。

## 3. 理论研究员审查及调整

实际读取固定版本：

research/ROUND-052-FEASIBILITY.md

vendor/UniSparse/models/cifarnet.py

vendor/UniSparse/models/submodules/blocks.py

vendor/UniSparse/models/submodules/layers.py

vendor/UniSparse/utils/utils.py

experiments/EXP-035/config.json

experiments/ROUND-035/build_a1.py

experiments/ROUND-043/workload.py

experiments/EXP-035/runs/EXP-035-INTEGRATION-007/fixed_models.json

理论研究员接受ROUND-052静态可行性报告。

将候选剪枝位置由conv4调整为conv5，理由为更高的形状确定性物理参数压缩收益。

conv4每删除一个输出通道，物理参数减少4610。

conv5每删除一个输出通道，物理参数减少67842。

后者同时缩减conv5输出及fc1对应的64个输入位置。

该结论只涉及张量形状，不代表准确率、实际SOP或延迟必然改善。

本轮选择conv5删除16/256通道，即6.25%。

不运行conv4候选，不进行多层搜索，不改变fc1现有1024个隐藏神经元支持集。

## 4. 科学问题与假设

Q-018：

经过UniSparse权重及活动稀疏化、fc1结构化剪枝后，能否通过追加真实卷积通道剪枝，在较小性能损失下进一步降低物理参数量及理论SOP？

H-036：

在固定B1父模型、固定conv5剪枝比例及固定训练来源筛选数据下，至少一个候选能够同时达到预先规定的物理参数量、SOP和准确率筛选条件。

本假设仅用于低成本探索性筛选，不推断官方测试集性能、恢复训练后性能或跨种子稳定性。

原H-033/H-034/H-035科学状态及门槛不变。

## 5. 固定模型身份

以实际固定清单为准：

experiments/EXP-035/runs/EXP-035-INTEGRATION-007/fixed_models.json

B0 SHA256：

19b1312cbaae49ad95a7d001270c4357d7ea23b2584d19698b0084b3da4b094f

B1 SHA256：

21ad97345e5e738417dd4d0d43439e4cf437c8d171fc4a7acdeec5f827200c3c

B2 SHA256：

f2786fe5c54dda5f8deeb32fdd2e93c93ab2e96621421ef3d107e80c9b62782a

B1实际文件：

experiments/EXP-026/models/50-R1.pth

所有父模型保持只读。

C1、C2均由B1独立构建。

不得从B2出发额外获得恢复训练。

B2只作为现有组合强基线。

## 6. 候选方法公式

C1：有效权重L1。

有效权重：

W_eff = sign(W) × max(abs(W) − threshold, 0)。

必须与实际SparseConv2d.sparse_weight()一致。

conv5有效权重形状为[256,256,3,3]。

score_L1[c] = sum(abs(W_eff[c,i,u,v]))。

对输入通道及卷积核空间维度求和。

score形状为[256]。

删除得分最小的16个输出通道。

得分相同时按原始通道ID升序决定删除顺序。

C2：活动排序。

使用B1模型的activation5输出。

实际脉冲张量形状按运行核查，预期为[T,N,C,H,W]。

score_FR[c] = sum(s[t,n,c,h,w]) / (T×N×H×W)。

跨全部校准样本、时间步及空间位置累积计数。

禁止直接平均不同大小Batch的均值。

删除平均活动最低的16个输出通道。

平局按原始通道ID升序处理。

两组通道索引保持原始顺序，保存完整分数、删除及保留索引。

C2不是完整SCA复现，不宣称新重要性指标。

若C1和C2删除集合相同，保存这一结果，禁止为了制造差异人为改变通道集合。

## 7. 真实结构化切片要求

删除conv5输出通道后：

conv5.out_channels=240。

conv5.in_channels=256。

bn5.num_features=240。

fc1.in_channels=240×8×8=15360。

fc1.out_channels=1024。

fc2维度保持不变。

同步切片：

- conv5原始权重输出维度。
- bn5 affine weight/bias。
- bn5 running_mean/running_var。
- bn5相关通道级penalty buffer。
- fc1输入维度。

对于保留的原始conv5通道c，其fc1输入索引为：

64c,64c+1,...,64c+63。

必须根据实际flatten顺序确认该映射。

保留所有未涉及结构删除的参数及状态。

保留层级threshold、penalty和标量统计。

重新核查SparseNeuron的prev_bns/next_convs引用，防止引用旧对象。

保持activation5原有语义及必要注册元数据。

动态有效权重mask由原参数化生成，不将其误当独立持久参数。

清理运行期膜电位及SparseBN临时缓存。

不得改变神经元类型、时间步、软阈值机制或原始稀疏算法。

预期候选物理参数量：

19839844 − 16×67842 = 18754372。

CPU逐张量核验实际切片结果。

若实际模型参数数量与预期不同，保存真实结果并解释，停止进入GPU阶段。

## 8. 固定数据协议

复用EXP-035物理隔离训练文件：

experiments/EXP-035/data/train.npz

SHA256：

adc25cc0aa6e14ade6e1900573f96fa8e28da0cf8d9475f3f17234b0290be69d

固定45000个训练样本。

拟议子集选择方法：

按训练文件中的原始样本ID升序排列。

前512个样本作为D_cal。

之后4096个样本作为D_screen。

保存实际完整ID列表及SHA256。

两组不重叠。

所有模型使用相同D_screen样本及顺序。

候选选择只使用训练来源信息。

D_cal与D_screen对原预训练模型不是独立未见数据，因此本轮结果仅作为训练来源探索性筛选证据。

不读取validation.npz。

不读取diagnostic.npz。

不读取原混合训练批次及官方测试集。

沿用EXP-035真实Landlock及DataLoader worker隔离设施。

不得重新生成历史数据文件。

## 9. 固定实际GPU筛选配置

本节仅为待审计划，未经独立审核及新GPU授权不得执行。

模型：CifarNet。

数据集：CIFAR-10训练来源子集。

T=4。

严格FP32。

AMP关闭。

cuDNN及matmul TF32关闭。

cuDNN benchmark关闭。

固定原确定性推理转换。

Batch Size=64。

workers=4。

shuffle=False。

drop_last=False。

模型eval模式。

torch.no_grad或等价无梯度计算。

每批正确reset神经元状态。

不更新BN统计。

不更新优化器。

不执行手动稀疏更新。

B0、B1、B2、C1、C2均在固定4096张D_screen上计算实际结果。

若两个候选保留索引相同，可复用经核验完全相同的候选对象及相应推理证据，明确记录，不伪造独立重复运行。

## 10. 对象级正确性检查

继承ROUND-043及ROUND-047中实际可复用的合同与检查。

重点补充：

1. 新模型真实结构及参数量。
2. 全部参数及buffer预期切片一致性。
3. fc1输入索引映射正确性。
4. SparseNeuron引用正确性。
5. 实际有限Logits与脉冲检查。
6. B1对应activation5删除通道输出门控与紧凑模型前向比较。
7. 对应保留通道脉冲及下游activation_fc1实际比较。
8. 固定批次重复性及reset。
9. 现有SOP统计正确性和统计范围。
10. 实际数据隔离与固定模型文件保护。

门控等价检查：

在B1的activation5输出中，将待删除通道脉冲置零。

保持其他计算规则不变。

与真实紧凑模型比较相同输入下的Logits及可对应保留脉冲。

采用现有结构等价的固定样本、固定批次及原适用容差。

不得自行放宽1e-5等适用原门槛。

若结构变化引起实际浮点或脉冲差异，记录真实数值、样本ID及发生位置，停止受影响候选。

不因用户授权绕过必要检查。

筛选执行前必须生成并验证适用对象级准入证据。

如现有AGENTS.md要求在对象证据生成后另行独立审核，应停止等待该审核，不得以训练来源筛选名义绕过既有准入约束。

## 11. 评价指标

每组保存：

- 实际物理参数量。
- Accuracy。
- CE。
- FR_global及逐层FR。
- SOP_sample_weighted。
- SOP_author。
- 逐层SOP。
- 有效非零权重数量及统计范围。
- 逐样本ID、标签、预测及CE。
- 真实运行时间和显存记录。

保持原SOPMonitor跳过static_conv的统计范围。

不得将理论SOP当作实测能耗或GPU加速。

额外报告C1/C2：

删除通道索引交集。

删除集合Jaccard系数。

相对B1的参数下降率。

相对B1的准确率差及CE差。

相对B1的理论SOP下降率。

本轮不新增正式推断性检验，不进行超参数搜索。

## 12. 预先固定候选推进条件

以下条件需科研负责人批准，并在实际筛选前提交固定协议。

物理参数量=18754372。

相对B1额外理论SOP下降至少1%。

相对B1筛选准确率下降不超过0.5个百分点。

全部必要对象级及数据隔离检查通过。

达到条件的候选可建议进入下一轮恢复训练，但不得自动执行。

若C1、C2均通过：

优先选择筛选准确率较高者。

准确率相同时选择实际SOP较低者。

仍相同时优先C1。

若两个候选都未达到：

完整保存负面结果。

不自动增加候选、修改剪枝率、改用conv4或追加恢复训练。

由理论研究员重新评估。

筛选门槛未达到只意味着当前候选不满足本轮推进标准，不证明所有卷积结构化剪枝方法无效。

## 13. 实现范围与资源效率

新功能优先放入独立ROUND-053模块。

复用原ROUND-035、ROUND-043、ROUND-045、ROUND-047已验证的对象加载、数据隔离、精度配置、统计和资源监督逻辑。

不得修改vendor原始Baseline源码。

不得覆盖历史EXP-035运行目录。

不得直接调用写入固定历史目录的旧函数。

不重新实现通用科研管理系统。

不重复测试与本轮新结构无关且固定身份未变化的历史功能。

但必须验证复用模块与新候选结构适配。

固定合同、真实入口、资源监督、人工授权及必要负面测试不得省略。

## 14. 本轮实际执行阶段

阶段A：最小CPU实现及审核准备。

建议CPU上限600秒。

允许：

- 读取固定源码和模型身份。
- CPU构建C1。
- 完成真实参数及buffer切片检查。
- 实现C2活动统计及候选构建路径。
- 使用合成张量测试C2构建。
- 读取必要训练ID元数据以冻结样本计划，但不得读取真实图像及标签。
- 复用现有受控GPU入口。
- 完成与本轮新增结构相关的必要CPU测试。
- 固定独立合同、源码清单、配置、C1候选身份及C2待执行规则。

阶段A禁止GPU、真实模型前向、反向、优化器更新、正式训练或实际数据性能筛选。

阶段B：未来一次真实GPU探索性筛选。

建议单张RTX4090。

GPU墙钟预算300秒。

CPU计算预算900秒。

该预算仅为待审建议，不是本轮GPU授权。

阶段B需理论研究员独立审核阶段A源码、合同及固定身份，并取得科研负责人单独授权。

如实际资源估计不足，不得隐瞒或自行扩大预算。

本轮不训练任何新模型。

## 15. 科研交付

保存实际存在的：

TASK.md。

config.json。

候选选择合同。

固定父模型清单。

C1候选清单及SHA256。

真实CPU结构切片审计。

合成单元测试记录。

固定数据ID计划。

实际源码清单及版本。

GPU入口及未来执行说明。

资源账本。

REPORT.md。

limitations.md。

未执行阶段明确标记PENDING。

更新：

research/ROUND-053-TASK.md

research/EXPERIMENT_PLAN.md

research/EXPERIMENT_REGISTRY.csv

research/HYPOTHESES.md

research/RESEARCH_STATE.md

research/DECISION_LOG.md

research/RESEARCH_HANDOVER.md

原实验结果及理论版本保持不变。

H-036在实际筛选完成前保持UNTESTED。

提交GitHub科研分支并核验实际远程Commit。

返回：

- 实际分支及Commit SHA。
- C1实际模型身份及参数数量。
- 全部实际CPU检查结果。
- C2适配实现情况。
- 固定筛选协议及数据计划。
- 新增必要源码及复用模块。
- 未来GPU入口及人工启动格式。
- 实际资源使用及全部异常。
- 尚未完成事项。

完成阶段A后立即停止。

不自行启动GPU阶段，不进行训练或正式开发验证评价。

等待理论研究员独立审查及科研负责人新授权。

## 科研负责人实际阶段 A 授权

批准 DEC-053 IMPLEMENT + SCREEN 的阶段 A；固定 B1、conv5 删除 16、C1 有效 L1 与 C2 活动排序、CPU 600 秒；不批准 GPU、真实前向或性能筛选，阶段 B 须另审与授权。
