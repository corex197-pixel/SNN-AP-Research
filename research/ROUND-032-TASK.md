# Codex科研执行任务：ROUND-032

# PD-TKD固定终点模型评价与协议偏差披露

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-032
- 实验编号：EXP-034
- 依赖训练实验：EXP-033
- 科研决策：DEC-032，EVALUATE WITH DISCLOSED DEVIATION
- 理论版本：v0.3.3，保持不变
- 科学问题：Q-016
- 科研假设：H-030、H-031、H-032
- 候选方法：PD-TKD
- GitHub仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-031-pdtkd-formal-training
- 本轮建议分支：research/round-032-pdtkd-fixed-evaluation
- EXP-033实际运行提交：76f8c01edb1f4ca7dc4719c82ed307d66b02716f
- EXP-033正式训练代码：d0a8d2de0a7ef0456d85dac76e301dadc70dd72e
- EXP-033最终结果提交：9346e6573807ab690dbdd7e39003af11b23a1610

任务性质：固定终点模型的只读性能评价，公开保留原数据访问协议偏差。

P0：保护全部已训练模型及历史实验记录。

P0：补齐尚未执行的真实评价入口负面测试。

P1：评价固定七组模型。

P1：完成真实配对统计、机制分析及原性能门槛计算。

本轮禁止任何重新训练、微调、重新剪枝、模型选择或超参数调整。

## 2. 必须读取的固定科研协议

原完整科研任务：

Commit：
0d4cb3dcd88aeed1e15ba77be64ace3d30ad08af

文件：
research/ROUND-027-TASK.md

Git blob SHA：
afbd47e1dc48733c044c55cb893359443bf9793a

读取EXP-033最终版本：

Commit：
9346e6573807ab690dbdd7e39003af11b23a1610

文件：

experiments/EXP-033/TASK.md

experiments/EXP-033/REPORT.md

experiments/EXP-033/config.json

experiments/EXP-033/epoch_metrics.csv

experiments/EXP-033/training_sample_audit.csv

experiments/EXP-033/checkpoint_manifest.json

experiments/EXP-033/candidate_evaluation_admission_lock.json

experiments/EXP-033/endpoint_tests.json

experiments/EXP-033/delivery_integrity_audit.json

experiments/EXP-033/data_isolation_delivery_audit.json

experiments/EXP-033/endpoint_protocol_coverage_audit.json

原科学公式R127—R134、固定模型、数据、评价指标、统计方法和性能门槛保持不变。

本轮只修改评价阶段的准入实现及证据适用范围。

## 3. 理论研究员正式审查结论

理论研究员已实际访问GitHub并读取EXP-033真实训练数据、训练源码、终点源码、数据加载器及原评价协议。

五组训练全部完成，各5轮。

每组875次成功优化器更新。

全部4,375次成功更新。

AMP跳步0。

教师及P0保持不变。

实际终点恢复与纯推理模型输出一致。

每组512张训练来源样本的保留神经元脉冲差异为0。

训练过程中没有观察到验证样本索引进入实际训练Batch。

但是：

第一，实际评价入口负面测试遗漏，原候选评价锁只有11项检查，未满足原12项要求。

第二，原TrainFileOnly加载器将CIFAR-10五个训练批次的全部50,000条图像和标签载入内存，其中包含4,500条开发验证记录。

该行为违反ROUND-031严格物理禁止访问验证数据的要求。

现有证据没有显示验证记录参与实际训练、模型更新或本轮终点选择，但不能宣称原严格物理访问协议得到满足。

理论研究员建议保留全部固定训练模型，公开记录偏差，获得用户新授权后进行限定的探索性性能评价。

不能事后追认原协议完全有效。

## 4. 原历史状态保护

EXP-029保持PARTIAL / INVALID_EVIDENCE。

EXP-030保持PREFLIGHT_FAILED / BLOCKED。

EXP-031原CPU工程结果保持不变。

EXP-032原GPU准入结果保持不变。

EXP-033：

training_execution=TRAINING_COMPLETED。

endpoint_object_checks=PASSED_11。

original_endpoint_protocol_coverage=INCOMPLETE。

strict_physical_data_access=PROTOCOL_DEVIATION。

original_full_protocol_validity=NOT_ESTABLISHED。

原候选评价锁保持原样，不修改其required_tests、PASSED或PENDING字段。

H-030/H-031/H-032保持UNTESTED，等待实际评价及理论研究员科学审查。

EXP-034是独立的、有公开协议偏差说明的固定模型评价，不是重新训练实验。

## 5. 固定模型身份

B0教师：

SHA256：
cd6e151efe68ee77ef57ce474d0e83737321f271d4bace1ef8809013a66ae60d

P0：

SHA256：
95073e1c9b3731a792fc72d596b3fa1c96b86989b328241b00bb663020c80958

K0第5轮推理模型：

SHA256：
89cc4e189ed38dcb6feaa97c1a9a4425550a8d6d05385203b54ba12fe900c656

K1：

SHA256：
3efb2688ac015abd0ee6e493bc027e57bc06a5e8ca2a5d2c679b63c3ef466843

K2：

SHA256：
c52501f518634458a886dda4047fd76a1666666b2d310f704ca72075ea298138

K3：

SHA256：
8afafab95aecc2f90627c05a542d88a3b4e83a40602aa40acfd533d2ac30edf5

M6：

SHA256：
91544d648eb0f7242a3e7db889d52c7d789749c34cc99d0ef94552415fbe5261

五组路径：

/home/hym/keyan1/experiments/EXP-033/models/<group>/epoch-005-inference.pth

实际路径以固定checkpoint_manifest.json为准。

必须同时核查对应第5轮恢复检查点及原清单。

七个实际模型全部只读。

评价前后重新核查文件SHA256及模型状态。

不使用任何其他Epoch或历史候选模型替代。

## 6. 原候选评价锁

原EXP-033候选锁：

experiments/EXP-033/candidate_evaluation_admission_lock.json

SHA256：

d6a765d91f47d780fa8357c538fc169adff8bbbf3faf40414b16d8b6589da821

原EXP-033训练配置SHA256：

5e7b5def11c71e40f43fa070d7a2a3a9c47921fe90862156092cac9978d158fb

原训练源码清单SHA256：

24d71af2c1d2dc3679ea4f3bce77446d608bb030ba802267adbe2e4c56e1fe30

必须核查本地及固定GitHub提交中的真实文件身份。

允许继承原11项真实对象级检查证据，但必须确认固定权重、相关源码、检查点和证据哈希未变化。

不要求无意义地重新执行五组训练或95项训练前GPU准入。

原11项对象级检查不能代替尚未执行的真实评价入口负面测试。

## 7. 评价入口最小实现

优先读取：

experiments/ROUND-027/evaluate.py

experiments/ROUND-027/gate.py

experiments/ROUND-031/endpoint_admission.py

experiments/ROUND-031/launch_guard.py

experiments/ROUND-031/io_utils.py

experiments/ROUND-030/remote_identity.py

experiments/ROUND-014/controlled_data.py

新实现放在：

experiments/ROUND-032/

新输出放在：

experiments/EXP-034/

复用已验证的纯模型构建和评价数学计算逻辑。

不得直接执行历史ROUND-027/evaluate.py。

历史代码绑定旧EXP-029输出路径及旧准入机制。

不得调用历史固定输出目录的write或dump。

只做本轮必要评价适配，不进行无关重构。

## 8. 补齐真实评价入口负面测试

在任何真实开发验证集加载器构造之前，完成实际新评价入口的拒绝测试。

至少测试以下条件：

1. 缺少任意一组实际终点身份检查。

2. 缺少任意一组恢复模型与推理模型前向等价证据。

3. 第5轮检查点文件或哈希改变。

4. 训练记录不完整或不是固定5轮。

5. 候选评价锁未同步指定GitHub提交。

6. 缺少真实用户评价授权。

7. 实际模型、数据划分或评价配置与固定身份不一致。

8. 实际评价源码发生未经授权的变化。

9. 使用原不完整EXP-033候选锁直接尝试评价。

10. 缺少本轮已披露数据访问偏差的明确批准。

测试必须调用未来实际评价入口的守卫逻辑。

使用人工测试对象及受控替身记录：

validation_loader_constructions。

actual_evaluation_calls。

拒绝情况下两者必须均为0。

不得使用真实开发验证数据执行负面测试。

不得只测试单独validator返回False。

测试替身授权不能作为真实运行授权证明。

可使用独立、明确标记的合成完整锁测试守卫接受及拒绝路径，解决测试项本身尚未写入真实锁的依赖关系；该合成锁永远不能用于正式评价。

## 9. 新评价准入锁

原11项实际对象级检查及本轮entry_negative_tests全部核验后，生成新的：

experiments/EXP-034/candidate_evaluation_admission_lock.json

新锁必须绑定：

EXP-034及父实验EXP-033。

原候选锁SHA256。

原11项实际证据身份。

本轮真实评价入口负面测试。

七个固定模型SHA256。

实际评价源码及配置身份。

原固定数据划分。

原性能门槛。

数据访问偏差披露文件。

实际远程提交。

新锁不得通过修改历史候选锁生成。

不能从本轮已执行测试记录反向定义原必需检查集合。

保留原12项评价检查要求。

本轮准备阶段生成的新锁仍为等待审核状态，不是正式评价授权。

## 10. 数据隔离与偏差处理

保存：

protocol_deviation_assessment.md

明确记录：

原训练加载器物理读取了包括开发验证记录在内的全部原始训练批次。

未观察到验证记录进入实际训练采样或模型更新。

原物理访问限制未满足。

本轮评价属于公开该偏差后的限定探索性评价。

不宣称原实验完整无偏差。

正式评价只允许使用固定4500张开发验证样本。

数据划分文件：

experiments/EXP-004/splits/indices.json

SHA256：

69dccfe992236766aea575a0a66495802ca889ca329d61f51e8de3c1ab7f3165

评价授权生效后，才允许读取真实开发验证样本。

鉴于CIFAR-10原始文件的批量序列化特性，本轮允许在已授权评价阶段读取原训练批次以提取固定4500张样本。

评价Dataset应仅保留所选验证样本及对应原始ID。

保持历史评价图像转换、归一化及样本内容完全一致。

不得使用其余样本进行模型评价或调参。

禁止官方测试集读取和评价。

不使用旧500张诊断池。

未来确认性训练应另外建立物理隔离的分割文件；本轮不为此重新训练。

## 11. 固定评价配置

模型：CifarNet。

数据集：CIFAR-10固定4500张开发验证样本。

七组：B0、P0、K0、K1、K2、K3、M6。

时间步T=4。

严格FP32。

关闭AMP。

关闭cuDNN TF32。

关闭matmul TF32。

Batch Size=64。

workers=4。

shuffle=False。

drop_last=False。

保留尾批。

模型eval模式。

torch.no_grad或等价无梯度推理。

正确reset全部神经元状态。

禁止optimizer.step。

禁止手动稀疏更新。

禁止更新BN持久化统计。

禁止改变软阈值或有效权重参数化。

统一实际输入及标签顺序。

固定模型、固定样本、固定评价配置。

不选择表现最好的模型或Epoch。

## 12. 评价指标

重新真实评价全部七组，不复制历史准确率。

主要指标：

Accuracy。

CE。

FR_global。

SOP_sample_weighted。

SOP_author。

物理参数量。

物理参数压缩率。

有效非零权重数。

有效权重稀疏率。

逐层SOP及FR。

推理模型文件大小。

实际评价耗时。

保存每个样本的：

原始样本ID。

标签。

预测类别。

正确性。

CE。

逐时间步logits。

逐时间步logits形状：

[T,N,K]=[4,4500,10]。

所有指标定义保持原ROUND-027协议。

SOP是理论活动运算量，不代表实测硬件能耗或推理加速。

如未采集逐样本SOP，则其配对置信区间记NA。

## 13. 时序机制评价

使用实际B0与P0逐时间步logits。

严格继承R127—R134的固定教师竞争类别及损伤定义。

蒸馏温度4。

rho=0.5。

基于真实固定损伤权重，计算各学生：

逐时间步未加权KL。

时间平均logits的KL。

真实类别判别间隔差。

损伤加权KL。

按原损伤程度进行必要描述性统计。

所有诊断仅用于解释真实评价结果。

不得根据诊断调整损伤公式、模型、权重、蒸馏参数或预注册门槛。

不能因M6降低KL就自动宣称分类准确率得到改善。

## 14. 配对统计

固定2000次配对Bootstrap。

seed=20261128。

numpy.default_rng PCG64。

95%百分位置信区间。

按样本ID严格配对。

保持原比较顺序及原统计方法。

主要比较：

K1-K0。

K2-K1。

M6-K0。

M6-K1。

M6-K2。

M6-K3。

M6-B0。

辅助比较：

K0/K1/K2/K3/M6分别相对P0。

报告：

准确率百分点差。

准确率95%区间。

CE差。

CE差95%区间。

参考模型错误而候选正确的样本数。

参考模型正确而候选错误的样本数。

预测不一致数量。

区间属于未校正探索性统计。

不能将单一训练种子的样本Bootstrap解释为跨训练种子稳定性。

## 15. 历史强对照核查

EXP-028的F0有效历史结果：

Accuracy=93.288889%。

CE=0.23999141862657336。

SOP/sample=74488282.94244444。

本轮真实K0必须重新评价。

读取EXP-028原逐样本结果，与本轮K0按照样本ID比较。

报告准确率、CE、FR、SOP及预测不一致数量。

若有差异，保持真实结果，不强行修改以匹配F0。

如发现未解释的科研计算或协议差异，停止对应机制归因。

## 16. 原性能门槛

保持原预注册数值标准。

H-030：

K1-K0准确率至少+0.3个百分点。

H-031：

K2-K1至少+0.3个百分点。

H-032：

M6-K2及M6-K3分别至少+0.3个百分点。

M6整体数值条件：

1. 分别超过K0/K1/K2/K3至少0.3个百分点。

2. B0-M6准确率差不超过0.5个百分点。

3. M6 CE不高于K2。

4. M6物理参数量11399524。

5. M6 SOP不超过P0的101%。

必须分别保存：

performance_threshold_results。

current_evaluation_admission_status。

original_protocol_deviation_status。

不得因为数值门槛通过就将原EXP-033完整协议标记VALID。

原包含科研合规要求的整体门槛不能事后改写为已通过。

本轮只判断原数值条件是否达到，以及当前探索性证据是否值得后续独立验证。

H-030/H-031/H-032最终科学状态由理论研究员审查。

## 17. 资源与停止条件

需用户新授权。

单张符合实验室共享管理规定的RTX4090。

新增GPU总占用上限5分钟。

新增CPU累计计算上限30分钟。

新增训练Epoch=0。

只执行一次固定七组性能评价。

准备、必要测试、失败及评价计入本轮预算。

不重置历史资源账本。

如果资源不足、模型哈希变化、评价入口拒绝测试失败、用户授权缺失、实际远程身份异常或数据身份不一致，立即停止。

不通过修改模型、评价配置或数值容差绕过检查。

部分评价结果保留真实状态，不将其作为完整七组比较。

## 18. 执行阶段与人工授权

阶段A：

CPU只读审查。

实现实际评价入口。

完成真实负面测试。

核验固定模型及原11项对象证据。

生成新评价准入锁。

提交GitHub。

返回实际评价代码Commit SHA、源码清单SHA256、配置SHA256及新评价锁SHA256。

阶段A禁止读取真实4500张开发验证图像及标签。

理论研究员和用户明确审核上述固定身份后，方可进入阶段B。

阶段B：

用户实际确认评价授权。

真实入口再次核验全部固定身份。

单卡执行七组只读评价。

统计、生成报告并同步GitHub。

不能由Codex自行伪造用户批准。

如需交互式确认，直接提供实际启动命令和精确确认文本。

不再重复全部GPU训练前检查。

## 19. 科研交付

新增：

research/ROUND-032-TASK.md

experiments/ROUND-032/

experiments/EXP-034/

保存：

TASK.md

config.json

source_identity_manifest.json

parent_training_evidence_audit.json

protocol_deviation_assessment.md

data_isolation_audit.json

fixed_model_manifest.json

entry_negative_tests.json

evaluation_admission_coverage.json

candidate_evaluation_admission_lock.json

evaluation_authorization_record.json

evaluation_entry_audit.json

validation_summary.csv

validation_per_sample.csv

layer_sops.csv

layer_FR.csv

temporal_logits_manifest.json

temporal_distillation_diagnostics.csv

K0_historical_reproduction_audit.json

paired_bootstrap.json

hypothesis_gate_results.json

resource_usage.csv

historical_directory_audit.json

status.json

REPORT.md

limitations.md

run.log

figures/

大型logits保留服务器，提供真实路径、shape、dtype、样本顺序及SHA256。

所有历史实验和模型保持只读。

未产生的文件标记真实原因。

## 20. 科研状态更新

更新：

research/RESEARCH_STATE.md

research/EXPERIMENT_PLAN.md

research/EXPERIMENT_REGISTRY.csv

research/DECISION_LOG.md

新增DEC-032。

保留EXP-033真实训练完成及历史协议偏差。

EXP-034评价完成时，若当前评价协议有效，应明确标记：

execution_status=COMPLETED。

evidence_scope=EXPLORATORY_WITH_DISCLOSED_TRAINING_ACCESS_DEVIATION。

original_strict_training_protocol_validity=NOT_ESTABLISHED。

不能将本轮结果作为无偏差独立确认性研究。

不修改理论版本。

不新增科学假设。

## 21. 最终返回

- GitHub实验分支。
- 实际评价代码SHA。
- 真实用户授权记录。
- 新评价准入锁SHA256。
- 最终结果Commit SHA。
- 真实评价入口负面测试结果。
- 七组固定模型身份核验。
- 七组真实Accuracy、CE、FR、SOP、参数量。
- 主要配对准确率差及95%区间。
- M6相对K2/K3的时序机制结果。
- H-030/H-031/H-032数值门槛。
- M6原数值推进条件。
- K0历史F0重建比较。
- 资源消耗。
- 全部异常及偏差。
- 实验报告和原始数据路径。

完成评价后停止。

不重新训练，不自动搜索参数，不新增蒸馏方法，不访问官方测试集。

无论M6结果是否理想，都交付全部真实结果。

由理论研究员决定继续研究或终止PD-TKD路线。