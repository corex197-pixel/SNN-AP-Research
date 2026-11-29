# Codex科研执行任务：ROUND-030

# PD-TKD磁盘恢复修复集成与最终真实GPU准入验证

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-030
- 实验编号：EXP-032
- 科研决策：DEC-030，INTEGRATE + FINAL GPU ADMISSION
- 理论版本：v0.3.3，保持不变
- 工程协议版本：v1.1.0
- 科学问题：Q-016
- 科研假设：H-030、H-031、H-032
- 候选方法：PD-TKD
- GitHub仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-029-recovery-root-cause
- 本轮建议分支：research/round-030-final-gpu-admission
- 原合同提交：8e50ebec214c32a9232bf8b344f3602c78ced60d
- EXP-030实际预检代码：470d16b0ef5223d8e951ee8886b11277e5021527
- EXP-030最终结果：3634c88ce221f4b1b0e3853b4667032540e2c1fa
- EXP-031主诊断代码：9adef89c3428412ce4ba68262695b114548be034
- EXP-031自动求导测试代码：4bf5c1ff1225d8137429e33253908f69ef9bb393
- EXP-031最终结果：4cf8968431e6c802221706d947b1471c7e203157
- 依赖实验：EXP-027、EXP-028、EXP-029、EXP-030、EXP-031

任务优先级：

P0：真实磁盘恢复工具接入实际GPU预检路径。

P0：输出目录保护接入实际执行路径。

P0：完成原95项合同的独立真实验证。

P1：验证实际入口的远程身份核查能力。

本轮仅执行工程集成和最终GPU准入。

禁止启动正式训练、正式验证集评价、官方测试集评价及任何新科学实验。

## 2. 固定科研协议

必须读取以下固定版本。

原完整科学任务：

Commit：
0d4cb3dcd88aeed1e15ba77be64ace3d30ad08af

文件：
research/ROUND-027-TASK.md

Git blob SHA：
afbd47e1dc48733c044c55cb893359443bf9793a

原独立验收合同：

Commit：
8e50ebec214c32a9232bf8b344f3602c78ced60d

文件：
research/ROUND-028-ADMISSION-CONTRACT.json

SHA256：
bc4cb33dd5dc63635dd1b65d54ef7d0add994bf685fd3df548a0168f9bee4139

必须核验固定文件身份。

保留全部R127—R134、科学假设、五组实验、原模型、数据划分、损失函数、训练配置和预注册推进门槛。

不新增科研公式，不调整科学方法。

原95项合同的检查语义、样本范围、目标组别、数值容差及失败动作均不得削弱。

## 3. EXP-031真实科研依据

服务器实际环境：

Python 3.11.9。

PyTorch 2.4.1+cu118。

CPU测试结果：

直接加载原optimizer.state_dict：

- 动量共享存储。
- 原分支更新污染恢复分支。
- 下一步参数最大差0.036900000000000155。

deepcopy后加载：

- 无共享存储。
- 无更新污染。
- 参数最大差0。

真实磁盘重新加载：

- 无共享存储。
- 无更新污染。
- 参数最大差0。

人工SGD数学参考最大误差约1.53e-16。

真实CPU线性模型前向及自动求导测试通过。

注意：原CPU自动求导测试没有实际执行AMP scaler及scheduler更新，不能替代真实GPU恢复验证。

EXP-030原GPU失败根因仍为UNCONFIRMED。

EXP-031正式状态为COMPLETED，限定CPU工程诊断。

## 4. 历史状态保护

EXP-029永久保留PARTIAL / INVALID_EVIDENCE。

EXP-030永久保留PREFLIGHT_FAILED / BLOCKED。

EXP-031保留COMPLETED，限定CPU工程测试。

H-030/H-031/H-032继续UNTESTED。

不得利用本轮新测试事后追认历史无效实验。

不得复用EXP-029部分训练模型作为后续正式候选。

原95项合同和历史源码保持只读。

## 5. 实际代码检查与最小集成

读取实际代码：

experiments/ROUND-028/gpu_preflight.py

experiments/ROUND-028/cpu_preflight.py

experiments/ROUND-028/verifier.py

experiments/ROUND-028/independent_verify.py

experiments/ROUND-028/formal_entry.py

experiments/ROUND-029/optimizer_recovery.py

experiments/ROUND-029/output_guard.py

experiments/ROUND-029/autograd_recovery.py

新实现放在：

experiments/ROUND-030/

本轮实验输出放在：

experiments/EXP-032/

不得改写历史ROUND-027、ROUND-028、ROUND-029实验源码。

不得修改vendor官方UniSparse代码。

只修改当前任务所需的恢复、输出路径及真实入口核验机制。

禁止无关重构。

## 6. 原合同迁移

原合同中存在固定EXP-030证据路径及源码身份引用。

新实验必须使用独立EXP-032目录，不得将原合同路径直接用于新结果写入。

允许建立新的合同迁移文件：

research/ROUND-030-ADMISSION-CONTRACT.json

保留原95项contract_id。

仅修改本轮实验身份、证据目录、对应实际源码身份及必要的执行阶段说明。

新旧合同必须进行结构化差异比较。

输出：

contract_migration_audit.json

确认：

- 检查项目数量仍为95。
- contract_id集合完全一致。
- 原目标组别不变。
- 原预期样本数量不变。
- 原样本索引哈希不变。
- 原张量形状要求不变。
- 原数值断言不变。
- 原容差不变。
- 原失败动作不被削弱。

D08精确要求保持：

continuous_vs_restored_exact=true。

max_parameter_abs_diff=0。

补充共享存储及实际梯度诊断作为本次修复专项证据，不替换或减少原合同检查。

新合同及迁移审计必须在任何新预检执行之前提交GitHub。

如果存在需要改变原科学断言的冲突，停止并报告，不自行修订。

## 7. 固定模型及实验配置

原B0教师SHA256：

cd6e151efe68ee77ef57ce474d0e83737321f271d4bace1ef8809013a66ae60d

原P0模型SHA256：

95073e1c9b3731a792fc72d596b3fa1c96b86989b328241b00bb663020c80958

实际路径从原固定科学任务及检查点清单读取。

保持：

CIFAR-10。

45000张原训练样本。

4500张开发验证样本，但本轮禁止读取正式验证集。

D_grad固定512张。

T=4。

五组K0、K1、K2、K3、M6。

仅训练fc2.weight和fc2.bias。

rho=0.5。

beta=0.5。

蒸馏温度=4。

Batch Size=256。

SGD。

momentum=0.9。

weight_decay=0。

初始lr=0.01。

原5轮CosineAnnealingLR。

seed=12450。

保留CuPy LIF、原替代梯度及有效权重机制。

本轮上述配置只用于真实临时模型预检。

禁止开始任何一组正式5轮训练。

## 8. 真实磁盘恢复集成

必须修复EXP-030中保存检查点后直接使用原内存state_dict恢复的问题。

使用EXP-031已经CPU验证的磁盘恢复工具，或等价的最小实现。

实际过程：

1. 创建临时真实模型及优化器。
2. 执行必要的真实GPU AMP更新。
3. 保存包含模型、优化器、scheduler、GradScaler的真实检查点。
4. 核验检查点文件SHA256。
5. 从磁盘实际重新加载检查点。
6. 在独立恢复模型及独立优化器上加载全部状态。
7. 不得使用原优化器当前仍持有的内存张量作为恢复状态来源。

仅加载项目自身生成、来源和哈希可信的检查点。

加载顺序应与实际优化器及scheduler初始化语义一致。

保存与恢复必须涵盖真实训练路径使用的状态。

如果实际正式恢复实现另外包含Epoch、随机数状态或采样器状态，也应明确记录这些状态的处理方式，不将单步恢复测试宣称为完整跨Epoch训练复现。

## 9. GPU共享存储直接诊断

在资源允许时，优先使用K0临时模型执行一次旧恢复路径的直接机制诊断。

记录：

两个分支实际device。

momentum_buffer的storage data_ptr。

storage_offset。

shape和dtype。

恢复瞬间的真实动量值或张量哈希。

原分支执行下一更新后、恢复分支执行更新之前的动量变化。

下一次更新实际梯度。

真实参数差。

该旧路径仅为故障机制诊断。

旧路径是否复现共享存储不改变新路径准入条件。

不得因旧路径失败而污染正式预检模型。

诊断完成后销毁旧路径临时模型及优化器。

不使用旧路径产生的检查点作为新候选。

如果旧GPU路径复现共享存储并造成更新污染，记录为本次GPU机制复现支持。

不得描述为已直接观察到历史EXP-030运行当时的存储地址。

## 10. 五组真实GPU恢复验收

分别对K0、K1、K2、K3、M6执行完整真实预检。

每组使用原固定训练batch及原数学公式。

恢复前必须检查模型、优化器、scheduler及scaler一致性。

真实记录两分支全部非空优化器状态张量的存储信息。

确保原分支与恢复分支不存在非预期共享存储。

控制相同输入、标签、教师输出、参考P0输出及随机数状态。

正确reset全部相关神经元。

下一次真实更新时：

- 保存原分支更新前的恢复分支参数及优化器状态快照。
- 执行原分支真实AMP前向、反向和优化器更新。
- 核验恢复分支参数及动量尚未变化。
- 保存原分支实际unscale后的梯度。
- 执行恢复分支相同输入下的前向、反向及更新。
- 保存恢复分支实际unscale后的梯度。
- 比较两分支实际梯度、参数、优化器全部状态、scheduler及GradScaler。

记录真实AMP状态变化及实际成功更新。

不能用初次更新梯度替代第二次更新梯度。

保存独立快照，避免后续原地更新改变已经采集的证据。

原D08要求保持逐元素一致，不放宽数值标准。

若仍不一致，明确区分：

存储共享。

梯度不一致。

AMP更新差异。

神经元状态差异。

后端非确定性。

其他未知原因。

不自动修改科学配置或重复尝试不同精度设置。

## 11. 输出目录保护真实集成

使用EXP-031已验证的显式输出目录方案。

禁止调用历史common.write或common.dump向旧EXP目录写入数据。

本轮所有输出必须进入EXP-032或其唯一Run ID子目录。

检查所有实际写入入口，包括：

JSON。

CSV。

NPZ。

模型检查点。

运行日志。

准入证据。

图表。

不能只测试新工具，却继续在真实预检脚本调用历史输出函数。

对历史EXP-029、EXP-030及EXP-031建立运行前后完整文件清单及哈希审计。

不允许未授权新增、删除或修改。

历史文件保持只读。

允许新Run目录中的原子状态更新，但不得覆盖旧Run结果。

## 12. 正式入口远程身份验证

本轮正式训练和评价CLI仍然必须拒绝实际执行。

不启用正式训练及验证集评价回调。

建立最小只读远程核验能力：

实际查询指定GitHub远程分支及Commit SHA。

实际读取固定提交对应的合同、源码清单、证据索引及候选锁。

重新计算关键文件哈希。

确认本地实际对象与远程固定提交一致。

不可由调用者直接传入remote_matches=True替代真实查询。

远程不可访问、认证失败、文件缺失或哈希不一致时默认拒绝。

人工授权采用科研负责人显式审批。

未来正式授权必须绑定：

EXP-032。

训练或评价阶段。

实际固定合同SHA256。

候选准入锁SHA256。

实际源码清单SHA256。

经人工审核的GitHub提交SHA。

目标模型哈希。

批准资源及执行范围。

Codex不得自行生成用户批准事实。

不要求建设复杂密码学签名或身份认证平台，但必须明确人工授权来源与程序核验边界。

如果无法建立可信的自动授权来源，保留由用户或理论研究员独立审核后显式启动的人工流程。

测试替身只能用于测试，不作为真实运行授权证明。

## 13. 实际执行顺序

阶段A：CPU工程集成。

- 读取固定协议。
- 核验原合同。
- 建立并提交新合同迁移版本。
- 接入磁盘恢复工具。
- 接入输出保护工具。
- 完成真实入口只读核验接口。
- 执行CPU单元测试及原合同所需CPU检查。
- 核查实际源码身份。
- 提交预检代码及源码清单。

阶段A全部必要检查通过后，且已获得本轮GPU资源授权，允许直接进入阶段B。

阶段B：一次真实GPU预检。

- 检查共享GPU实时资源。
- 使用单张已授权RTX4090。
- 完成原真实网络R127—R134检查。
- 完成原固定样本及真实候选检查。
- 完成五组实际磁盘恢复和D08检查。
- 完成原资源测量。
- 保存全部原始证据。
- 独立核验原95项合同。
- 核验历史文件保护。
- 提交真实结果。

本轮不需要在阶段A和阶段B之间重复请求资源授权。

但阶段B完成后必须停止，不得自动启动正式训练。

## 14. 原合同通过与候选锁

只有全部原95项合同及本轮修复必需检查通过后，才能生成：

candidate_training_admission_lock.json

候选锁必须绑定：

实际合同身份。

实际源码身份。

原B0/P0检查点哈希。

原数据划分。

全部实际证据及其哈希。

五组真实候选检查。

实际GPU恢复检查。

独立验证报告。

实际Run ID。

候选锁不是正式训练授权。

锁内明确：

formal_training_authorized=false。

formal_training_started=false。

formal_evaluation_authorized=false。

独立人工审核状态为PENDING。

缺少任何必要检查或实际独立验证失败时，不得生成可被正式入口接受的候选锁。

## 15. 资源预算及停止条件

需要用户新授权。

单张符合实验室共享管理规定的RTX4090。

GPU总占用上限5分钟。

CPU累计计算上限30分钟。

正式训练Epoch=0。

正式验证集访问次数=0。

GPU预检仅执行一次正式验收，不进行反复GPU重试。

前置检查、资源测量、诊断及失败均计入预算。

不因会话重启重置预算。

从实际任务准备阶段开始尽可能覆盖进程树CPU计量。

未完整计量的部分必须记录，不得将下界描述为精确累计值。

出现以下情况停止：

- 合同迁移改变原科学断言。
- 固定模型或数据身份异常。
- 原公式检查超限。
- 新恢复路径存在共享存储。
- 原分支更新污染恢复分支。
- 任一组D08未达到逐元素一致。
- 输出路径保护失败。
- 历史实验文件被修改。
- 真实证据独立核验失败。
- 资源不足或超限。
- 出现未经授权的训练或评价调用。

不得通过改变容差、Batch Size、学习率、模型、AMP配置或损失公式取得通过。

## 16. 结果状态

若全部预检通过：

execution_status=PREFLIGHT_COMPLETED。

admission_status=PENDING_INDEPENDENT_REVIEW。

formal_training_authorized=false。

formal_training_started=false。

若任一必要检查失败：

execution_status=PREFLIGHT_FAILED或BLOCKED。

保存全部失败证据。

不自动开展新修复轮次。

H-030/H-031/H-032保持UNTESTED。

不将GPU预检通过描述为PD-TKD性能有效。

## 17. 科研状态更新

新增：

research/ROUND-030-TASK.md。

research/ROUND-030-ADMISSION-CONTRACT.json。

更新：

research/RESEARCH_STATE.md。

research/EXPERIMENT_PLAN.md。

research/EXPERIMENT_REGISTRY.csv。

research/DECISION_LOG.md。

记录DEC-030。

保留EXP-029、EXP-030、EXP-031原状态。

理论版本保持v0.3.3。

不新增科学假设。

不修改原性能推进条件。

## 18. 交付文件

在EXP-032独立目录保存原合同要求的完整真实证据。

重点增加：

contract_migration_audit.json

recovery_integration_audit.json

gpu_alias_diagnosis.json

gpu_storage_audit.csv

restored_branch_protection.json

next_update_gradient_manifest.json

optimizer_recovery_exact.json

recovery_update_equivalence.json

historical_directory_audit.json

remote_identity_verification.json

formal_entry_guard_tests.json

source_identity_manifest.json

independent_contract_verification.json

admission_coverage_matrix.csv

resource_usage.csv

status.json

REPORT.md

limitations.md

run.log

通过时生成candidate_training_admission_lock.json。

原始检查点和大型真实梯度保留服务器，记录实际路径、shape、dtype及SHA256。

远程报告中不得虚构未采集的张量或未完成的测试。

## 19. GitHub交付与强制停止

从固定提交4cf8968431e6c802221706d947b1471c7e203157建立独立分支。

按顺序提交：

合同及迁移审计。

实际修复代码。

实际源码身份清单。

真实预检结果。

候选准入锁（仅在全部条件满足时）。

最终科研报告。

不修改main。

不force push。

不覆盖历史结果。

最终返回：

- GitHub实验分支。
- 新合同提交SHA。
- 实际执行代码SHA。
- 候选准入锁SHA（若有）。
- 最终结果提交SHA。
- 原95项合同通过情况。
- 旧GPU恢复路径共享存储诊断结果。
- 五组新恢复路径存储隔离及梯度比较结果。
- 五组D08最大参数差。
- 输出目录与历史文件保护结果。
- 实际远程身份核验结果。
- 仍未解决的正式入口限制。
- 实际CPU/GPU资源消耗。
- 异常与阻塞。
- 完整报告和原始证据路径。

必须明确本轮正式训练次数、正式验证集访问次数及官方测试集访问次数均为0。

提交后停止。

不启动后台正式训练。

等待理论研究员独立审核以及用户后续授权。

本轮是当前PD-TKD路线的最后一次计划内GPU工程准入验证，不允许自动开展额外修复循环。