# Codex科研执行任务：ROUND-029

# PD-TKD暂停期间的优化器恢复根因诊断与最小工程修复

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-029
- 任务编号：EXP-031
- 任务性质：CPU_ONLY_ENGINEERING_DIAGNOSIS
- 科研决策：DEC-029，SUSPEND + ROOT CAUSE REPAIR
- 理论版本：v0.3.3，保持不变
- 科学问题：Q-016
- 科研假设：H-030、H-031、H-032
- GitHub仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-028-independent-admission
- 本轮建议分支：research/round-029-recovery-root-cause
- 上轮合同提交：8e50ebec214c32a9232bf8b344f3602c78ced60d
- 上轮实际预检代码：470d16b0ef5223d8e951ee8886b11277e5021527
- 上轮最终结果SHA：3634c88ce221f4b1b0e3853b4667032540e2c1fa
- 依赖实验：EXP-027、EXP-028、EXP-029、EXP-030

本轮最高优先级：

P0：诊断并修复优化器恢复状态可能共享存储的问题。

P0：修复历史实验输出路径误写问题。

P1：明确正式入口的独立认证实现及未解决限制。

本轮不是PD-TKD正式训练任务。

GPU授权为0秒。

禁止启动CUDA计算、真实GPU预检、正式训练或验证集评价。

## 2. 必须继承的固定科研协议

读取：

Commit：
0d4cb3dcd88aeed1e15ba77be64ace3d30ad08af

文件：
research/ROUND-027-TASK.md

Git blob SHA：
afbd47e1dc48733c044c55cb893359443bf9793a

读取：

Commit：
8e50ebec214c32a9232bf8b344f3602c78ced60d

文件：
research/ROUND-028-ADMISSION-CONTRACT.json

合同SHA256：
bc4cb33dd5dc63635dd1b65d54ef7d0add994bf685fd3df548a0168f9bee4139

原95项合同保持不变。

所有R127—R134、实验分组、数据、模型、超参数和性能门槛保持不变。

不删除或放宽D08逐元素一致性要求。

本轮只针对已经发现的工程问题做最小诊断与修复。

## 3. 原实验状态

EXP-029永久保留PARTIAL / INVALID_EVIDENCE。

EXP-030保留PREFLIGHT_FAILED / BLOCKED。

EXP-030的95项合同证据已产生，但五组D08恢复后下一更新检查失败。

没有生成候选训练准入锁。

H-030/H-031/H-032保持UNTESTED。

PD-TKD正式性能实验暂停。

不允许用本轮CPU工程测试事后追认EXP-029或EXP-030。

## 4. 已核验的真实异常

EXP-030五组恢复瞬间：

模型状态相等。

优化器param_groups相等。

优化器全部状态相等。

每组两个非空momentum_buffer完全相等。

调度器和GradScaler状态相等。

但恢复后的下一次更新：

K0：最大参数差2.568960189819336e-5。

K1：5.1915645599365234e-5。

K2：4.8667192459106445e-5。

K3：4.582107067108154e-5。

M6：5.438178777694702e-5。

上述结果均违反原D08精确一致性要求。

原GPU实验没有记录实际存储地址，故共享存储仍然属于待确认根因。

## 5. 理论研究员独立复现结果

理论研究员已在PyTorch 2.10.0 CPU环境实际执行SGD动量恢复最小测试。

直接对原优化器state_dict调用另一个优化器的load_state_dict：

动量共享存储。

原优化器更新后，恢复优化器的动量也发生变化。

两个分支下一次参数更新不一致。

使用deepcopy或序列化后重新加载：

两个分支动量存储独立。

原分支更新不改变恢复分支动量。

相同梯度下下一次参数更新完全一致。

该测试只证明这一机制可能发生。

不能替代服务器实际PyTorch版本上的独立复现，更不能证明EXP-030 GPU差异的唯一根因。

## 6. 已定位的实际源码

读取固定实际预检代码：

470d16b0ef5223d8e951ee8886b11277e5021527

experiments/ROUND-028/gpu_preflight.py

第48—49行附近：

保存检查点后直接从原内存state加载模型及优化器：

restored.load_state_dict(state['model'])

ro.load_state_dict(state['optimizer'])

没有从磁盘重新读取检查点。

第60行附近：

先执行second(m,opt,sc)。

再执行second(restored,ro,rc)。

可能使第二个分支使用被第一个分支修改后的共享动量。

禁止直接把该推测描述为已确认GPU根因。

## 7. CPU最小机制复现

使用服务器实际UniSparse虚拟环境的CPU PyTorch。

记录实际Python和PyTorch版本。

使用CUDA_VISIBLE_DEVICES=""或等价CPU隔离。

不得初始化GPU。

使用确定性的人工标量或小型向量参数，SGD：

lr=0.01。

momentum=0.9。

weight_decay=0。

dampening=0。

nesterov=False。

固定初始参数和两次梯度。

至少比较三种恢复方式：

A：原state_dict直接加载。

B：deepcopy(state_dict)后加载。

C：torch.save后从磁盘torch.load，再加载。

对每种方式记录：

两个分支初始化参数。

恢复瞬间动量值。

恢复瞬间动量张量shape和dtype。

untyped_storage().data_ptr()。

storage_offset。

实际存储是否共享。

原分支执行下一次更新前后的两个分支动量。

恢复分支执行更新前的实际动量。

两个分支最终参数。

两个分支最终动量。

实际最大差异。

应首先判断服务器CPU环境是否复现共享存储。

如果没有复现，如实报告，不通过改变环境或模拟方式强行获得预期结果。

## 8. 独立数学参考

SGD动量：

v_next=mu*v+g。

theta_next=theta-lr*v_next。

若原分支A与恢复分支B错误共享动量存储，并且两者下一次梯度完全相同，则：

v_A=mu*v+g。

v_B=mu*v_A+g。

参数差：

theta_B-theta_A=-lr*mu*((mu-1)*v+g)。

使用人工固定参数及梯度进行独立数学对照。

分别记录直接加载、深拷贝、磁盘加载的理论值及实际值。

不要将该公式写为新的SNN剪枝创新。

不要增加科研理论版本。

## 9. 最小恢复修复

优先采用真实磁盘检查点恢复：

torch.save(state,path)

loaded=torch.load(path,map_location="cpu")

restored.load_state_dict(loaded['model'])

ro.load_state_dict(loaded['optimizer'])

rs.load_state_dict(loaded['scheduler'])

rc.load_state_dict(loaded['scaler'])

只加载项目自身生成且来源可信的检查点。

禁止继续使用原优化器仍然持有的内存状态张量进行恢复。

注意保存操作不等于内存状态已经独立。

实际加载后还需验证：

原模型与恢复模型没有意外参数共享。

原优化器与恢复优化器没有动量存储共享。

原分支更新后、恢复分支更新前，恢复参数和优化器状态完全不变。

相同输入下两分支实际梯度一致。

两分支最终模型状态和优化器状态一致。

本轮只在CPU合成测试及允许的CPU离线证据处理中执行。

未来真实GPU测试必须单独获得授权。

## 10. 既有真实检查点的CPU诊断

优先读取EXP-030的：

raw_artifact_manifest.json

shareable_tensor_manifest.json

optimizer_momentum_tensor_audit.csv

postfailure_cpu_diagnosis.json

recovery_update_equivalence.json

真实完整检查点仅在服务器本地读取。

保留原文件，只读操作，核验SHA256。

允许使用其中实际保存的fc2权重、bias、动量及梯度张量，在CPU上检查：

原始动量与恢复瞬间动量是否一致。

连续分支和恢复分支最终动量是否一致。

参数差与实际动量变化的关系。

已有证据是否符合共享存储的预测特征。

注意原始检查点保存的梯度不一定是下一次更新使用的梯度。

如缺少下一次实际梯度，不得用第一次梯度替代后宣称数学解释已被证实。

离线CPU分析不能恢复原GPU存储地址或证明原GPU执行顺序中的实际别名关系。

若原始文件缺失，报告阻塞，不重新生成历史数据。

## 11. 输出路径最小修复

原ROUND-027/common.py将E固定为：

ROOT/'experiments/EXP-029'。

原ROUND-028/gpu_preflight.py继续调用C.write，导致部分结果误写入EXP-029。

新代码必须：

使用显式输出目录。

将写入路径作为函数参数传递。

禁止依赖历史实验模块的固定输出全局变量。

对输出路径进行resolve及目录边界检查。

拒绝路径穿越和指向历史实验目录的符号链接。

历史模块只复用必要的纯计算函数。

不调用会将结果写入历史实验目录的dump或write函数。

对EXP-029和EXP-030原目录建立运行前后文件清单及哈希对照。

不允许本轮新增、修改或删除历史实验文件。

测试必须使用临时目录或本轮EXP-031独立目录。

至少测试：

正常输出至当前目录。

拒绝写入EXP-029。

拒绝写入EXP-030。

拒绝通过相对路径绕过限制。

拒绝通过符号链接绕过限制。

验证失败后不存在实际目标文件修改。

## 12. 正式入口认证的最小处理

原formal_entry.py当前CLI无条件拒绝正式训练及评价。

本轮必须保持这一行为。

不实现或启用正式GPU训练回调。

审查现有入口：

不应信任调用者直接传入的remote_matches=True。

未来正式入口应通过真实GitHub远程查询获得指定提交及锁状态。

不应允许普通测试替身自行宣布已经获得用户批准。

明确记录后续人工批准应绑定：

实验编号。

批准阶段。

独立合同SHA256。

实际源码清单SHA256。

候选准入锁SHA256。

批准所依据的GitHub提交SHA。

用户授权范围及资源预算。

实际目标模型哈希。

说明如何由实际科研负责人完成阶段授权，以及程序如何读取真实锁和核对批准范围。

不能将Codex自行创建的布尔值或JSON声明当作独立人工授权证明。

如当前环境不能提供可信的自动身份认证，保留人工执行入口和显式批准流程。

无需构建新的复杂认证系统。

本轮只交付最小接口、CPU验证及真实限制说明。

## 13. 代码范围

新增：

experiments/ROUND-029/

experiments/EXP-031/

允许增加：

optimizer_recovery.py。

CPU机制测试。

显式输出目录工具。

相应单元测试。

入口认证说明或最小接口。

具体文件名可根据实际代码结构确定。

不修改历史ROUND-027或ROUND-028实验代码。

不修改vendor源码。

不改变PD-TKD损失、权重、神经元动力学、模型结构和训练流程。

不要重写原95项合同。

不要新增论文创新模块。

## 14. 本轮工程成功条件

E1：

服务器CPU环境真实执行直接加载、深拷贝和磁盘恢复比较。

E2：

实际记录存储地址及更新污染检查，而不仅仅比较恢复瞬间数值。

E3：

磁盘恢复方案在CPU独立测试中满足模型和优化器下一次更新完全一致。

E4：

历史实验目录误写防护测试全部通过。

E5：

原EXP-029和EXP-030文件未发生未授权修改。

E6：

正式入口继续拒绝未授权训练及评价。

E7：

原GPU根因仍未确认时，如实保留这一限制。

E8：

没有启动GPU或正式训练。

上述条件不包含任何准确率、SOP或新科学性能门槛。

CPU工程通过不等于EXP-030合同重新通过。

不生成候选正式训练准入锁。

## 15. 资源预算

仅CPU。

GPU授权0秒。

CPU累计计算上限15分钟。

正式训练0 Epoch。

不启动CUDA模型或GPU进程。

不读取正式验证集或官方测试集。

不自动进入真实网络GPU预检。

所有准备、测试、离线诊断和失败重试均计入预算。

资源不足、数据缺失或测试失败时如实报告并停止。

不得因为本轮测试耗时很短而自动开展额外GPU任务。

## 16. 科研状态更新

新增：

research/ROUND-029-TASK.md

更新：

research/RESEARCH_STATE.md

research/EXPERIMENT_REGISTRY.csv

research/DECISION_LOG.md

必要时更新AGENTS.md中的历史输出目录保护要求。

EXP-029继续PARTIAL / INVALID_EVIDENCE。

EXP-030继续PREFLIGHT_FAILED / BLOCKED。

EXP-031定位为CPU工程诊断。

PD-TKD保持SUSPENDED_PENDING_ENGINEERING_REVIEW。

H-030/H-031/H-032保持UNTESTED。

理论版本保持v0.3.3。

不修改原科研假设、推进门槛或历史有效结果。

## 17. 实验交付

至少保存：

TASK.md

config.json

environment.txt

code_version.json

commands.sh

status.json

cpu_alias_reproduction.json

cpu_recovery_comparison.csv

optimizer_storage_audit.csv

sgd_analytic_reference.json

historical_checkpoint_diagnosis.json

output_path_tests.json

historical_directory_audit.json

formal_entry_limitations.md

resource_usage.csv

REPORT.md

limitations.md

run.log

保留全部真实测试结果和失败记录。

未产生数据标记NA。

若原GPU根因无法根据既有证据确认，必须明确写为UNCONFIRMED。

## 18. GitHub交付与停止

从3634c88ce221f4b1b0e3853b4667032540e2c1fa创建独立分支。

遵守AGENTS.md。

提交本轮任务、最小代码修复、实际CPU测试结果、原始数据及科研状态。

不修改main。

不force push。

不覆盖历史实验。

最终返回：

- GitHub实验分支。
- 实际执行代码SHA。
- 最终结果SHA。
- EXP-031执行状态。
- 实际PyTorch版本。
- 三种恢复方式的共享存储及参数差异。
- CPU真实磁盘恢复结果。
- EXP-030原GPU根因是否已确认。
- 输出目录防护结果。
- 历史实验文件保护审计。
- 正式入口认证仍存在的限制。
- 实际CPU计算时间。
- GPU使用时间。
- 实验报告及真实数据路径。
- 异常、未完成事项和阻塞。

完成后停止。

即使CPU工程测试全部通过，也不得自动开展GPU预检、正式训练、继续EXP-029部分训练或评价。

等待理论研究员审查及用户新决定。