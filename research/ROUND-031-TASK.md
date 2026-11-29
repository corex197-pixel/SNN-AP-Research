# Codex科研执行任务：ROUND-031

# PD-TKD五组正式性能实验——固定协议训练与终点评价准入

## 1. 任务身份

- 项目：SNN-AP Research
- 当前轮次：ROUND-031
- 实验编号：EXP-033
- 科研决策：DEC-031，IMPLEMENT + FINAL BOUNDED VALIDATION
- 理论版本：v0.3.3，保持不变
- 科学问题：Q-016
- 科研假设：H-030、H-031、H-032
- 候选方法：PD-TKD
- GitHub仓库：https://github.com/corex197-pixel/SNN-AP-Research
- 上轮分支：research/round-030-final-gpu-admission
- 本轮建议分支：research/round-031-pdtkd-formal-training
- 上轮新合同提交：e2286575b29d851330c6b64642ddc7278166be85
- 上轮实际预检代码SHA：f82ace77ba65b29eaefbec575a7e0c86dcc689ff
- 上轮源码清单提交：be607a016ab1d6207bc8bbb65ee2e559f0e7772b
- 上轮远程身份核验提交：8031a63964a8b088eb398e2271e0b927a78cf598
- 上轮最终结果SHA：fe49afdae446668ea61eb4811a4bea5271f03359
- 依赖实验：EXP-027、EXP-028、EXP-029、EXP-030、EXP-031、EXP-032

P0：继承已经独立审核的GPU准入证据。

P0：将实际训练及终点准入入口与固定协议正确绑定。

P1：五组正式训练，各5轮。

P1：完成五组实际第5轮终点模型的评价准入。

本轮允许正式训练，但正式验证集评价仍需独立终点审核及下一阶段授权。

不得再次扩大工程任务或新增科研算法。

## 2. 理论研究员正式审查结论

EXP-032已由理论研究员读取真实GitHub内容并完成独立静态审核。

原95项合同与迁移合同的12类科学检查字段完全一致。

独立验证器报告95/95通过。

K0、K1、K2、K3、M6真实GPU磁盘恢复均满足：

- 原模型与恢复模型状态一致。
- 优化器动量存储独立。
- 原分支更新不污染恢复分支。
- 下一次实际梯度一致。
- 下一次模型更新逐元素一致。
- D08最大参数差为0。

新GPU旧路径K0诊断复现共享动量、恢复状态污染和2.568960189819336e-5参数差。

该差值与EXP-030历史K0误差完全一致。

GPU共享存储机制已经获得真实复现支持。

历史EXP-030当时的GPU指针未记录，因此历史根因仍不得标记为直接观测确认。

EXP-032可以作为已通过独立科研审核的预检依据，但不是PD-TKD有效性能证据。

## 3. 固定原科研协议

必须读取完整原科研任务：

Commit：
0d4cb3dcd88aeed1e15ba77be64ace3d30ad08af

文件：
research/ROUND-027-TASK.md

Git blob SHA：
afbd47e1dc48733c044c55cb893359443bf9793a

必须读取新合同：

Commit：
e2286575b29d851330c6b64642ddc7278166be85

文件：
research/ROUND-030-ADMISSION-CONTRACT.json

SHA256：
ece2e18d7a553a35d7bf60576e8954bed3e0c2897b5c245ceb7042b3f0bd0290

候选准入锁：

Commit：
fe49afdae446668ea61eb4811a4bea5271f03359

文件：
experiments/EXP-032/candidate_training_admission_lock.json

SHA256：
c6d0c0cf04e96c48690db82d63f76f6d2fb8edef45c01f9abd5c546c65580a01

Git blob SHA：
119ea50ec42c4b771d7d01f4aab4ffcc5847d221

源码清单：

experiments/EXP-032/source_identity_manifest.json

SHA256：
fda79e44e4bf2ce1b3ecb26d305af003045037240660d6146c811976e99ed8dd

证据索引：

experiments/EXP-032/evidence_index.json

SHA256：
797d11e62941f3baed509167e0358ccb06250b23ba190ee819e34cc0b072d566

独立验证报告：

experiments/EXP-032/independent_contract_verification.json

SHA256：
562bc1edaf802c2bad6c9d650f74782e53607fcb612eb445d80dc2e957312424

以上文件均需核验真实身份。

原科学公式、超参数、实验分组、数据划分、评价指标、统计方法及预注册性能门槛全部继承。

本任务只改变执行阶段、实验输出位置及正式授权机制。

## 4. 历史状态保护

EXP-029永久保持PARTIAL / INVALID_EVIDENCE。

EXP-030永久保持PREFLIGHT_FAILED / BLOCKED。

EXP-031保持COMPLETED，限定CPU工程诊断。

EXP-032保持PREFLIGHT_COMPLETED，并新增独立科研审核记录。

不得修改历史候选锁中的原PENDING字段来伪造当时已授权状态。

新增独立审核及授权记录，而不是覆盖历史锁。

H-030、H-031、H-032保持UNTESTED。

不得复用EXP-029的K0/K1/K2/K3部分或完整训练检查点。

保留EXP-027及EXP-028全部有效科学结果。

## 5. 固定父模型

B0：

SHA256：
cd6e151efe68ee77ef57ce474d0e83737321f271d4bace1ef8809013a66ae60d

P0：

SHA256：
95073e1c9b3731a792fc72d596b3fa1c96b86989b328241b00bb663020c80958

路径从原固定任务及模型清单读取。

五个学生全部从原P0独立初始化。

教师B0和参考P0全部冻结。

正式训练前后核验父文件SHA256。

不得从任何预检临时模型或历史部分训练检查点启动正式训练。

## 6. 固定实验组

K0：

普通CE。

K1：

CE+0.5*L_KD_mean。

K2：

CE+0.5*L_KD_time。

K3：

CE+0.5*L_shift。

M6：

CE+0.5*L_PD。

严格继承R127—R134。

真实损伤：

d[t,n]=(m_teacher[t,n]>0)*relu(m_teacher[t,n]-m_P0[t,n])。

样本内时间权重：

w[t,n]=(1-rho)+rho*T*d[t,n]/sum_t(d[t,n])。

零损伤样本全部权重为1。

rho=0.5。

beta=0.5。

蒸馏温度tau_d=4。

K3循环错位：

w_shift[t,n]=w[(t+1)%T,n]。

教师及参考模型输出和时间权重全部detach。

保持实际FP32 KD计算及原AMP任务CE。

不改变损伤定义、权重归一化、KL方向、温度缩放或归约方式。

不得搜索其他参数。

## 7. 固定训练配置

CIFAR-10。

固定训练集45000张。

固定开发验证集4500张，本轮正式训练及终点准入期间禁止访问。

D_grad固定512张。

数据划分SHA256：

69dccfe992236766aea575a0a66495802ca889ca329d61f51e8de3c1ab7f3165

D_grad索引SHA256：

93c4c834c3fd3c8b92a64caa88da8a671e27be23dc2df11999c8e5f3dfbe47d8

CifarNet。

T=4。

原CuPy LIF。

仅训练fc2.weight和fc2.bias。

Batch Size=256。

workers=4。

drop_last=True。

每轮175个batch，实际44800张。

五组各5轮。

SGD。

momentum=0.9。

weight_decay=0。

初始lr=0.01。

CosineAnnealingLR，T_max=5，eta_min=0。

每轮结束调用一次scheduler.step()。

AMP=True。

每组独立新建GradScaler和优化器。

seed=12450。

继承原epoch-specific采样及增强控制。

教师、固定P0和当前学生使用相同实际增强输入。

固定原软阈值。

手动稀疏更新次数为0。

原非零有效连接允许自然变化。

物理参数量固定11399524。

## 8. 实际训练源码集成

优先审查：

experiments/ROUND-027/common.py

experiments/ROUND-027/train.py

experiments/ROUND-027/endpoint_admission.py

experiments/ROUND-027/evaluate.py

experiments/ROUND-030/gpu_preflight.py

experiments/ROUND-030/formal_entry.py

experiments/ROUND-030/remote_identity.py

experiments/ROUND-030/source_identity.py

experiments/ROUND-029/optimizer_recovery.py

新代码放在：

experiments/ROUND-031/

新输出放在：

experiments/EXP-033/

复用已经验收的纯计算、模型构建、数据加载、损失及训练更新实现。

不得直接执行历史ROUND-027/train.py。

该历史入口仍绑定旧EXP-029路径、旧训练锁及旧远程分支。

禁止复用其历史输出全局变量、旧准入逻辑及不独立的expected_samples。

不修改vendor和历史实验源码。

新代码只进行正式执行所需的最小适配。

## 9. 已验收证据与新代码身份的关系

EXP-032通过的是预检代码及其实际依赖，不自动覆盖任意新增正式训练代码。

因此：

生成本轮正式训练源码身份清单。

明确比较新训练代码与已经验收的模型构建、losses、优化器更新及状态控制逻辑。

所有科研计算逻辑必须保持等价。

仅允许输出目录、正式授权入口、过程记录及必要恢复保护的适配。

针对新执行入口开展最小集成冒烟测试。

实际临时训练检查使用固定父模型及训练数据。

验证五组实际训练入口的初始化、损失、梯度、参数保护和状态控制与已验收路径一致。

不得用冒烟模型继续正式训练。

不要求无意义地重新执行完整95项预检。

但若发现已验收核心源码、数学公式、模型构造或训练语义发生实质变化，则原对应证据不能直接复用。

此时停止并报告，不自行重新定义验收标准。

## 10. 正式人工授权

原ROUND-030正式入口仍默认拒绝执行。

不得简单把human_review_authorized改成无条件True。

本项目采用合作式人工授权流程，不要求建立复杂密码学认证系统。

理论研究员已经审核EXP-032固定提交及候选锁。

用户需要提供新的明确正式训练授权。

本轮正式训练前，必须提交：

- 本轮实际训练代码。
- 本轮固定配置。
- 新训练源码身份清单。
- 原EXP-032证据继承审计。
- 最小集成检查结果。

向用户提供实际提交SHA、新源码清单SHA256和配置SHA256，以便将真实人工批准绑定到实际运行版本。

如果当前Codex环境不能可靠识别独立人工授权来源，则由用户亲自执行已审核的正式启动命令，或在明确审核上述身份后发出新的启动授权。

不得由Codex自行生成用户批准事实、伪造批准记录或使用测试替身作为授权。

真实执行入口必须核验：

实验编号及授权阶段。

固定候选准入锁SHA256。

实际固定科研合同SHA256。

实际源码清单。

实际训练配置。

原B0/P0模型身份。

真实远程提交。

用户资源预算。

不能把调用者传入的remote_matches=True当作真实远程证据。

真实远程验证应读取指定分支及固定提交对应文件。

未获得真实人工启动批准时，不执行正式训练。

## 11. 正式训练与评价入口分离

继续保持独立执行阶段。

本轮允许：

A：正式训练入口适配及必要集成检查。

B：获得明确授权后，五组各5轮连续训练。

C：真实终点模型准入。

本轮禁止：

D：正式4500张验证集评价。

训练入口不得构造正式验证集加载器。

终点准入仅使用固定训练来源D_grad及必要人工测试样本。

原评价入口继续保持默认拒绝。

不得自动从终点准入启动正式评价。

## 12. 正式训练执行

五组分别重新初始化。

每组独立进行5轮。

每轮175个计划训练batch。

每组875次计划优化器尝试。

保持同轮样本顺序、增强随机种子和丢弃索引一致。

每轮结束保存原子恢复检查点及完整训练记录。

第5轮保存独立纯推理模型。

严格记录成功更新及AMP跳步。

禁止第6轮。

禁止提前停止并选取表现最好的Epoch。

优先连续运行，不主动中断后续训。

EXP-032只验证单步恢复，没有验证完整跨Epoch恢复。

如果正式训练中断，保留检查点和真实状态。

本轮不自行启动未经验证的跨Epoch恢复，也不自动重新训练。

## 13. 每轮状态保护

所有学生：

仅fc2.weight和fc2.bias允许变化。

冻结全部其他参数及持久化buffer。

固定原权重软阈值。

教师和P0全状态保持不变。

正确reset所有神经元。

无手动稀疏更新。

无额外正则项。

记录逐层有效连接数量及相对P0的新增、失活情况。

每轮检查全部冻结参数和buffer。

教师与P0无梯度。

物理参数量保持11399524。

若出现非目标变化、非有限值或未经授权的配置修改，立即停止对应正式任务。

## 14. 每轮记录

保存：

训练CE、KD、总损失及Accuracy。

学习率。

采样顺序哈希。

实际丢弃样本索引。

数据增强随机控制。

成功优化器更新。

AMP跳步。

训练样本数量。

参数有限性。

冻结状态及阈值保护。

手动稀疏更新次数。

有效连接变化。

训练墙钟及资源消耗。

GPU峰值allocated/reserved。

K3和M6额外保存：

损伤权重统计。

权重方差和范围。

零损伤及非均匀权重样本比例。

错位元素数量。

逐时间步平均损伤和KL。

原固定诊断样本的必要逐样本数据。

训练过程中不访问正式验证集选择模型或调整参数。

## 15. 实际终点模型准入

五组正式训练全部完成后，独立执行终点审核。

必须检查实际第5轮恢复检查点和纯推理检查点。

至少满足原ROUND-027终点准入全部要求：

- 实际模型哈希及身份。
- 五组固定训练轮数和更新记录。
- 全部采样顺序及尾批一致。
- 实际训练配置及源码身份。
- 非目标参数及buffer保护。
- 原软阈值保护。
- 保留神经元脉冲与P0一致。
- 物理参数量正确。
- 参数有限。
- 恢复检查点与纯推理检查点全部模型状态一致。
- 两种实际加载路径分别执行真实前向，输出一致。

不能只比较state_dict然后宣称前向等价。

固定必要样本身份及覆盖范围必须源于原任务或提前定义的终点检查清单。

不得根据实际测试结果重新生成预期覆盖。

终点测试只能使用训练来源样本。

对实际候选进行逐组检查，而不是只验证人工示例模型。

不得复用EXP-028或EXP-029旧终点锁。

## 16. 终点评价准入锁

真实终点检查全部通过后生成新的：

candidate_evaluation_admission_lock.json

绑定：

EXP-033。

五组最终模型哈希。

恢复及纯推理检查点哈希。

实际终点检查证据。

完整训练记录哈希。

采样审计哈希。

实际训练及终点源码身份。

原科学合同。

B0/P0文件哈希。

实际训练授权记录。

预注册性能判断标准。

明确：

formal_evaluation_authorized=false。

validation_started=false。

independent_review=PENDING。

候选评价锁不是正式评价授权。

完成推送及真实远程核验后停止。

理论研究员独立审核通过并获得用户评价授权后，才进入正式验证集评价。

## 17. 后续评价计划：本轮不执行

未来固定七组：

B0、P0、K0、K1、K2、K3、M6。

固定4500张开发验证样本。

严格FP32。

关闭cuDNN TF32。

关闭matmul TF32。

关闭AMP。

Batch Size=64。

workers=4。

保留尾批。

正确reset神经元。

真实重新计算全部组指标。

保存逐样本预测、标签、CE、逐时间步logits。

按原任务进行配对Bootstrap。

2000次。

seed=20261128。

numpy.default_rng PCG64。

H-030：

K1-K0至少+0.3 pp。

H-031：

K2-K1至少+0.3 pp。

H-032：

M6-K2和M6-K3分别至少+0.3 pp。

M6整体门槛：

相对K0/K1/K2/K3分别至少+0.3 pp。

与B0准确率差不超过0.5 pp。

CE不高于K2。

参数量11399524。

SOP不超过P0的101%。

科研及工程协议有效。

当前不执行任何上述正式验证集评价。

不得提前计算、查看或汇报七组正式验证准确率。

## 18. 输出目录及历史保护

全部新结果使用EXP-033独立目录及唯一Run ID。

禁止调用历史common.write、common.dump等固定历史输出路径函数。

显式指定输出目录。

运行前后核查历史EXP-029、EXP-030、EXP-031、EXP-032文件清单及哈希。

新结果不得覆盖旧实验。

大型检查点保留服务器并记录实际路径、文件大小及SHA256。

提交科研报告、统计数据及必要证据。

不提交大型权重或数据集。

## 19. 资源预算

需用户新批准。

一张符合实验室共享管理规定的RTX4090。

GPU总占用上限30分钟。

CPU累计计算上限90分钟。

正式训练最多25个Epoch。

前置集成检查、必要临时更新、正式训练及终点准入计入预算。

不得重置累计预算。

实际计量尽可能覆盖完整进程树。

GPU进程墙钟不能解释为GPU内核精确耗时。

CPU未完整计量的部分明确报告。

不使用第二张GPU。

不影响其他用户任务。

## 20. 停止条件

以下任一情况停止对应任务：

固定模型或数据哈希不一致。

原准入证据无法核验。

新科研计算逻辑与已验收路径存在实质不一致。

实际正式入口未获得真实授权。

非目标参数或buffer变化。

软阈值变化。

发生手动稀疏更新。

物理参数量改变。

损失、梯度或参数非有限。

OOM。

资源预算不足或超限。

实际数据协议异常。

历史输出污染。

未授权正式验证集访问。

不修改学习率、Batch Size、AMP、蒸馏温度或其他核心配置解决异常。

保留全部失败和部分完成结果。

不自动增加新Run或新训练预算。

## 21. 科研状态更新

新增：

research/ROUND-031-TASK.md。

更新：

research/RESEARCH_STATE.md。

research/EXPERIMENT_PLAN.md。

research/EXPERIMENT_REGISTRY.csv。

research/DECISION_LOG.md。

记录DEC-031及EXP-032独立审核结论。

保持理论版本v0.3.3。

保留原H-030/H-031/H-032。

不新增公式及科学假设。

EXP-033实际状态区分：

PLANNED。

IMPLEMENTED_NOT_RUN。

RUNNING。

PARTIAL。

TRAINING_COMPLETED。

ENDPOINT_ADMISSION_COMPLETED。

BLOCKED。

本轮即使训练和终点准入全部完成，也不能将完整科学性能实验标记COMPLETED/VALID，因为正式评价尚未执行。

## 22. 交付文件

至少保存：

TASK.md

config.json

environment.txt

code_version.json

commands.sh

status.json

source_identity_manifest.json

protocol_inheritance_audit.json

candidate_lock_verification.json

actual_training_entry_tests.json

training_authorization_record.json

parent_checkpoint_audit.json

data_split_audit.json

epoch_metrics.csv

training_sample_audit.csv

distillation_metrics.csv

frozen_parameter_audit.json

teacher_protection_audit.json

threshold_audit.csv

topology_transition.csv

checkpoint_manifest.json

endpoint_tests.json

endpoint_spike_audit.csv

candidate_evaluation_admission_lock.json

evaluation_lock_commit.json

historical_directory_audit.json

resource_usage.csv

REPORT.md

limitations.md

run.log

未生成的指标和文件明确注明原因。

不虚构验证结果、配对统计或科学假设判定。

## 23. GitHub提交顺序

从固定提交fe49afdae446668ea61eb4811a4bea5271f03359创建独立分支。

先提交任务、配置及最小正式训练代码。

提交新源码清单及预检证据继承记录。

获得真实人工正式训练启动授权。

执行五组正式训练。

保存实际训练证据。

执行独立终点准入。

通过后生成候选评价锁。

提交全部结果并核验远程身份。

不修改main，不force push。

不覆盖历史实验文件。

## 24. 最终交付

返回：

- GitHub实验分支。
- 实际正式训练代码SHA。
- 实际训练源码清单SHA256。
- 实际配置SHA256。
- 实际人工授权记录。
- EXP-032准入证据继承核查结果。
- 五组完成Epoch。
- 五组实际成功更新次数及AMP跳步。
- 五组最终模型路径及SHA256。
- 教师和P0保护检查。
- 全部冻结参数及buffer检查。
- 实际终点准入结果。
- 候选评价锁SHA256。
- 最终结果Commit SHA。
- 真实远程核验结果。
- CPU及GPU资源消耗。
- 全部异常及阻塞。
- 实验报告及原始训练数据路径。

必须明确正式验证集访问次数和官方测试集访问次数均为0。

训练和终点准入完成后停止，等待理论研究员审核及正式评价授权。

本轮不设计新方法，不调整超参数，不重复完整GPU预检，不启动额外训练。