# ROUND-001 预注册方案

完整协议、指标、阈值及预算见 [ROUND-001-TASK.md](ROUND-001-TASK.md)，原样保存于运行前。EXP-000 审查；EXP-001 CPU 合成机制及实际 ATLIF 单元测试；EXP-002 仅在可靠权重、数据及其他前提齐备后执行；EXP-003 仅在 EXP-002 所有预设门槛通过后执行。

资源估计：CPU 少于 10 分钟，GPU 0；硬预算 CPU 累计 30 分钟、单 GPU 累计 1 小时；不训练、不下载。R1/R2 相对误差容差 float64 1e-10，float32 1e-5。
ROUND-002 修复与冒烟协议见 ROUND-002-TASK.md；EXP-004 尚未正式训练，安全入口、数据划分和资源预算待解决，见 ../experiments/EXP-004/REPORT.md。

ROUND-003 协议见 ROUND-003-TASK.md；用户只授权 EXP-004-BENCH-01 单卡测量，不授权完整训练。已固定分层索引及独立验证入口；完成正式 GPU 路径审查与资源批准后方可启动训练。

ROUND-004 预注册任务与用户单卡八小时批准见 ROUND-004-TASK.md；因缺少实际空闲 GPU，非零活动 AMP 前置验证和正式训练尚未完成。

ROUND-004 EXP-004-RUN-002 运行中断于 37 个已完成 Epoch；GPU 预算已到期，本次仅对已有记录 CPU 审计，后续 SOP 评估或续训需单独授权。

ROUND-005 经用户授权，从第37轮最新检查点恢复第38—200轮，单张 GPU 总预算 7 小时；恢复测试、正式续训及最终验证包含在内。历史 37 轮与最佳模型保持不变，不额外训练。详见 ROUND-005-TASK.md。

ROUND-006 预注册：固定主要模块 conv3_x.1.residual_function.2、alpha=1.5；原 R4—R12 和预设进入条件保持不变，v0.1.2 增加辅助 R14。固定诊断池 256 样本，种子2026；按配对样本 Bootstrap 2000次 seed2027。详见 ROUND-006-TASK.md。

ROUND-007预注册：独立训练来源剩余244个索引，conv1.2，alpha 1.0与1.5；H-004的FR/E/损失及完整性门槛均须满足，且裁剪后的可达恢复比例>=0.5才能执行EXP-006；G4为样本级统一幅值竞争对照。原H-001结论和门槛保留。

ROUND-008预注册EXP-007：固定训练集来源分层500校准图、seed2029；B0/B1/B2/M1按ROUND-008协议，仅校准集选择阈值，锁定后4500验证集评价，主目标SOP节省10%，12动作上限；不使用诊断池或测试集。

EXP-007-RUN-001已停止并标记INVALID：B2未按固定排序循环。修复后的RUN-002预先规定B2接受动作后从排序中下一模块继续；初始无效而无分数模块置于排序末尾按模块顺序排列，只有实际边际SOP收益达到原门槛时可接受。保留RUN-001完整记录及资源消耗，RUN-002预算扣除已用时间。

## ROUND-009 / EXP-008 预注册
固定同一194轮检查点及45000/4500划分；B0/P0推理对照、F0/F1/F2/M2各5轮独立同初始化微调，1.25倍固定阈值，seed=2030。固定C0、公式、学习率、无测试集、预算和预设H-007/H-008门槛详见ROUND-009-TASK.md。仅第5轮为主结果；运行前检查代理计数误差≤1e-5与梯度。

## ROUND-010 预注册
EXP-009 C0/C1/C2固定12倍率、20%/30%目标及最多3次跨越区间中点；EXP-010包含同输入BN模式对照、普通Adaptive BN和按执行顺序的总体方差逐层校准。候选仅在固定500校准样本选择，全部配置锁定后才使用4500验证样本；FP32，无训练、无诊断池及测试集。完整公式、预算和门槛见ROUND-010-TASK.md。

## ROUND-011 / EXP-011 预注册
G0原代码、G1公式13局部因子对齐、M4幅值和重置独立路径；同一第194轮模型、阈值初始化×1.25、sp=0.002、3组各5轮。必须先通过人工单双路径梯度、多时间步、真实网络与AMP前置测试；所有最终第5轮检查点独立以其学习阈值结构全局倍率校准，锁定后评价固定验证集。详情见ROUND-011-TASK.md。

## ROUND-012 预注册
EXP-012 D0/G0-S/G1-S/M4-S每组最多20次batch、16次成功更新；同时满足所有数学、有限性、非零更新模块数和8 ULP向量分离门槛才运行EXP-013三组各5轮。固定原检查点及划分，动态N按实际batch计算，后缩放只作用阈值任务梯度。所有公式、门槛与固定评价详见ROUND-012-TASK.md。

## EXP-014 preregistration
Full fixed protocol: research/ROUND-013-TASK.md. Three preselected internal ATLIF modules, 25% per layer (8/16/32); baseline and independent Random, L1, firing-rate and actual loss-ranked compact models. A determines choices; disjoint B tests ranking stability only. All selections locked before 4500 validation samples. Equivalence tolerance 1e-5. Paired sample bootstrap 2000, seed 2027. No gradient training, BN recalibration, official test or extra pruning-rate search.

## ROUND-014 EXP-015 preregistration
Official UniSparse SHA b5b3da4fcd2e7abcd2c20c93d41cf63ef3201daa, MIT. Independent environment and external controlled adapters. CPU synthetic correctness and author SOP audit first; GPU short benchmark only after official CuPy forward/backward and sparse-state prerequisites, single RTX4090, at most 10 warmup plus 30 measured batches, batch256, T4, seed12450, <=600 GPU seconds, <=2700 cumulative CPU seconds. No test set, full epoch, AT-LIF tuning, or new algorithm. Full protocol: ROUND-014-TASK.md.

## ROUND-015 / EXP-016 preregistration
See ROUND-015-TASK.md. Upstream b5b3da4fcd2e7abcd2c20c93d41cf63ef3201daa; RTX4090 one GPU <=900 seconds; CPU <=2700 seconds; downloads <=200MB; dedicated dependency disk <=2GiB. CPU R57–R61 mechanism tests, official CuPy/Torch comparisons, full-model checks and only then bounded short benchmark. No 300-epoch training or official test set. All failures and skipped tests remain recorded.

## EXP-017 / ROUND-016 preregistration
Official CifarNet T4, seed12450, batch256, training 45000/validation4500 from train-only data, 175 train batches with drop_last, no official test. U0=0, U1=λ_ref, U2=3λ_ref if author value unknown, λ fixed prior to formal training. Each independently initialized for 20 epochs with 300-epoch cosine; fixed epoch 20 primary comparison, screening criteria and complete budget in ROUND-016-TASK.md. GPU wall <=4500s; CPU cumulative <=10800s. Save metrics, evaluation isolation, full resumable checkpoints, samples and finite-state audit.

## EXP-018/019 — ROUND-017 preregistration
Exact parent epoch20 U0/U2 SHA256 and fixed data/lambdas are in ROUND-017-TASK.md. Preflight exact state and paired update recovery, then epoch20 cost attribution; paired stage endpoints 60,100,200,300 with gates accuracy drop<=5pp, SOP savings>=5%, all penalized densities>=1%, finite and restorable, equal epochs. Four-mask costs use same actual monitored binary inputs, author scope, 4500 train-origin validation and sample-weighted aggregation. Epoch60 H-018 primary; synthetic accounting is not training causality. User budget GPU 28800 wall seconds and CPU57600 cumulative seconds.


## ROUND-018 EXP-020
Preregistered protocol ROUND-018-TASK.md. Fixed 512 D_grad and 512 D_cal, seed 20261128, disjoint from validation and old diagnostic pool. G0/G1/G2, rho=.25, q=[0,.0025,.005,.01,.02,.04,.08,.16], primary q=.02, SOP target 5% and admissible 4–6%; validation only after lock. GPU≤1800s CPU≤3600s. No training or official test.


## ROUND-019 EXP-021
Fixed parent, samples, rho and permutations from EXP-020. G1 q=.04; G0/G2 initial [0.04,0.08], R82 then ≤4 bisections, abs calibration reduction mismatch≤0.001 and range 4–6%; commit lock before validation. Fixed performance gates unchanged; GPU≤900s, CPU≤1800s. Full protocol ROUND-019-TASK.md.


## ROUND-020 EXP-022
Fixed parent, D_grad/D_cal, BN target paths, rho=.25 and G0/G1 q from EXP-021. H-020 requires at least one G1 layer cosine <−1e−6; if absent stop protected performance. Otherwise same-q mechanism q=.02, fixed finite P0/P1 SOP matching and preregistered 2×2 tests; GPU≤900s, CPU≤1800s. Full protocol ROUND-020-TASK.md.


## ROUND-021 EXP-023
Fixed U2 epoch100 parent, split and 512+512 exposure samples, alpha=.25, unmodified activity regularizer. H-022 requires both D_grad and D_cal A_p≥.20 with same min/max layer in conv1.conv/conv2/conv3.conv. If passed and tests passed: independent W0/W1/W2 epochs101–110, fixed endpoint110; GPU≤2700s CPU≤5400s. Full protocol ROUND-021-TASK.md.


## ROUND-022 EXP-024
Fixed U2 epoch300 parent, D_grad/D_cal/4500 validation, original FP32 model and FP64 algebra; B0/S0/S1/S2/S3/M5, 512 of 2048 deleted, M5 block=16, seed20261128. Actual admission tests with inputs/batch sizes/assertions/results precede selection; selection commit before D_cal/validation. GPU≤1200s, CPU≤2700s. Full ROUND-022-TASK.md.


ROUND-023 EXP-025 COMPLETED as static audit; three candidates UNDER_REVIEW, not admitted. Next-stage conditional engineering proposal in ../experiments/EXP-025/next_stage_proposal.md requires independent user authorization; no experiment started.


## ROUND-024 EXP-026
Fixed U2 epoch300; strict FP32; D_grad selection and fitting, D_cal independent reconstruction diagnosis, fixed validation after pushed selection lock; 50% primary and 75% auxiliary; R0 three PCG64 permutations, R1/R2/R3, no SGD. 2000 paired bootstrap; GPU≤1200 s, CPU≤2700 s. Full protocol ROUND-024-TASK.md.

## ROUND-025 EXP-027
Use five unchanged saved candidates and fixed D_grad/D_cal/validation. First generic preflight; then actual two-pair D_grad elementwise checks, parameter/support/readout and 32-sample parent-gate equivalence; required-set negative tests and pushed admission lock are mandatory before any D_cal/validation loader. R121 is analysis only. No refitting or training. GPU≤600s, CPU≤1800s.

## ROUND-026 EXP-028
Fixed 75-R1, F0 fc2-only eval features and F1 all parameters train mode, five epochs each, shared epoch-specific training orders/augment seeds, SGD momentum .9 lr .01 cosine 5 epochs, AMP, no manual sparse updates. Separate actual-object training and endpoint evaluation admission locks must be remote-verified. GPU≤1800s CPU≤5400s; 50k original CIFAR train files only, no official test.

## ROUND-027 EXP-029
Fixed B0/P0, actual temporal damage on 512 D_grad; proceed only if >=10% nonuniform and shifted difference nonzero, plus real-candidate and mathematical preflight. K0/K1/K2/K3/M6 each five epochs fc2 only, beta=.5 rho=.5 tau=4; distinct preflight/train/endpoint/evaluate processes, remote admission locks and entry-level fail-closed tests. GPU≤1800 s CPU≤5400 s.

## ROUND-028 EXP-030 stage A
Precommit independent acceptance contract, then CPU and single GPU temporary-model tests only; independently recheck evidence and source identities. PENDING_INDEPENDENT_REVIEW on pass; no formal training, validation or later-stage authorization. GPU≤300s CPU≤1800s.

## ROUND-030 EXP-032
DEC-030 fixed 95-check contract migration and one GPU engineering preflight; no formal training or validation. Candidate lock awaits human independent review and additional authorization. See ROUND-030-TASK.md.

## ROUND-031 EXP-033
Fixed five groups five epochs followed by endpoint admission only, no validation. Human confirmation after final source and config identities is required. See ROUND-031-TASK.md.

## ROUND-032 EXP-034
Prespecified seven fixed models and 4500 validation IDs; exploratory only with disclosed training data-access deviation. Phase A prepares a new 12-check candidate evaluation lock; phase B requires independent review and separate human authorization. See ROUND-032-TASK.md.


## ROUND-032 阶段 B 交付

ROUND-032 / EXP-034 阶段 B 已由用户交互授权执行一次；固定七组及配对统计完成，后续不自动增加训练或评价。


## ROUND-033 结项（无新增实验）

DEC-033 STOP + REASSESS，停止当前固定 PD-TKD 候选推进，原门槛不变。仅归档现有结果及事后描述性 CPU 数值核查；不新增实验编号、GPU、前向或训练。未来计划须由理论研究员另行设计并由负责人授权。


## ROUND-034 阶段 A

ROUND-034 静态候选矩阵 A0/A1/A2/B0/B1/B2/B3 见 ROUND-034-NEXT-STAGE-PROPOSAL.md；拟议 3×5 轮尚未授权，当前零 GPU、零前向、零训练。无新增实验注册。


## ROUND-035 阶段 A

EXP-035 七组固定矩阵与 H-033/034/035 见 ROUND-035-TASK.md。阶段 A 独立准备数据、CPU A1 及受限探针；训练/评价实现及真实隔离验证待修复并需后续授权，任何正式训练/评价仍未授权。


## ROUND-036 工程集成

ROUND-036 EXP-035-INTEGRATION-001 为工程准备，四 worker Landlock 探针及采样/合成统计已测试；训练和评价核心草稿未接通受控入口与远程准入，下一阶段不得执行。需先完成入口集成与真实 GPU 预检的另行授权。


## ROUND-037 工程集成

ROUND-037 完成部分模型加载、调度合成测试和受限实际 DataLoader 验证；四阶段生产工作流、真实对象证据、远程授权、资源监督及 GPU 检查仍待完成，尚无正式训练或评价授权。


## ROUND-038 预检入口

ROUND-038：仅完成预检生产入口 CPU 准备，不自动启动对象 GPU 预检。合同已锁定训练来源样本、等价和恢复容差；正式训练、终点准入及评价入口维持拒绝。后续预检需独立审查及新的资源授权。


## ROUND-039 定向覆盖修复

ROUND-039 定向修复预检恢复与证据覆盖，旧预检合同所有检查、样本、容差保留，附加独立 AMP 溢出条件；CPU 通过不替代真实 GPU 对象测试，监督进程外部正常退出确认及独立审核仍为训练候选证据条件。


## ROUND-040 状态

EXP-035 首次 GPU 预检因原 3 对 2+1 一致性断言失败而中止；详见 runs/EXP-035-DIAG-PREP-001/REPORT.md。专项诊断仅完成 CPU 工程准备，未来 GPU 120 秒、CPU 600 秒为未授权提案，不自动重跑预检。H-033/H-034/H-035 UNTESTED。


## ROUND-042 诊断审查

已归档 A1 固定三样本批次敏感性及逐层证据；当前不自动重做预检或训练。固定批次评价、尾批样本权重与 SOP 独立核查仅为候选草案，待审并需新授权。EXP-035 BLOCKED，H-033/034/035 UNTESTED。


## ROUND-043 集成未完成

原复合批次检查拆为同批重复/reset、尾批加权、固定活动 SOP 及跨批差异披露；原结构及对象要求继续继承。现有原型未接生产入口，全部真实 GPU 检查待后续独立授权。


## ROUND-043 续执行 CPU 准备

真实生产入口 CPU 回归完成，等待理论研究员审核合同和源码；GPU 600 秒/CPU 1200 秒仅为后续提案，须另行授权。16 项真实对象检查尚未通过。


## ROUND-045 训练入口待审核

A2/B2/B3 固定训练入口 CPU 工程准备完成；真实 GPU 训练、终点准入及验证尚未执行，候选锁需独立审查，未来预算另批。


ROUND-045 收尾：预检证据在其范围内由理论研究员接受；正式训练 v9 入口 CPU 验收通过，GPU 训练和终点评价仍未授权。


## ROUND-046 正式训练待负责人启动

独立审核结论已由负责人认可并单独归档；已批准固定三组共15轮资源，但训练尚未执行。由负责人在服务器交互终端手动启动，训练后终点准入和验证仍需后续授权。


## ROUND-047

ROUND-047 后续：独立审核固定源码、CPU 证据和训练归档；另行授权真实终点准入；归档并独立审核其对象级证据后，再由科研负责人决定是否单独授权固定七组正式评价。保持原模型、固定终点及门槛。


## ROUND-048

ROUND-048：现已归档已认可的独立源码审核；由负责人在远程身份及实际人工确认核验后启动 EXP-035-ENDPOINT-001。终点结果须先归档及独立审核，正式七组评价仍需单独授权。


## ROUND-049

EXP-035-ENDPOINT-001 实际记录归档后，由理论研究员审查对象数据、资源账本及原候选锁；真实 endpoint_review.json 和负责人单独授权均具备后方可执行七组评价，不自动启动。


## ROUND-050

ROUND-050：终点独立审核已获认可并归档；真实七组评价须在包含审核及全部证据的远程提交、有效 GPU 和负责人亲自交互确认下启动。评价结果尚不存在。


## ROUND-051

EXP-035 固定七组评价执行完成；等待理论研究员独立审核原始证据、负面结果及证据边界，再开展研究缺口与创新性审查，不自动开启新实验。


## ROUND-052

ROUND-052 结项及静态可行性见 ROUND-052-FEASIBILITY.md；后续单层有效 L1 与活动对照仅为待审方案，层、比例、校准/确认、匹配对照和资源需理论研究员独立确定及负责人授权。不得以开发验证集重复选择。


## ROUND-053

EXP-036 阶段 A 合同及 ID 已先固定；C1 CPU 构建、C2 合成机制测试通过。后续仍需实际 EXP-036 受限 worker、监督、对象级准入与独立审核隔离及筛选入口集成，不能直接复用 EXP-035 硬绑定入口；最终需理论审核和负责人阶段 B 新授权。


## ROUND-054

EXP-036 objects 与 screen 分阶段入口已实现，需独立入口审核、新对象 GPU 授权、真实对象证据归档及独立审核，再由负责人单独授权固定五组筛选；不得自动训练。

## ROUND-055

ROUND-055 后 EXP-036 仍先独立审核 v5，再分别授权对象准入及固定五组筛选；不改变原合同、样本或性能门槛。

## ROUND-056

ROUND-056 后 v7 入口仍须独立审核及分别获得对象和筛选授权；固定科学协议不变。

## ROUND-057

ROUND-057 入口审核归档后，等待负责人交互启动固定 512 样本对象准入；失败不自动重试；后续筛选需对象证据独立审核及新授权。

## ROUND-058

EXP-036-OBJECTS-001 FAILED；先独立审核固定批次专项诊断及资源，不重试原对象阶段，不执行筛选；可选单次卷积对照尚未实现，证据不足须记录 INCONCLUSIVE。

## ROUND-059

ROUND-059：等待负责人实际启动 EXP-036-DIAG-001；失败不自动重试，hook 输出不一致或证据不足时机制结论 INCONCLUSIVE。

## ROUND-060

ROUND-060 新对象和筛选入口仍需完成控制流、受限加载、独立锁绑定与CPU集成测试；完成和独立审核前不运行GPU。

## ROUND-060 续执行

ROUND-060 续执行仍须完成监督器、真实对象证据锁、筛选证据链及其生产路径CPU回归；未完成前不启动GPU。

## ROUND-061

ROUND-061 对象入口等待独立审核、新GPU授权及人工确认；成功后候选锁仍需独立审核，筛选入口和授权均未完成。

## ROUND-062

ROUND-062：负责人已批准一次固定对象检查并将亲自交互启动；入口审核及补充身份复核远程同步后执行，筛选仍需独立审核及新授权。

## ROUND-063

ROUND-063 后先独立审核真实对象证据及新筛选入口，筛选来源4096训练样本且须新授权；当前未运行性能筛选。

## ROUND-064

ROUND-064 / DEC-064 REVIEW + CONTINUE SCREEN：负责人认可理论研究员就固定提交 487b20192e23dc0d0a1b353bf230cc60386e8cc8 的两项限定范围独立审核；OBJECTS-002 完成且对象证据为 REVISED_OBJECT_PROTOCOL，OBJECTS-001 仍 FAILED，root cause NOT_ESTABLISHED。两份独立审核已归档并由真实 Real.verify 通过；固定五组 screen-001 为 PENDING，需负责人交互启动，获批准单卡 GPU 120 秒 / CPU 360 秒；本轮无 GPU、模型前向或真实图像标签读取。H-036 UNTESTED，v0.3.3，PD-TKD STOPPED。

## ROUND-065

ROUND-065 / DEC-065 CONTINUE + SCREEN CLOSURE：EXP-036-SCREEN-001 COMPLETED；真实5组4096训练来源样本结果及身份离线复核通过，C1/C2原数值门槛PASS，按既定顺序首选C2。H-036 UNTESTED；理论研究员拟在完整原始证据独立复核后作限定范围判定。C3仅为从固定C2开始的局部CE恢复静态提案，尚未获工程或训练授权。OBJECTS-001 FAILED、OBJECTS-002 COMPLETED，root cause NOT_ESTABLISHED；PD-TKD STOPPED，v0.3.3。
