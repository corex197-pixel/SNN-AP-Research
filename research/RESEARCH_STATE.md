# ROUND-003 科研状态

DEC-003 REPAIR → CONTINUE，理论 v0.1.1；Q-001 主线，Q-002 竞争解释，H-001/H-002 UNTESTED。

EXP-001 COMPLETED；EXP-002/003 BLOCKED；EXP-004 IMPLEMENTED_NOT_RUN。已生成 CIFAR-10 训练来源 45000/4500/500 分层索引及 256 诊断样本。独立训练验证入口、状态隔离 A/B/C CPU 对照及 CPU 恢复训练测试通过；A/C 阈值差 0，B/A 为 0.000124812126。原本训练入口不再作为受控版本使用。

GPU benchmark RUN-002（代码 `4d8272eee513ae5e303d9a8cb3cc97d4aec82b68`）完成，单卡 4090、约 4.46 GiB allocated、训练均值 0.198 秒/batch，完整训练粗估约 4.28 小时；首次 RUN-001 设备编号失败。旧代码设种子和评估保存全部 CUDA RNG，可能触及其他可见 GPU，已修复，仅在所选 GPU 上执行了训练计算；修复后的 GPU 路径仍需检查。未启动完整训练，未将短基准作为假设证据。

最终训练入口代码 `7afbeea1afbe80fccff16636d13457e88153102e`；需理论审阅 AMP 跳步和 GPU 状态隔离，并由用户单独批准正式训练资源及终止条件。参见 ../experiments/EXP-004/REPORT.md。ROUND-002 结果提交 `7b9372b558cbf32d07847cea2b4008e6f9867cff`。


## ROUND-004 — 前置检查受阻

用户批准单 RTX 4090、含前置检查的 8 小时上限以及 EXP-004-RUN-001 一次 200 epoch 训练。协议与代码见 ROUND-004-TASK.md、experiments/EXP-004/round004/。前置检查 PREFLIGHT-001 的单卡、划分、GPU A/C、检查点一致性通过，但 AMP 受控测试的活动量为 0，不能充分验证手动更新；PREFLIGHT-002 启动时 GPU 已被其他进程占用，可用显存低于 8 GiB，故中止。当前无实际空闲 GPU；正式训练未启动。GPU 预算记录见 round004/budget.json，不延长既定绝对截止时间。H-001/H-002 UNTESTED。


## ROUND-004 正式运行审计 — PARTIAL

EXP-004-RUN-002 仅完成 37/200 轮；训练与监护进程均已退出，原状态仍为 RUNNING，确切退出时间和原因未知。最佳验证第 34 轮 accuracy 0.814、loss 0.5378644655、FR_global 0.0576531808、FR_author 0.0489380468。最新和最佳检查点哈希与指标记录一致，已在 CPU 验证可读及参数有限；续训未测试。无最终 SOP 数据，未使用正式测试集。H-001/H-002 UNTESTED，EXP-002/003 BLOCKED。详见 ../experiments/EXP-004/REPORT.md 及 audit_summary.json。


ROUND-005 预注册：用户已批准单卡7小时；恢复前测试和续训结果以 round005/SUPERVISOR-001/status.json 及独立恢复段实际记录为准。父运行永久保留 PARTIAL，不重置随机种子或200轮调度器。


## ROUND-005 恢复运行

父运行 EXP-004-RUN-002 保留 PARTIAL；恢复段 EXP-004-RUN-003 状态 COMPLETED，最近完成 Epoch 200，全程最佳 Epoch 194，最佳验证准确率 0.9171111111111111。执行代码 `03def08d9fab5c37968a2a2eaa37675666cb4110`；详细退出记录、GPU 预算及检查点哈希见 round005/SUPERVISOR-001/delivery.json；正式运行数据见 runs/EXP-004-RUN-003/。最终固定验证 已产生 final_summary.json。不使用正式测试集，H-001/H-002 保持 UNTESTED。


## ROUND-006 状态

EXP-002 COMPLETED：中部模块alpha=1.5，R_FR=0.597728，mean E=0.026041，95% CI [0.02574658759203404, 0.026323316503716793]；依据预注册阈值该条件对具有实际幅度的H-001提供反对证据。任务损失变化 -0.024406，CI [-0.09605079152643584, 0.0389564814817811]，EXP-003 门槛未达到，BLOCKED。H-001/H-002 科学状态仍 UNTESTED，等待理论研究员审查；后续补充层为探索性，不能替换主要条件。未使用测试集或训练。详见 ../experiments/EXP-002/REPORT.md。


## ROUND-007 科研状态（覆盖旧状态中相同假设的过时标记）

原H-001 CURRENT_EVIDENCE_AGAINST，范围限原中部主要条件；H-002 UNTESTED，EXP-002 COMPLETED，EXP-003 BLOCKED；EXP-004 COMPLETED。

EXP-005 COMPLETED：244个剩余诊断样本，前部 alpha=1.5，H-004预设门槛达到；R_FR=0.444135，E=0.168514，损失变化=0.144484。EXP-006 COMPLETED：R_E=0.667882，R_loss=0.172414，预设H-005门槛及G4特异性判定均未达到，不能排除效应，证据不足。H-004/H-005 的正式科学状态等待理论研究员审查。诊断池500张现均用于机制分析，后续不可再视为独立最终评价集。详见 EXP-005/006 报告。


## ROUND-008 科研状态

DEC-008 PIVOT + IMPLEMENT；原幅值补偿主线暂停，H-001 CURRENT_EVIDENCE_AGAINST（原限定条件）、H-004 CURRENT_EVIDENCE_SUPPORTS（前部限定条件）、H-005 INSUFFICIENT_EVIDENCE，保留历史原始证据。EXP-007-RUN-001 INVALID（B2循环顺序实现错误），修复后的RUN-002 COMPLETED。M1验证SOP降幅 10.4711%，准确率 89.9333%，相对B0下降 1.7778个百分点；预设筛选信号未达到。M1与B2预算匹配但未展现明确优势，B1预算不匹配。H-006保留UNTESTED待理论审查。详见 ../experiments/EXP-007/REPORT.md。

## ROUND-009 预注册
DEC-009 PIVOT + IMPLEMENT；H-006 INSUFFICIENT_EVIDENCE。EXP-008 PLANNED，H-007/H-008 UNTESTED。原动态贪心搜索停止；固定预算内开展四组微调，详见ROUND-009-TASK.md。

EXP-008 COMPLETED；H-007预设效果门槛=False，H-008预设效果门槛=False，整体筛选信号=False。正式科学假设状态仍UNTESTED待理论研究员审查；详情见../experiments/EXP-008/REPORT.md。

## ROUND-010 预注册
DEC-010 REFINE + IMPLEMENT；暂缓额外梯度训练，EXP-009和EXP-010 PLANNED；H-007 CURRENT_EVIDENCE_AGAINST（限定回升预测，约束效应不可识别），H-008 INSUFFICIENT_EVIDENCE，H-009/H-010 UNTESTED。

EXP-009、EXP-010 COMPLETED。20%目标下C1/C2不优于C0；P0 batch BN相对eval的SOP变化为 -27.4200%，且重复稳定，达到H-009预设探索性幅度。H-010筛选门槛未达到。H-009/H-010正式状态仍UNTESTED，待理论研究员审查；详见EXP-009/010报告。

## ROUND-011 预注册
DEC-011 PIVOT + IMPLEMENT；H-009 CURRENT_EVIDENCE_SUPPORTS（指定模式条件）、H-010 CURRENT_EVIDENCE_AGAINST（指定20%预算相对C0），H-011 UNTESTED。EXP-011 PLANNED；严格先完成前向及梯度前置检查，三组最多各5轮。

EXP-011 COMPLETED；H-011预设筛选=False。G0前四轮后因发现M4混合精度问题中断并恢复，失败记录和两个代码版本均已保存；全部真实结果详见../experiments/EXP-011/REPORT.md。H-011正式状态仍UNTESTED，待理论研究员审查。

## ROUND-012 预注册
DEC-012 REPAIR + REPLICATE；H-011 INSUFFICIENT_EVIDENCE，EXP-012 PLANNED、EXP-013 BLOCKED等待进入门槛；H-012/H-013 UNTESTED。保留ROUND-011前置异常、中断及恢复记录。

EXP-012 COMPLETED，H-012工程进入门槛通过；EXP-013 COMPLETED，H-013预设筛选=False。H-012/H-013正式科学状态仍为UNTESTED，待理论研究员审查；见../experiments/EXP-012/REPORT.md和../experiments/EXP-013/REPORT.md。

## ROUND-013 initiated
DEC-013 approved STOP + PIVOT away from ARTG. EXP-012 and EXP-013 remain COMPLETED, H-012 SUPPORTED within its tested scope and H-013 INSUFFICIENT_EVIDENCE. EXP-014 is preregistered; H-014/H-015 remain UNTESTED pending theoretical review. Index split, code, and protocol committed before formal evaluation.

### ROUND-013 result
EXP-014-RUN-001 COMPLETED: all 224 A and B single-channel measurements and five 4500-sample validation groups. Synthetic and four real 32-sample equivalence checks passed. All compact groups removed 96,880 parameters (8.93%). H-014 and H-015 preregistered screening gates not met; both remain UNTESTED pending theory review. P-Loss worse than FR/L1, and its SOP savings is >2 percentage points below FR. No new training or official test. See experiments/EXP-014/REPORT.md.

## ROUND-014 — DEC-014
Stop active AT-LIF local-improvement route and preserve its 13 rounds. New UniSparse Q-010 is at stage-0 engineering admission, not reproduced. EXP-014 remains COMPLETED; H-014/H-015 CONTRADICTED only under the prespecified EXP-014 conditions. EXP-015 is preregistered; no additional performance hypothesis is asserted.

EXP-015-RUN-001 PARTIAL; UniSparse admission BLOCKED: official CuPy backend missing. CPU weight/penalty and binary SOP synthetic tests passed, train-only loader smoke passed, but CuPy equivalence, GPU forward/backward and benchmark are untested. GPU use 0. No 300-epoch cost estimate or pretrained weights verified. See ../experiments/EXP-015/REPORT.md.

## ROUND-015 preregistration
DEC-015 REPAIR + CONTINUE: retain UniSparse as priority candidate; EXP-015 remains PARTIAL. EXP-016 tests official CuPy backend and effective-connectivity accounting. H-016 and H-017 remain UNTESTED pending researcher review. No ECAS training or official test data.

## ROUND-015 results
EXP-016 COMPLETED. CuPy 13.5.1 installed in the dedicated inherited-package venv; first official backend run failed on np.int and was preserved, isolated compatibility patch followed by backend success. CifarNet GPU forward/backward and nonzero penalty smoke passed. Synthetic H-016 mechanism gate passed; scientific state awaits theoretical review; H-017 UNTESTED. Engineering admission is ENGINEERING_ADMITTED within tested conditions; formal 300-epoch training PENDING, formal nonzero λ UNKNOWN. EXP-015 remains PARTIAL. The paper explicitly described initial-structure approximation; no novelty or trained-network performance claim. See ../experiments/EXP-016/REPORT.md.

## ROUND-016 initiated
DEC-016 approved controlled UniSparse working-point pilot EXP-017; EXP-015 remains PARTIAL, EXP-016 COMPLETED, engineering admitted only. H-016 PARTIALLY_SUPPORTED only for synthetic fixed conditions; H-017 UNTESTED. Full reproduction and full training remain PENDING. Preflight and configuration lock precede three independent 20-epoch runs.

### ROUND-016 result
EXP-017 COMPLETED: U0/U1/U2 each 20 epochs, same seed, original UniSparse updates, 300-epoch scheduler; no official test. Both U1 and U2 pass preregistered screening, U2 recommended by lowest sample-weighted SOP; formal 300-epoch training remains PENDING separate approval. H-016 PARTIALLY_SUPPORTED only for prior synthetic mechanism; H-017 UNTESTED. Data and recovery audits in ../experiments/EXP-017/.

## ROUND-017 initiated
DEC-017 approved U0/U2 continuation from epoch20, mandatory 60/100/200 gates, epoch20/60/100/200/300 counterfactual cost decomposition; U1 remains backup and EXP-017 remains completed. H-016 PARTIALLY_SUPPORTED, H-017/H-018 UNTESTED. Original UniSparse algorithm, fixed data and official-test isolation preserved; complete reproduction not claimed.

ROUND-017 delivery: EXP-018 COMPLETED at {'U0': 300, 'U2': 300}; EXP-019 COMPLETED at epochs [20, 60, 100, 200, 300]. H-016 PARTIALLY_SUPPORTED; H-017/H-018 UNTESTED pending theory review. See EXP-018/019 reports.

ROUND-017 final delivery verification: original delivery supervisor exited for unknown reason; replacement completed delivery. Epochs 21–300 are continuous for both groups, sample pair audits pass, all parent and epoch-300 checkpoint hashes match, and all 1,120 validation shard hashes match. The epoch-60 H-018 amplitude gate remains unmet; H-017/H-018 remain UNTESTED pending theoretical review. Detailed CPU-only audit: ../experiments/EXP-018/final_delivery_audit.json.


ROUND-018 DEC-018 IMPLEMENT + CONTINUE: EXP-020 PLANNED, fixed U2 epoch300 and R74–R80, no training or official test. H-016 SUPPORTED scoped mismatch; H-018 PARTIALLY_SUPPORTED; H-017/H-019 UNTESTED. Stage gates and resource authorization in ROUND-018-TASK.md.

EXP-020-RUN-001 PARTIAL: real local replay, R78 and SOP reference checks passed; B0 channel reporting failed due to tensor-to-scalar indexing error. Preserved raw files; RUN-002 corrects reporting and deducts RUN-001 resource use.

ROUND-018 EXP-020 COMPLETED: q=.02 H-019 direction passed; G1 matched q=.04, G0/G2 unmatched at fixed scales, so overall training progression gate failed and paired matched-control CI unavailable. H-017/H-019 remain UNTESTED pending theory review. RUN-001 failure and locked-condition FR supplement preserved; cumulative GPU wall and CPU in EXP-020/resource_usage.csv.


ROUND-019 DEC-019 REFINE + CONTINUE; EXP-020 COMPLETED with original progression gate failed; EXP-021 PLANNED with fixed G1 q=.04, finite G0/G2 cost-only matching and locked validation. H-019 SUPPORTED scoped; H-017 INSUFFICIENT_EVIDENCE, training impact untested.

ROUND-019 EXP-021 COMPLETED. Budget matching succeeded; G1−G0 accuracy −0.04444 pp (gate fails), G1−G2 +0.53333 pp (gate passes). Overall progression failed; H-017 INSUFFICIENT_EVIDENCE pending theory review, H-019 scoped SUPPORTED per theory decision. EXP-020 original gate remains failed. See ../experiments/EXP-021/REPORT.md.


ROUND-020 DEC-020 REFINE; EXP-020/021 COMPLETED with original progression gates failed. EXP-022 PLANNED; first test real full-network task gradient conflict; P1 mechanism and matched validation only if preregistered gate passes. H-020/H-021 UNTESTED.

ROUND-020 EXP-022 COMPLETED: true task/activity conflict G1 conv1.norm cosine −0.155419; P0/P1 matched budget, but P1 failed all three accuracy advantage gates versus G0/G1/P0. No continuation of current MP-EFR/TP-EFR training mainline is recommended under preregistered rule. H-020/H-021 remain UNTESTED pending theory review. EXP-020/021 failure records preserved. See ../experiments/EXP-022/REPORT.md.


ROUND-021 DEC-021 STOP + PIVOT: MP-EFR/TP-EFR training mainline stopped, controlled UniSparse retained; EXP-020/021/022 COMPLETED with original negative gates preserved. EXP-023 PLANNED; H-022 gate determines whether W0/W1/W2 101–110 training is permitted. H-020 SUPPORTED scoped; H-021 CONTRADICTED scoped; H-022/H-023 UNTESTED.

ROUND-021 EXP-023 delivery: status COMPLETED, completed {'W0': 110, 'W1': 110, 'W2': 110}; H-022 admission True, H-023 advancement False. H-022/H-023 remain UNTESTED pending theory review; prior negative evidence retained. See ../experiments/EXP-023/REPORT.md.

ROUND-021 protocol deviation: pre-training unequal-tail unit test was mislabeled (1+1); genuine 2+1 test passed only post-run. EXP-023 executed to completion; original full correctness admission was not entirely verified at start. H-023 paths both failed; theory review must account for this execution deviation.


ROUND-022 DEC-022 STOP + PIVOT: stop fixed-layer SEAWP allocation; retain controlled UniSparse and all EXP-023 negative results and admission deviation. EXP-024 PLANNED; fixed 25% fc1 hidden-neuron structural pruning, exact reconstruction and machine-verifiable admission precede selection/evaluation. H-024/H-025 UNTESTED.

ROUND-022 EXP-024 delivery: PARTIAL; admission RUNNING; progression NA. H-024/H-025 UNTESTED pending researcher review. EXP-023 admission deviation remains preserved. See ../experiments/EXP-024/REPORT.md.

EXP-024-RUN-001 PARTIAL: R103 error 1.74997e-5 exceeded 1e-5; no selection or validation. Preserved run; RUN-002 checks strict FP32 by disabling TF32, retains tolerance and counts previous budget.

ROUND-022 EXP-024 delivery: COMPLETED; admission PASSED; progression False. H-024/H-025 UNTESTED pending researcher review. EXP-023 admission deviation remains preserved. See ../experiments/EXP-024/REPORT.md.


ROUND-023 DEC-023 STOP + REASSESS: ESC-JP/M5 current formal route STOPPED; UniSparse remains current Controlled Baseline; all candidates UNDER_REVIEW, none ENGINEERING_ADMITTED. EXP-024 COMPLETED and progression FAILED: H-024 SUPPORTED scoped and H-025 PARTIALLY_SUPPORTED (S3 only; gates vs S1/S2 failed). RUN-001 error and 45 strict/default FP32 prediction differences remain preserved; EXP-023 pre-run admission deviation remains. EXP-025 static review COMPLETED; C-DPSS priority conditional on license, repairing CIFAR test-as-validation leakage and remaining checks. No GPU used. See ../experiments/EXP-025/REPORT.md.


ROUND-024 DEC-024: retain UniSparse; C-DPSS/SCA/Dynamic and Spik4lite UNDER_REVIEW; M5 remains STOPPED, EXP-024 progression FAILED and EXP-025 CPU accounting gap retained. EXP-026 ongoing: 50% primary, 75% exploratory, fixed-support ridge, no SGD/test; H-026/H-027 UNTESTED. See ../experiments/EXP-026/status.json.


ROUND-024 EXP-026 process COMPLETED, formal execution INVALID: baseline reconstructed; preselection check coverage failed and automatically marked PASSED; exploratory evidence retained; H-026/H-027 remain UNTESTED pending theoretical review. No official test or SGD. See ../experiments/EXP-026/REPORT.md.

ROUND-025 DEC-025: EXP-026 remains INVALID and its H-026/H-027 evidence INVALID_EVIDENCE; independent EXP-027 planned with actual-object gate and unchanged candidates. UniSparse remains Controlled Baseline; no switch or new method.


ROUND-025 EXP-027 independent execution COMPLETED with candidate-specific admission VALID; fixed 50% H-026 drop gate false, H-027 all-gates false, 75% auxiliary only. H-026/H-027 remain pending theoretical decision. EXP-026 remains INVALID; no retraining/test set/new method. See ../experiments/EXP-027/REPORT.md.

ROUND-026 DEC-026: EXP-026 INVALID and EXP-027 VALID preserved; H-026 CURRENT_EVIDENCE_AGAINST scoped and H-027 CONTRADICTED scoped with D_cal MSE reduction subclaim supported. Fixed-support reconstruction STOPPED; EXP-028 PLANNED conventional F0/F1 finetuning, H-028/H-029 UNTESTED; UniSparse remains Controlled Baseline.


ROUND-026 EXP-028: F0/F1 each completed 5 epochs; training admission passed; original RUN-004 endpoint evaluation INVALID due missing pre/post-load check and premature B0/partial P0 evaluation. Existing checkpoints were not retrained; EVAL-001 completed with repaired candidate-specific evaluation lock and VALID evaluation. H-028/H-029 preregistered gates both false; scientific statuses remain UNTESTED pending theory review. All deviations retained in ../experiments/EXP-028/REPORT.md.

ROUND-027 DEC-027: H-028 PARTIALLY_SUPPORTED and H-029 INSUFFICIENT_EVIDENCE scoped; gates failed. Keep UniSparse and EXP-028 F0/F1 strong controls. EXP-029 PLANNED, four independent stages with actual-entry negative tests; H-030/031/032 UNTESTED. No search or official test.


ROUND-027 EXP-029 PARTIAL / INVALID_EVIDENCE: initial preflight training lock erroneously lacked explicit synthetic R127–R129 and full optimizer momentum restore checks; training was stopped after K0/K1/K2=5 epochs, K3=1 complete with epoch2 interrupted, M6=0. No endpoint admission or formal validation performed. Posthoc CPU tests cannot restore original admission. Original locks and all failures preserved; H-030/H-031/H-032 UNTESTED. See ../experiments/EXP-029/REPORT.md.

ROUND-028 DEC-028: EXP-029 remains PARTIAL / INVALID_EVIDENCE; EXP-030 stage A only is authorized. Before testing, independent acceptance contract must be committed; all results await independent researcher review and separate user authorization. H-030/H-031/H-032 remain UNTESTED; no formal training or validation permitted.

ROUND-028 EXP-030 stage A PREFLIGHT_FAILED / BLOCKED: all five next-update recovery comparisons differ; no candidate admission lock, formal training, or validation. CPU shared-optimizer-storage reproduction is a plausible cause, not proof of GPU alias. Historical EXP-029 remains PARTIAL / INVALID_EVIDENCE; H-030/H-031/H-032 remain UNTESTED. See ../experiments/EXP-030/REPORT.md.

ROUND-029 DEC-029: PD-TKD SUSPENDED_PENDING_ENGINEERING_REVIEW; EXP-029 remains PARTIAL / INVALID_EVIDENCE and EXP-030 remains PREFLIGHT_FAILED / BLOCKED. EXP-031 CPU engineering diagnosis COMPLETED: direct optimizer restore aliases on this CPU, real disk restore and actual autograd test pass, historical directories unchanged. Original GPU root cause UNCONFIRMED; no GPU or formal training/validation. H-030/H-031/H-032 remain UNTESTED. See ../experiments/EXP-031/REPORT.md.

ROUND-030 DEC-030: EXP-032 PREFLIGHT_COMPLETED / PENDING_INDEPENDENT_REVIEW; migrated 95 checks passed by independent verifier and five disk-restored GPU branches exactly match, no formal training or evaluation authorized. Original EXP-029 PARTIAL / INVALID_EVIDENCE and EXP-030 PREFLIGHT_FAILED / BLOCKED remain unchanged; EXP-031 CPU diagnosis COMPLETED; H-030/031/032 UNTESTED. Await independent review and separate user authorization.

ROUND-031 DEC-031: user reports EXP-032 independent scientific review accepted; EXP-032 lock remains unchanged. EXP-033 IMPLEMENTED_NOT_RUN, 95 inherited evidence checks and five-group temporary GPU integration passed; formal training and endpoint wait for explicit human confirmation of exact review commit, source manifest and config. H-030/H-031/H-032 UNTESTED; no formal validation or test.

ROUND-031 EXP-033: actual K0/K1/K2/K3/M6 each completed 5 epochs (875 updates and zero AMP skips) and endpoint process completed with 11 recorded object-level checks. Independent delivery audit found ROUND-027 original evaluation entry_negative_tests requirement omitted from candidate lock; endpoint protocol coverage INCOMPLETE, candidate lock only pending review and formal evaluation remains unauthorized. No official test or validation. H-030/H-031/H-032 UNTESTED. See ../experiments/EXP-033/REPORT.md.

EXP-033 data-isolation audit: TrainFileOnly loads all 50,000 CIFAR training-file records into memory, including 4,500 held-out validation records, though training and D_grad indices are disjoint from validation and no validation evaluation was performed. Strict no-access is not met; scientific validity requires independent review. See ../experiments/EXP-033/data_isolation_delivery_audit.json.

ROUND-032 DEC-032: user acknowledges and accepts EXP-033 historical physical validation-data preloading deviation for a limited exploratory fixed-model evaluation; original strict protocol validity remains NOT_ESTABLISHED. EXP-034 stage A prepared; original 11 endpoint checks and new actual-entry negative fixtures reviewed, pending independent review and separate human evaluation-start authorization. No validation images or labels read in phase A; H-030/H-031/H-032 UNTESTED.


## ROUND-032 阶段 B 交付

EXP-034 阶段 B 七组固定模型完成探索性评价，原训练物理数据访问偏差保留，原严格协议 NOT_ESTABLISHED。H-030/H-031/H-032 数值门槛均未达到，科学状态仍 UNTESTED，待理论研究员独立判断。


## ROUND-033 DEC-033：STOP + REASSESS

停止当前固定 PD-TKD 性能推进，保留 UniSparse Controlled Baseline、EXP-028 F0/EXP-033 K0 对照及全部历史失败。H-030/H-031/H-032 为理论研究员限定范围 CURRENT_EVIDENCE_AGAINST（枚举映射 CONTRADICTED）。EXP-034 COMPLETED，证据为 EXPLORATORY_WITH_DISCLOSED_TRAINING_ACCESS_DEVIATION；EXP-033 原严格协议 NOT_ESTABLISHED。下一方向等待理论研究员和科研负责人决定。见 [PD-TKD-CLOSURE.md](PD-TKD-CLOSURE.md)。


## ROUND-034 阶段 A

ROUND-034 阶段 A 静态审查完成；DEC-034 为拟议、尚未由科研负责人批准，DEC-033 继续有效。U0/U2 与 25/50/75 固定模型哈希匹配；下一轮矩阵、物理隔离和资源仅为待审核提案。无新实验、GPU 或训练。见 STRUCTURED-COMPRESSION-REASSESSMENT.md。


## ROUND-035 阶段 A

DEC-034 历史批准由本轮用户所交任务报告；此前仓库 NOT_APPROVED 记录作为当时状态保留，本轮真实用户明确批准 DEC-035。EXP-035 阶段 A 已进行独立数据准备、A1 CPU 构建及 Landlock 子进程探针，真实训练入口级强制隔离和训练/评价实现仍缺失，正式运行准备 BLOCKED；H-033/H-034/H-035 UNTESTED。无 GPU/模型前向/训练。


## ROUND-036 工程集成

ROUND-036 EXP-035-INTEGRATION-001 为 PARTIAL；固定模型与训练文件身份通过，Landlock 四个真实 DataLoader worker 拒绝受保护文件的独立探针通过，完整四阶段入口、真实训练进程隔离集成及 GPU 对象预检仍缺失。EXP-035 保持 BLOCKED；DEC-036 经用户批准仅 CPU 工程测试。H-033/034/035 UNTESTED。


## ROUND-037 工程集成

ROUND-037 EXP-035-INTEGRATION-002 PARTIAL，EXP-035 仍 BLOCKED。四个实际模型 CPU 加载、检查点合成 IO、五轮采样、合成入口测试及真实四 worker 的合成授权调度隔离测试已执行；真实生产上下文隔离/执行和预检、终点、评价闭环未完成。H-033/H-034/H-035 UNTESTED，无 GPU/前向/训练。


## ROUND-038 预检入口

ROUND-038 DEC-038 经用户批准，EXP-035-INTEGRATION-003 预检生产链 CPU 集成 17 项检查通过，状态 CPU_PREFLIGHT_ENTRY_READY_PENDING_REVIEW。GPU 对象预检全部 PENDING；EXP-035 整体仍 BLOCKED，训练、终点及评价未授权，H-033/H-034/H-035 UNTESTED。见 runs/EXP-035-INTEGRATION-003/REPORT.md。


## ROUND-039 定向覆盖修复

ROUND-039 DEC-039 已批准，EXP-035-INTEGRATION-004 按指定范围修正磁盘 RNG、调度器、独立 AMP 溢出、逐步骤冻结、输入与候选锁绑定；合成 CPU 专项与生产链 17 项回归通过，真实 GPU 全部 PENDING。EXP-035 整体 BLOCKED，H-033/034/035 UNTESTED。


## ROUND-040 首次预检失败与诊断准备

DEC-040 已批准。EXP-035-PREFLIGHT-001 实际预检 FAILED，A1/B1 512 样本结构等价记录通过；尾批断言失败，原误差未保存。其余未到达项目 PENDING，EXP-035 BLOCKED；H-033/H-034/H-035 UNTESTED，理论 v0.3.3 不变。受限专项诊断 CPU 准备已完成，真实 GPU 诊断待独立审核与新授权。见 experiments/EXP-035/runs/EXP-035-DIAG-PREP-001/REPORT.md。DEC-033 仍有效。


## ROUND-042 诊断归档与准入适用性复核

DEC-042 已批准。EXP-035-BATCH-DIAG-001 执行 COMPLETED；A1 三样本批次形状比较超过原 1e-5，首个已观察差异 conv3.conv，后续出现脉冲翻转，根因未证实。PREFLIGHT-001 仍 PREFLIGHT_FAILED，EXP-035 BLOCKED，H-033/034/035 UNTESTED；理论 v0.3.3 和 DEC-033 PD-TKD STOPPED 不变。固定批次准入仅为待审草案，见 experiments/EXP-035/runs/EXP-035-DIAG-AUDIT-001/REPORT.md。


## ROUND-043 前瞻性合同与 CPU 原型（PARTIAL）

DEC-043 已批准。新合同及合成加权、SOP、有限性和历史绑定原型已准备；生产预检集成、真实入口 CPU 验收及 GPU 对象检查均未完成，EXP-035 BLOCKED，PREFLIGHT-001 保持 PREFLIGHT_FAILED，H-033/034/035 UNTESTED。不得启动新预检。详见 EXP-035-INTEGRATION-005/REPORT.md。


## ROUND-043 续执行：预检入口 CPU 完成，等待审查

EXP-035-INTEGRATION-005 的新监督器、受限 worker、工作负载、16 项合同和候选绑定已接线，最终 CPU 17 项及附加拒绝检查通过：CPU_PREFLIGHT_ENTRY_READY_PENDING_REVIEW。真实 GPU 检查全部 PENDING；EXP-035 BLOCKED，H-033/034/035 UNTESTED，PD-TKD STOPPED。旧 PARTIAL 记录继续保留。


## ROUND-045 第二次预检归档与训练入口

EXP-035-PREFLIGHT-002 实际 16 项合同记录完成、CPU 审计通过；候选锁原始字段仍待审核/同步，正式训练尚未授权。A2/B2/B3 训练生产入口及 CPU 边界回归已准备，真实训练与终点评价均未执行；EXP-035 BLOCKED，H-033/034/035 UNTESTED，v0.3.3 及 PD-TKD STOPPED。见 EXP-035-INTEGRATION-006 报告。


## ROUND-045 有限收尾 v9

理论研究员接受 PRE-002 限定范围预检；训练实际路径补齐预检运行配置、SparseBN 临时输入清理、组起止/设备总体负载记录和 3 GiB 磁盘门槛。v9 CPU 14 项通过，v8 两项测试路径错误已保留。正式训练源码 v9 仍等待最终独立审核及新授权；EXP-035 未完成，H-033/034/035 UNTESTED。


## ROUND-046 独立审核与训练授权

科研负责人认可理论研究员针对 c497b487b6fa336827a76cb834416ae5411161c5 的 INDEPENDENT_REVIEW_PASSED 限定结论，批准 A2/B2/B3 各 5 轮、单 RTX4090 GPU 1800 秒 / CPU 5400 秒；真实独立审核记录已单独归档，原候选锁未改。正式训练尚未执行，须负责人亲自交互启动及确认；终点准入和验证评价未执行。EXP-035 未完成，H-033/034/035 UNTESTED，v0.3.3，PD-TKD STOPPED。


## ROUND-047

DEC-047：EXP-035-TRAIN-001 三组各五轮训练已归档审计；EXP-035 整体仍 BLOCKED。终点及七组评价入口完成 CPU 合成回归，真实 GPU 对象准入和验证评价未运行，等待独立审核及分别授权。H-033/H-034/H-035 UNTESTED；理论 v0.3.3；PD-TKD STOPPED。

ROUND-047 续执行：修正独立计时显存及逐组结果保护，v8 CPU 合成测试通过，实际 GPU 终点及评价仍 PENDING；见 EXP-035-INTEGRATION-007/FOLLOWUP_REPORT.md。


## ROUND-048

负责人认可 a33beeb8 的限定范围独立源码审核；真实审核声明已归档。EXP-035-TRAIN-001 训练完成；固定终点准入已授权由负责人交互启动，但尚未执行，正式评价亦未执行。EXP-035 整体未完成；H-033/H-034/H-035 UNTESTED，理论 v0.3.3，PD-TKD STOPPED。


## ROUND-049

EXP-035-ENDPOINT-001 真实终点 10 项对象记录通过且归档审计完成，监督退出记录为 0；候选评价锁保留待独立审核字段，正式评价未授权、未执行。EXP-035 整体未完成，H-033/H-034/H-035 UNTESTED，理论 v0.3.3，PD-TKD STOPPED。


## ROUND-050

负责人确认 ROUND-049 归档已同步，认可 EXP-035-ENDPOINT-001 固定终点证据限定范围独立审核，原候选锁不变；批准负责人亲自启动一次固定七组评价，正式评价尚未执行，EXP-035 尚未完成，H-033/H-034/H-035 UNTESTED，理论 v0.3.3，PD-TKD STOPPED。


## ROUND-051

EXP-035-EVAL-001 七组固定开发验证评价真实完成，31,500 条记录和九项配对 Bootstrap 已 CPU 复核，最终科学审核 PENDING。H-033 参数条件通过但准确率条件未通过；H-034 三项数值条件通过；H-035 方向性结果正面。B2 为当前重点组合强基线；H-033/H-034/H-035 仍 UNTESTED，v0.3.3，PD-TKD STOPPED。


## ROUND-052

EXP-035 评价 COMPLETED；理论研究员已独立审核、负责人认可其单种子限定证据。H-033 CONTRADICTED、H-034 SUPPORTED、H-035 SUPPORTED（方向性，均限定当前协议）。保留 UniSparse B0 原对照与 B2 组合强基线；DEC-052 转向成熟技术组合与适配，未新增实验或假设。PD-TKD STOPPED，v0.3.3。


## ROUND-053

DEC-053 阶段 A PARTIAL：真实 C1 CPU 构建与结构检查通过，C2 活动公式及合成构建通过；EXP-036 受控生产入口和实际对象准入尚未集成，不能执行 GPU 筛选。Q-018/H-036 UNTESTED；H-033 CONTRADICTED，H-034 SUPPORTED，H-035 方向性 SUPPORTED（均原限定范围）；PD-TKD STOPPED，v0.3.3。


## ROUND-054

ROUND-054 EXP-036 两阶段生产入口与 CPU 合成回归已实现（v4 15/15），等待理论研究员独立源码审核；真实 C2、对象 GPU 准入与性能筛选尚未执行，阶段 B 须分别授权。H-036 UNTESTED，原 H-033/034/035 判定不变，v0.3.3，PD-TKD STOPPED。

## ROUND-055

ROUND-055 定向修复及 v5 合成 CPU 20/20；真实对象检查和筛选未执行，等待独立审核及各自授权。H-036 UNTESTED；PD-TKD STOPPED；理论 v0.3.3。

## ROUND-056

ROUND-056 修复 worker 变量覆盖，v7 合成 CPU 21/21；真实 GPU 对象和筛选均未执行，等待独立审核和新授权。H-036 UNTESTED、PD-TKD STOPPED、理论 v0.3.3。

## ROUND-057

ROUND-057：负责人认可 EXP-036 固定版本入口独立审核，批准本人交互启动一次 180 秒 GPU / 540 秒 CPU 对象准入；真实对象及筛选尚未执行。H-036 UNTESTED，PD-TKD STOPPED，理论 v0.3.3。

## ROUND-058

ROUND-058：EXP-036-OBJECTS-001 FAILED，C1 原第二批门控等价失败；C2 512 样本活动及 CPU 静态切片复核通过但对象准入未完成。专项诊断准备受合成测试范围限制，等待独立审核和新 GPU 授权；筛选 BLOCKED，H-036 UNTESTED，PD-TKD STOPPED，v0.3.3。

## ROUND-059

ROUND-059：专项诊断入口限定范围独立审核经负责人认可并归档，批准负责人亲自启动一次固定批次诊断，实际诊断 PENDING；原对象 FAILED、筛选 BLOCKED，H-036 UNTESTED，PD-TKD STOPPED、v0.3.3。

## ROUND-060

ROUND-060：EXP-036-DIAG-001 COMPLETED，已离线复核，数值微扰经LIF阈值传播获得较强支持，根因 NOT_ESTABLISHED。新前瞻性合同已固定，工程仅部分完成，真实对象和筛选 BLOCKED；原对象 FAILED，H-036 UNTESTED，PD-TKD STOPPED，v0.3.3。

## ROUND-060 续执行

ROUND-060 续执行仍 PARTIAL；C2只读和实际受限 worker 合成验证有进展，但真实监督器、候选锁和筛选链尚未接通，GPU不可启动；H-036 UNTESTED、v0.3.3、PD-TKD STOPPED。

## ROUND-061

ROUND-061：对象专用生产入口 CPU_OBJECT_ENTRY_READY_PENDING_REVIEW；仅合成CPU控制流通过，真实对象 PENDING，screen BLOCKED。ROUND-060历史仍 PARTIAL，OBJECTS-001 FAILED，DIAG-001 COMPLETED且根因 NOT_ESTABLISHED；H-036 UNTESTED，PD-TKD STOPPED，v0.3.3。

## ROUND-062

ROUND-062：对象入口附条件独立审核获得负责人认可，实际合同及源码拒绝分支补充复核通过并归档；OBJECTS-002 等待负责人真实人工执行，screen BLOCKED。原对象 FAILED、诊断 COMPLETED且根因 NOT_ESTABLISHED，H-036 UNTESTED，v0.3.3，PD-TKD STOPPED。

## ROUND-063

ROUND-063：OBJECTS-002 COMPLETED、修订合同十项运行检查通过，独立对象审核PENDING；五组筛选入口限定CPU准备完成，真实screen BLOCKED待两项审核与新授权。原OBJECTS-001 FAILED，H-036 UNTESTED，PD-TKD STOPPED，v0.3.3。

## ROUND-064

ROUND-064 / DEC-064 REVIEW + CONTINUE SCREEN：负责人认可理论研究员就固定提交 487b20192e23dc0d0a1b353bf230cc60386e8cc8 的两项限定范围独立审核；OBJECTS-002 完成且对象证据为 REVISED_OBJECT_PROTOCOL，OBJECTS-001 仍 FAILED，root cause NOT_ESTABLISHED。两份独立审核已归档并由真实 Real.verify 通过；固定五组 screen-001 为 PENDING，需负责人交互启动，获批准单卡 GPU 120 秒 / CPU 360 秒；本轮无 GPU、模型前向或真实图像标签读取。H-036 UNTESTED，v0.3.3，PD-TKD STOPPED。

## ROUND-065

ROUND-065 / DEC-065 CONTINUE + SCREEN CLOSURE：EXP-036-SCREEN-001 COMPLETED；真实5组4096训练来源样本结果及身份离线复核通过，C1/C2原数值门槛PASS，按既定顺序首选C2。H-036 UNTESTED；理论研究员拟在完整原始证据独立复核后作限定范围判定。C3仅为从固定C2开始的局部CE恢复静态提案，尚未获工程或训练授权。OBJECTS-001 FAILED、OBJECTS-002 COMPLETED，root cause NOT_ESTABLISHED；PD-TKD STOPPED，v0.3.3。
