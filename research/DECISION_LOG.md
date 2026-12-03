# 决策记录

DEC-001 — CONTINUE：主线 Q-001；Q-002 为竞争解释；Q-004 为独立备选；本轮不实现创新算法。动力学代数已提出，但真实网络任务作用尚无证据。

DEC-002 — REPAIR：ROUND-001 交付阶段性通过，EXP-001 数值通过但独立无捕获对照未完成。Q-001、Q-002、理论 v0.1.0 保持不变；已确认阈值梯度平方与 Batch 求和，不修改 baseline；EXP-004 准备 baseline 复现。

DEC-003 — REPAIR → CONTINUE：EXP-001 正式验收通过；Q-001 主线不变、H-001/H-002 UNTESTED。采用独立验证集与诊断池，修复测试集选模型和评估状态污染；保持 AT-LIF 核心算法；本轮允许经授权单卡资源测量，完整训练另需批准。

DEC-004 — CONTINUE：ROUND-003 基本验收，R13 有 CPU 工程证据；保留 AMP 跳步后原始手动阈值更新，完成 GPU 前置检查及训练日志后执行获批 EXP-004，Q-001 和 v0.1.1 不变。前置检查状态以实际记录为准。

ROUND-004 执行审计记录：正式训练部分完成（37/200），停止原因未知；不将其视作完整 baseline，不自动续训或运行 EXP-002/003。H-001/H-002 保持 UNTESTED；后续科研决策待理论研究员审查。

DEC-005 — REPAIR → CONTINUE：37轮已具备任务学习能力；两份检查点CPU可读且哈希吻合，无证据证明 AT-LIF 导致中断；从最新检查点恢复以保留投入，H-001/H-002 未验证。

DEC-006 — CONTINUE：EXP-004 Controlled Baseline 通过理论验收；H-001/H-002 尚未验证。按原方案开展 EXP-002，只有满足门槛方可执行 EXP-003；不新增算法，R14 是预注册辅助可恢复性上界。

DEC-007 — REFINE + REPLICATE：原H-001的当前反对证据保留，原主线不得作为普遍补偿不足继续推进；Q-001A仅针对前部探索发现开展固定独立样本验证，条件性运行反事实，不无限更换干预条件。

DEC-008 — PIVOT + IMPLEMENT：保留H-001/H-004限定条件证据与H-005证据不足，暂停幅值补偿主线；转向校准任务损失与实际SOPs联合驱动的TCAP候选活动剪枝。TCAP是工作名称，不宣称原创性；不训练。

## DEC-009 — PIVOT + IMPLEMENT
理论研究员确认H-006 INSUFFICIENT_EVIDENCE，停止当前TCAP动态贪心方案，不推广为该类方法普遍无效。转向AT-LIF固定阈值短期预算约束微调和自蒸馏，按ROUND-009预注册先导验证；H-001至H-005历史状态保留。

## DEC-010 — REFINE + IMPLEMENT
H-007对本轮预期回升为CURRENT_EVIDENCE_AGAINST但约束作用不可识别，H-008 INSUFFICIENT_EVIDENCE。暂停额外微调，转向已有检查点同预算评价和BN校准先导；保留ROUND-009所有结果及梯度检查时序偏差。

## DEC-011 — PIVOT + IMPLEMENT
H-009 CURRENT_EVIDENCE_SUPPORTS限定原诊断条件；H-010 CURRENT_EVIDENCE_AGAINST限定主要20%预算与C0比较，C3比较证据不足。停止后训练阈值/BN校准作为主线，转向阈值幅值及重置路径代理梯度；统一缩放保留为强对照。

## DEC-012 — REPAIR + REPLICATE
H-011 INSUFFICIENT_EVIDENCE：原筛选失败且最终模型不可分辨，不推广为代理梯度普遍无效。先修复共享阈值梯度干预尺度；仅当EXP-012的全部工程门槛通过后开展性能实验。

## DEC-013 — STOP + PIVOT (ROUND-013)
User approved stopping the current ARTG optimization direction while retaining H-012's shared-threshold gradient-scale finding. Investigate true structured internal-channel pruning; do not infer novelty for direct removal loss. No training or official test set in EXP-014.

DEC-013 execution evidence: EXP-014 completed; both prespecified screening gates were not met. This is an observation for theory review, not an autonomous new research decision.

## DEC-014 — STOP + PIVOT
User and theory review formally stop the current AT-LIF local improvement mainline while preserving all historical experiments; prioritize UniSparse stage-0 engineering admission, with no claim of reproduction or originality. H-014/H-015 are CONTRADICTED only within EXP-014's fixed conditions; H-012 remains SUPPORTED, H-013 INSUFFICIENT_EVIDENCE.

DEC-014 stage-0 evidence: EXP-015 partial; admission blocked pending isolated compatible CuPy environment and required controlled tests. This records the gate outcome, not a new research direction decision.

## DEC-015 — REPAIR + CONTINUE
User approved isolated CuPy environment repair, official backend admission tests and synthetic effective-connectivity activity-cost checks, without formal ECAS training, 300-epoch training or test set access. EXP-015 remains PARTIAL as a historical record.

DEC-015 execution evidence: engineering admission passed under the tested environment and limited examples; formal full-training approval remains PENDING and paper nonzero λ remains unresolved. H-016 synthetic mechanism passed pending theory; this is not a new algorithm or autonomous research-direction decision.

## DEC-016 — CONTINUE + BASELINE
User approved EXP-017 U0/U1/U2, each 20 epochs of 300-epoch cosine schedule, with locked R68 reference if official λ is unverified. Preserve author updates including AMP-skip manual penalty; no official test, extra candidates, >20 epoch training or ECAS.

DEC-016 execution: EXP-017 completed; U1/U2 both passed fixed pilot screening, U2 ranked first by prespecified lower-SOP criterion. This is an exploratory recommendation for later approval, not authorization for additional training.

## DEC-017 — CONTINUE + BASELINE
User selected U2 as controlled combined-sparsity baseline, U0 as dense-control continuation, and U1 as backup only. Approved up to 300 epochs with mandatory 60/100/200 gates and R69–R73 cost attribution, within one RTX4090/8-hour and CPU16-hour cap. No U1 continuation, official test, ECAS, retraining, search or change to author updates.


## DEC-018 — IMPLEMENT + CONTINUE
End UniSparse controlled-baseline preparation; test MP-EFR as a specific unproven incremental mechanism, without claims of novelty. EXP-020 only; see ROUND-018-TASK.md. Preserve all ROUND-017 evidence and fixed H-018 gate.


## DEC-019 — REFINE + CONTINUE
Keep MP-EFR unchanged; perform finite calibration-only G0/G2 budget matching around fixed G1 q=.04. Preserve EXP-020 failure and do not infer training effects.


## DEC-020 — REFINE
Stop standalone unprotected MP-EFR as main candidate; run a single preregistered task-gradient conflict and protected-gradient mechanism experiment. No further modules if valid gate fails.


## DEC-021 — STOP + PIVOT
Stop MP-EFR/TP-EFR training mainline; retain controlled UniSparse and all negative evidence. Test SEAWP fixed K-normalized exposure allocation; no novelty claim or automatic gate relaxation.


## DEC-022 — STOP + PIVOT
Stop SEAWP fixed-layer allocation; preserve EXP-023 negative evidence and pretraining test deviation. Investigate exact readout contribution and physically compact 25% pruning under fixed fair controls.


## DEC-023 — STOP + REASSESS
Stop current ESC-JP/M5 formal advancement; retain UniSparse Controlled Baseline and all prior evidence. C-DPSS is the first conditional engineering-review candidate, not a replacement; its license and CIFAR test-set selection leak block admission. SCA official code and weights UNKNOWN. The theoretical researcher decides the next step.


## DEC-024 — HOLD BASELINE SWITCH + DIAGNOSE
UniSparse remains Controlled Baseline; prior candidates UNDER_REVIEW; M5 remains STOPPED. Prespecified 50%/75% fixed-support readout reconstruction is an exploratory diagnostic, not a claim of novelty. No training or official test set.

## DEC-025 — REPAIR + REPLICATE
EXP-026 remains INVALID permanently; retain all raw exploration and errors. Freeze UniSparse as Controlled Baseline, pause fixed-support reconstruction advancement and independently retest five locked models under EXP-027. No refitting, new method, training or official test set.

## DEC-026 — STOP + IMPLEMENT STRONG BASELINE
Stop fixed-support least-squares reconstruction. Preserve all evidence, retain UniSparse Controlled Baseline, independently finetune the fixed 75-R1 F0/F1 for at most 5 epochs each as conventional task baselines, with two independently verified locks. No new method or extra search.

## DEC-027 — IMPLEMENT + BOUNDED VALIDATION
Retain UniSparse controlled baseline and EXP-028 conventional finetuning controls. Explore a fixed pruning-damage temporal KD hypothesis with K0/K1/K2/K3/M6 only; no automatic continuation, new variants, search, full-model training or official test.

## DEC-028 — REPAIR + INDEPENDENT ADMISSION
One final bounded repair; preserve EXP-029 PARTIAL / INVALID_EVIDENCE. Stage A only: precommitted independent contract and real temporary-candidate checks. Stop for theoretical review and separate authorization; no training or official validation.

ROUND-028 stage-A stop: EXP-030 recovery next-update exactness failed for K0/K1/K2/K3/M6; do not generate admission lock or train. Preserve all evidence and require independent researcher review; no new scientific decision inferred. See ../experiments/EXP-030/REPORT.md.

DEC-029 SUSPEND + ROOT CAUSE REPAIR: preserve EXP-029/030 statuses, suspend PD-TKD performance tests. EXP-031 CPU-only engineering checks completed; no inference that historical GPU admission passed, no automatic GPU or formal stage. Await independent review.

DEC-030 INTEGRATE + FINAL GPU ADMISSION: accept EXP-031 CPU-scoped findings, preserve historical statuses, execute EXP-032 95-check GPU preflight only; no formal action without independent review and new authorization.

DEC-031 IMPLEMENT + FINAL BOUNDED VALIDATION: accept independent review of EXP-032, preserve historical states, prepare EXP-033; require human confirmation bound to new execution identities before training; formal evaluation remains unauthorized.

EXP-033 delivery audit: preserve actual five-group training and candidate lock; original evaluation entry_negative_tests is absent from ROUND-031 candidate lock required set. Do not retrospectively change the original lock or represent endpoint protocol coverage as complete. Formal evaluation remains blocked pending theory review and a separately authorized solution.

EXP-033 data isolation deviation: the shared loader preloads held-out validation records while training and endpoint consume train-only indices. Preserve evidence and defer protocol-validity assessment to the researcher; no validation evaluation or automatic further experiment.

DEC-032 EVALUATE WITH DISCLOSED DEVIATION: preserve EXP-033 models, original 11-check candidate lock and physical-access deviation; permit fixed exploratory evaluation only after new entry negative tests, lock, independent review and explicit human start. No retraining or official test.


## ROUND-032 阶段 B 交付

DEC-032 阶段 A 独立审核通过由用户报告，固定身份见 EXP-034/independent_review_record.json；阶段 B 仅作为已披露训练访问偏差的探索性证据，保留全部负面结果，等待理论研究员决策。


## DEC-033 — STOP + REASSESS

理论研究员独立审查结论由用户报告：固定单种子 EXP-034 的三项预注册准确率门槛失败，M6 的 KL/CE 改善不能替代准确率目标。停止该固定 PD-TKD 候选性能推进；保留 UniSparse、F0/K0 及历史偏差和负面证据。H-030/H-031/H-032 为限定范围 CURRENT_EVIDENCE_AGAINST（枚举 CONTRADICTED）。不授权重训、KD 参数搜索、新变体或下一实验。


## ROUND-034 阶段 A

ROUND-034 提议 DEC-034 REASSESS + IMPLEMENT STRONG BASELINE，状态 PROPOSED / NOT_APPROVED；仅静态审查与方案，未正式改变 DEC-033 或授权实现、数据准备和训练。保留全部历史失败和 PD-TKD STOP。


## ROUND-035 阶段 A

DEC-034 先前批准由本轮用户提供的任务文本报告，旧 PROPOSED / NOT_APPROVED 记录保留；本轮用户明确批准 DEC-035 IMPLEMENT STRONG BASELINE，仅阶段 A 独立数据准备、CPU A1 和工程测试（数据 CPU≤600 s，其他 CPU≤1800 s，新数据≤1 GiB）。不授权 GPU、前向、反向、更新、训练及性能评价。正式阶段真实隔离及入口未完成，BLOCKED。


## ROUND-036 工程集成

DEC-036 REPAIR + INTEGRATE 经用户明确批准，追加 CPU 上限 1800 秒，不重建数据、不授权 GPU、模型前向/反向/优化器更新、正式训练或验证性能评价。阶段 A 集成尚未完成；保留全部失败和 BLOCKED。


## ROUND-037 工程集成

DEC-037 REPAIR + FINALIZE 用户批准追加 CPU 1800 秒，仅 CPU 工程；无 GPU、真实模型前向/反向/优化器更新或训练评价。独立集成运行部分完成，真实入口与资源/身份/证据语义闭环未完成，继续 BLOCKED。


## ROUND-038 预检入口

DEC-038 REPAIR 已获用户批准：仅生产 GPU 预检入口及 CPU 集成，追加 CPU 上限 1800 秒；不批准 GPU、真实模型前向/反向/优化器更新、正式训练或验证性能评价。CPU 调用链测试通过并待理论审查；不解除 EXP-035 整体 BLOCKED。


## ROUND-039 定向覆盖修复

DEC-039 REPAIR — TARGETED COVERAGE PATCH 经用户批准，追加 CPU 上限 600 秒；保留 ROUND-038 架构和历史证据，不允许 GPU、真实模型前向/反向、优化器更新、训练或验证性能评价。GPU 预检和后续训练需分别授权。


## DEC-040 — ARCHIVE + TARGETED DIAGNOSE

科研负责人批准完整归档首次预检失败及 A1/B1 正面结构记录，准备固定 D0—D3 诊断；EXP-035 保持 BLOCKED，H-033/034/035 UNTESTED。原误差未知、原门槛不变、不归因；GPU 诊断须独立审核和新授权。无新增正式实验、训练或性能评价。DEC-033 继续有效。


## DEC-042 — ARCHIVE + REFINE ADMISSION PROTOCOL

负责人批准归档真实专项诊断和 CPU 复核，允许提出未来协议草案；未批准改变原合同、容差或生产代码。首次预检失败与后续未完成项目保持原状态；是否调整准入须理论研究员审查及新批准。


## DEC-043 — REFINE + RESUME PREFLIGHT

科研负责人批准前瞻性固定批次合同及仅 CPU 集成准备；旧合同和失败不变。当前仅完成部分 CPU 原型，生产入口及后续 GPU 使用均不可启动；新 GPU 须另行批准。


ROUND-043 续执行沿用已批准 DEC-043，无新决策；新合同生产链已 CPU 集成，所有真实 GPU 条件仍 PENDING，等待独立审核和单独授权。


## DEC-045 — ARCHIVE + IMPLEMENT TRAINING

负责人批准归档实际第二次 GPU 预检及仅 CPU 训练入口集成；预检完成不构成独立审查或正式训练批准。旧失败和原候选锁保留，正式训练需真实独立审核和新授权。


ROUND-045 有限收尾继续使用既有 DEC-045；理论研究员接受历史 GPU 预检限定证据，新训练入口 v9 仍待最终独立审核及单独资源授权。


## DEC-046 — IMPLEMENT + EXECUTE TRAINING

负责人认可针对 c497b487b6fa336827a76cb834416ae5411161c5 的理论独立审核，并批准单 RTX4090、GPU 1800 秒 / CPU 5400 秒、A2/B2/B3 各 5 轮的固定训练。Codex 只归档审核与准备命令；负责人须亲自交互启动及确认，不授权正式验证评价。原候选锁不改。


## ROUND-047

DEC-047 — ARCHIVE + PREPARE EVALUATION：接受用户对训练归档及限额 CPU 工程准备的授权；三组训练审计见 EXP-035-INTEGRATION-007。终点与评价各需独立审核、独立人工确认及新的 GPU 资源授权；本轮不进行真实计算。


## ROUND-048

DEC-048 — CONTINUE + EXECUTE ENDPOINT：负责人认可限定范围独立源码审核，批准一次负责人交互启动的固定 GPU 终点准入，单 RTX 4090、GPU 600 秒、CPU 1200 秒及共享与空间条件；本次仅归档审核并准备入口，正式评价不在授权范围。


## ROUND-049

DEC-049 — ARCHIVE + PREPARE FINAL EVALUATION：负责人批准真实终点只读归档及 CPU 300 秒；10 项实际证据与锁、资源账本已核验，等待理论研究员独立审核及正式评价新授权。


## ROUND-050

DEC-050 — CONTINUE + EXECUTE FINAL EVALUATION：负责人认可真实终点证据独立审核并批准一次固定七组评价，由负责人交互启动；单 RTX4090，GPU 1800 秒，CPU 5400 秒及共享和磁盘条件。本次仅进行身份核验及审核归档。


## ROUND-051

DEC-051 — ARCHIVE + CONTINUE STRONG BASELINE：负责人批准 CPU 归档与统计复核，保留 B2 并披露 H-033 准确率条件未通过、H-034 数值条件通过以及 H-035 方向性结果；不改变原门槛，最终科学结论待独立审核。


## ROUND-052

DEC-052 — CONTINUE + REFINE：科研负责人认可 EXP-035 限定范围独立科学审核及 H-033 CONTRADICTED、H-034 SUPPORTED、H-035 方向性 SUPPORTED；保留 B0/B2，探索成熟结构剪枝与恢复组合。不能仅凭组合声明原创；本轮只有静态审查。


## ROUND-053

DEC-053 — IMPLEMENT + SCREEN（仅阶段 A）：负责人批准固定 B1、conv5 16/256 的有效 L1 与活动候选，CPU 600 秒、GPU 0。C1 与合成 C2 已进行 CPU 检查；生产入口尚未完成，阶段 A PARTIAL，阶段 B 未授权。


## ROUND-054

DEC-054 — REPAIR + INTEGRATE：负责人批准 900 秒 CPU、GPU 0；真实两阶段代码及 v4 CPU 15 项回归完成。真实 GPU 诊断、C2 和性能结果未执行，须独立审查及新授权。

## ROUND-055

DEC-055 REPAIR — TARGETED PATCH：限定 CPU 修复导入冲突、模型清单身份及 SOP 后状态保护；保留 ROUND-054 证据，未执行真实 GPU。

## ROUND-056

DEC-056 REPAIR — MINIMAL BUGFIX：将固定模型身份与训练 ID 分开，实际生产数据分支以合成替身连续测试。

## ROUND-057

DEC-057 IMPLEMENT + GPU OBJECT PREFLIGHT：接受有限范围入口独立审核；负责人单独交互启动固定对象准入；筛选未授权。

## ROUND-058

DEC-058 ARCHIVE + TARGETED DIAGNOSE：保存对象失败、C2 活动和静态身份；固定原失败批次专项诊断，不放宽合同，不自动筛选。

## ROUND-059

DEC-059 IMPLEMENT + LIMITED DIAGNOSE：接受限定范围独立审核及已披露局限，仅授权负责人交互启动固定原失败批次诊断一次；不授权筛选。

## ROUND-060

DEC-060 REFINE + RESUME OBJECT ADMISSION：保留原失败，固定事后前瞻性修订合同；当前仅部分工程，未达到对象准入启动条件。

## ROUND-060 续执行

DEC-060 续执行：原预算累计、原合同不变；部分 CPU 适配未达到 CPU_OBJECT_ENTRY_READY_PENDING_REVIEW。

## ROUND-061

DEC-061 REPAIR + STAGEWISE INTEGRATION：仅实现对象专用入口并完成限定范围CPU验收；筛选入口不在本轮，需后续独立决策。

## ROUND-062

DEC-062 REVIEW + RESUME OBJECT ADMISSION：接受附条件独立审核，补充直接身份拒绝复核通过，负责人交互启动一次对象准入；无筛选授权。

## ROUND-063

DEC-063 ARCHIVE + PREPARE SCREEN：保留对象锁待审核，完成原始证据归档及筛选入口限定CPU准备，不改变原科学性能门槛。

## ROUND-064

ROUND-064 / DEC-064 REVIEW + CONTINUE SCREEN：负责人认可理论研究员就固定提交 487b20192e23dc0d0a1b353bf230cc60386e8cc8 的两项限定范围独立审核；OBJECTS-002 完成且对象证据为 REVISED_OBJECT_PROTOCOL，OBJECTS-001 仍 FAILED，root cause NOT_ESTABLISHED。两份独立审核已归档并由真实 Real.verify 通过；固定五组 screen-001 为 PENDING，需负责人交互启动，获批准单卡 GPU 120 秒 / CPU 360 秒；本轮无 GPU、模型前向或真实图像标签读取。H-036 UNTESTED，v0.3.3，PD-TKD STOPPED。

## ROUND-065

ROUND-065 / DEC-065 CONTINUE + SCREEN CLOSURE：EXP-036-SCREEN-001 COMPLETED；真实5组4096训练来源样本结果及身份离线复核通过，C1/C2原数值门槛PASS，按既定顺序首选C2。H-036 UNTESTED；理论研究员拟在完整原始证据独立复核后作限定范围判定。C3仅为从固定C2开始的局部CE恢复静态提案，尚未获工程或训练授权。OBJECTS-001 FAILED、OBJECTS-002 COMPLETED，root cause NOT_ESTABLISHED；PD-TKD STOPPED，v0.3.3。
