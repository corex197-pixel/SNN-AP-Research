# 文献：初步风险排查，未完成系统查重

- Bu, Shi, Yu (NeurIPS 2025), [Activity Pruning for Efficient Spiking Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fa12d67b5939c37ea8a4659c31a08d2c-Abstract-Conference.html).
- Han, Srinivasan, Roy (CVPR 2020), [RMP-SNN](https://arxiv.org/abs/2003.01811).
- Hao, Bu, Ding, Huang, Yu (AAAI 2023), [Reducing ANN-SNN Conversion Error through Residual Membrane Potential](https://arxiv.org/abs/2302.02091).
- Shi, Ding, Hao, Yu (ICLR 2024), [Towards Energy Efficient Spiking Neural Networks](https://proceedings.iclr.cc/paper_files/paper/2024/hash/dd3c889922df2112a5b1769e3c19e28e-Abstract-Conference.html).

残余膜电位、软重置及相关误差已有文献；不宣称原创性。


ROUND-007 初步创新性风险排查，非系统查重：

- Wang et al., [Adaptive Calibration: A Unified Conversion Framework of Spiking Neural Network](https://arxiv.org/abs/2412.16219).
- Shi, Bu, Yu, [UniSparse: Combining Weight Pruning and Spike Sparsification in Spiking Neural Networks](https://proceedings.mlr.press/v306/shi26a.html), ICML 2026.
- [Optimizing the Energy Consumption of Spiking Neural Networks for Neuromorphic Applications](https://doi.org/10.3389/fnins.2020.00662), 2020.

## ROUND-009 相关工作与创新风险
- Thomas Louis et al., On Reducing Activity with Distillation and Regularization for Energy Efficient Spiking Neural Networks (2024), https://arxiv.org/abs/2406.18350
- Optimizing the Energy Consumption of Spiking Neural Networks for Neuromorphic Applications (2020), https://doi.org/10.3389/fnins.2020.00662
- Xinyu Shi et al., UniSparse: Combining Weight Pruning and Spike Sparsification in Spiking Neural Networks, ICML 2026, https://proceedings.mlr.press/v306/shi26a.html
知识蒸馏、活动正则化和SynOps优化已有研究；本方案是借鉴成熟思想的AT-LIF先导改进，独立学术创新性尚未证明。

## ROUND-010 BN相关工作与创新风险
- EagleEye: Fast Sub-Net Evaluation for Efficient Neural Network Pruning, ECCV 2020, https://arxiv.org/abs/2007.02491
- Wu and Johnson, Rethinking "Batch" in BatchNorm, 2021, https://arxiv.org/abs/2105.07576
- Membrane Potential Batch Normalization for Spiking Neural Networks, ICCV 2023, https://openaccess.thecvf.com/content/ICCV2023/html/Guo_Membrane_Potential_Batch_Normalization_for_Spiking_Neural_Networks_ICCV_2023_paper.html.
- A Free Lunch From ANN: Towards Efficient, Accurate Spiking Neural Networks Calibration, ICML 2021, https://proceedings.mlr.press/v139/li21d.html
普通BN统计重新校准已有相关研究，逐层候选方法尚未证明独立创新性。

## ROUND-011 相关工作和创新风险
- Learnable Surrogate Gradient for Direct Training Spiking Neural Networks, IJCAI 2023, https://ijcai.org/proceedings/2023/335
- SpQuant-SNN: ultra-low precision membrane potential with sparse activations unlock the potential of on-device spiking neural networks, 2024, https://doi.org/10.3389/fnins.2024.1440000
- Kook et al., Stabilizing Direct Training of Spiking Neural Networks: Membrane Potential Initialization and Threshold-robust Surrogate Gradient, 2025, https://arxiv.org/abs/2511.08708
- ELVIA analysis, https://elvia-atlas.org/atlas/cases/neurips2025-0028-activity-pruning-for-efficient-spiking-neural-networks.html ，为待独立审查的外部分析，不是同行评审论文；2026-11-27尝试读取时外部工具返回cache miss，未能独立核验其内容。可学习阈值、替代梯度及梯度路径已有研究；本轮尚未证明独立学术创新性。

## ROUND-012 梯度尺度相关工作与创新风险
- Esser et al., Learned Step Size Quantization, ICLR 2020, https://arxiv.org/abs/1902.08153
- Zenke and Vogels, The Remarkable Robustness of Surrogate Gradient Learning for Instilling Complex Function in Spiking Neural Networks, 2021, https://pmc.ncbi.nlm.nih.gov/articles/PMC7619566/
- Learnable Surrogate Gradient for Direct Training Spiking Neural Networks, IJCAI 2023, https://ijcai.org/proceedings/2023/335
- Kook et al., Stabilizing Direct Training of Spiking Neural Networks: Membrane Potential Initialization and Threshold-robust Surrogate Gradient, https://arxiv.org/abs/2511.08708
共享参数梯度缩放与替代梯度尺度已有研究，mean改sum本身不宣称独立创新。

## ROUND-013 existing work
SCA is prior structured spike-activity channel pruning and regeneration during training: https://proceedings.mlr.press/v235/li24bz.html . UniSparse combines weight pruning and spike sparsification: https://github.com/xyshi2000/UniSparse . Direct task-loss sensitivity and structural pruning are established ideas; EXP-014 does not claim invention. See BASELINE_CANDIDATES.md for verification and unknowns.

## ROUND-014
UniSparse [ICML 2026](https://proceedings.mlr.press/v306/shi26a.html) 的联合连接与脉冲稀疏是既有方法。C-DPSS [代码](https://github.com/JunLi0514/C-DPSS)包含动态稀疏结构；[SBC](https://arxiv.org/abs/2506.03996)为已有二阶后训练压缩研究。原始公式映射见 UNISPARSE_BASELINE.md；不得将这些既有思想单纯更名为创新。

## ROUND-015 相关工作与近似审查
[UniSparse ICML 2026](https://proceedings.mlr.press/v306/shi26a.html) 第7页明确使用初始结构常数近似动态连接/活动映射，以缓解正反馈；本轮仅验证这种既有近似与有效扇出在合成情形下的差别。[Optimizing the Energy Consumption of Spiking Neural Networks for Neuromorphic Applications](https://doi.org/10.3389/fnins.2020.00662) 和 [Backpropagation With Sparsity Regularization for Spiking Neural Network Learning](https://doi.org/10.3389/fnins.2022.760298) 体现既有 SNN 能耗及稀疏正则研究；[Unstructured Pruning Framework ICLR 2024](https://github.com/xyshi2000/Unstructured-Pruning) 已研究联合稀疏。不可将有效连接加权或联合稀疏直接宣称为首创。

ROUND-016 retains the author’s explicit initial-structure approximation; the pilot tests original UniSparse and does not establish novelty for effective fanout. Official CifarNet nonzero λ remains UNKNOWN after limited source audit.

ROUND-017 R69–R73 is symmetric two-order cost attribution (Shapley-style accounting), not a new pruning algorithm and not a causal estimate of training interventions; UniSparse's initial-structure approximation remains the author's explicit design.


## ROUND-018 references and novelty boundary
- https://doi.org/10.3389/fnins.2020.00662 — Optimizing the Energy Consumption of Spiking Neural Networks for Neuromorphic Applications.
- https://doi.org/10.3389/fnins.2022.760298 — Backpropagation With Sparsity Regularization for Spiking Neural Network Learning.
- https://ieeexplore.ieee.org/document/11132570/ — IEEE record; automated bibliographic inspection blocked by site verification.
- https://proceedings.mlr.press/v306/shi26a.html — UniSparse (Shi, Bu, Yu; ICML 2026).
Related SynOps/activity/weight-sparsity ideas exist. No first-discovery claim for normalized fanout weighting or convex combination.


## ROUND-020 PCGrad prior art
Yu et al., Gradient Surgery for Multi-Task Learning, NeurIPS 2020, https://arxiv.org/abs/2001.06782. Projection of conflicting gradients onto a constraint boundary is closely related to PCGrad; no novelty claim for the projection or orthogonality constraint.


## ROUND-021 exposure-aware weight pruning
UniSparse https://proceedings.mlr.press/v306/shi26a.html ; Spiking Activity Based Pruning https://proceedings.mlr.press/v235/li24bz.html ; Dynamic Joint Pruning https://ieeexplore.ieee.org/document/11132570/ (automated record inspection blocked by site); Unsupervised Adaptive Weight Pruning https://doi.org/10.3389/fnins.2020.598876 . Related activity-aware and dynamic joint pruning may overlap; no SEAWP novelty claim. Fixed-activity SOP identities do not establish training causality.


## ROUND-022 pruning prior work
Li et al. activity-based SNN pruning https://proceedings.mlr.press/v235/li24bz.html ; Molchanov et al. importance estimation https://research.nvidia.com/publication/2019-06_importance-estimation-neural-network-pruning ; Luo et al. ThiNet https://arxiv.org/abs/1707.06342 ; Ye et al. greedy selection https://proceedings.mlr.press/v119/ye20b.html . Greedy selection, linear readout decomposition, and exact task-loss scoring are not claimed as new; the formulation also applies to suitable ANNs.


## ROUND-023 structured pruning evidence
SCA: Li et al., ICML 2024, https://proceedings.mlr.press/v235/li24bz.html. C-DPSS: Li et al., Neurocomputing 2026, https://doi.org/10.1016/j.neucom.2026.134101 (ABSTRACT_ONLY). Gou et al., Frontiers 2025, https://doi.org/10.3389/fnins.2025.1545583. Yao et al., ICCV 2023, https://openaccess.thecvf.com/content/ICCV2023/html/Yao_Inherent_Redundancy_in_Spiking_Neural_Networks_ICCV_2023_paper.html. Full search record and risks: ../experiments/EXP-025/literature_search_log.md.


## ROUND-024 prior work and candidate
Spik4lite: Refactoring Neuromorphic Sparsity for Efficient Spiking Neural Networks on Commodity Edge Devices, ICML 2026, https://icml.cc/virtual/2026/poster/63522 ; repository https://github.com/yongzhishe/Spik4lite fixed commit 4d33fca2576680eb114744340df51e926aad2f2f, Apache-2.0 reported; environment, weights and reproduction UNKNOWN; UNDER_REVIEW. Conference page access failed during this audit.
Shi, Li and Ward-Cherrier, Spiking Brain Compression: Post-Training Second-order Compression for Spiking Neural Networks, arXiv:2506.03996 v3 (2026), https://arxiv.org/abs/2506.03996 ; task used name Optimal Spiking Brain Compression, but arXiv current title is as recorded here.
He, Zhang and Sun, Channel Pruning for Accelerating Very Deep Neural Networks, ICCV 2017, https://openaccess.thecvf.com/content_iccv_2017/html/He_Channel_Pruning_for_ICCV_2017_paper.html ; page access 403 in this session. Least-squares reconstruction and compensation are established prior art.

## ROUND-027 KD prior-work pointers
Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network (2015), https://arxiv.org/abs/1503.02531; Knowledge from the original network: restore a better pruned network with knowledge distillation, https://doi.org/10.1007/s40747-020-00248-y; Yu et al., Temporal Separation with Entropy Regularization for Knowledge Distillation in Spiking Neural Networks, CVPR 2025, https://openaccess.thecvf.com/content/CVPR2025/html/Yu_Temporal_Separation_with_Entropy_Regularization_for_Knowledge_Distillation_in_Spiking_CVPR_2025_paper.html; Efficient Logit-based Knowledge Distillation of Deep Spiking Neural Networks for Full-Range Timestep Deployment, ICML 2025, https://proceedings.mlr.press/v267/yu25y.html; Not All Timesteps Matter Equally: Selective Alignment Knowledge Distillation for Spiking Neural Networks, IJCAI 2026, https://ijcai.org/proceedings/2026/410. Temporal and nonuniform KD are prior art; novelty not established.

ROUND-027 source-access audit: the arXiv Hinton paper, PMLR ICML 2025 landing page, and IJCAI 2026 official proceedings entry were accessible. The supplied CVPR page returned HTTP 403 and the Springer DOI redirect failed in this environment; these two are retained as supplied bibliographic pointers, not independently checked full-text evidence. The IJCAI abstract describes selective timestep reweighting, so nonuniform temporal alignment itself cannot be claimed novel. No exhaustive novelty conclusion follows from these checks.


## ROUND-034 阶段 A

ROUND-034 理论研究员提示的待独立核验条目：SLAMP arXiv:2603.14946；SPEAR arXiv:2507.02945（提示与 SynOps 约束结构剪枝相关）；BASC arXiv:2608.19239。本轮未检索确认标题、贡献或优先权，具体重叠须由理论研究员继续审查；UniSparse、SCA、C-DPSS 见本文件及 BASELINE_CANDIDATES.md 的既有审查。不可直接声称多粒度、层间预算分配或选择性冻结为原创。


## ROUND-035 阶段 A

ROUND-035：用户转述理论研究员已核查 SPEAR arXiv:2507.02945（RL结构搜索和SynOps目标）、SLAMP arXiv:2603.14946（时间失真/层自适应权重稀疏）、BASC arXiv:2608.19239（时序量化及边界通道相关修正）；本阶段未自行重新检索，来源归属为用户提供的理论研究员审查。既有 L1、参数/SOP 预算和冻结不宣称原创。
