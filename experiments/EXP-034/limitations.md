- EXP-033 training physically loaded held-out validation records into memory. User accepted this deviation for a later exploratory evaluation; original strict protocol validity remains NOT_ESTABLISHED.
- Stage A contains no real validation image/label reads, no real validation loader, and no model performance evaluation. All negative-entry tests use controlled synthetic contexts and spies.
- Evaluation source has not been run against the fixed 4500 validation images; real output, performance, statistical results and budget adequacy remain unknown.
- Source checks deliberately omit opening CIFAR data batch files in phase A; their preexisting fixed hashes are rechecked only after the separate human evaluation authorization.
- CPU accounting is incomplete; the preparation reserve is not measured CPU time. Historical snapshot comparison covers the period stated in its audit, not the whole conversation.
- Candidate lock awaits independent review and human start authorization; it must not be mistaken for an already granted evaluation approval.
- The protocol evaluates a single training seed; paired sample bootstrap is not evidence of cross-seed stability. SOP is theoretical operation count, not measured energy.


## 阶段 B 更新
- 阶段 A 时“尚未评价／等待授权”的表述为历史状态；阶段 B 已经由用户交互授权并完成一次探索性评价。
- 固定配置及源码规定 FP32、AMP/TF32 关闭；未另行采集实际后端设置遥测。阶段 B 缺少全历史目录的运行前快照，因此无法证明所有历史文件阶段 B 前后逐个不变；固定模型和原锁已核验。
- CPU 为不完整计量，120 秒预留不是测量值；单种子配对样本 bootstrap、未校正多重比较不能替代独立训练种子验证。
- 先前远程超时及 timm FutureWarning 均保留；原严格数据访问偏差及 EXP-033 锁覆盖缺陷不因本评价消除。
