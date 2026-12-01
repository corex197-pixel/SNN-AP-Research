# ROUND-047：训练归档及终点、评价入口准备

EXP-035-TRAIN-001 的真实训练与检查点只读审计见 TRAINING_AUDIT_REPORT.md、training_audit.json、endpoint_state_audit.json 和 recovery_completeness_audit.json。A2/B2/B3 各完成 5 轮及 875 次成功更新，AMP 跳步和手动稀疏更新均为零；15 个恢复检查点及 3 个第 5 轮推理模型的身份与状态核查通过。固定父模型保护、冻结及阈值检查和数据隔离记录见原始审计。验证性能尚未测量。

本次实现的生产路径是 supervisor.py → 独立源码审核、远程身份及交互授权 → worker.py 的 Landlock 进程隔离 → endpoint.py 或 evaluate.py。固定第 5 轮终点检查与正式评价分阶段、分资源账本和独立人工授权；终点候选锁须监督成功、同步及独立审查后才可用于后续评价。评价工作负载对七组固定模型执行同样的 64+20 固定验证划分、逐样本记录、配对统计和固定成本测量。真实 GPU、真实前向和验证评价本轮均未执行，故代码的真实 GPU 对象结果仍 PENDING，不应将合成测试当成实际准入。

最终 CPU 回归 entry_cpu_tests_v6.json：16/16 通过。测试包括缺失或篡改对象、缺少人工授权、直接 worker、历史账本冲突、缺少终点证据、合成证据拒绝、统计、精度，以及通过真实监督器和受限 worker 的两阶段合成正向路径；两阶段各有 4 个 DataLoader worker，拒绝 8 个受保护路径。审核、人工输入、GPU 边界和计算在正向测试中为显式替身，并非真实评价。验证文件身份负面测试触发的 PermissionError 是对合成文件故意篡改后的预期拒绝；保留 v1–v6 结果，不覆盖先前测试。

主要局限：无法由 CPU 合成测试证明未来 GPU 运算或真实检查点前向正确；训练采样完整顺序仅有哈希、丢弃样本和种子记录，不能凭此重建全部逐样本顺序；训练时长为一次顺序运行，不支持跨种子或跨环境结论。CPU 资源只具有部分计量，见 resource_ledger.json。EXP-035 仍 BLOCKED，H-033/H-034/H-035 为 UNTESTED，理论 v0.3.3，PD-TKD STOPPED。原失败预检及全部历史锁、数据和模型保持不变。
