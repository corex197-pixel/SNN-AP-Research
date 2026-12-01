# EXP-035-INTEGRATION-002：ROUND-037 集成进展

本轮 `PARTIAL`；EXP-035 仍 `BLOCKED`。用户批准 DEC-037、追加 CPU≤1800 秒，不批准 GPU、真实模型前向/反向、优化器更新、训练或验证性能评价。原阶段 A 和 ROUND-036 失败/部分完成记录保持不变。科研假设 H-033/H-034/H-035 UNTESTED。

## 已完成的 CPU 工作

- [model_loader.py](../../../ROUND-037/model_loader.py) 对 A0/U0、A1、B0/U2、B1 四个固定模型进行实际 SHA256、父对象和结构核查。四个模型已在 CPU 真实构造并加载，未运行前向；A1/B1 各 19,839,844 参数、fc1 16384→1024、fc2 1024→100。见 model_loading_cpu_audit.json。
- 训练数据文件按原 45,000 条全局 ID 顺序与固定划分一致；五个 epoch 的 44,800 使用、200 丢弃、175 batch 和原采样/worker 种子按实际 ID 计算并记录哈希。没有读取验证或诊断数据内容。
- 受控读取策略接入 `entry.run_entry` 的合成证据和授权上下文，随后在同一进程施加 Landlock 并运行真实 train.npz DataLoader；4 个真实 PyTorch worker 实际返回 16 张训练数据及增强张量，主进程及每个 worker 对 validation、diagnostic、5 个混合训练批次及 test_batch 的全部打开尝试均被拒绝。具体 PID、ID、路径、白名单见 dispatcher_worker.json。该测试使用合成授权上下文，并非生产 RealContext 的真实入口测试；未测试 CUDA/CuPy。Landlock 只管读取和目录枚举，不是写入防护。
- 阶段调度同一函数上以合成上下文执行 33 个拒绝情景和 4 个替身放行，拒绝时无隔离或执行调用；缺少受保护数据路径的实际生产入口负面测试不能由此替代。四阶段真实 CLI 在无审核提交的场景退出码 2，但仅验证这一拒绝条件。见 entry_synthetic_test.json、production_entry_noauth.json。
- 实现实验目录内的独占原子检查点文件操作、哈希及恢复原语；以合成张量验证磁盘重载、已有文件拒绝和路径穿越拒绝。真实模型、优化器、调度器、AMP 和 RNG 恢复后的下一步更新未经测试。见 checkpoint_cpu_test.json。
- 已适配训练和评价计算函数、端点模型加载、固定配对统计和预算账本原语；这些代码没有通过真实模型计算测试，亦没有完成四阶段生产入口的联动。静态检查不能替代完整实现验收。

## 关键未完成事项

[entry.py](../../../ROUND-037/entry.py) 的生产 `RealContext.establish_isolation` 和 `execute` 仍明确抛出错误，实际四阶段工作负载没有接通；它的合成替身放行不得描述成生产路径通过。真实独立预检、正式训练、终点准入和正式评价路径、训练评价准入证据的具体数值语义校验、验证数据受权后加载、完整远程和人工启动证据、自动资源监督及停止后恢复流程、真实入口的全部负面和正向测试仍缺失。不得启用正式执行。本轮部分的 `train_stage.py` 及计算函数属于未接通、未真实验证的实现候选；不能将其视作完整训练程序。

`resource_guard.py` 只提供进程内账本原语，没有独立监督进程与完整进程树实时 CPU 统计；在 watchdog 中断和重启时的跨进程预算审计尚未完成。写入路径保护仅覆盖新检查点辅助函数，历史目录整体保护及所有输出路径尚未验证。实际 CUDA/CuPy 路径、AMP 溢出、对象前向等价、真实模型恢复下一步更新、尾批和 SOP 的 GPU 证据均 PENDING；需要未来用户单独批准后才可进行 GPU 预检。预检不得自动授权训练或正式评价。

两次调度器 worker 测试遇历史同名 `entry` 与 `worker_probe` 模块导入冲突，已分别保留 dispatcher_worker_001_failure.log、dispatcher_worker_002_failure.log，并通过明确导入修复后重测。固定模型和三个数据分割文件未重新生成，未修改历史结果、候选锁或理论。GPU、真实模型前向/反向、优化器更新、正式训练和验证性能评价均为零。只测量部分 CPU，含导入、失败子进程和 Git 的总额无法精确给出，见 resource_ledger.json。
