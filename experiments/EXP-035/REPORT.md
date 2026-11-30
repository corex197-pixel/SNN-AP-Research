# EXP-035 阶段 A：数据准备与 CPU 候选

状态 `BLOCKED / A_PARTIAL`。用户明确批准 DEC-035 的 CPU 阶段 A；任务文本报告先前 DEC-034 已获负责人批准，此对话里先前批准原文未独立找到，故将其来源记为用户本轮提供的任务陈述，不覆盖历史提交。数据准备代码提交 `7992ea4`，CPU A1 代码 `0b9f6d3`，CPU 测试代码 `30c85ff`；独立准入合同预先提交 `b1eee85`。理论版本 v0.3.3；H-033/034/035 UNTESTED。

## 真实已完成

- 独立数据准备读取且哈希核对五个原 CIFAR 训练批次，无官方 test_batch。固定划分 SHA256 与原文件匹配，45000/4500/500 三集合 ID 唯一、两两不交、并集为 50000。每条样本的 uint8 图像字节、标签及 ID 与原始一致，写盘后重新加载全量逐条一致。三个文件共 154,052,244 字节，低于 1 GiB。路径、数量、哈希、各源文件身份见 data_preparation_manifest.json 和 data_integrity_audit.json。
- 在独立准备进程内每个数据分区抽 3 条，原始与新文件的相同 PIL/历史 transform 下的固定随机增强及确定性转换均逐元素一致。训练专用新 TrainDataset 另抽 3 条，返回 ID/标签、固定 RNG 增强与历史转换一致；抽样非对所有随机变换序列的穷举。
- U0/U2 第300轮和 B1 文件哈希与历史清单匹配。A1 从 U0 自身实际 `sparse_weight` 按 L1、神经元 ID 稳定排序删 1024 个，保存完整删除与保留 ID 于 A1_selection_manifest.json。A1 文件路径 `experiments/EXP-035/models/A1.pth`，SHA256 `5105f95524fa50e5a58b1d0b6ffbf64306ecda688ab4fed5a2a063e4642d8f92`；删除列表压缩 JSON SHA256 `65476b6e9b642c072efde49d01cf3a9058c5282db8da5c573cd78ca576117bfb`。实际 fc1 16384→1024、fc2 1024→100，参数 19,839,844，68 个持久状态张量与父切片/原值一致，下游模块引用正确；B1 同结构及其历史索引 CPU 复核通过，A1/B1 删除集合不相同。真实模型前向等价尚未测试，不得标记 GPU 对象准入通过。
- Linux Landlock ABI4 的独立受限子进程实际测试：train 文件可打开，validation、diagnostic 与混合原始批次均 errno 13；该测试只证明小型子进程内核策略有效。同 UID 的未受限父进程仍能读取这些文件；完整实际训练入口、所需运行时库和 worker 子进程尚未装入或证明正确隔离。用户命名空间 unshare 被系统拒绝，不能据此宣称完整正式训练隔离。
- 新训练专用数据集只引用 train.npz；train/evaluate 实际入口目前是安全拒绝占位符，两个入口分别以退出码 2 拒绝，未加载数据。它们不是完整训练/评价实现，不能将占位符拒绝测试声称为真实未来训练实现的完整负面测试。计划采样/尾批基础数值检查通过。见 cpu_test_results.json。

## 停止原因和待执行

完整真实训练/评价代码、真实训练进程操作系统隔离及 worker 继承、实际对象前向等价、AMP/梯度/冻结/优化器范围、真实磁盘恢复、终点锁、远程认证及用户授权均缺失，须保持 PENDING。按协议真实隔离未建立时停止正式运行准备，不能用 Python 白名单或 Landlock 原型替代。新的模型前向、反向、优化器更新、GPU、正式训练、验证性能评价均为 0；无新实验性能指标。未来 GPU预检须经新的明确资源批准，只在训练入口和隔离修复后，使用临时 A1/B1 逐对象检查、AMP/状态/恢复/尾批及完整入口拒绝测试，固定源、配置、合同、模型并远程锁，预检不能自动授权正式训练或评价。

数据准备段已测 CPU 4.892 s、其他脚本已测部分约 4.983 s；导入、若干子进程、Git/文本处理等没有完整计入，预算仍需按剩余保守范围处理，不能将已测数当准确累计。最初隔离探针因 `os.O_PATH` 缺失失败，记录在 data_access_isolation_probe_001_failure.json，修复后子进程探针通过；不删除异常。构建过程中有 timm FutureWarning。未单独追踪所有历史文件的写入行为，本轮 git 差异仅 EXP-035 与科研文档，历史锁/数据未改。

## 证据边界

DEC-033 和 PD-TKD STOP、EXP-026 INVALID、EXP-029 PARTIAL / INVALID_EVIDENCE、EXP-030 PREFLIGHT_FAILED / BLOCKED、EXP-033 历史原锁和物理访问偏差不变；EXP-034 仍为已披露偏差的探索性证据。不得据此宣称任何新方法已有效，不能将样本 Bootstrap 当跨种子证据。所有大文件仅存服务器；路径和哈希供独立审核。

## 受限真实加载器补充探针

在预加载 Python ZIP 编码模块后，Landlock 受限子进程成功实际构造 train-only 数据集（45000 条），其 fork 子进程继承隔离并无法打开 validation 文件（errno 13），见 landlock_loader_audit.json。该探针尚未运行训练入口、PyTorch DataLoader worker、真实增强或实际模型，不能解除正式运行阻塞。两次失败保留在 landlock_loader_probe_001_failure.json 和 landlock_loader_probe_002_failure.json：过窄白名单使运行时无法加载 `/opt/conda/lib/python3.11/encodings/cp437.py`；预加载后复测成功。探针的子进程 CPU 未完整计量。
