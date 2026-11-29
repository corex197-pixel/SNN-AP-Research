# EXP-031：CPU 优化器恢复诊断与最小修复

## 状态和边界

ROUND-029 / DEC-029；CPU 工程诊断 **COMPLETED**，E1–E8 在本次 CPU 范围内满足。代码在 `experiments/ROUND-029/`，主诊断代码提交 `9adef89c3428412ce4ba68262695b114548be034`；附加真实自动求导验证代码提交 `4bf5c1ff1225d8137429e33253908f69ef9bb393`。实验不涉及正式模型训练或正式验证集、官方测试集，不生成候选准入锁。EXP-029 仍为 `PARTIAL / INVALID_EVIDENCE`，EXP-030 仍为 `PREFLIGHT_FAILED / BLOCKED`，H-030/H-031/H-032 为 UNTESTED，PD-TKD 保持 SUSPENDED_PENDING_ENGINEERING_REVIEW。原合同 SHA-256 保持 `bc4cb33dd5dc63635dd1b65d54ef7d0add994bf685fd3df548a0168f9bee4139`，未改变 95 项要求或 D08 容差。

## 服务器 CPU 真实复现

在 UniSparse 虚拟环境、Python 3.11.9、PyTorch `2.4.1+cu118`、`CUDA_VISIBLE_DEVICES=''` 下，使用相同的人工参数、两次梯度和 SGD（lr=.01、momentum=.9、weight_decay=0、dampening=0、nesterov=false）：

| 恢复方式 | 动量共享存储 | 原分支更新污染恢复动量 | 两分支最终参数最大差 |
|---|---|---|---:|
| 直接加载同一 state_dict | 是 | 是 | 0.036900000000000155 |
| deepcopy 后加载 | 否 | 否 | 0 |
| torch.save 后实际从磁盘 torch.load | 否 | 否 | 0 |

逐模式的指针、偏移、类型、形状、前后参数与动量见 `cpu_alias_reproduction.json`、`optimizer_storage_audit.csv`。独立 SGD 数学参考最大误差不超过 `1.53e-16`（浮点误差），见 `sgd_analytic_reference.json`。指针只描述对应 CPU 进程在测试时的实际地址。

新增的 `optimizer_recovery.restore_from_trusted_disk` 从项目可信文件加载模型、优化器、调度器和 scaler，并检查模型及优化器与原分支不共享张量存储。`autograd_recovery.json` 另用 CPU 小线性模型和真实前向/自动求导确认：相同输入得到相同预测及梯度；原分支更新前后，恢复分支模型与优化器不变；两分支更新后模型、优化器、调度器和 scaler 完全相同。本轮不改写 ROUND-028 代码，新 helper 是供未来审查和集成的最小工程修复，并未对真实 GPU 路径完成验证。

## 既有 EXP-030 检查点分析

本次只读并通过历史清单校验五组 × 四个完整检查点的 SHA-256。所有 10 个分类读出张量的原始与恢复瞬间动量一致；连续及恢复分支最终保存的 10 个动量张量也一致，但最终参数不一致。这种现象与共享状态可能同时存在，但不足以确定因果。保存的最终动量相同时，用最终动量差直接解释参数差会留下非零残差；原始文件没有保存下一次实际梯度，未以初次梯度替代。原 GPU 设备指针和当时具体别名关系未记录，因此 **EXP-030 原 GPU 根因仍为 UNCONFIRMED**。逐张量差异及局限见 `historical_checkpoint_diagnosis.json`。

## 输出目录与入口

新增 `output_guard.py` 要求显式输出根目录，拒绝受保护 EXP-029/030、相对路径穿越及指向历史目录的符号链接，并对最终文件使用排他创建；测试全部通过，记录见 `output_path_tests.json`。其检查针对正常实验进程，未声明对恶意并发替换路径的竞态具有原子防护。两轮历史目录运行前后各 254 个文件或符号链接，文件哈希、大小和链接目标均一致，新增/删除/修改均为零，详见 `historical_directory_audit.json`。此防护为新代码，历史 `common.write` 保持原样，未来接入必须使用新接口，不能继续调用历史固定路径写函数。

实际 `formal_entry.py training` 和 `evaluation` CLI 均以 PermissionError 拒绝。原 `formal_entry.run` 仍接受调用者注入的授权、远程匹配值和证据读取器，不能作为独立认证边界；本轮未启用训练回调或建设完整认证系统。未来人工批准绑定项与真实远程查询要求见 `formal_entry_limitations.md`。

## 资源和未完成事项

GPU 0 秒；未初始化 CUDA。CPU 分段实测小计和其计量范围见 `resource_usage.csv`：包含运行前后文件哈希、主监督进程及自动求导导入后的 CPU 时间；部分准备、自动求导导入与报告生成未完整计量，因此小计不是全部 CPU 总量，无法给出精确累计值。主诊断进程墙钟约 7.83 秒。没有因为剩余预算开展 GPU 测试。

本轮只完成 CPU 工程诊断和隔离工具，不能追认 EXP-030 的 GPU 预检或证明实际 GPU 根因。后续是否接入新 helper、审查真实入口认证、重新验证 GPU 路径，均需理论研究员审查并依据后续授权执行。
