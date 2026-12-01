# EXP-035-INTEGRATION-004：预检覆盖缺口修正

DEC-039 已由用户批准；本轮仅修复指定覆盖缺口。状态 `CPU_TARGETED_PATCH_READY_PENDING_REVIEW`，EXP-035 整体仍 `BLOCKED`。H-033/H-034/H-035 保持 UNTESTED。未执行真实 GPU、模型前向/反向、优化器更新、正式训练或验证集性能评价。

## 修复及证据

- **磁盘 RNG**：`recovery_utils.py` 处理 Python、NumPy、Torch 及 CUDA RNG；真实预检的恢复分支使用 `reloaded['rng']`，并比较保存前与磁盘重载状态、恢复后状态和两分支最终 RNG。CPU 合成测试只验证 Python/NumPy/CPU Torch 磁盘状态及后续随机数一致；CUDA 状态及真实模型下一步比较仍 PENDING。
- **调度器**：真实预检在第一步更新后推进 scheduler，断言保存时 `last_epoch=1` 且学习率非初始；磁盘恢复后校验 scheduler 和 optimizer 状态，两分支第二步后再次推进并逐元素比较。CPU 测试使用真实 CPU scheduler 和合成参数，不调用 optimizer.step，验证保存第 1 步及继续第 2 步一致。
- **AMP 溢出**：独立临时标量、优化器与 scaler 的未来 GPU 检查注入非有限梯度，要求梯度非有限、参数不变、scale 精确乘 backoff、尝试 1 次/成功 0 次/跳步 1 次。CPU 测试只验证判定函数和错误缩放拒绝；真实 GradScaler GPU 检查 PENDING。
- **状态与输入**：A2/B2 首步及连续/恢复分支第二步都检查非 fc2 持久状态，三个组每一步检查阈值；B3 首步检查 BN running mean 适应。训练来源前 256 条在 DataLoader 前设置 Python/NumPy/Torch seed 12450 和 worker generator 99912451，GPU 运行时记录 ID、标签与增强输入 SHA256，并复核重放输入。实际神经元后端、精度和峰值显存在 GPU 运行中记录，现均未测量。
- **隔离**：受限工作进程在施加 Landlock 前后检查操作系统线程仅 1 个且无受保护输入文件描述符，随后构造 DataLoader；CPU 回归实际四个 worker 对 8 个受保护路径全部被拒绝。CUDA/CuPy 后续创建的线程继承当前进程限制，但实际 GPU 运行时依赖尚需预检确认。
- **候选证据**：子进程仅能写 `provisional_preflight_evidence.json`，明确 `valid_training_admission=false`。监督器只有在子进程退出码 0、无超时、预算未超过、检查集合及对象/授权/资源账本一致时才绑定候选锁；候选仍为未授权训练、未同步、待独立审核和 `supervisor_process_exit_confirmation=PENDING_EXTERNAL_AUDIT`。外部还须核实监督进程自身正常退出，超时、失败及缺失证据不得作为有效训练准入。

原 512 个结构等价样本、3 对 2+1 尾批、容差及全部 12 项原检查未删；新合同额外增加第 13 项独立 AMP 溢出检查，继承关系及哈希见 `preflight_contract.json`。原 ROUND-038 证据未覆盖或更改。

## CPU 验收和限制

`targeted_cpu_tests.json` 中 5 类合成专项通过，包括磁盘 RNG、非初始 scheduler、溢出判定、冻结/阈值拒绝以及真实候选绑定函数对监督失败、超时、超额、缺检查和账本不一致的拒绝。合成候选没有授权训练。`cpu_entry_tests.json` 为生产监督器调用链的 17 项回归，正向替代仅用于远程、人工授权和 GPU 边界；仍使用真实受限子进程和真实训练 DataLoader。生产核验器已独立读取两类 CPU 证据并核验合同继承。

真实 GPU 对象测试没有执行，不能宣称 AMP 溢出、CUDA RNG、真实恢复下一步一致、CuPy 运行、最终候选锁或任何科研性能门槛通过。后续仍需理论研究员审查固定身份和合同，再由负责人另行授权 GPU 预检；即使 GPU 预检通过，也不能自动授权训练或评价。GPU 墙钟 600 秒、CPU 1200 秒仅为继承的未来预检建议，不保证实际够用。

未重建数据、未重新剪枝、未修改固定模型及历史证据。CPU 账本累计可测部分及其漏计范围见 `resource_ledger.json`；PD-TKD 保持 STOPPED。


## 真实远程无授权拒绝

真实生产监督器针对远程提交 `1f203857ec5bdd542503bbc953f9c98a902019b3` 完成身份、合同继承和两类 CPU 证据核验后，因无交互终端授权而按预期退出；未查询 GPU、未访问受保护数据或创建真实预检目录。见 `real_remote_noauth_test.json`。此测试绑定上述提交，后续结果元数据提交需要在未来实际启动前按其审核提交重新核验。
