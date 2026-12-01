# ROUND-039：EXP-035 定向预检覆盖修正

用户批准 DEC-039 REPAIR — TARGETED COVERAGE PATCH；继承 ROUND-038 固定模型、数据、样本、容差及预检合同，仅修复磁盘 RNG、非初始调度器、独立 AMP 溢出、逐步骤冻结与阈值、固定输入随机控制、线程/文件描述符隔离和监督成功状态绑定。新独立合同位于 `experiments/EXP-035/runs/EXP-035-INTEGRATION-004/preflight_contract.json`，保留原合同全部检查并增加溢出检查。

追加 CPU 上限 600 秒；GPU、真实模型前向/反向、优化器更新、训练及验证性能评价均不批准。合成 CPU 专项和真实生产链 CPU 回归后提交并停止，等待理论审查与独立 GPU 预检授权；不自动启动下一阶段。详细实现、证据及限制见 `experiments/EXP-035/runs/EXP-035-INTEGRATION-004/REPORT.md`。
