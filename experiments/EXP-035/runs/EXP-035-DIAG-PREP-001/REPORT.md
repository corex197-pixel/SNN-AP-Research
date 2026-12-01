# ROUND-040 / EXP-035 首次 GPU 预检失败归档

DEC-040 已由科研负责人批准。EXP-035 仍 BLOCKED，EXP-035-PREFLIGHT-001 为 PREFLIGHT_FAILED；H-033/H-034/H-035 UNTESTED，理论 v0.3.3 不变。代码 fe5ac60f3eaa66a04c247dd7aea9841c627e30df；人工交互授权和单 GPU UUID GPU-87b60eb0-0457-a0e2-2b3f-78cb0c68ceff 见原 preflight_authorization.json。原始运行目录 11 个文件和原 INTEGRATION-004 持久账本以 failure_evidence_manifest.json 绑定，完整原样纳入版本控制，未重新生成。

## 合同覆盖

| 原合同项目 | 实际证据与状态 |
|---|---|
| train_ids_order_and_worker_isolation | PASSED：check-01；主进程及四 worker 对 8 个受保护路径均 errno 13，前后单线程、未继承受保护 fd。不能由此推论所有其他时刻的访问情况。 |
| landlock_cuda_cupy_runtime | PASSED：check-02，受限子进程各见一个设备。 |
| four_fixed_models_and_structure | PASSED：check-03 对四对象加载及静态结构检查。 |
| A1_B1_gated_forward_and_retained_spikes | PASSED：check-04、05、06；各 512 训练来源样本，两个最大 logits 绝对误差均为 0，保留脉冲不一致均为 0。原逻辑未逐项独立验证所有 logits/spikes 的有限性，因而不能把零误差当成完整有限性证明。 |
| fp32_reset_tail_and_sop | FAILED / INCOMPLETE：A1 首 3 张的 3 对 2+1 归一化误差断言失败，SOP 后续部分未执行；异常前没有持久化误差，真实数值未知，不能重建或推断根因。 |
| A2_B2_fc2_optimizer_scope; B3_all_parameter_optimizer_scope; three_groups_amp_finite_gradients_and_steps; A2_B2_frozen_tensors; B3_BN_state_adapts_threshold_fixed; manual_penalty_calls_zero; disk_restore_all_optimizer_scheduler_scaler_rng_and_next_step_exact; isolated_amp_overflow_skip_and_scale | PENDING：代码位于失败断言之后，未触达。 |

6 个 check 文件包含结构等价的子记录，不能计作 13 项中 6 项通过。按运行日志与代码顺序推断更新路径未执行；没有独立完整更新计数文件。没有候选训练准入锁，原预检结束前固定模型保护检查未执行。现对 U0/U2/A1/B1 文件重新只读哈希，全部匹配历史清单，详见 fixed_object_audit.json；它不是运行前后成对证明。未经性能评价，结构等价不代表准确率优势。

## 资源和边界

原运行退出码 1、timeout null，GPU 墙钟 21.08683266909793 秒，已计 CPU 47.245605 秒；原资源上限 GPU 600 秒、CPU 1200 秒。CPU 计数包含监督进程及等待子进程，轮询可能遗漏短命或已回收后代，不是绝对精确值。原始持久账本未清零，剩余预检预算未转移。完整异常见原 preflight.log。

本轮新增 GPU 调用 0、真实模型前向/反向 0、优化器更新 0、训练 0；仅训练来源数据供隔离 DataLoader 测试，未读取验证、诊断、混合源或正式测试内容。CPU 专项集成 11/11，记录见 cpu_entry_tests.json；纯合成数值检查见 cpu_math_tests.json；只读对象哈希约 0.999 秒，集成测试进程及已等待子进程计 18.160212 秒（可能遗漏短命后代），合成数值检查仅计导入后约 0.0005 秒，未对所有独立命令/解释器导入及短命后代形成完整统一累计计数；因此不伪称精确总 CPU。新增已计部分远低于 600 秒，但实际总量只能按该统计局限理解。cpu_fixture_live_ledger.json 及 EXP-035-BATCH-DIAG-901 是纯 CPU 模拟，ledger 中 gpu_wall_seconds 是模拟监督的墙钟字段，不表示实际 GPU 使用。

## 专项诊断准备与限制

预先固定 diagnostic_contract.json：D0 重现原 A1 首三个训练 ID 的 3 对 2+1 定义及 1e-5；D1 同批次 reset 重复；D2 逐层钩子、脉冲不一致与监控前后输出一致；仅在固定门槛成立且未定位时 D3 对 A0/B0/B1 检查。记录原逐时间步及均值 logits、有限性、每样本误差、预测/正确性/margin、版本和精度、输入及模型身份。非有限值保留状态及原数组，终止受影响分析。任何首个观察差异并不自动证明原因。

独立监督器核验历史失败账本、原合同、固定模型及训练数据哈希、已审核的源文件清单和 CPU 证据，检查远程 HEAD、交互人工授权、独立预算及新账本；受限 worker 在读训练数据前设置 Landlock，检查主进程与四个 worker 拒绝访问受保护路径。诊断不生成正式训练准入锁。CPU 测试不等于真实 GPU 通过，生产诊断尚未运行，相关全部结果仍 PENDING；专项程序须经理论研究员独立审查并取得新的明确 GPU 授权，拟议上限 GPU 120 秒、CPU 600 秒。不得自动重新运行原预检或正式训练。
