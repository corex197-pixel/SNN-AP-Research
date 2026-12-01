# ROUND-045 有限收尾：运行配置、临时状态与资源记录

继续已批准 DEC-045，不新增科研决策或性能实验。理论研究员接受 EXP-035-PREFLIGHT-002 在实际对象及测试范围内的证据，但修正后的正式训练入口仍等待最终独立审核；原候选锁和全部历史原始记录未改，EXP-035 整体未完成，H-033/H-034/H-035 UNTESTED、理论 v0.3.3、PD-TKD STOPPED。

## 实际训练路径修改

- `worker.py` 在 Landlock 建立和真实数据加载器隔离检查后、进入训练 backend 前调用 `runtime.configure_runtime()`：CPU 线程 2、cuDNN 和 matmul TF32 关闭、cuDNN benchmark 关闭；保留原 CUDA autocast AMP，不新增确定性算法限制。实际配置写入 worker_isolation.json。训练模型加载后，每组记录实际参数 dtype 与 SparseNeuron 后端；这些为未来运行时记录，本轮不能声称真实 GPU 已验证。
- `training.py` 在每次正常训练更新后的 `functional.reset_net(model)` 紧接执行 `clear_ephemeral(model)`，仅将各 SparseBN 的 `pre_norm_input` 置 None，不修改参数、BN 持久状态、阈值或训练公式；所有组使用同一规则。
- `train_stage.py` 在各组 `fit_group` 前后记录 UTC 时间和可取得的选定 GPU 总利用率、显存占用/剩余。设备查询失败时记录 unavailable；总利用率包含本实验，不能据此推断其他用户的竞争。开始和结束快照位于 `fit_group` 外，H-034 原先固定的完整组内训练计时边界不变。保留数据等待、训练计算、检查点写入和其他开销。
- `supervisor.py` 检查训练输出文件系统至少 3 GiB 可用，并在进入 GPU 检查后、创建真实训练记录之前再次检查；不足即拒绝。候选锁与预检源码未修改。

## 测试结果与异常

新的 `training_entry_cpu_tests_v9.json` 的 14 项均通过：真实受限 worker 的合成计算边界记录线程数 2、两个 TF32 均关闭、benchmark 关闭；通过实际 worker 模块身份确认加载 ROUND-045 训练引擎。合成 SparseBN 实例清理前后所有参数和持久 state_dict 逐元素一致，测试 AST 证明实际训练循环在 reset 后紧接调用该函数；无模型前向。3 GiB 以下拒绝、等于 3 GiB 接受；GPU 负载快照只通过替身输出测试，没有调用 GPU。监督、人工授权缺失、模型/源码/数据身份、历史账本、直接 worker、真实四 DataLoader worker 隔离及合成路径不创建真实锁等回归通过。

前一次 `training_entry_cpu_tests_v8.json` 中两个新测试失败：测试进程导入旧 ROUND-037 同名训练模块，另一个测试没有加入所需数据模块搜索路径。v8 实际结果和测试目录均已保留；v9 测试按绝对路径核对真实 worker/训练源码后通过。两次测试均无真实 GPU、真实模型前向/反向、优化器更新或正式训练；timm 导入 FutureWarning 保留。

原 ROUND-045 已计 CPU 测试 177.580108 秒、只读核验 1.419253266 秒；v8 和 v9 测试分别计 28.463668 和 28.192433 秒，已计累计 235.655462266 秒，仍继承原 1200 秒上限。额外命令、模块导入及短命/已回收后代未完全计量，累计值是已计部分而不是精确总 CPU 消耗；见 `finishing_cpu_resource_ledger.json`。未读取受保护数据内容。

## 身份与后续

- 生产源码清单 `training_source_manifest_v9.json` SHA256：`ad838763ef575f364861d6d7d3a65a57432aa5f8bf56eff33287d140b57e0649`。
- 实际 CPU 测试 `training_entry_cpu_tests_v9.json` SHA256：`09c2b7b44722d7a84a115fd0fbc45847308467059f631f10af8002a23efa3de1`。
- 原候选锁 SHA256 保持 `9170eb99829aeed0f43aad9d1563144c3cb104d426cc051d4ea14e324ff5e522`。

更新后的独立审核记录要求见 REVIEW_REQUIREMENTS.md 的 v9 补充；`independent_training_review.json` 当前不存在。未来训练入口必须由理论研究员审核固定源码与证据后，由科研负责人单独批准 GPU/CPU 预算并亲自在交互终端确认。真实 GPU 训练与终点评价均未执行。
