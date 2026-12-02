# ROUND-055 — EXP-036 定向修复报告

起始提交 467d4b47ae005edea16b4bb264c64e46415b2c78；DEC-055；继承 EXP-036，不新增科学实验。

原生产顺序先解析 ROUND-054/metrics.py，再由 ROUND-040/diagnostic.py 导入 compare，真实 CPU 复现 ImportError，保存在 round055_import_conflict.json。新 deterministic_data.py 直接使用 controlled_data.transform(False)，保留 CHW 图像转换、标签和原 ID；三个合成样本与历史 EvalTrain 逐元素相同（非位置 ID）。历史代码未修改。

新 fixed_identity.py 对 EXP-035 七组清单先核验 SHA，再比较 B0/B1/B2 完整条目及 B0/B1 加载器路径、哈希；实际 B2 使用已核验清单。篡改清单被拒绝。原清单 SHA b97d0050415160a42ad22e8240c73f0d43f7d03c409bb413258554f339c49871；C1 保持 3d99b1e2006c3abcf8339218bc6233930f7f004e4e82850749b363a2e3a9462b。

对象工作负载增加 B1 活动统计前后的持久状态检查、C1/C2 的 SOP 后候选与 B1 状态核验。合成模型检查验证状态改变时拒绝。运行时记录参数 dtype、实际神经元后端、autocast、TF32、benchmark 和禁止手动稀疏更新；真实运行仍待执行。

v5 合成 CPU 回归 20/20 通过，含原入口适用回归与真实导入、适配器、清单及 SOP 后状态测试；实际 Landlock 和四个 worker 使用合成数据，GPU、人工授权、远程和模型计算边界为替身，不代表真实对象准入通过。原 v1—v4 证据未覆盖；无筛选锁。CPU 已计量 22.643717 秒，其他开销不完整；限制见 round055_resource_ledger.json。对象和筛选均未运行，H-036 UNTESTED，PD-TKD STOPPED，v0.3.3。未访问真实图像，未使用 GPU 或执行真实模型前向/反向、训练或优化器更新。

源码清单 SHA256 e58619dbda17f5ae85fdbdf68ba09f25034f3a65002cbc88cdfc7b14208191a4；CPU 证据 a8244c05b2e583e735bd2cfbcc07ea364fabc3960a0551b8a89ef8af6376ef7d；原对象合同 1694f9ee22594feaf5fb6b5d41df313fb530cdee3d35ee8ddf915ffd6411a73d。入口独立审核及两阶段独立资源授权均待进行。
