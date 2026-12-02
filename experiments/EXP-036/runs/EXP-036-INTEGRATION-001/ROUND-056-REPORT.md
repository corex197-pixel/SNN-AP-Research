# ROUND-056 — EXP-036 worker 最小修复

起点 6d1443fe1052a23a07666021bf55db497bfc1f3b，DEC-056，未新增科学实验。

原问题使用合成列表传给真实 fixed_identity.check 复现，得到 TypeError: list indices must be integers or slices, not str；真实异常记录见 round056_type_error.json。worker 将身份字典固定命名为 fixed_models，将 45000 个训练 ID 命名为 train_ids，check 接收原身份字典。其余科学协议不变。

实际生产 worker.run 非 synthetic_data 分支的连续控制流在合成替身下执行：ID 顺序校验、真实确定性适配器、真实清单校验、到合成 workload 调用。错误类型、错误 ID 和错误清单均拒绝；未生成真实候选锁。GPU 查询、受限环境、加载数据和工作负载均为替身，此项不证明真实 GPU 工作负载执行或隔离；其他既有 Landlock 合成回归保持。

v6 21/21 和 v7 21/21 通过，v7 增加错误类型负面检查；两轮分别计量 CPU 23.025148 和 23.331348 秒。其他开销未完整计量。无 GPU、真实前向、真实图像、训练或真实性能筛选。原对象合同 SHA 1694f9ee22594feaf5fb6b5d41df313fb530cdee3d35ee8ddf915ffd6411a73d；C1 SHA 3d99b1e2006c3abcf8339218bc6233930f7f004e4e82850749b363a2e3a9462b；v7 源码清单 e35b5412e71841d3867d44c6f5ab51b09035a9fc477a0560640c7ad654fa40e1；v7 CPU 证据 8838fce13f0ef98f71854c90c6065657d929dd5880f5e4972c95f84ec41b2eef。

H-036 UNTESTED，PD-TKD STOPPED，v0.3.3。独立审核和对象阶段单独授权仍待进行，未创建真实通过审核文件。
