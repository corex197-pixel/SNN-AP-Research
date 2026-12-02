# EXP-036 ROUND-058 失败归档与专项诊断准备

原始运行 f4866c7a4d582f89d15ded39ee7c559105a5f075，EXP-036-OBJECTS-001 FAILED：worker 在 C1 batch 1 报 ValueError；监督器 exit_code=1，timeout=null，GPU 墙钟 17.819749746005982 秒，CPU 已计量 44.922397 秒，轮询可能遗漏短进程。前一次 shared GPU unsuitable 拒绝仅依据负责人提供的记录披露；CPU 消耗未完整计量，不记作零。

原始授权、日志、隔离证据、逐批记录、活动记录、候选清单和资源账本保留原样，逐文件哈希见 cpu_static_audit.json 的 raw_files。72 MiB C2.pth 留在服务器，未提交 Git。因第二批异常中断，worker_result.json 和 candidate_screening_lock.json 均不存在；仅 check-01 数据隔离记录，不代表十项对象准入通过。

C1 batch 0：64 样本，Logits 误差及两处脉冲差异为零；batch 1：64 样本，finite/binary 为真，同批重复一致；逐时刻最大绝对误差 0.55828857421875，时间平均 0.1395721435546875，归一化分别 0.02691407044144449 和 0.006966459774920973；activation5 不同 3，activation_fc1 不同 4。原 1e-5 及零脉冲门槛未过。尚不能确定根因。

C2 的 512 固定 ID、8 个 64 批、256 项计数、分母 524288、活动分数及同分按 ID 排序经 CPU 复核；删除集合 [12, 32, 56, 57, 65, 71, 143, 158, 169, 211, 214, 218, 221, 223, 235, 237]。固定 C2 SHA256 102773611cc5608f3f80aaec8bc718d2e313191d5df9daf034126e2156c23ed1，物理参数 18754372；与 B1 的 68 个参数/buffer 状态切片一致。C1/C2 交集 [32, 56, 65, 211, 221]，Jaccard 0.18518518518518517。B0/B1/B2/C1 文件身份一致。C2 已构建不等于对象准入通过。

静态核对已安装 SpikingJelly 0.0.0.0.14：厂商 LIF tau=2、decay_input=True、threshold=1、reset=0；安装源码中充电为 v+(x-v)/tau、硬重置及 >= 门槛与预定参考递推在实数意义一致，实际 GPU 数值顺序须以真实运行记录为准，离线参考不冒充 CUDA 膜电位。

固定原第二批 64 个 ID 的专项合同 SHA256 6370301d1b0dc67690351db6973197a9cf422b1d96a64a7977e81ddc59cc19dc；源码清单 2ec1ea7d1264aecf4373c19f50889cc8e3b4f1fbec87844a286e039dccbc1b8b；合成 CPU 检查 0d29140c348d5fd8e1a69ff8c2f9c1dd5bf4a785dadb7596638c33a377df19a1，4/4 通过。入口只读核验失败账本及文件身份，通过独立监督、人工作业和复用原 train-only Landlock worker 设计；实际诊断、GPU、受限端到端链及资源开销均未经本轮执行或完整验证，需理论研究员独立审查及新的 GPU 授权。未运行真实前向，未读取真实图像或标签。60 秒 GPU/300 秒 CPU 仅是建议，成本未知；失败不自动重试。可选连续卷积对照尚未实现；若诊断结果不足则 INCONCLUSIVE，不能自行扩展。

CPU 已计量静态审计 2.279597 秒，合成测试自进程极少；导入、子进程、哈希、Git 和其他开销未完整计量。原合同和 C1 未改，H-036 UNTESTED，PD-TKD STOPPED，理论 v0.3.3。首次失败记录不可事后追认。
