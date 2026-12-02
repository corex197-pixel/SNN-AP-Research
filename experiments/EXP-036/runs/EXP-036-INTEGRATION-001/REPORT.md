# ROUND-054 EXP-036 两阶段入口 CPU 集成

状态：CPU_ENTRY_IMPLEMENTED_PENDING_INDEPENDENT_REVIEW；真实 GPU 对象准入与性能筛选均 PENDING。继承 ROUND-053 C1 原文件、分数、通道与合同；实际 C1 SHA256 未变化。独立对象合同 ROUND054-1 在代码与测试前提交，固定 512 张 D_cal、8×64、1e-5，和 84 张 [64,20] SOP 参考、4096 张 64×64 筛选及整数正确数阈值。

实际生产入口 `experiments/ROUND-054/supervisor.py` 分 objects/screen：验证固定源码、合同、配置、数据计划、C1/B0/B1/B2 文件、CPU 证据，核对真实独立审核、远程提交、一次性人工挑战、RTX4090 和累计资源；子进程受 token 控制。对象阶段只读 train.npz，在真实 Landlock 后映射原始 ID、使用 EvalTrain 的 transform(False)，产生真实活动分数与 C2，执行 C1/C2 门控、脉冲、重复性/reset、参数切片及实际 SOP 参考；每批差异先保存再作门槛判断。监督器成功后只形成等待独立审核的候选筛选锁。筛选入口核验对象锁、10 项记录、C2 活动/固定身份、预算、隔离和真实独立审核后，重新隔离并按 B0/B1/B2/C1/C2、64×64 批进行样本加权评价；逐组先保存结果，五组完成才输出推进门槛。文件和模型历史路径不覆盖。

最终 CPU v4 15/15 通过：缺授权、远程头不匹配、五类身份篡改、缺对象或失败/合成记录、缺独立审核、直接 worker、预算冲突、既有输出保护、监督失败、非位置 ID 映射、整数门槛；objects/screen 均经真实监督器与真实 Landlock worker，四个 worker 各拒绝 8 个路径。真实计算、审核、远程及人工输入使用明确合成替身；未产生真实候选锁。v1/v2/v3 与各运行记录均保留。先前训练、预检、C1 文件和验证数据不改写。

真实 GPU、真实模型前向、真实数据的数值等价、SOP、C2 和筛选均未执行，CPU 测试不能证明 GPU 成功；理论独立源码审核和两次真实人工授权仍是必要条件。SOP 参考、对象比较和完整工作负载在共享 GPU 下的耗时未测，300/900 总预算充分性未知。source_manifest_v4.json 覆盖实际生产调用链和继承依赖；ENTRY_REVIEW_REQUIREMENTS.md 给出两阶段格式。H-036 UNTESTED，原假设结论不变，理论 v0.3.3，PD-TKD STOPPED。
