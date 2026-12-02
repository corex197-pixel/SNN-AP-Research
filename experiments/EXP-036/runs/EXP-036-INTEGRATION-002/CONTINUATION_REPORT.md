# ROUND-060 续执行报告 — PARTIAL

起始提交 3b057070a7cb305c08d57383b0d2f30fabac5a7f，新合同 SHA256 412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b 保持未变，历史诊断归档不重复运行。原对象 FAILED，原合同、C1、C2、原失败账本及原始文件经 continuation_fixed_identity.json 只读核验一致。

修复草稿中 ROUND-054/ROUND-060 同名 object_workload 与 core 的解析，使用显式路径加载；实际受限 worker 模块搜索顺序下导入测试通过。第二批独立算子与输入身份保存在专用不可覆盖文件，判定失败前先写出；保存首次及第二次候选计算的参考记录，后续批次不复用覆盖。此修复目前只经合成辅助函数测试，尚未真实运行对象计算。

worker.py 增加历史 C2、活动及候选清单逐文件哈希和活动排序验证，受限规则只为三文件开放读取、不授予整个历史目录；独立进程实际 Landlock ABI4 确认三个文件可读、原历史另一个文件与8个受保护数据路径均 errno13。Landlock 仅处理读取及目录枚举，不提供写隔离。测试进程退出时 torch atexit 尝试导入 tabulate 触发 PermissionError，进程退出码0，完整 stderr 保留于测试记录；不得忽略实际生产影响。

复用 ROUND-054 的实际 worker 控制流，以合成字节/计算替身及真实 Landlock、4个 worker 测试通过，结果明确标记 synthetic，无候选锁；授权控制通道合成正负测试通过，但未通过实际监督器调用。新增 evidence.py 对新合同/身份、逐项记录、隔离、部分结果和独立审查实施拒绝式校验，现仅做缺失与空证据负向测试，未接实际筛选入口，不能以此声称筛选验证完成。

最新版 v9 CPU 合成记录 11/11，包含真实生产模块解析、C2元数据错误拒绝、第二批落盘、实际受限 worker 替身和拒绝路径。完整源码清单 SHA256 f33ab4781f274e5c3bdb3eadab61de526773fae0c09d2ac3d7634e985e112471；测试证据 SHA256 502576e2ee1f6915ba98b64fa300ffcd3226f41aef9d9683ecf27071aa661e53。此次与原 ROUND-060 已计量 CPU 小计 123.757585 秒；导入、单独 Landlock、Git、shell及短进程等未完全计量，不能推算精确剩余。

**状态仍 PARTIAL，不可启动。** experiments/ROUND-060/object_workload.py:run 与 worker.py 入口明确以 ROUND060_INCOMPLETE 拒绝；supervisor.py:run 同样拒绝。确切缺口：复用 054 监督器的真实授权/预算/退出接线尚未实现；实际对象完整 required_checks 的 GPU 工作负载尚未端到端运行或用替身完整验证；成功后候选锁尚未由监督器生成；evidence.py 尚未与五组实际 screen 入口和远程独立审查绑定；缺失/篡改的完整证据正负集成回归尚未完成。不能发出真实 GPU 启动命令，不能将状态标为 CPU_OBJECT_ENTRY_READY_PENDING_REVIEW。

本次未使用 GPU、真实模型前向、反向、训练或真实数据图像/标签。未生成真实锁或独立审核通过记录。真实新对象 PENDING，筛选 BLOCKED，H-036 UNTESTED，PD-TKD STOPPED，理论 v0.3.3。
