# EXP-035-INTEGRATION-001：ROUND-036 CPU 工程集成

本轮 `PARTIAL`；EXP-035 原阶段 A 保持 BLOCKED，原状态、合同、失败证据和所有固定模型数据保留。科研负责人批准 DEC-036 和新增 CPU 上限 1800 秒，不批准 GPU、模型前向/反向、优化器更新、训练或真实验证评价。H-033/H-034/H-035 UNTESTED；理论 v0.3.3。

## 实际完成及证据

1. 实际哈希读取 U0、U2、A1、B1 及 train.npz，与固定身份全部一致。validation 和 diagnostic 哈希仅继承阶段 A 清单；未打开或读取它们的文件内容，未读取原始混合数据与官方测试集。见 identity_audit.json。
2. 固定独立集成合同 `74d0c10` 后，实现 Linux x86_64/aarch64 Landlock ABI 核验及读取白名单；新解释器载入运行时后、训练数据加载及 worker 创建前施加限制。独立 worker_probe 的真实 train.npz DataLoader 使用 4 个 PyTorch worker，各返回 4 个真实训练样本及 [3,32,32] 形状的增强结果。主进程与每个 worker 对 validation、diagnostic、5 个原混合批次和 test_batch 的 8 个打开探针均得到 errno 13；探针未读取受保护内容。实际 PID、worker ID、样本 ID、白名单与每条拒绝见 worker_probe.json。
3. 白名单包含 train.npz、必要运行时目录 `/opt/conda`、`/usr`、`/lib`、`/lib64`、`/dev`、`/proc`、Python site-packages 及专用临时目录，未将科研根目录、原始数据目录或 HOME 作为读取白名单。Landlock 此实现仅限制文件读取和目录枚举，不是写入防护，也不限制未受约束的同 UID 其他进程。其在独立测试入口有效，不等于正式训练入口及 CUDA/CuPy、PyTorch 全路径已验证。
4. 首次受限 worker 测试因临时目录未在白名单中导致多进程共享文件描述符失败，进程被停止，完整错误保留 worker_probe_001_failure.log；增加专用临时目录及测试超时后复测通过。CPU 失败过程未完整计量。
5. 固定 epoch 采样和 2000 次、9 项配对 Bootstrap 计算以明确的合成 ID/指标进行测试；标签不匹配拒绝。合成测试不是对象级科研证据。train_engine.py 和 eval_engine.py 是仅经静态语法检查的计算草稿，并未接入受控流程或运行；不得宣称完整实现、通过模型测试或可投入正式实验。

## 未完成及停止条件

独立 GPU 预检、正式训练、终点准入和正式评价的实际四阶段入口尚未完成；实际训练进程 Landlock 集成、真实 DataLoader 与训练对象联动、CUDA/CuPy 运行时权限、远程锁/人工授权、训练和评价的真实入口负面及合成正向测试、真正可恢复原子检查点与统一资源监督尚缺失。现有 ROUND-035/entry.py 为无条件拒绝的旧占位符，其拒绝不能算本轮真实入口覆盖。训练/评价草稿缺乏完整固定模型加载、保护和交付等机制，状态必须 BLOCKED，不自动启动后续计算。具体完整清单见 implementation_audit.json 和 gpu_checklist.json。

未重新生成数据，未修改固定检查点或历史原始结果；无 GPU 使用、真实模型前向/反向或优化器更新，无验证性能评价。过去数据访问偏差、EXP-026/029/030 等历史失败及 PD-TKD STOP 不变。新增 CPU 已测部分见 resource_ledger.json；失败的 worker、导入、脚本工具和 Git 等没有统一累计，不能将部分计量视为完整 CPU 总量。

要完成后续工程，需先完成四阶段可执行入口和真实数据读取隔离的闭环，绑定证据、远程身份、用户交互授权、对象级检查、恢复、预算及输出路径，随后对实际入口开展合成正负向测试；再经理论审查和单独批准 GPU 预检。预检不得自动视为训练或评价授权。
