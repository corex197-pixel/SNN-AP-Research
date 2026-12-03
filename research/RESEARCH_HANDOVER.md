# 科研交接：ROUND-033 断点

当前 DEC-033 为 STOP + REASSESS；当前固定 PD-TKD 候选停止推进，下一方向等待理论研究员重新审查及科研负责人授权。当前 Controlled Baseline 为 UniSparse 官方固定版本 b5b3da4fcd2e7abcd2c20c93d41cf63ef3201daa；理论版本 v0.3.3 不变。

详细证据、假设边界和负面结果见 [PD-TKD-CLOSURE.md](PD-TKD-CLOSURE.md)。理论研究员对 H-030/031/032 的限定结论为 CURRENT_EVIDENCE_AGAINST，仓库枚举映射为受限条件下 CONTRADICTED。EXP-034 COMPLETED，但仅是披露 EXP-033 训练期间物理访问验证记录偏差后的探索性证据；EXP-033 原严格协议有效性 NOT_ESTABLISHED。不可追认。

保留 EXP-026 INVALID、EXP-029 PARTIAL / INVALID_EVIDENCE、EXP-030 PREFLIGHT_FAILED / BLOCKED、EXP-031 CPU 诊断、EXP-032 GPU 工程准入、EXP-033 固定五组和原不完整评价锁、EXP-034 全部评价原始记录。EXP-028 F0 和 EXP-033 K0 为标准 CE 读出强对照；相同种子一致不代表跨种子稳定。

不得自动重训、搜索 KD 配置或新增 M7；不使用官方测试集。未来新实验需固定数据隔离、评价准入、独立审查和单独资源授权。


## ROUND-034 阶段 A

ROUND-034 阶段 A 已完成静态正面证据及可行性审查；DEC-034 仅提议，DEC-033 仍有效。U0/U2 epoch300 和历史 25/50/75 对象哈希匹配；尚未找到已锁定的 50% U0 A1 候选清单。现有 TrainFileOnly 物理读取混合验证记录，分割方案与新入口必须在另行授权后实现和验证。下一步等待理论研究员审查及负责人批准，不自动实验。见 STRUCTURED-COMPRESSION-REASSESSMENT.md 和 ROUND-034-NEXT-STAGE-PROPOSAL.md。


## ROUND-035 阶段 A

ROUND-035：EXP-035 三个隔离数据文件与 CPU A1 已生成，文件身份见 experiments/EXP-035；独立 Landlock 子进程试验可限制读取，但真实训练进程和工作线程尚未受验证，训练/评价入口目前仅拒绝占位，正式运行准备 BLOCKED。五组历史状态不变，新 H-033/034/035 UNTESTED；后续需完成真实入口/权限设计、独立审核和新授权。


## ROUND-036 工程集成

ROUND-036：独立受限 DataLoader 探针 4 worker 均拒绝 8 个受保护文件；采样和合成配对统计通过。真实四阶段入口、GPU CuPy 白名单、远程/人工授权锁、资源监督仍未集成；训练/评价计算仅草稿，EXP-035 保持 BLOCKED。见 runs/EXP-035-INTEGRATION-001/REPORT.md。


## ROUND-037 工程集成

ROUND-037 交付 EXP-035-INTEGRATION-002 PARTIAL：CPU 模型加载、合成准入和四 worker 受限训练数据测试通过，但实际入口 RealContext 的隔离及执行仍明确报错，训练/评价及终点预检尚未接通；不可启动 GPU 或正式实验。见 runs/EXP-035-INTEGRATION-002/REPORT.md。


## ROUND-038 预检入口

ROUND-038 EXP-035-INTEGRATION-003：GPU 预检监督器及隔离子进程 CPU 测试通过，真实 12 项对象检查均 PENDING；源身份、合同和证据见本轮目录。待理论研究员审核和负责人独立 GPU 授权；EXP-035 整体仍 BLOCKED，禁止自动训练/评价。


## ROUND-039 定向覆盖修复

ROUND-039 EXP-035-INTEGRATION-004：定向补丁和 CPU 回归已归档；恢复分支使用磁盘 RNG，调度器从非初始状态继续，溢出和保护检查待真实 GPU 验证；候选锁保留监督进程外部退出确认和独立审核要求。下一步等待理论研究员审核和负责人 GPU 预检授权，EXP-035 整体 BLOCKED。


## ROUND-040 交接

EXP-035-PREFLIGHT-001 失败原始证据与原持久账本已归档；尾批误差数值原先未保存、原因未知。D0—D3 固定诊断合同和 CPU 工程证据见 experiments/EXP-035/runs/EXP-035-DIAG-PREP-001/；真实 GPU 工作尚未运行，需审核固定代码身份并由负责人单独授权。EXP-035 BLOCKED；H-033/034/035 UNTESTED；DEC-033 停止 PD-TKD 仍有效。


## ROUND-042 交接

EXP-035-BATCH-DIAG-001 COMPLETED：首个已观察差异 conv3.conv，conv4.activation 样本 0 第四步一处脉冲翻转；根因未定。读取 DIAG-AUDIT-001/REPORT.md、D2_layers.csv、ADMISSION_DRAFT.md；原 1e-5 预检仍失败，EXP-035 BLOCKED。等待理论研究员审查与新批准，勿自动重新运行 GPU。


## ROUND-043 交接（PARTIAL）

新合同在 960c706 先固定；合成加权/SOP/有限性和历史证据绑定测试已保存。生产工作负载、监督/worker/候选锁及实际评价聚合接线与 CPU 回归未完成，不存在可用 GPU 预检启动命令。见 EXP-035-INTEGRATION-005/REPORT.md。EXP-035 BLOCKED；H-033/034/035 UNTESTED。


## ROUND-043 续执行交接

保留原 PARTIAL 记录；现已完成预检生产链 CPU 集成及 17 项回归和附加拒绝测试，见 EXP-035-INTEGRATION-005/continuation-007/REPORT.md。真实 GPU 尚未运行，EXP-035 BLOCKED。人工批准、独立审查和预算均不能由 CPU 结果替代。


## ROUND-045 交接

PRE-002 原始证据及对象级审核见 EXP-035-INTEGRATION-006/PREFLIGHT_AUDIT.md；训练入口和 CPU 证据见 TRAINING_ENTRY_REPORT.md。独立训练审核文件尚不存在，原候选锁未改；训练需理论研究员审核和新资源授权，EXP-035 BLOCKED。


## ROUND-045 训练入口有限收尾

训练入口已在 Landlock 后设置线程数 2、TF32 和 benchmark 关闭，每次正常更新 reset 后清理 SparseBN 临时状态；组边界记录设备总体负载，启动前磁盘至少 3 GiB。v8 测试模块遮蔽失败保留，v9 14 项通过；见 EXP-035-INTEGRATION-006/FINISHING_REPORT.md 和 REVIEW_REQUIREMENTS.md，等待真实独立审核与新授权，不启动训练。


## ROUND-046 审核归档与启动断点

EXP-035-INTEGRATION-006/independent_training_review.json 记录负责人认可的独立审核，原候选锁未改。负责人批准单共享 RTX4090、GPU 1800 秒 / CPU 5400 秒、三组各5轮，但须亲自交互启动和输入挑战；训练、终点准入与验证均未执行。审核仅覆盖所读取源码与已有证据，实际入口须重核服务器二进制身份。


## ROUND-047

ROUND-047：TRAIN-001 三组训练各 5 轮完成；检查点与资源审计、终点/评价入口和 v6 合成 CPU 测试见 EXP-035-INTEGRATION-007/INTEGRATION_REPORT.md。entry_review.json 尚不存在；真实终点、正式评价均未运行，详见 ENTRY_REVIEW_REQUIREMENTS.md。不要将训练指标当作验证性能。

ROUND-047 续执行：修正独立计时显存及逐组结果保护，v8 CPU 合成测试通过，实际 GPU 终点及评价仍 PENDING；见 EXP-035-INTEGRATION-007/FOLLOWUP_REPORT.md。


## ROUND-048

ROUND-048：源码独立审核已获负责人认可并归档于 EXP-035-INTEGRATION-007/entry_review.json。固定终点已批准由负责人亲自交互启动，尚未运行；正式评价未授权。入口、合同、证据及资源限制见 ROUND-048-TASK.md。


## ROUND-049

ROUND-049 真实终点记录和只读审核见 EXP-035-INTEGRATION-007/ENDPOINT_ARCHIVE_REPORT.md；10 项通过但候选锁不是正式评价授权，endpoint_review.json 尚不存在。无 GPU 重跑或正式验证。


## ROUND-050

ROUND-050：endpoint_review.json 记录负责人认可的独立审核；原候选锁保持不变。已批准负责人亲自启动一次固定七组评价，未执行；入口、授权范围及固定配置见 ROUND-050-TASK.md。


## ROUND-051

ROUND-051 正式评价七组完成并归档；独立统计与原九项 Bootstrap 一致，报告见 EXP-035-INTEGRATION-007/round051/REPORT.md。H-033 准确率门槛未通过、H-034 数值条件通过、H-035 方向性正面；仍需科学独立审核，不能解释为非劣效证明。


## ROUND-052

ROUND-052：EXP-035 已科学结项（限定单种子探索），三个假设判定见 HYPOTHESES.md；B0 原对照、B2 后续组合强基线。历史失败不变。静态结构、物理参数账本和两个未授权候选见 ROUND-052-FEASIBILITY.md，等待理论研究员方法筛选及实验设计。


## ROUND-053

ROUND-053 EXP-036 阶段 A PARTIAL：C1 真实 CPU 检查点 18754372 参数、C2 活动/切片合成测试通过；screen_entry.py 为拒绝运行占位。生产受限 worker、准入、独立审核锁、筛选与预算监督仍未集成；见 EXP-036/REPORT.md。


## ROUND-054

ROUND-054 新入口和 CPU 测试见 EXP-036-INTEGRATION-001/REPORT.md 与 ENTRY_REVIEW_REQUIREMENTS.md。两阶段 GPU 对象及筛选均 PENDING；C1 原始文件不变、C2 真实候选尚不存在，H-036 UNTESTED。

## ROUND-055

ROUND-055：v5 源码 e58619dbda17f5ae85fdbdf68ba09f25034f3a65002cbc88cdfc7b14208191a4，CPU 证据 a8244c05b2e583e735bd2cfbcc07ea364fabc3960a0551b8a89ef8af6376ef7d；20/20 合成 CPU 检查，真实 GPU 对象/筛选均 PENDING，尚无独立审核。见 ROUND-055-REPORT.md。

## ROUND-056

ROUND-056：源码清单 e35b5412e71841d3867d44c6f5ab51b09035a9fc477a0560640c7ad654fa40e1，CPU 证据 8838fce13f0ef98f71854c90c6065657d929dd5880f5e4972c95f84ec41b2eef；v7 合成 21/21。真实对象和筛选未运行，独立审核待完成。

## ROUND-057

ROUND-057：入口独立审核已获负责人认可并归档，entry_review.json SHA256 4b8fac4bf263db94be9f41c15f892c449e8b88aa41e53629fb8308dac25fba18；OBJECTS-001 尚未执行，授权仅限负责人交互启动一次 GPU 180 秒 / CPU 540 秒。筛选未授权，H-036 UNTESTED。

## ROUND-058

ROUND-058：原失败第二批 activation5 不一致3、activation_fc1不一致4；C2 102773611cc5608f3f80aaec8bc718d2e313191d5df9daf034126e2156c23ed1 静态切片通过但未准入。专项合同 6370301d1b0dc67690351db6973197a9cf422b1d96a64a7977e81ddc59cc19dc，源码清单 2ec1ea7d1264aecf4373c19f50889cc8e3b4f1fbec87844a286e039dccbc1b8b，CPU 证据 0d29140c348d5fd8e1a69ff8c2f9c1dd5bf4a785dadb7596638c33a377df19a1；GPU 诊断未执行，入口端到端未验证。

## ROUND-059

ROUND-059：独立审核 SHA256 3d483ac63c2f24250ad58267116b157aa50ab3f9b318a2ad262a5d3fa4655dd8；原失败保留，固定批次诊断尚未运行。CPU 测试未覆盖完整监督及 Landlock；提前返回状态检查、未复现分支 activation_fc1 和 hook 一致性有限制。

## ROUND-060

ROUND-060：诊断真实完成、根因 NOT_ESTABLISHED；新合同 412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b、组件源码 4a007b0f8ca484d3e57646ede2deb7e3cfb5c40c349dab14c0c28ffe574cfc13、CPU组件证据 eb2acb07723d8ae749b548068c6c5786cfffa62370c94a2421edc8fd0a3c5513；生产对象/筛选入口未集成、不可启动，见 INTEGRATION-002/REPORT.md。

## ROUND-060 续执行

ROUND-060 续执行：PARTIAL，源码清单 f33ab4781f274e5c3bdb3eadab61de526773fae0c09d2ac3d7634e985e112471，CPU测试 502576e2ee1f6915ba98b64fa300ffcd3226f41aef9d9683ecf27071aa661e53；最新11项定向检查通过但非完整入口，真实监督器、候选锁与筛选绑定仍缺。

## ROUND-061

ROUND-061 对象入口 CPU_OBJECT_ENTRY_READY_PENDING_REVIEW；源码清单 ac1f20962951d242d27414a2ad46c7ac606eca6de8321d068cddf6c93dda8848，CPU证据 f55ecf3536af22465f4cd8b791a004ced660551491726847f043c34c0b6cc7fd。真实GPU检查、实际锁和筛选均未执行；见 ROUND-061-REPORT.md。

## ROUND-062

ROUND-062：审核 SHA256 850f93b93e417a410488c0f2433edcf9dbc364a16be48e3691edc01e0b6ec057，补充身份拒绝证据 SHA256 4404f1b22d1f973af258347fd33bc34b2d62870653d86baa20118b0b2dd1d892；对象等待负责人交互启动，原失败保留，H-036 UNTESTED。

## ROUND-063

ROUND-063：OBJECTS-002锁 4f13fc2b041072c6b83ee50e91b52f513a77a2b4275091105e29da54290e90a5，独立审核PENDING；筛选源码 7a83be1f9d1e629024cc28648bc92d8eb95e333fcdc4b12c045ed0635e36c56e、CPU证据 12fe3ddc74d4452e3b2f72ee72c0cd9bf0ff6e83d4d853009c81fbef4eb129b7；两项审核和新GPU授权均未完成。

## ROUND-064

ROUND-064 / DEC-064 REVIEW + CONTINUE SCREEN：负责人认可理论研究员就固定提交 487b20192e23dc0d0a1b353bf230cc60386e8cc8 的两项限定范围独立审核；OBJECTS-002 完成且对象证据为 REVISED_OBJECT_PROTOCOL，OBJECTS-001 仍 FAILED，root cause NOT_ESTABLISHED。两份独立审核已归档并由真实 Real.verify 通过；固定五组 screen-001 为 PENDING，需负责人交互启动，获批准单卡 GPU 120 秒 / CPU 360 秒；本轮无 GPU、模型前向或真实图像标签读取。H-036 UNTESTED，v0.3.3，PD-TKD STOPPED。

## ROUND-065

ROUND-065 / DEC-065 CONTINUE + SCREEN CLOSURE：EXP-036-SCREEN-001 COMPLETED；真实5组4096训练来源样本结果及身份离线复核通过，C1/C2原数值门槛PASS，按既定顺序首选C2。H-036 UNTESTED；理论研究员拟在完整原始证据独立复核后作限定范围判定。C3仅为从固定C2开始的局部CE恢复静态提案，尚未获工程或训练授权。OBJECTS-001 FAILED、OBJECTS-002 COMPLETED，root cause NOT_ESTABLISHED；PD-TKD STOPPED，v0.3.3。
