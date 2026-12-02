# EXP-035-ENDPOINT-001 真实固定终点归档审计

审计结果：10 项对象级记录通过，等待理论研究员独立审核。候选锁仍为 valid_evaluation_admission=false、formal_evaluation_authorized=false；原字段未修改。实际运行代码提交 de3a6d7e6484864cb781b25c6523f91b64c943dc；授权记录为 interactive exact challenge，GPU UUID GPU-e682cddd-e16f-7159-1b78-45e674c55ea6。

## 合同覆盖

- check-01.json：train_only_isolation — PASSED
- check-02.json：training_identity — PASSED
- check-03.json：load_all_fixed_models — PASSED
- check-04.json：reload_exact_A2 — PASSED
- check-05.json：frozen_feature_A2 — PASSED
- check-06.json：reload_exact_B2 — PASSED
- check-07.json：frozen_feature_B2 — PASSED
- check-08.json：reload_exact_B3 — PASSED
- check-09.json：finite_logits_spikes — PASSED
- check-10.json：state_and_file_protection — PASSED

## 三组对象级记录

| 组 | 恢复 SHA256 | 推理 SHA256 | logits / activation_fc1 脉冲精确相等 | 有限性 / 持久状态 |
|---|---|---|---|---|
| A2 | `617094220bd0a86c454b0602524039f796140a73de650df733065480d85e23ab` | `fa9df3492d4057af3087481a53010df2aeef9b24fe7671cf88ca1035522b546a` | True / True | True / True |
| B2 | `954d2c2bf2e45a4fd1b427c6f967177194bd2489d6591c3ef12c9d025fbd4485` | `f2786fe5c54dda5f8deeb32fdd2e93c93ab2e96621421ef3d107e80c9b62782a` | True / True | True / True |
| B3 | `b917b715278010bbee2049e51e117c7e511df0cfec863b1b42503adac8ebd096` | `4972a6870da8f6ea3b59d2e1ec3cf94d1a8ca50a13eedecbd83eecd62b94428d` | True / True | True / True |

每组记录 512 个训练样本、8 批、样本 ID SHA256 `a20db5f227cb08ce106b055c48b6508e94fde95ed5b238c40ab7fe600fec2c28`。A2 对 A1、B2 对 B1 的 activation_fc1 特征不一致数均为 0。B3 的 feature_mismatch=0 是初始化默认值，未比较 B3 与 B1；脉冲记录仅涵盖 activation_fc1，不代表全部层。未保存完整张量或独立最大绝对误差，不能反推此类数值。源码将批次大小以 [64]*count 生成，实际检查 512 个 ID 和 8 批，而非逐批另存大小。

## 模型、隔离和精度

七个固定模型的加载记录与当前文件哈希一致，A0/B0 参数量各 36720484，其余紧凑模型为 19839844（后者 A2/B2/B3 参数数量由固定清单及实际加载代码验证，逐组加载记录未单独列数值）。主进程前后线程数均 1，受保护文件描述符均为空；主进程和 4 个 DataLoader worker 各 8 项受保护路径均以 errno 13 拒绝。Landlock 为读与目录枚举隔离，不是写隔离。训练文件 train.npz 当前 SHA256 `adc25cc0aa6e14ade6e1900573f96fa8e28da0cf8d9475f3f17234b0290be69d` 与入口固定身份一致；实际文件哈希被入口核查但未独立输出具体值。本次没有打开验证数据。

运行记录：FP32、autocast 关闭、cuDNN/matmul TF32 关闭、benchmark 关闭、CPU 线程 2。精度字符串为记录值，实际逐对象参数 dtype 检查覆盖 A2/B2/B3 恢复及推理对象和 A1/B1 比较对象；未独立保存神经元后端明细。

## 资源与保护

GPU 墙钟 33.921216558199376 秒，CPU 计量 46.559881 秒；均低于 600 / 1200 秒。CPU 轮询可能漏计短命或已回收子进程。监督账本 FINISHED、endpoint、退出码 0、timeout null；其字段与预算记录一致。进程最终退出仍以原候选锁 PENDING_EXTERNAL_AUDIT 为准，等待独立审核。

候选评价锁 SHA256 `08e00f98bb717654c4eb0bf5bbd7d38e8618fe25d5f6fedfa599fb6cde507253`。授权、worker 结果、预算和监督账本的锁引用哈希均一致；原始文件清单见 endpoint_raw_evidence_manifest.json。日志包含 timm.models.registry 弃用 FutureWarning，未见其他记录异常。训练、首次失败预检及跨批次 1e-5 失败均未改写。

## 下一步

理论研究员应依据原始对象记录、合同、监督账本和候选锁独立审查。真实 endpoint_review.json 须包含 status、endpoint_lock_sha256、contract_sha256、reviewer_statement、review_date_utc，只有真实审查后才可生成并推送。正式评价须科研负责人另行授权；建议资源仍为一张 RTX4090、GPU 1800 秒、CPU 5400 秒，非已批准额度。EXP-035 整体未完成，H-033/H-034/H-035 UNTESTED，理论 v0.3.3，PD-TKD STOPPED。
