# 局限与异常

- Actual validation SHA is checked by worker but not independently recorded; success follows worker control flow, not a saved actual digest.
- Result batch-size list is emitted as a fixed list after aggregate validates actual batch sequence.
- Landlock covers read and directory enumeration, not write isolation.
- First GPU resource refusal only reported by user; no original standalone log or metered CPU record is available.
- Device load includes this experiment; cannot attribute to others.
- GPU CPU polling can miss short or reaped descendants.
- Sample bootstrap is not across-training-seed stability.
- 单种子、固定数据与配置；不能由配对样本 Bootstrap 推断训练种子间稳健性。
- 实际设备总体利用率含本实验，不能直接归因其他任务。
- 未独立保存全部模型运行前后原始张量；保护证据为执行时记录的检查结果。
