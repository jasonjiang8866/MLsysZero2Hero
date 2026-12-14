# L13 · Worked answers / 参考解答

[English guide](README.md) · [中文讲义](README.zh-CN.md) · [Python](solution.py) · [Input matrix](replay.py)

## A · What passed the gate? / 哪些组合会放行？

| Rule / 规则 | Allows / 放行 | Unsafe allows / 误放 | False refusals / 误拒 |
| --- | ---: | ---: | ---: |
| Original / 旧规则 | 8 | 5 | 3 |
| Truthiness / 只看真假值 | 64 | 58 | 0 |
| Explicit / 显式空容器 | 6 | 0 | 0 |

There are eight falsy cases per axis in this fixture. They are omission, `null`, `false`, `0`, `0.0`, `""`, `[]` and `{}`. The baseline accepts eight inventory states paired with detail `[]`. Five are unsafe, and it misses all three valid combinations with detail `{}`. Checking truthiness alone accepts 8 × 8 pairs. Only 3 × 2 meet the contract. A nonempty object may describe storage even if a nested value is empty. A string is the wrong JSON type.

每个轴上有八种假值输入。旧规则在详情为 `[]` 时放过八种列表值，其中五种不符合约定，又漏掉了详情为 `{}` 的三种合法组合。只看真假值会放过 8 × 8 组，满足约定的只有 3 × 2 组。`{"network": []}` 的外层对象带有字段，`"[]"` 是字符串，都不能证明没有挂载。

One subtle counterexample is inventory `null` with detail `[]`. Even the old rule allows it. The fix restores empty objects **and** rejects malformed inventory evidence. Missing inventory `mounts` is allowed only with valid live detail in this transfer path. Missing detail always blocks.

一个容易漏掉的反例是列表为 `null`，详情为 `[]`，旧逻辑也会误放。修复既兼容空对象，又收紧对异常列表值的处理。仅在本案例的 transfer 路径中，列表可省略 `mounts`，前提是实时详情明确为空。详情缺字段始终拒绝。

## B · Proof of release / 释放证据

At threshold 2, `absent → unknown → absent` ends at one. A request acknowledgement contributes zero observations. A stale inventory or unreadable view is inconclusive. Once an observation breaks the streak, gather fresh evidence. The three recovery readings and eight later independent checks belong to separate receipts. Adding them into an eleven-check rule would erase that distinction.

把阈值设为 2，`absent → unknown → absent` 最后只连续确认了一次。请求已受理不计入缺席次数，陈旧列表或读取失败也不能证明资源消失。恢复任务和独立观察器分别出具回执，不应把两者改写成同一任务连续检查了 11 次。

## C · How much was at risk? / 费用和时间

Use the local reconciliation field `elapsed_billing_bound_s`, exposed as `elapsed_s` in the extract. The interval starts at creation intent and ends when independent absence was observed. GitHub job start and finish times measure something different.

计费窗口从创建意图到独立确认。摘录中的 `elapsed_s` 来自本地对账字段 `elapsed_billing_bound_s`。请勿拿两次工作流的开始和结束时刻相减来代替。

```text
r = 1.39 + 0.005952380952380952 USD/h
t = 3198.004193305969 s
t / 60                      ≈ 53.30 min
t / 3600 × r                ≈ US$1.240073
(t / 60) + 80               ≈ 133.30 min
(t / 3600 + 80 / 60) × r   ≈ US$3.101342
```

At fixed rates the time limit binds after another 76.70 minutes. The dollar limit binds after another 118.63 minutes. At +80 minutes the time budget has already failed. The US$1.240073 estimate covers the whole run including temporary disk. The observer itself reported `unverified_no_local_intent` for cost. Actual excess spend requires billing evidence and a defensible release time without the incident.

按相同费率外推，再过约 76.70 分钟先触及时间上限，再过约 118.63 分钟才触及金额上限，两者均从原窗口末端起算。额外 80 分钟时已经超时。US$1.240073 是含临时磁盘的整次运行估值。独立观察器的费用字段仍为 `unverified_no_local_intent`。要估计事故损失，还需要实际账单和正常情况下的释放时间。

## D · Handoff / 值班交接

| Question / 问题 | Answer / 结论 |
| --- | --- |
| Work complete? / 计算完成？ | Yes. 25 GPU tests, 36 studies, 648 attempts and 216 pairs. / 已完成。 |
| Archive verified? / 归档校验？ | Yes. Provisional measurements survived the cleanup failure. / 已验证，保留测量结果。 |
| Resource gone? / 资源释放？ | Initially unknown. Targeted recovery and independent observation later proved absence. / 初始未知，后续两份回执确认不存在。 |
| Accepted? / 正式验收？ | No. Origin failure skipped finalization. Keep `paid_execution_accepted=false` and the grant closed. / 原任务失败，正式验收跳过，授权已关闭。 |

**Prevention.** Alert on any open creation intent that exceeds its release deadline, including stale or missing inventory. Have a read-only observer compare the journal against fresh inventory independently of the delete predicate. Pause automatic retries, inspect both views and escalate ambiguous ownership or storage. Keep sanitized variations in CPU regression tests. A separate runner using the same predicate still shares the defect.

**预防。** 对到期未结的创建意图告警，覆盖库存陈旧或不可读的情况。用独立的只读巡检对照日志与最新列表，无需先通过删除条件才能发现遗留资源。暂停自动重试，复核两个视图，遇到归属或存储不明时升级处理。把脱敏样本加入 CPU 回归。仅换执行器仍会复用同一处错误。

## Evidence / 证据来源

- [Frozen record at the merged #32 revision](https://github.com/jasonjiang8866/flashattentionanycard/blob/040f3f87a21818fb68b6e6c8e6d1a9b9587f5d1b/runpod/evidence/initialization-20261213-record.json) · [Measurement and recovery report](https://github.com/jasonjiang8866/flashattentionanycard/blob/040f3f87a21818fb68b6e6c8e6d1a9b9587f5d1b/runpod/INITIALIZATION_RESULTS.md)
- [Original transfer guard](https://github.com/jasonjiang8866/flashattentionanycard/blob/4077e08d2f45b23fa229abff03081dd8fff15dc6/runpod/paid_smoke.py#L530-L550) · [Repaired guard](https://github.com/jasonjiang8866/flashattentionanycard/blob/040f3f87a21818fb68b6e6c8e6d1a9b9587f5d1b/runpod/paid_smoke.py#L530-L554) · [Read-only typed inspection](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113259568/job/151077666931)
- [Controller handoff](https://github.com/jasonjiang8866/flashattentionanycard/blob/4077e08d2f45b23fa229abff03081dd8fff15dc6/.github/workflows/runpod-transfer-cleanup.yml) · [Course-side change](https://github.com/jasonjiang8866/MLsysZero2Hero/pull/21)

[incident.json](incident.json) contains selected fields from the frozen record. Resource names are omitted. The inspection reported an empty dictionary in each view. The views in Python use invented identifiers. The original ZIPs, credentials and raw environments are unnecessary for the lab.

[incident.json](incident.json) 只摘录已固定记录中的部分字段，已省略资源名称。实查所见的两个挂载字段均为空字典。Python 中的资源标识为合成值，无需任何原始 ZIP、密钥或环境变量。

Optional verification with a local copy of the source JSON, preserving LF bytes / 可选校验，使用保留原始 LF 字节的本地源文件。

```sh
python -S evidence.py /path/to/initialization-20261213-record.json
```

The command checks the original SHA-256 and compares the projection with the bundled extract. It does not contact a provider or reissue a receipt. / 该命令校验原文件哈希并比对摘录，不会联系服务商或重新签发回执。
