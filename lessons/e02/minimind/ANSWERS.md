# Worked results / 参考答案

[中文练习](README.zh-CN.md) · [English worksheet](README.md) · [Code / 代码](solution.py) · [Sources / 来源](data/SOURCES.md)

## Measurement boundaries / 计时边界

| Run / 实验 | A → B | Clock and sample / 计时与样本 | Scope / 范围 |
|---|---|---|---|
| MiniMind · 2026-12-13 | Native → Triton | Synchronized host time, 30 pairs per length / 同步主机计时，每个长度 30 对 | 32 calls per sample on one block-0 activation / 第 0 块单处激活，32 次热调用取平均 |
| MiniMind · 2026-12-13 | Native → Triton | Same timer, separate loop, 30 pairs per length / 同一计时器，另测 30 对 | One FP16 forward with full logits, cache off / 每样本一次完整前向，关闭 KV 缓存 |
| E02 · 2026-12-09 | Eager → fused | CUDA events, 7 pairs per case / 每组 7 对设备事件计时 | 20 calls averaged, single-call profiles recorded separately / 20 次取平均，另录单次 trace |

Both runs used RTX 4090 hardware. MiniMind uses width 768, ε=10⁻⁶ and four rows per Triton program. E02 uses width 1,000 or 1,024, ε=10⁻⁵ and one row per program. CUDA events measure elapsed time on the device timeline including possible gaps. The synchronized host clock also covers eager dispatch and the final wait.

两次实验都使用 RTX 4090。MiniMind 的宽度为 768、ε=10⁻⁶、每个 Triton 程序处理四行。E02 宽度为 1,000 或 1,024、ε=10⁻⁵、每个程序处理一行。CUDA Event 的设备时间间隔可能包含空隙，同步主机计时还覆盖 eager 分发和末尾等待。

## A1 · Two estimators / 两种统计量

Let a and b denote arm medians. A is native and B is Triton. For fixed work W, throughput is W divided by time. The reported throughput change therefore equals a/b−1. Signed latency change is b/a−1. Compute both before rounding.

设 a、b 为两臂各自的中位延迟。吞吐增幅 a/b−1，延迟变化 b/a−1。必须先用未舍入数据计算。每对差 dᵢ=Aᵢ−Bᵢ 始终以正数表示 Triton 更快。

| S | Scope / 范围 | a → b (µs) | a−b (µs) | median(dᵢ) (µs) | a/b | Wins / 胜 |
|---|---|---:|---:|---:|---:|---:|
| 128 | Isolated RMSNorm | 30.167047 → 16.278797 | 13.88825 | 13.86805 | 1.853150× | 30/30 |
| 512 | Isolated RMSNorm | 30.017063 → 16.176750 | 13.84031 | 13.91969 | 1.855568× | 30/30 |
| 128 | Full prefill | 2992.3065 → 2982.1175 | 10.189 | 13.5050 | 1.003417× | 20/30 |
| 512 | Full prefill | 3055.0290 → 3040.6620 | 14.367 | 13.8005 | 1.004725× | 20/30 |

| S | Tokens/s at batch=1 / 批量为 1 | Prefill latency / 延迟 | Throughput / 吞吐 | Native MAD (µs) |
|---|---:|---:|---:|---:|
| 128 | 42,776.37 → 42,922.52 | −0.3405% | +0.3417% | 15.6790 |
| 512 | 167,592.52 → 168,384.38 | −0.4703% | +0.4725% | 19.1115 |

Example at S=512, native throughput is 512 × 1,000 / 3.055029 ms. For latency comparisons the arm medians can come from different sampling positions. In general, taking medians and subtracting do not commute. Compare the original array positions before any sorting.

以 S=512 为例，原生吞吐为 512 × 1,000 / 3.055029 ms。两臂的中位值可能来自不同位置。先取中位数再相减，与逐对相减后取中位数，回答的问题不同。MAD 反映单臂离散程度，不能用它代替配对效应的误差区间。

## A2–A3 · Order and sensitivity / 顺序与敏感性

| S | Native first / AB | Triton first / BA | Median of adjacent block means / 相邻块均值的中位数 |
|---|---:|---:|---:|
| 128 | −11.471 µs · 6/15 | +35.487 µs · 14/15 | +18.6255 µs · 12/15 |
| 512 | −21.251 µs · 5/15 | +45.976 µs · 15/15 | +14.5570 µs · 12/15 |

![S=128 original order / 原始顺序](figures/order-128.svg)
![S=512 original order / 原始顺序](figures/order-512.svg)

Even indices are AB. Odd indices are BA. At S=128 the first two differences are +1.764 and +35.487 µs. For a stable second-position penalty c and a local saving τ within a short block, AB and BA would produce τ−c and τ+c. Their mean cancels c. The first block gives 18.6255 µs. Keep all pairs, including S=512 indices 20 and 28. The two plots use different vertical scales.

偶数索引 AB，奇数索引 BA。S=128 开头两对分别省 1.764、35.487 µs。若同一小段内后跑者都多花 c，真实节省为 τ，则 AB 和 BA 分别为 τ−c、τ+c，均值恰好抵消 c。第一块为 18.6255 µs。两图纵轴不同，S=512 索引 20 和 28 的极端值均保留。

Fixed alternation balances counts but aliases order with parity and time. A drift or carryover could change the estimate. Different orders also appear in the isolated measurements, where both strata still favor Triton. Neither clock variation nor caching is identified as the cause. Fifteen blocks from one session remain dependent observations.

固定交替能平衡计数，顺序仍与奇偶和时间关联。漂移或前一个任务的残留影响都可能改变结果。孤立测量也有顺序差异，但两个分组都支持 Triton。现有证据无法判定频率或缓存是否为原因，同一轮中的 15 个块也不能视作 15 次独立复现。

## B1–B2 · Amdahl’s law / 阿姆达尔定律

With fixed work, suppose only fraction f of baseline elapsed time is accelerated by k in context. The new relative time is (1−f)+f/k. Total speedup G and the inverse calculation for k ≠ 1 are

固定工作量下，假设基线耗时的 f 能在模型内加速 k 倍，其他耗时不变。新耗时相对于原来为 (1−f)+f/k。整体加速比和 k ≠ 1 时的反推公式如下。

```text
G = 1 / (1 − f + f/k)
throughput gain = G − 1
f* = (1 − 1/G_observed) / (1 − 1/k)
```

| S | Isolated latency / 孤立延迟 | Gain if f=1% / 假设 | Gain if f=5% / 假设 | 16× gap / 线性外推 | Implied f / 隐含占比 | 16× gain / 外推吞吐 | Fitted f* / 等效占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | −46.0378% | +0.4625% | +2.3561% | 222.212 µs | 16.1305% | +8.0218% | 0.7396% |
| 512 | −46.1082% | +0.4632% | +2.3598% | 221.445 µs | 15.7207% | +7.8150% | 1.0199% |

![S=128 Amdahl scenarios / 情景](figures/amdahl-128.svg)
![S=512 Amdahl scenarios / 情景](figures/amdahl-512.svg)

The green point starts at f=1%, the diamond uses the 16× proxy and the dashed line marks observed throughput gain. At f=0 the gain is zero. At f=1 the total factor is k. At f=1% and k→∞ the gain ceiling is 1/0.99−1, or 1.0101%. A local slowdown for f>0 gives G<1.

绿点初始为 f=1%，菱形是 16 倍外推，虚线是吞吐实测。f=0 时无收益，f=1 时整体加速比等于 k。f=1% 且 k→∞ 时，吞吐增幅上限为 1/0.99−1，即 1.0101%。只要 f>0，局部变慢会令 G<1。

**The extrapolation misses the observed saving.** The 32-call wall-clock loop amortizes one synchronization over repeated calls to the same block-0 activation. A full eager forward dispatches many different operations and synchronizes once at the end. Its 16 sites can have different marginal costs. Host dispatch can overlap GPU work. Medians need not add. The full forward still computes attention, MLP and all logits. The archive cannot allocate the missing microseconds to any single cause.

**外推和实测之间的差额不能直接归为某种开销。** 孤立循环在第 0 块同一份激活上重复 32 次，共用一次同步。完整前向在多种操作之间穿插 16 处归一化，最后同步一次。各处边际成本可能不同，主机发射和 GPU 执行可能重叠，中位数也未必可加。注意力、MLP 和完整 logits 仍然需要计算。归档无法把差额分摊给某一种原因。

**Interpret f* as a scenario.** It assumes the isolated ratio transfers intact and all other terms, including order, stay fixed. Many in-model combinations of f and k could fit one G. No MiniMind trace here measures the fraction. The E02 traces cannot fill this gap.

**等效占比仅用于情景分析。** 它要求孤立加速比原样可迁移，顺序及其余因素均不变。多组模型内 f 和 k 都能得到同一个 G。没有记录 MiniMind 整模时间线，E02 的 trace 也无法代替它。

## C · Ten operator cases / 十组算子

![Matched E02 results / E02 组内对照](figures/e02.svg)

Each bar is a median of seven per-call CUDA-event samples, each already averaged over 20 calls. Four AB and three BA pairs make seven. Report every pair and leave complete-block analysis to MiniMind. Profiled durations never enter this table. The generated `e02_cases.csv` and `trace_inventory.csv` link all ten rows to the 20 files.

每条柱为 7 个 CUDA Event 样本的中位值，记录器已把每个样本除以 20。每组 AB 4 对、BA 3 对，完整保留第七对，只在 MiniMind 使用成块分析。计时不取自 trace 的持续时间。十组数据和 20 条 trace 的对应关系见生成的 `e02_cases.csv` 与 `trace_inventory.csv`。

- **Kernel count / 启动数**. Keep complete positive-duration GPU events (`ph=X`, `cat=kernel`, `dur>0`). Sort by timestamp. Five FP32 cases each show 6→1. Five FP16 cases show 9→1. The 20 files contain 85 matching events in total. / 排除 CPU、运行时和流关联事件，仅取有效 GPU kernel，按时间排序。五组 FP32 各 6→1，五组 FP16 各 9→1，总计 85 个。
- **FP16, 64×1024, s1**. Eager copy kernels 1, 7 and 9 agree with activation and weight promotion to FP32 and the output cast to FP16. The fused implementation converts internally. 48.8400/14.5888≈3.348×. Its speedup belongs to this case only. / 第 1、7、9 个复制事件与激活和权重转 FP32、输出转 FP16 相符。融合算子内部转换。本组 3.348× 不能替换 MiniMind 的 k。
- **64×1000, stride 1→2**. Fused FP16 changes by +0.3360 µs and FP32 by −0.6944 µs at identical launch count. Memory-transaction attribution would need counters. / 融合结果分别变化 +0.3360 和 −0.6944 µs，启动数相同却方向不同。若要归因于显存事务，仍需要硬件计数器。
- **Accuracy / 精度**. The per-element check uses absolute error ≤ atol + rtol × abs(reference). FP16 uses 10⁻³ for both terms and FP32 uses 10⁻⁵. / 对照 CPU FP64，最大绝对误差单独超过 atol 不足以判定失败，须同时计入相对容差。

## D · Example decision / 示例结论

In this run, isolated RMSNorm improved consistently while prefill throughput rose by 0.342% and 0.472% at the two lengths. Order-sensitive pairs and a single session leave repeatable prefill gains and serving effects unresolved. A follow-up should predeclare a useful threshold, balance randomized AB/BA within short blocks across independent sessions, report session-level uncertainty and profile a separate model pass.

本轮孤立 RMSNorm 稳定加速，两个长度的 prefill 吞吐观测增幅分别约为 0.342% 和 0.472%。顺序敏感且只有一次会话，尚无法确认稳定收益，更不能外推到 decode 或在线服务。下一轮可预设业务门槛，在多次独立会话内分块随机平衡 AB/BA，按会话评估不确定性，并在计时之外单独采集整模时间线。
