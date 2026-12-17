# Case II answers / 案例二参考答案

Run `python build.py` and retain full precision until presentation. / 先用完整精度计算，再格式化。

## A1 · Units, gains and absolute savings / 单位与收益

| S | Mode | Native ms | Triton ms | tokens/s N → T | gain | p50 difference µs | median pair µs |
|---:|---|---:|---:|---:|---:|---:|---:|
|128|eager|6.709025|6.294482|19,079 → 20,335|6.59%|414.543|417.204|
|128|static eager|6.569286|6.161186|19,485 → 20,775|6.62%|408.1005|411.853|
|128|graph|1.032152|0.842558|124,013 → 151,918|22.50%|189.5945|189.5945|
|512|eager|6.744749|6.326534|75,911 → 80,929|6.61%|418.2155|420.254|
|512|static eager|6.268898|5.886331|81,673 → 86,981|6.50%|382.567|387.265|
|512|graph|1.482399|1.276487|345,386 → 401,101|16.13%|205.9115|206.8575|

Throughput = B×S×1000 / median milliseconds. Speedup = median(N)/median(T). Latency decrease and throughput increase have different denominators. For S128 graph, latency decreases 18.37% while throughput increases 22.50%. Graph has the largest relative gain at each length, eager the largest absolute p50 saving. Graph already has a shorter native baseline. / 吞吐 = B×S×1000 / 延迟中位数（ms）。以 S=128 的 Graph 为例，延迟下降 18.37%，吞吐增长 22.50%。Graph 的基线短，百分比增益最大。两个长度下，节省绝对时间最多的都是 eager。

## A2 · Paired order / 顺序偏差

| S | Mode | AB median saved µs | BA median saved µs | AB/BA wins | 15-block median µs |
|---:|---|---:|---:|---|---:|
|128|eager|415.810|418.595|15/15, 15/15|421.452|
|128|static eager|411.021|424.637|15/15, 15/15|414.854|
|128|graph|183.403|193.172|15/15, 15/15|188.393|
|512|eager|410.170|430.148|15/15, 15/15|419.673|
|512|static eager|385.001|390.722|15/15, 15/15|385.151|
|512|graph|203.422|209.023|15/15, 15/15|206.593|

Taking medians is nonlinear. Pair by index. Do not sort each arm before subtracting. Averaging adjacent AB/BA deltas can cancel a roughly equal additive first/second-position effect. It cannot remove arbitrary drift or capture-order effects. All blocks share one physical GPU and session. No population-level interval is claimed. / 中位数非线性，分臂排序后相减破坏配对。相邻分块可缓解近似恒定的先后顺序加性偏差，但不能解决任意漂移或准备顺序影响。30 次是同一会话重复，不是 30 张卡。

## B1 · Clock boundaries / 计时边界

For intervals [0,4], [2,6], [8,9], durations sum to 9 µs. The union covers 7 µs in a 9 µs span, leaving 2 µs of gaps. The sum double-counts overlapping intervals. Wall comes from pass 1. Pass 2 records host submission and stream elapsed time **together**. Submission may block, and the stream may wait for host work. Pass 3 profiles a different sample. / 三段区间时长之和为 9 µs，并集为 7 µs，跨度为 9 µs，间隙为 2 µs。第一轮测 wall，第二轮同时测 host submit 和 stream span，第三轮单独采集 trace。

| S | Graph metric (µs) | Native | Triton |
|---:|---|---:|---:|
|128|wall p50|1032.152|842.558|
|128|host submit p50|6.0065|5.9470|
|128|stream span p50|1027.072|839.120|
|512|wall p50|1482.399|1276.487|
|512|host submit p50|8.7210|8.6965|
|512|stream span p50|1481.120|1274.656|

The submitting-thread trace uses exclusive priority over nested ranges, so its bucket sum equals that trace's annotation duration. GPU union intervals and GPU span belong to the same trace. Span minus busy measures gaps between kernels. Copies or other work can fill these gaps. Profiler perturbs execution, and host and device intervals overlap. Do not subtract host/stream/wall across passes or add CPU and GPU medians. / 同一 trace 内的互斥 host 分类可以相加。同一 GPU trace 的 span−union busy 得到 kernel 间隙，不等于 GPU 空闲。Profiler 扰动、CPU/GPU 重叠和独立 pass 阻止简单相减得到 Python overhead。

## B2 · Trace audit / 真实 trace

| S | Mode | Native GPU kernels | Triton GPU kernels | Native/Triton launch API events | scalar reads N/T |
|---:|---|---:|---:|---|---|
|128|eager|468|356|468 / 356|1 / 1|
|128|static eager|466|354|466 / 354|0 / 0|
|128|graph|466|354|1 / 1|0 / 0|
|512|eager|476|364|476 / 364|1 / 1|
|512|static eager|474|362|474 / 362|0 / 0|
|512|graph|474|362|1 / 1|0 / 0|

Each isolated sample contains 32 norms. Native executes 256 kernels and Triton 32, or 8→1 per norm. In eager it has 256→32 launch API events. In graph each arm has one host graph launch for the 32-call capture. All 16 replacements in full forward remove 16×7=112 GPU executions, including in eager and static eager. Graph does not fuse those kernels automatically into a single node. The other two kernels disappear from both backends on moving to static, but counting cannot assign the time difference to the scalar read alone. The static computation omits auxiliary loss and the output wrapper too. / Graph 只需一次主机提交，仍会执行其中的 GPU 节点。孤立样本包含 32 次 norm，每次从 8 个 kernel 减到 1 个。整模一次 forward 替换 16 处，三种模式均减少 16×7=112 次执行。两臂从 eager 切到 static 各少两次执行。静态路径同时省去了标量读取、未使用的辅助损失和输出容器，不能单独归因。

## C1 · Amdahl assumptions / 拟合的假设

| S | Mode | isolated N/T | model N/T | fitted f |
|---:|---|---:|---:|---:|
|128|eager|1.815×|1.06586×|13.76%|
|128|graph|8.453×|1.22502×|20.83%|
|512|eager|1.794×|1.06611×|14.01%|
|512|graph|8.365×|1.16131×|15.78%|

No static eager local measurement, hence no static fit. Assume fixed work, an exclusive baseline fraction f, an unchanged local speedup k when integrated and an unaffected remainder. Isolated eager averages 32 calls. Isolated graph replays 32 captured norms. Neither is a direct measurement of the 16 dispersed norms inside the decoder. Thus equivalent f is only the value making a toy model reproduce observed speedup. Even in a single mode, do not multiply isolated wall savings by 16 as a measured attribution. / 假设工作量固定，局部耗时互斥，速度比能原样迁移，其余部分不变。static eager 缺少同模式孤立测量，不能拟合。局部 32 次循环或回放与完整前向的 16 处分散调用不同，拟合 f 仅说明模型需要多大的份额才能解释观测。不得把孤立节省×16 当作测量得到的总贡献。

## C2 · Review decision / 工程复盘

The two effects have different denominators. For example, at S=128 both graph arms use one host launch. Changing the backend saves 112 kernel executions and about 190 µs, yielding 22.50% higher throughput. The eager change saves about 415 µs but starts from a longer baseline. Compare replay to the same backend's static eager path to keep the computation aligned. Buffer reuse and capture policy also differ, so that ratio alone cannot isolate launch cost.

以 S=128 为例，Graph 的两个后端各提交一次。更换后端后少执行 112 次 kernel，节省约 190 µs，吞吐提升 22.50%。eager 节省约 415 µs，起点更慢，百分比增益更小。比较回放方式时应固定后端，以 static eager 为对照。缓冲复用和捕获策略也会改变，下面的比值不能单独量出提交开销。

| S | Static eager / graph wall · Native | Static eager / graph wall · Triton |
|---:|---:|---:|
|128|6.36×|7.31×|
|512|4.23×|4.61×|

The earlier native eager baseline was about 3 ms, versus 6.7 ms here. GPU UUIDs differ and the later run prepared graphs before eager timing. The records do not isolate host load, clocks or preparation as the cause. Repeat on the same identified device across independent sessions with fixed weights, software, shapes, inputs and warmup. Randomize preparation and mode order. Record clocks, power and memory. For serving, include capture, changing inputs, scheduling, queues, KV cache and decode. Measure time to first token, time per output token and throughput separately.

12 月 13 日 native eager 约 3 ms，本轮约 6.7 ms。物理卡 UUID 不同，本轮在 eager 计时前准备图。现有记录无法将差异单独归因于主机负载、频率或准备流程。复验时固定物理卡、软件、权重、形状、输入和预热，多次独立运行，随机化准备及模式顺序，并记录频率、功耗与显存。线上评估还要计入捕获、动态输入复制、调度、排队、KV cache 与 decode，分别报告首 token 延迟、每个输出 token 延迟和吞吐。
