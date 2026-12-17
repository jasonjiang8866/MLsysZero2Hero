# E02 进阶 · 案例二 · CUDA Graph 回放下的 RMSNorm 融合

[English](README.md) · [案例一](../README.zh-CN.md) · [数据与版本](data/SOURCES.md) · [双语答案](ANSWERS.md)

**先预测。** 两种 Graph 实现每次 prefill 都只从主机提交一次。把 16 处 RMSNorm 换成 Triton，还能加速吗？哪个模式节省的微秒最多？哪个模式的相对吞吐增益最大？

本节只用 CPU 和 Python 3.12 标准库。数据来自 [12 月 15 日 RTX 4090 实验](https://github.com/jasonjiang8866/flashattentionanycard/pull/37)。案例一的 12 月 13 日 MiniMind 实验使用另一张物理 4090，吞吐提升不到 0.5%。该结果与 12 月 9 日算子 trace 均单独保留，不与本节数据混算。

## 离线运行

从仓库根目录开始，后续命令都在案例二目录运行。

```sh
cd lessons/e02/minimind/graph_replay
python audit.py
python -m unittest -v test_lab test_exercises
python build.py
```

打开仓库根目录下的 `out/e02-minimind-graph/E02-CUDA-Graph-Lab.html`。选择 S=128 和整模 prefill，依次切换 eager、static eager 与 graph，比较主机提交次数和设备执行次数。点选散点或拖动滑块，查看同一对的两个原始值。再切到 S=512。输出目录还包括 `pairs.csv`（300 组 wall 配对）、`trace_inventory.csv`（20 份摘要）与 `results.json`。可用 `python build.py --out PATH` 指定输出位置。

在图表下方拖动「查看分桶」，两条标线会一起移动。把起始窗口缩到 20%，选中第 20 桶，再恢复到 100%。核对第 20 桶的时间范围和计数是否保持不变。缩放只裁剪窗口，保留原分桶。柱高表示该区间内**开始执行**的 kernel 数，空桶不能证明 GPU 空闲。

默认审计检查公开报告、摘要内部关系和 kernel 启动分桶计数。制作课程时已在本地复核 20 份原始 trace。持有原始归档时可运行 `python audit.py --archive /path/to/minimind.tar.gz` 逐文件复算。仓库不附原始 trace，详见[数据出处与验证范围](data/SOURCES.md)。

默认构建后可用 `node test_controls.cjs ../../../../out/e02-minimind-graph/E02-CUDA-Graph-Lab.html` 检查交互逻辑。安装 Playwright 与 Chromium 后，运行 `python test_browser.py --screenshots` 验证离线渲染并保存两张示例截图。环境变量 `CHROMIUM` 可指定系统浏览器路径。

课程更新会触发[离线页面验收](../../../../.github/workflows/e02-guide.yml)。320、360、768 和 1100 像素四种宽度都覆盖中英文、两种序列长度和五种有效负载与模式组合，并在触屏模拟下验证点选。成功运行后，`E02-Graph-Guide` 附件保留 14 天，内含单文件 HTML 和两张截图。自行构建课程仍只需要 Python 标准库。

## 固定一个维度再比较

两臂使用同一份 SFT 权重、全序列 logits、FP16、B=1、seed=42，关闭 KV cache。同一模式下，Native（A）与 Triton（B）只替换八个 decoder block 中每层两处归一化。跨后端结果按容差验收。归档中 static eager 和 graph 与各自后端的 eager 输出完全一致。S=127 仅测正确性。CPU 练习核对归档结果，不重新推理。

| 模式 | 计算路径 | 对照方法 |
|---|---|---|
| Eager | 原始上游 forward，逐操作提交 | 固定 eager 比较 A 与 B |
| Static eager | 提前检查 RoPE，省去一次标量读取、未用辅助损失和输出容器，仍逐操作提交 | 与 graph 采用相同可捕获计算，保留逐操作提交 |
| Graph | 固定输入，回放上述静态计算并复用输出缓冲，计时排除捕获和准备 | 固定 graph 比较 A 与 B，或固定后端比较两种静态路径 |

S=128 和 512 各有三种整模条件、两种孤立 RMSNorm 条件（eager 和 graph）。每个条件每臂预热 10 次，第一轮记录 30 组交替 AB/BA 的同步 wall 配对。第二轮另测 30 组，每组同时记录可重叠的 host submit 与 stream span。第三轮每臂单独采集一份 profiler 样本。十个条件合计 **300 组 wall 配对、300 组诊断配对和 20 份 trace**。不能按索引跨轮次、跨条件拼对。

整模一次样本对应一次 prefill，孤立算子一次样本对应 32 次 norm 调用。计时样本已是**每单位的毫秒数**。换算为每次 norm 时，只将 trace 的原始计数和时长除以 32，不能再除一次 wall 样本。

## 查看第一对

```python
import json
from pathlib import Path

report = json.loads(Path("data/minimind-20261215-report.json").read_bytes())
eager = report["timings"]["128"]["prefill"]
graph = report["diagnostics"]["measurements"]["128"]["prefill"]["graph"]["wall"]
for row in (eager, graph):
    n, t = (row[arm]["samples_ms"][0] for arm in ("native", "triton"))
    print(n, t, (n - t) * 1000)  # ms, ms, µs
```

## CPU 作业

补全 [exercise.py](exercise.py) 的六个函数，运行 `python test_exercises.py --student`。[测试](test_exercises.py) 包含最小示例、所需返回字段和实测样本。完成后再看[参考实现](solution.py)和[双语答案](ANSWERS.md)。

1. **A1 · 先配对，再汇总。** 在 `paired` 中计算两臂中位数、未缩放 MAD、速度比 N/T、带符号的延迟变化 (T/N−1)×100 和吞吐变化 (N/T−1)×100。有 token 数时计算 tokens/s。返回 p50 之差、配对差中位数和全部差值，单位 µs。拒绝空数组、长度不同、非正或非有限样本。按相对和绝对收益分别排序六个整模条件。
2. **A2 · 顺序。** `by_order` 按零起始索引分组，偶数 AB、奇数 BA，均取 N−T。记录胜、平、对数和中位数。`block_deltas` 对相邻 AB/BA 差值取均值，拒绝不完整分块。它能缓解哪种位置偏差？同一张卡上 30/30 胜能说明什么？
3. **B1 · 时间重叠。** 用 `interval_union` 求 (0,4)、(2,6)、(8,9) 的区间并集时长、跨度和间隙，并与时长之和比较。阅读 [audit.py](audit.py)，分析提交线程按 launch > sync > other CUDA > ATen > Python > 未分类分配互斥时长的原因。wall 减去 stream 能否得到 Python 耗时？
4. **B2 · 提交与执行。** 实现 `kernel_reduction`。复核孤立样本的 256→32 次执行及六组整模的减少量。解释一次 Graph 主机提交为何仍有数百次 GPU 执行。用 `trace_inventory.csv` 找到标量读取。静态路径还改变了哪些工作？
5. **C1 · Amdahl 反推。** 在 `equivalent_share` 中用**同模式、同长度**的整模速度比 S 和局部速度比 k 计算 (1−1/S)/(1−1/k)。k=1 时返回 `None`，越界结果不裁剪。尝试滑块并解释为什么拟合份额依赖假设。
6. **C2 · 工程复盘。** 区分同模式内的后端收益与同后端的 static eager/graph 之比。分别报告 p50 节省、主机提交、kernel 计数与计时边界。设计固定物理卡、随机化准备顺序的复验。要评估 decode 或线上服务，还需测哪些环节？本节只做实验设计。
