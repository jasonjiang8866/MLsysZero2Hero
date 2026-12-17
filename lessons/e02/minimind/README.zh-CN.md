# E02 进阶 · 从 RMSNorm 到 MiniMind 整模吞吐

[English](README.md) · [E02 前向练习](../README.zh-CN.md) · [数据与版本](data/SOURCES.md)

**继续学习[案例二 · CUDA Graph 回放](graph_replay/README.zh-CN.md)。** 用 12 月 15 日另一张物理 RTX 4090 的数据，比较 eager、static eager 与 graph。

**问题**  同样是 RTX 4090 上的 RMSNorm，为什么孤立延迟下降约 46%，MiniMind 的 prefill 吞吐却只涨了不到 0.5%？你将用两份实测归档，决定哪些数字可以放进同一个公式。

先修知识为 Python、[RMSNorm 融合](../README.zh-CN.md)和中位数。本节属于 T0，使用 Python 3.12 标准库和仓库中的两份历史记录。完成练习无需安装依赖、下载权重或启动 GPU。

**做个预测。** MiniMind 的 8 个解码块各替换两处归一化。如果把单算子的节省乘以 16，能预测完整前向的节省吗？先写下你认为必须成立的条件。希望独立作答时，请先读作业并编辑 [exercise.py](exercise.py)。

## 运行

从仓库根目录进入本课。后续命令都在同一目录执行。

```sh
cd lessons/e02/minimind
python -m unittest -v test_lab
python check_work.py --reference
python analyze.py
```

最后一条命令用参考实现重新计算并导出表格和图表。在浏览器中打开仓库根目录下的 `out/e02-minimind/RMSNorm-Lab.html`，切换语言和序列长度。完成每个函数后可以检查自己的进度。未完成的 TODO 会单独报出。全部通过后再生成自己的结果。

```sh
python check_work.py
python analyze.py --student --out ../../../out/e02-minimind-student
```

## 取出第一对

```python
from evidence import load_mini, mini_arms, load_e02

r = load_mini()
a, b = mini_arms(r, 128, "prefill")
print(a[0], b[0], a[0] - b[0])  # µs
cases, traces = load_e02()
m = cases[0]["methods"]["eager"]
print(m["samples_us"], len(traces[m["trace"]]))
```

最后打印的数字是原始事件总数。你需要自己筛选出 GPU kernel。配对键包括实验、工作负载、形状、精度、步长和原始索引。相同编号的孤立样本和整模样本属于两次不同的测量，不能互相相减。

## 作业

1. **A1 · 配对与单位**。在 `paired` 中返回两臂 p50、未缩放 MAD、加速比、有符号延迟变化、固定工作量吞吐增幅和逐对差。比较中位数之差与差的中位数。按长度复算 tokens/s。MiniMind 原始数是每次的 ms，E02 已是每次的 µs。
2. **A2 · 顺序**。在 `by_order` 中按原始零基索引拆分 AB 和 BA。A 为 native 或 eager，B 为 Triton 或 fused。始终计算 A−B，平局单列。解释为何两种长度的胜数相同仍不足以作出性能承诺。
3. **A3 · 敏感性**。在 `block_deltas` 中把相邻 AB、BA 两个差取均值，检查这 15 个块的中位数和正值数。写明这能抵消哪种位置效应。尝试输入 7 对，指出不能丢掉第七对的原因。
4. **B1 · Amdahl 定律**。在 `amdahl` 中计算整模加速比。试 f=0、1%、5%、100% 和局部变慢的情形。若 f=1%，把这部分时间降到零，吞吐上限是多少？
5. **B2 · 外推与反推**。在 `scenarios` 中只取同一 S 的两项 MiniMind 汇总。分别算出单次差乘 16、其隐含基线占比、预测吞吐增幅和拟合实测值的等效占比。列出让推算成立的假设。
6. **C · 复核全部 trace**。在 `kernels` 中按时间排序有效事件。复算十组各 7 对的延迟，查看 FP16、64×1024、s1 的转换事件，再比较 64×1000 的步长。解释哪些因果判断超出了证据范围。
7. **D · 做决定**。用三句话写出观测、限制和下一轮验证设计。区分 prefill、decode、在线服务。本次不执行新实验。

## 自查

[双语参考答案与五张图](ANSWERS.md) · [参考实现](solution.py) · [回归测试](test_lab.py)

在仓库的 `out/e02-minimind/` 中分别核查两组数据。

- `minimind_pairs.csv` 有 120 行，按 S 和 scope 分组。`e02_pairs.csv` 有 70 行，按 case 分组。使用原始全精度数据做计算。
- `e02_cases.csv` 给出十组汇总，`trace_inventory.csv` 列出 20 个文件及其 SHA-256。`results.json` 中时间均为 µs，百分数以 100 为基数，f 保留为比例。

如需测试讲义控件，可选用 Node.js 内置模块运行 `node test_controls.cjs ../../../out/e02-minimind/RMSNorm-Lab.html`。该测试用模拟元素检查交互逻辑，未覆盖浏览器布局。
