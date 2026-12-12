# E02 · 为 Attention 实现数值稳定的 Softmax

[English](softmax.md) · [RMSNorm 练习](README.zh-CN.md) · [课程地图](../../docs/curriculum.md)

一个 query 可以看到两个 key，第三个 key 被遮住。分数是 `[1000, 1000, −∞]`，上游梯度是 `[1, −2, 4]`。试着手算概率和分数的梯度。如果三个 key 都被遮住，下一层应该收到什么？

## 先手算一行

每行分数可以是有限值，也可以用 `−∞` 表示遮罩。先求行最大值 $m$，再计算 $u_i = \exp(x_i - m)$，最后除以 $\sum_j u_j$。例子中的分子为 `[1, 1, 0]`，所以概率 $p$ 为 `[0.5, 0.5, 0]`。减去最大值后，指数函数的输入都不大于零。

设 $g = \partial L / \partial p$，则分数的梯度为 $dx_i = p_i (g_i - \sum_j p_j g_j)$。上游梯度的加权平均是 −0.5，结果为 `[0.75, −0.75, 0]`。如果只对 `p.sum()` 求导，归一化后每行的梯度都为零，很多实现错误就会漏掉。

**整行遮罩。** 本实验约定这种行的输出和梯度都为零。把这一行用于平移的值设为零，除数设为一，避免两个负无穷相减产生 NaN，也避免除以零。输入中的 NaN 和正无穷超出本练习范围。

## 动手实现两个 kernel

1. 打开 [Triton 实现](../../src/mlsys_lab/e02_softmax.py)，遮住 `_forward` 和 `_backward` 的函数体。每个 program 处理一行，用 FP32 做归约，输出沿用输入精度。练习支持非空的 FP16、FP32 二维矩阵，最多 4,096 列，计算一阶梯度。
2. 一行有 1,000 个分数，实际会加载 1,024 个位置。最后 24 个位置应该如何参与最大值归约？假设整行都是负数，试着填零，推算分母会怎样变化。前向无效位置应填 `−∞`，反向无效位置应填零。
3. 保存前向概率供反向使用。按上游梯度自己的步长取数，广播后的行步长可能为零。跑完[测试](../../tests/test_e02.py)，解释为什么被遮住的位置即使有非零上游梯度，分数梯度仍为零。

## 运行与提交

使用 Linux、Python 3.12、PyTorch 2.9.0、Triton 3.5.0、NumPy 和 pytest。解释器验证可使用 CPU 版 PyTorch。在仓库根目录运行，每次指定新的输出文件。

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q tests/test_e02.py -k softmax
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m mlsys_lab.e02_softmax_lab --device cpu --output out/softmax-cpu.json
```

测试覆盖遮罩、大幅值输入、宽度边界和非连续梯度。实验程序用 CPU FP64 PyTorch 和 autograd 核对十组有限输入。比较宽度 1,024 和 1,000 时的 FP16、FP32 误差。固定 64 × 1,000，核对列步长 1 和 2 两组的输入哈希及上游梯度哈希是否分别相同。

在 NVIDIA GPU 上计时需使用支持 CUDA 的 PyTorch，并在未设置 `TRITON_INTERPRET` 的终端执行。

```bash
git rev-parse HEAD
PYTHONPATH=src python -m mlsys_lab.e02_softmax_lab --device cuda --output out/softmax-cuda.json
```

提交 JSON、代码版本、前向及梯度最大误差，并解释整行遮罩的处理。若有 CUDA 数据，再报告 PyTorch 与 Triton 的延迟中位数之比。预热后交替测量两种实现，每种采集七组 CUDA event 样本，每组调用 20 次。基线为在有限输入上运行的 `torch.softmax`。计时覆盖前向调用及其中的布局转换，出现减速也要记录。

**通往分块 Attention。** 将 `[0, 0, 2]` 在第二个分数后切开。第一块最大值为 0，分母为 2。读到第二块后最大值变成 2，先把旧分母乘以 $\exp(0-2)$，再加 1。试着推导累积的 value 向量加权和该怎样同步修正。
