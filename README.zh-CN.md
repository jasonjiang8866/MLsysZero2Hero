# MLsysZero2Hero

[English](README.md)

面向已有机器学习和编程基础的学习者，以实验和项目为核心，走向 **ML Systems / AI Infra 与 GPU Kernel Engineering**。

“Zero”指零系统优化经验。先修要求：Python、PyTorch tensor/autograd、基本线性代数、Linux 和 Git；kernel 路线补充 C++/CUDA 基础。

**动手实验。** [E00 已在 RTX 4090 上通过端到端验收](https://github.com/jasonjiang8866/MLsysZero2Hero/actions/runs/44523422041)。下一课 [E01 · GPU 在等什么？](lessons/e01/README.zh-CN.md) 用单卡对比主机供数延迟与小算子启动开销。讲义和实验程序可在本地使用，[四组 RTX 4090 原始 trace 和诊断结果](docs/results/e01-45288496471.md)已可离线复查。接着进入 [E02 · 动手写一个融合的 RMSNorm 算子](lessons/e02/README.zh-CN.md)，比较手写前向 kernel 与 PyTorch eager 的数值误差、启动次数和延迟。 [十组 RTX 4090 实测与 20 份 trace](docs/results/e02-48283962034.md)。

**E02 进阶 · CPU 练习。** [RMSNorm 延迟降了 46%，为什么 MiniMind 的 prefill 吞吐只涨了不到 0.5%？](lessons/e02/minimind/README.zh-CN.md) 用真实配对数据检验 Amdahl 定律的假设和执行顺序偏差。

**E02 · [CUDA Graph 回放下的 RMSNorm 融合](lessons/e02/minimind/graph_replay/README.zh-CN.md)。** 两个后端都只提交一次 Graph，为什么其中一个少执行了 112 次 kernel？在双语离线页面里，用另一张 RTX 4090 的配对数据比较 eager、static eager 和回放。

## 从一个问题开始

**2,048 张 GPU，为什么还需要等待？**

开篇以 DeepSeek-V3 的 H800 训练系统引出 GPU 空转、expert 路由、节点内外通信，以及计算与通信重叠。后续章节用小实验逐步回答，最后完整复盘。R1 用于延伸 V3-Base 上的强化学习后训练；V3 基础设施技术不统一归到 R1 名下。

[开始 L00 · 跟着一个 token 走过 H800 集群](lessons/l00/README.zh-CN.md)。用 15 分钟预测三种专家布局的跨节点发送量，再检验算子快一倍能省几毫秒。只需 Python 标准库。

## 学习路线

| 阶段 | 范围 | 学员交付 |
| --- | --- | --- |
| 共同基础 | 测量、profiling、GPU 执行与内存、基础算子 | 可复现诊断和数值测试 |
| Kernel engineering | CUDA/Triton、GEMM、reduction、高效 attention、调优 | 正确算子与不同 shape 的性能分析 |
| ML systems | 集合通信、拓扑、分布式训练/attention、MoE、serving | 扩展效率和延迟报告、设计依据 |
| 综合应用 | DeepSeek 案例、RL 系统与毕业项目 | 端到端分析、代码和复现记录 |

两条路线都学习通信和 profiling 基础，进阶实现深度不同。

- [完整课表](docs/curriculum.md)
- [开发里程碑](docs/roadmap.md)
- [RunPod 实验与预算](runpod/README.md)

## 课程标准

每课未来提供独立中英文讲义，相同 lesson ID，共用代码、测试、数据和图表；包括术语对照、先修知识、硬件要求、练习和参考答案。每次实验包含假设、基线、正确性门槛、测量方法、观察与局限。合理解释一次未能加速的优化也是有效成果。

实验分级：CPU/参考 trace、单卡、2–4 卡、已验证网络条件的多节点。模拟拓扑结果不能冒充真实集群测量，单卡学员可以完成核心课程。

## 首轮实验额度

项目所有者于 2026-11-16（新加坡时间）授权 **US$20、1000 分钟**。暂按所有已分配 GPU 的累计分钟数保守记账，包含启动和重试；计划将临时存储、清理等费用也纳入 US$20 内。累计准入逻辑已实现并通过离线测试，[E00 控制器](runpod/e00.md)现已接入课程远程账本。

E00 和 E01 已通过手动 GPU 工作流使用仓库配置的 RunPod 凭据。各实验额度见[实验计划与记账规则](runpod/README.md)。

## 许可证

[MIT](LICENSE)。引用的外部论文、图表和数据保留各自许可证；课程解释和示意图应自行制作并注明来源。
