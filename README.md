# MLsysZero2Hero

[简体中文](README.zh-CN.md)

A bilingual, experiment-driven path from machine learning development to **ML Systems / AI Infrastructure and GPU Kernel Engineering**.

For learners who can already code and train a model. “Zero” means no prior systems-optimization experience. Python, PyTorch tensors/autograd, basic linear algebra, Linux and Git are prerequisites; C++/CUDA foundations are taught on the kernel track.

**Start the labs.** [E00 passed on an RTX 4090](https://github.com/jasonjiang8866/MLsysZero2Hero/actions/runs/44523422041). In [E01 · Why is the GPU waiting?](lessons/e01/README.md), compare host delays and fragmented launches on one GPU. The lesson and runner are available for local use. [Four RTX 4090 traces and worked diagnosis](docs/results/e01-45288496471.md) are available for offline study. Continue with [E02 · Write a fused RMSNorm kernel](lessons/e02/README.md) to implement a forward kernel and compare its accuracy, launch count and latency with eager PyTorch. [RTX 4090 results and 20 traces](docs/results/e02-48283962034.md).

**E02 advanced · CPU lab.** [Why did a 46% reduction in RMSNorm latency yield less than 0.5% higher MiniMind prefill throughput?](lessons/e02/minimind/README.md) Test the assumptions behind Amdahl’s law and inspect execution order with real pairs.

**E02 · [RMSNorm fusion under CUDA Graph replay](lessons/e02/minimind/graph_replay/README.md).** Both backends submit one graph. Why does one execute 112 fewer kernels? Compare eager, static eager and replay on a separate RTX 4090 in the bilingual offline guide.

## Start with a question

**Why would 2,048 GPUs spend time waiting?**

Our opening case follows DeepSeek-V3's H800 training system: GPU idle time, expert routing, intra-node/inter-node communication, and computation–communication overlap. Later chapters revisit these questions through small experiments and a detailed case study. R1 extends the story to reinforcement-learning post-training on V3-Base; it is not the source of all V3 infrastructure techniques.

[Start L00 · Follow one token across the H800 cluster](lessons/l00/README.md). In 15 minutes, predict dispatch bytes for three expert layouts and test whether halving compute time changes the critical path. Python standard library only.

## Learning route

| Stage | Scope | Evidence learners produce |
| --- | --- | --- |
| Common core | Measurement, profiling, GPU execution and memory, basic kernels | Reproducible diagnosis and numerical tests |
| Kernel engineering | CUDA/Triton, GEMM, reductions, efficient attention, tuning | Correct kernel and shape-dependent benchmark |
| ML systems | Collectives, topology, distributed training/attention, MoE, serving | Scaling/latency report and a justified design |
| Integration | DeepSeek case study, RL systems and capstone | End-to-end analysis, code and reproducibility record |

Both tracks learn communication and profiling fundamentals. Advanced implementation depth differs by track.

- [Full curriculum / 课程总表](docs/curriculum.md)
- [Development milestones / 开发里程碑](docs/roadmap.md)
- [RunPod experiment plan / 实验与预算](runpod/README.md)

## How the course is built

Each lesson will have separate English and Chinese explanations with the same lesson ID, shared code/tests/data/figures, bilingual terminology, prerequisites, hardware requirements, exercises and solutions. Every experiment states a hypothesis, baseline, correctness gate, measurement method, observations and limitations. A well-explained optimization that fails to improve performance is a valid result.

Experiments are tiered: CPU/reference-trace access; one GPU; 2–4 GPUs; verified multi-node hardware. Simulated topology results will never be presented as physical cluster measurements. Single-GPU learners can complete the core.

## Initial experiment envelope

The owner authorized **US$20 and 1,000 minutes** for this project's initial experiments on 2026-11-16 (Asia/Singapore). We conservatively account time as aggregate allocated GPU-minutes, including startup and retries. The plan keeps all charges within US$20, including temporary storage and cleanup. Cumulative admission logic is implemented and tested offline; the [E00 controller](runpod/e00.md) uses the dedicated course ledger.

The manual GPU workflows used the configured RunPod credential for E00 and E01. See the [experiment plan and ledger policy](runpod/README.md) for per-experiment limits.

## License

[MIT](LICENSE). External papers, figures and datasets retain their respective licenses; course diagrams and explanations should be original with attribution.
