# Evidence map / 数据出处

The [MIT license](../../../../LICENSE) covers both projects, copyright 2026 JYC. Link targets are pinned for audit. Local analysis makes no requests. / 两项目采用相同的 MIT 许可。以下链接固定版本，离线分析无需访问网络。

## FlashAttentionAnyCard · 2026-12-13

- [Report / 报告](https://github.com/jasonjiang8866/flashattentionanycard/blob/f8fc96bbf6f026acc4201c42cd371df2dc11eb00/examples/MINIMIND.md) · [Original JSON / 原始记录](https://github.com/jasonjiang8866/flashattentionanycard/blob/f8fc96bbf6f026acc4201c42cd371df2dc11eb00/runpod/evidence/minimind-20261213-record.json) · [Run 49107275541](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49107275541) · [Acceptance 49107992153](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49107992153)
- [Timing and coverage / 计时与覆盖](https://github.com/jasonjiang8866/flashattentionanycard/blob/95e485451615dc2a80ebc55ffb30022166f31aad/examples/minimind_prefill.py#L157-L218) · [FAAnyCard kernel](https://github.com/jasonjiang8866/flashattentionanycard/blob/95e485451615dc2a80ebc55ffb30022166f31aad/bo_kernel_tuner/kernels/rmsnorm.py) · [MiniMind upstream](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_minimind.py)
- The full source record has SHA-256 `4742b3296e9f1abb8c88aaa783f8b23f2368d2931e548b2050a9b19a73b7a523`.
- Only [result.report](minimind-20261213-report.json) is included locally. Preserve every sample and omit cloud lifecycle receipts. / 本地只收录完整实测报告，保留全部原始样本，省去云资源回执。
- To reproduce this file from the linked source record, run the following Python from this directory with the original JSON next to it. / 将原始 JSON 放在当前目录后可复现此文件。

```python
import json
from pathlib import Path

record = json.loads(Path("minimind-20261213-record.json").read_text())
report = record["result"]["report"]
Path("minimind-20261213-report.json").write_bytes(
    (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
)
```

- File SHA-256 is `077673d673096f60377339cbb90da127e9840438056456f060a54db9d21af3a4`. The report hash is `dffcac268c214869f07df9504e5ab19fe517544efebd237f6566e999ea9b2198` under Python `json.dumps(report, sort_keys=True)`. The runner hash is `a5ce6c824875923be0e73f20526603777980282520f1907fc47406700fd0ad67`. The archived `report.faanycard_revision` is the benchmark revision. It differs from the later results commit and the image source revision.
- In the local file use `timings.{128,512}.{rmsnorm,prefill}.{native,triton}.samples_ms`. Look up `protocol` and `paired_times` for the schedule. / 使用上述样本路径，源代码给出交替顺序。实测代码、镜像来源和报告收录版本分别记录。
- Matched FP16 weights, input seed 42, batch 1, full logits, no KV cache. Only the input and post-attention norms in each of eight decoder blocks change. S=127 appears in correctness checks only. / 两臂权重及输入相同，只有八层中每层两处归一化替换，127 仅测正确性。

## MLsysZero2Hero · 2026-12-09

- [Report / 报告](https://github.com/jasonjiang8866/MLsysZero2Hero/blob/cb117e7389c532fa00189a32caf1974ca4c09e12/docs/results/e02-48283962034.md) · [Original archive / 原始归档](https://github.com/jasonjiang8866/MLsysZero2Hero/blob/cb117e7389c532fa00189a32caf1974ca4c09e12/docs/results/e02-48283962034.zip) · [Run 48283962034](https://github.com/jasonjiang8866/MLsysZero2Hero/actions/runs/48283962034)
- [measure and run / 计时与采样](https://github.com/jasonjiang8866/MLsysZero2Hero/blob/c8d5d723a97339d72f89df50125826e33019fc77/src/mlsys_lab/e02.py#L87-L172) · [E02 kernel](https://github.com/jasonjiang8866/MLsysZero2Hero/blob/c8d5d723a97339d72f89df50125826e33019fc77/src/mlsys_lab/e02_kernel.py) · [Event selection / 事件筛选](https://github.com/jasonjiang8866/MLsysZero2Hero/blob/c8d5d723a97339d72f89df50125826e33019fc77/src/mlsys_lab/e01.py)
- File SHA-256 for [e02-48283962034.zip](../../../../docs/results/e02-48283962034.zip) is `3d0a8e167e2a38d87b0e527208fcf0d311db32b856bad0ac5f558195e6590481`.
- The ZIP contains a manifest, transfer receipt, summary and 20 Chrome JSON traces. Use `summary.json → cases[] → methods → {eager,fused} → samples_us`. `evidence.py` checks every member against the manifest and every trace against its method. / 校验 ZIP 及清单中 21 个数据成员，并将方法与对应的 trace 哈希绑定。20 条 trace 可解压后单独检查。
- In each case the runner iterates eager, then fused on zero-based even repeats and reverses the order on odd repeats. Traces were collected later, one call per method. / 每组偶数索引 eager 在先、奇数索引 fused 在先，性能计时后再单独采集每种方法的一次调用。
- Only archived accuracy summaries are checked. No model weights, tensor dumps or replay of numerical kernels are needed here. / 本案例校验归档中的精度结果，未重新运行模型或算子。

## Background / 原理

[CMU, performance and Amdahl’s law](https://users.ece.cmu.edu/~jhoe/course/ece643/latest/L05.pdf#page=24) · [NVIDIA CUDA C++ Best Practices Guide, Timing](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#timing)
