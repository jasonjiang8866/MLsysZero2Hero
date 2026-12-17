# Evidence / 数据出处

Both projects share the [MIT license](../../../../../LICENSE), JYC 2026. Trace schema and exclusive-bucket semantics follow [FAAnyCard examples/minimind_trace.py](https://github.com/jasonjiang8866/flashattentionanycard/blob/991645004e1f62f5f5c108fcb900dfac1cde48b3/examples/minimind_trace.py). The lesson's CPU trace parser independently implements the priority sweep and GPU interval union. / CPU 重算逻辑独立实现，遵循源项目计时分类。

- [PR #37](https://github.com/jasonjiang8866/flashattentionanycard/pull/37), pinned head `991645004e1f62f5f5c108fcb900dfac1cde48b3`. See [experiment documentation](https://github.com/jasonjiang8866/flashattentionanycard/blob/991645004e1f62f5f5c108fcb900dfac1cde48b3/examples/MINIMIND.md) and [archived record](https://github.com/jasonjiang8866/flashattentionanycard/blob/991645004e1f62f5f5c108fcb900dfac1cde48b3/runpod/evidence/minimind-20261215-record.json).
- [Measured code 4a3378f](https://github.com/jasonjiang8866/flashattentionanycard/commit/4a3378fb7dd8335df0c5cfd82614323ea1f35a8b). See original run [49439121855](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49439121855) and independent acceptance [49440381930](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49440381930).
- [Original artifact 16832962347](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49439121855/artifacts/16832962347), scheduled expiry 2027-01-14. The ZIP has SHA-256 `b69a17caf8bac1b9b5d50c8753b207bfa21de4ee792e89ec465b5b7d64650bb7`, matching the record.
- [The original report](minimind-20261215-report.json) comes from the ZIP’s `result.json` → `report`, serialized as `json.dumps(report,sort_keys=True,indent=2)+'\n'`. Canonical report SHA-256 (Python `json.dumps(report,sort_keys=True)` UTF-8 bytes without newline) `c89cb4ff955fe8cc853378f546a5ac40157991e936aeeb0a506bc5287fb345e9` matches PR #37 and original result. All original samples remain unmodified.
- The original ZIP member `minimind.tar.gz` contains 20 Chrome JSON traces, 1,738,103 compressed bytes, SHA-256 `d7c4e22d2451a26ddb6159dd83f0b2f370b7666df242057545d69739be8fb788`. We verified the compressed member and all 20 original file digests against the pinned record locally. The repository excludes raw traces, logs and allocation receipts.
- The benchmark used MiniMind revision `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`. SFT checkpoint SHA-256 `5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0`. Python 3.12.16, Torch 2.9.0+cu128, Triton 3.5.0, Transformers 4.57.6, driver 595.112.07. Refer to complete report for full configuration.

## Physical GPU separation / 物理卡隔离

| Date | Run | GPU UUID | Role |
|---|---|---|---|
|2026-12-13|49107275541|d8964693-8df0-7d3f-783d-e0b7adeffa06|Case I, historical eager study only|
|2026-12-15|49439121855|2349605e-3176-31c5-6961-18cb5d516508|Case II, all six prefill rows|

UUIDs checked against the [old record](https://github.com/jasonjiang8866/flashattentionanycard/blob/991645004e1f62f5f5c108fcb900dfac1cde48b3/runpod/evidence/minimind-20261213-record.json) and the new original report. The same model of GPU does not mean the same physical GPU. Case I's separate December 9 E02 20 traces are not this archive. No historical cross-card timings are included in Case II calculations. / 两组 trace 和两个日期均明确隔离。

## Two levels of verification / 两种复核范围

- `python audit.py` checks the canonical report and [histogram](kernel-start-counts.json) hashes, recomputes the timing statistics, and verifies all 20 summary identities, count totals, host category sums and kernel-span identities. The trace SHA-256 values in the report and exported inventory are the published digests. This path does not read the raw files.
- `python audit.py --archive /path/to/minimind.tar.gz` additionally verifies the original compressed archive and every member hash, parses the JSON, and compares every host and device summary field and every histogram bin. Use the tar member inside the original Actions ZIP, or the identical copy named `minimind-20261215-traces.tar.gz` from the offline course pack. The parser reads members in memory. Keep the raw archive outside the repository.
- The original archive may expire. All default exercises, tests and the HTML build run offline from the checked-in files.

默认命令重算配对统计，核验公开摘要内部关系和分桶总数。导出的 SHA-256 来自公开报告。持有本地原始归档时，传入 `--archive` 可额外校验压缩包和 20 个文件的哈希，重算全部主机与设备摘要、逐桶比对。请使用 Actions ZIP 内的 tar.gz 或离线课程包中相同的文件，保存在仓库外。原始附件到期不影响默认练习。

For the public fixture use `result.report` from the pinned JSON. Eager wall measurements live under `timings[S][workload]`. The other wall samples live under `diagnostics.measurements[S][workload][mode].wall`. The same mode entries contain `host_submit`, `stream_span` and the two `traces` summaries. The [measurement code](https://github.com/jasonjiang8866/flashattentionanycard/blob/4a3378fb7dd8335df0c5cfd82614323ea1f35a8b/examples/minimind_diagnostics.py) defines the passes.

Each histogram has 100 integer bins. For each mode/workload/length, use the larger profiled kernel span of its two arms as the shared window W in µs. Subtract each arm's own first kernel start from each start in that arm. Increment `all[min(99, floor(100 × offset / W))]` and, for a Triton RMSNorm kernel, the corresponding `fused` bin. The [parser](../audit.py) reproduces these counts. No absolute timestamps, stack frames or event payloads are stored in the histogram. A kernel may run across many bins and is counted once.

每个条件取两臂较长的 kernel 跨度为公共窗口，各自从首个 kernel 起点归零，等分 100 桶。`all` 计所有 kernel 的开始次数，`fused` 是其中 Triton RMSNorm 的次数。长 kernel 只在起点计一次，空桶也可能有正在执行的 kernel。该图无法还原逐事件时长。
