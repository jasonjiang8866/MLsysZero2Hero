# L13 · 实验跑完了，Pod 释放了吗？

[English](README.md) · [课程总表](../../../docs/curriculum.md) · [参考解答](ANSWERS.md)

**值班练习 · 20 分钟 · T0**　会读 Python 字典、JSON 和时间戳即可。使用 Python 3.12 标准库，无需网络、凭据或 GPU，费用为零。可独立于 L13 的分布式系统内容学习。

2026 年 12 月 13 日晚，你接手一台 RTX 5090 的实验。25 项 GPU 测试通过，36 组搜索共完成 648 次尝试和 216 对确认测量。归档已校验，GitHub Actions 却报红。独立清理任务也失败了。

**先写下你的判断。** 此刻能否关闭告警？能否用原授权再启动一次？需要哪一份证据才能证明资源已释放？

## 1　先读回执，再定性

这是 [FlashAttentionAnyCard #32](https://github.com/jasonjiang8866/flashattentionanycard/pull/32) 的真实事故。时间为新加坡时间，截到秒。工作流更新时间与资源观测时间分开列出。

| 时间 | 当时掌握的证据 | 可以得出的结论 |
| --- | --- | --- |
| 20:16:28 | 控制器记录创建意图 | 从这里起算保守计费窗口 |
| 21:03:45 | [原任务](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49108313235)校验归档，写入 `artifact_verified_cleanup_pending` | 计算和归档校验已完成 |
| 21:03:52、21:04:04 | 原任务与[首次独立清理](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113001973/attempts/1)先后失败，清理回执均为 `unknown` | 仍有计费风险，保留告警 |
| 随后 | [只读检查](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113259568)显示列表和详情的 `mounts` 都是空对象 `{}` | 可以复现同一处拒绝 |
| 21:08:02 | [定向恢复](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113360615)核实分配身份、镜像、启动时间、设备、地区、磁盘和挂载，仅处理原 Pod。第 3 次连续观测确认不存在 | 恢复任务已有释放证据 |
| 21:09:46 | [独立观察器第二次运行](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113001973/attempts/2)完成连续 8 次缺席观测 | 可关闭该 Pod 的遗留告警。原任务失败，正式验收步骤跳过，单次授权已关闭 |

**为什么两次都失败？** 两个执行器都调用同一个挂载判断。详情只要不等于 `[]` 就提前拒绝，`{} != []` 在 Python 中成立。于是两条路径都在发出删除请求前停下。这是共因失效（common-mode failure）。只读检查揭示了真实返回格式，无法据此断言供应商何时改变了 API。

## 2　复现和反证

在仓库根目录执行。第一条命令生成可直接打开的中英双语互动页，第二条只在终端输出结果。

```sh
python -S lessons/l13/runpod/replay.py --html out/L13-RunPod.html
python -S lessons/l13/runpod/replay.py
```

**假设**　仅接受明确的空容器，可以修复空对象误拒，同时挡住持久卷和不完整的详情。对比下列三种判断，固定唯一、归属一致的临时 Pod。列表和详情各取 15 个输入，穷举 225 对。

| 判断 | 做法 |
| --- | --- |
| 历史基线 | 详情必须是 `[]`，列表中的值只要为假就通过 |
| 待检验的捷径 | 列表和详情都只看 Python 真假值 |
| #32 修复 | 实时详情必须是 `[]` 或 `{}`。列表可缺少该字段，一旦提供也必须是这两种空容器之一 |

只有 `{}` 与 `{}` 这对来自本次只读观测，其余为合成反例。字段缺失与显式 `null` 分开计数。误放指本应拦截却通过检查，误拒指本应通过却被拦截。矩阵测试的是规则覆盖，不能推算线上故障概率。

先选“事故原样”，再试“假值”和“详情缺字段”。最后打开身份不符开关。即使两个容器都空，归属冲突也必须拦截。全程只返回模拟判断。

## 3　自己实现

编辑 [exercise.py](exercise.py)，每题都要给出可验证的判断。

1. **A · 挂载**　实现 `mounts_ok(inventory, detail)`。传入两个已解码 JSON 对象。返回严格的布尔值。解释为什么 `{"network": []}` 和字符串 `"[]"` 都要拒绝。
2. **B · 连续观测**　实现 `confirmed(observations, required)`。只统计结尾连续的 `"absent"`，`"present"` 和 `"unknown"` 都中断计数。阈值必须是正整数，布尔值也要抛出 `ValueError`。用 `absent, unknown, absent` 解释为什么累计两次会出错。
3. **C · 成本**　用 [incident.json](incident.json) 中的秒数、GPU 和磁盘小时费率重算估值。假设额外计费 80 分钟，US$4 与 130 分钟哪道上限先触发？这次故障究竟多花了多少钱？
4. **D · 交接**　分别写一句话描述计算、归档、资源释放和正式验收。提出一种即使清理代码再次失效也能发现遗留资源的监控方式。

```sh
cd lessons/l13/runpod
python -S replay.py --check
python -S -m unittest -v test_lab
```

`--check` 批改 A、B，未完成时返回非零状态。单元测试独立检查参考实现。C、D 对照[解答和原始证据](ANSWERS.md)。布尔判断必须精确，金额保留六位小数，最后一步再舍入。

## 4　带回课程控制器

课程仓库曾只接受 `{}`，恰好与事故中的旧详情判断相反。[MLsysZero2Hero #21](https://github.com/jasonjiang8866/MLsysZero2Hero/pull/21) 修正了这一点。阅读 [matches 与 cleanup_owned](../../../src/mlsys_lab/cleanup.py) 和 [恢复流程](../../../src/mlsys_lab/controller.py)。已知分配依赖可信日志、身份复核、显式终止许可和连续两轮详情与列表交叉确认。丢失创建回执时还要检查唯一候选。

3 次、8 次和 2 轮分别属于不同流程。实际操作必须遵守各项目自己的授权和持久卷策略。教学模型省略真实客户端、凭据、重试和写操作。它无法证明当前账户状态，也不能授权释放任何资源。
