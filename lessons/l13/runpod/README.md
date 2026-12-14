# L13 · The work finished. Is the Pod gone?

[简体中文](README.zh-CN.md) · [Curriculum](../../../docs/curriculum.md) · [Worked answers](ANSWERS.md)

**On-call exercise · 20 minutes · T0**　You need Python dictionaries, JSON and timestamps. Use Python 3.12 with its standard library. No network, credentials, GPU or spend. You can take this case independently of the distributed systems material in L13.

You take the pager on 13 December 2026. A single RTX 5090 passed 25 GPU tests. Its 36 searches produced 648 attempts and 216 confirmation pairs. The archive passed verification. GitHub Actions still shows a failed run, followed by a failed independent cleanup.

**Make a call before reading on.** Can you close the alert? Can you spend the same grant on another run? What evidence would prove that the resource is gone?

## 1　Read the receipts

This incident occurred in [FlashAttentionAnyCard #32](https://github.com/jasonjiang8866/flashattentionanycard/pull/32). Times are in Singapore time, truncated to seconds. Distinguish workflow update times from actual absence observations.

| Time | Evidence available | Conclusion |
| --- | --- | --- |
| 20:16:28 | Controller recorded creation intent | Start the conservative billing window here |
| 21:03:45 | The [origin](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49108313235) verified the archive and recorded `artifact_verified_cleanup_pending` | Computation and archive verification completed |
| 21:03:52 and 21:04:04 | The origin and [first independent cleanup](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113001973/attempts/1) failed. Both cleanup receipts said `unknown` | Keep the alert open. Charges may continue |
| Next | [Read-only inspection](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113259568) showed an empty object `{}` in both inventory and detail `mounts` | Reproduce the refusal without a GPU |
| 21:08:02 | [Targeted recovery](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113360615) verified the allocation, image, start time, GPU, region, disk and mounts, acted only on the original Pod and recorded a third consecutive absence | Recovery has evidence of release |
| 21:09:46 | [Independent observer, attempt 2](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113001973/attempts/2) completed eight consecutive absence checks | Close the orphan alert. Origin failure skipped formal acceptance. The one-off grant closed |

**Why did both paths fail?** Separate runners shared one predicate. The controller refused any detail value unequal to `[]`. Python evaluates `{} != []` as true, so both paths stopped before requesting removal. This is a common-mode failure. Inspection establishes the shape observed on this run. It cannot date a provider API change.

## 2　Reproduce and challenge the explanation

Run from the repository root. Open the generated file in a browser, or use the second command for a terminal-only replay.

```sh
python -S lessons/l13/runpod/replay.py --html out/L13-RunPod.html
python -S lessons/l13/runpod/replay.py
```

**Hypothesis**　Explicit empty containers can restore valid cleanup while rejecting attached storage and incomplete detail. Hold a unique temporary Pod and its ownership fixed. Cross 15 inventory inputs with 15 detail inputs for 225 pairs per rule.

| Rule | Decision |
| --- | --- |
| Historical baseline | Require `[]` in detail. Permit any falsy inventory value |
| Proposed shortcut | Check only Python truthiness in both views |
| #32 fix | Require `[]` or `{}` in live detail. Inventory may omit the field, but any supplied value must be one of those empty containers |

The `{}` and `{}` pair comes from the inspection. All other pairs are synthetic probes. Count omission separately from explicit `null`. An unsafe allow passes a case that must be blocked. A false refusal blocks a legitimate case. The counts measure coverage of these inputs. They cannot estimate production incident rates.

Start with **Incident**, then try **False** and **Missing**. Finally switch on the identity mismatch. Even two empty containers must fail when ownership conflicts. All decisions stay in memory.

## 3　Implement and defend a decision

Edit [exercise.py](exercise.py).

1. **A · Mounts**　Implement `mounts_ok(inventory, detail)`. Both arguments are decoded JSON objects. Return a Boolean. Explain why `{"network": []}` and the string `"[]"` must both fail.
2. **B · Consecutive evidence**　Implement `confirmed(observations, required)`. Count only the trailing streak of `"absent"`. Both `"present"` and `"unknown"` break it. Reject thresholds other than positive integers, including Booleans, with `ValueError`. Why is a total count wrong for `absent, unknown, absent`?
3. **C · Cost**　Recompute the estimate from seconds and the two hourly rates in [incident.json](incident.json). Suppose another 80 minutes were billed. Which limit would bind first, US$4 or 130 minutes? How much extra did the actual incident cost?
4. **D · Handoff**　Give one sentence each on computation, archive, release and formal acceptance. Propose a monitor that can still detect an orphan if this predicate fails again.

```sh
cd lessons/l13/runpod
python -S replay.py --check
python -S -m unittest -v test_lab
```

`--check` grades A and B and exits nonzero for unfinished work. Unit tests check the reference independently. Compare C and D with the [answers and primary evidence](ANSWERS.md). Decisions must match exactly. Round cost only at the end to six decimal places.

## 4　Compare the course controller

This repository originally required `{}`, the opposite of the old transfer detail rule. [MLsysZero2Hero #21](https://github.com/jasonjiang8866/MLsysZero2Hero/pull/21) addressed it. Read [matches and cleanup_owned](../../../src/mlsys_lab/cleanup.py) and [recovery](../../../src/mlsys_lab/controller.py). For known allocations the course uses a trusted journal, fresh identity checks, explicit termination permission and two consecutive rounds of paired detail and inventory absence. A lost create acknowledgement also requires a unique candidate.

Three checks, eight checks and two rounds belong to different paths. Honor each project's own authorization and persistent storage policy. This classroom model omits provider clients, credentials, retries and writes. It cannot verify current account state or authorize any live action.
