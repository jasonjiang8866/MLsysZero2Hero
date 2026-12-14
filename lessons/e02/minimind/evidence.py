"""Read immutable local snapshots without extracting a ZIP or running model code."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
DATA = ROOT / "data"
RESULTS = REPO / "docs" / "results"
MINI = "minimind-20261213-report.json"
E02 = "e02-48283962034.zip"
HASH = {
    MINI: "077673d673096f60377339cbb90da127e9840438056456f060a54db9d21af3a4",
    E02: "3d0a8e167e2a38d87b0e527208fcf0d311db32b856bad0ac5f558195e6590481",
}
SHAPES = ((1, 1024, 1), (64, 1024, 1), (512, 1024, 1), (64, 1000, 1), (64, 1000, 2))
DTYPES = ("float32", "float16")
METHODS = ("eager", "fused")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_original(name, folder=None):
    if folder is None:
        folder = RESULTS if name == E02 else DATA
    raw = (folder / name).read_bytes()
    require(sha(raw) == HASH[name], "SHA-256 mismatch for " + name)
    return raw


def validate_mini(r):
    # Both the archived run and its independent acceptance recorded this digest.
    h = sha(json.dumps(r, sort_keys=True, allow_nan=False).encode())
    require(
        h == "dffcac268c214869f07df9504e5ab19fe517544efebd237f6566e999ea9b2198", "report digest"
    )
    require(
        r["faanycard_revision"] == "95e485451615dc2a80ebc55ffb30022166f31aad"
        and r["minimind_revision"] == "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98",
        "unexpected model revision",
    )
    require(
        r["protocol"]
        == dict(
            timer="synchronized eager wall time, alternating AB/BA",
            op_calls_per_sample=32,
            prefills_per_sample=1,
            repeats_per_arm=30,
            warmup_per_arm=10,
        ),
        "MiniMind protocol",
    )
    require(
        r["batch"] == 1
        and r["dtype"] == "torch.float16"
        and r["passed"]
        and not r["use_cache"]
        and r["logits_to_keep"] == 0,
        "model configuration",
    )
    names = {
        f"model.layers.{i}.{n}"
        for i in range(8)
        for n in ("input_layernorm", "post_attention_layernorm")
    }
    require(
        r["replaced_norms"] == len(names) and set(r["timings"]) == {"128", "512"},
        "wrong timed lengths or replacements",
    )
    for s in ("127", "128", "512"):
        c = r["correctness"][s]
        require(
            c["passed"]
            and c["logits"]["passed"]
            and c["logits_shape"] == [1, int(s), 6400]
            and c["calls_by_layer"] == dict.fromkeys(names, 1)
            and set(c["layers"]) == names
            and all(x["passed"] for x in c["layers"].values()),
            "correctness or coverage",
        )
    for t in r["timings"].values():
        require(
            t["op_calls_including_warmup"] == 10 + 30 * 32
            and t["prefill_calls_including_warmup"] == dict.fromkeys(names, 40),
            "timed call count",
        )
        for section in ("rmsnorm", "prefill"):
            for name in ("native", "triton"):
                require(len(t[section][name]["samples_ms"]) == 30, "missing MiniMind pairs")
    return r


def load_mini(folder=DATA):
    return validate_mini(json.loads(read_original(MINI, folder)))


def mini_arms(report, s, section):
    """Only a unit conversion. Stored samples already represent a single call."""
    t = report["timings"][str(s)][section]
    return tuple([1000 * x for x in t[name]["samples_ms"]] for name in ("native", "triton"))


def case_id(c):
    return "{}-{}x{}-s{}".format(c["dtype"], *c["shape"], c["strides"][1])


def load_e02(folder=RESULTS):
    with zipfile.ZipFile(io.BytesIO(read_original(E02, folder))) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        require(manifest == json.loads(archive.read("transfer.json")), "transfer receipt")
        job = manifest["runtime"]["job"]
        require(
            job["attempt"] == "E02-48283962034-1"
            and job["source_sha"] == "c8d5d723a97339d72f89df50125826e33019fc77",
            "E02 job",
        )
        ids = {f"{d}-{r}x{w}-s{s}" for d in DTYPES for r, w, s in SHAPES}
        names = {f"{key}-{arm}.json" for key in ids for arm in METHODS}
        require(
            set(manifest["files"]) == names | {"summary.json"}
            and set(archive.namelist())
            == names | {"manifest.json", "transfer.json", "summary.json"}
            and len(archive.namelist()) == 23,
            "unexpected archive members",
        )
        payload = {}
        for name, item in manifest["files"].items():
            raw = archive.read(name)
            require(item["bytes"] == len(raw) and sha(raw) == item["sha256"], "manifest " + name)
            payload[name] = json.loads(raw)
    summary = payload.pop("summary.json")
    require(
        summary["experiment"] == "E02-RMSNorm-forward"
        and summary["repeats"] == 7
        and summary["calls_per_sample"] == 20,
        "E02 protocol",
    )
    cases = summary["cases"]
    require(len(cases) == 10 and {case_id(c) for c in cases} == ids, "E02 grid")
    for c in cases:
        require(set(c["methods"]) == set(METHODS), "E02 methods")
        for arm, m in c["methods"].items():
            name = f"{case_id(c)}-{arm}.json"
            require(
                m["trace"] == name and m["trace_sha256"] == manifest["files"][name]["sha256"],
                "trace binding " + name,
            )
            require(
                len(m["samples_us"]) == 7 and 0 <= m["max_tolerance_ratio"] <= 1,
                "invalid E02 timings or reference comparison",
            )
    for dtype in DTYPES:
        views = [c for c in cases if c["dtype"] == dtype and c["shape"] == [64, 1000]]
        require(
            len({(v["input_sha256"], v["weight_sha256"]) for v in views}) == 1,
            "stride controls use different values",
        )
    return cases, {name: trace["traceEvents"] for name, trace in payload.items()}
