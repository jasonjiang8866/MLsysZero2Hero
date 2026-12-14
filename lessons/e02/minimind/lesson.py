"""Render a standalone two-language reading view from analysis outputs."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def wrap(s, content):
    return f'<div class="variant s{s}">{content}</div>'


def bars(s, r):
    op, pf = r["rmsnorm"], r["prefill"]

    def barset(title, m, unit, scale, precision, change, caption):
        html = f'<div class="bars"><span class="sub">{title}</span><div class="big">{change}</div>'
        html += f'<div class="foot">{caption}</div>'
        for role, name in (("a", "Native"), ("b", "Triton")):
            value = m[role + "50"] / scale
            width = 100 * m[role + "50"] / m["a50"]
            html += (
                f'<div class="track {role}"><div class="bar" style="width:{width:.6f}%"></div>'
                f"<span>{name}</span><b>{value:.{precision}f} {unit}</b></div>"
            )
        return html + "</div>"

    opchart = barset(
        "[[孤立 RMSNorm|Isolated RMSNorm]]",
        op,
        "µs",
        1,
        3,
        f"−{-op['latency_pct']:.2f}%",
        "[[单次延迟变化|Latency change per call]]",
    )
    pfchart = barset(
        "[[完整 prefill|Full prefill]]",
        pf,
        "ms",
        1000,
        4,
        f"+{pf['gain_pct']:.3f}%",
        "[[吞吐变化 · 下图为延迟|Throughput change · bars show latency]]",
    )
    return (
        f'<div class="two">{opchart}{pfchart}</div>'
        f'<div class="figfoot"><b>S = {s}</b><span>'
        "[[各图以自己的 native 延迟为 100%|"
        "Each plot uses its own native latency as 100%]]</span></div>"
    )


def mini_rows(mini):
    rows = []
    for s, r in mini.items():
        for key, label in (("rmsnorm", "RMSNorm"), ("prefill", "Prefill")):
            st = r[key]
            tps = f"{st['a_tps']:,.0f} → {st['b_tps']:,.0f}" if key == "prefill" else "—"
            rows.append(
                f"<tr><td>{s}</td><td>{label}</td><td>{st['a50']:,.4f}</td>"
                f"<td>{st['b50']:,.4f}</td><td>{st['speedup']:.4f}×</td>"
                f"<td>{st['gap']:.4f}</td><td>{st['paired50']:.4f}</td>"
                f"<td>{st['wins']}/{st['n']}</td><td>{tps}</td></tr>"
            )
    return "".join(rows)


def strat_rows(mini):
    rows = []
    for s, r in mini.items():
        st = r["prefill"]
        cells = ""
        for idx in ("AB", "BA"):
            grp = st["orders"][idx]
            color = "warm" if idx == "AB" else "cool"
            cells += f'<td class="{color}">{grp["paired50"]:+.3f} · {grp["wins"]}/{grp["n"]}</td>'
        rows.append(
            f"<tr><td>{s}</td>{cells}<td>{st['paired50']:+.4f}</td>"
            f"<td>{st['mad_a']:.3f}</td><td>{st['block50']:+.4f}</td></tr>"
        )
    return "".join(rows)


def scenario_rows(mini):
    rows = []
    for s, r in mini.items():
        o, m, c = r["rmsnorm"], r["prefill"], r["scenario"]
        rows.append(
            f"<tr><td>{s}</td><td>{o['gap']:.5f}</td><td>{c['naive_us']:.3f}</td>"
            f"<td>{m['gap']:.3f}</td><td>{c['naive_gain_pct']:+.3f}%</td>"
            f"<td>{m['gain_pct']:+.4f}%</td><td>{c['equivalent_f'] * 100:.4f}%</td></tr>"
        )
    return "".join(rows)


def trace_table(e02):
    options, bodies = [], []
    chosen = "float16-64x1024-s1"
    for name, r in e02.items():
        dtype, shape, stride = name.split("-")
        sel = name == chosen
        pretty = f"{dtype.replace('float', 'FP')} · {shape.replace('x', ' × ')} · {stride}"
        options.append(f'<option value="{name}" {"selected" if sel else ""}>{pretty}</option>')
        body = f'<div data-case="{name}" {"" if sel else "hidden"}>'
        for method in ("eager", "fused"):
            m = r["methods"][method]
            tokens = []
            for i in range(1, m["count"] + 1):
                label = "RMS" if method == "fused" else str(i)
                kind = "copy" if i in m["copies"] else method
                tokens.append(f'<span class="launch {kind}">{label}</span>')
            body += (
                f'<div class="launches"><b>{method} · {m["count"]}</b>{"".join(tokens)}</div>'
                f'<div class="file">{m["trace"]}</div>'
            )
        a, b = r["methods"]["eager"], r["methods"]["fused"]
        body += (
            f'<div class="traceinfo"><b>{r["a50"]:.4f} → {r["b50"]:.4f} µs '
            f"&nbsp; · &nbsp; {r['speedup']:.3f}×</b>"
            f"<span>[[与 FP64 的最大绝对误差|Max absolute error vs FP64]] "
            f"&nbsp; {a['max_abs']:.3g} / {b['max_abs']:.3g}</span></div>"
        )
        body += '<div class="scroll"><table class="raw"><thead><tr><th>i</th>'
        body += "".join(f"<th>{i} {'AB' if i % 2 == 0 else 'BA'}</th>" for i in range(r["n"]))
        body += "</tr></thead><tbody><tr><td>A−B (µs)</td>"
        body += "".join(f"<td>{x:+.3f}</td>" for x in r["delta"])
        body += "</tr></tbody></table></div></div>"
        bodies.append(body)
    return "".join(options), "".join(bodies)


def render(out, mini, e02):
    page = (ROOT / "guide.html.in").read_text(encoding="utf-8")

    def variants(fn):
        return "".join(wrap(s, fn(s, r)) for s, r in mini.items())

    def svg(name):
        return (out / (name + ".svg")).read_text(encoding="utf-8")

    opts, bodies = trace_table(e02)
    meta = {}
    for s, r in mini.items():
        meta[s] = {
            "k": r["rmsnorm"]["speedup"],
            **r["scenario"],
            "obs": r["prefill"]["gain_pct"],
            "delta": r["prefill"]["delta"],
        }
    items = dict(
        hero=variants(bars),
        mini_rows=mini_rows(mini),
        scenario_rows=scenario_rows(mini),
        strat_rows=strat_rows(mini),
        orders=variants(lambda s, r: svg(f"order-{s}")),
        curve=variants(lambda s, r: svg(f"amdahl-{s}")),
        e02=svg("e02"),
        options=opts,
        traces=bodies,
        meta=json.dumps(meta, ensure_ascii=False, allow_nan=False),
    )
    for key, val in items.items():
        page = page.replace("{{" + key + "}}", val)
    page = re.sub(
        r"\[\[([^|\n]+?)\|([^|\n]+?)\]\]",
        r'<span class="zh" lang="zh-CN">\1</span><span class="en" lang="en">\2</span>',
        page,
    )
    if "[[" in page or "{{" in page:
        raise ValueError("unresolved lesson template")
    (out / "RMSNorm-Lab.html").write_text(page, encoding="utf-8")
