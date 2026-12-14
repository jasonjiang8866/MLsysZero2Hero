"""Portable SVG figures. Rendering is deterministic and uses no plotting packages."""

from html import escape

INK = "#172f39"
MUTED = "#526871"
GRID = "#d9e2df"
TEAL = "#007269"
CORAL = "#bc4728"
BASE = "#637b85"
PAPER = "#ffffff"


class Plot:
    def __init__(self, w, h, title):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'width="{w}" height="{h}" role="img" aria-label="{escape(title)}">',
            f"<title>{escape(title)}</title>",
            f'<rect width="100%" height="100%" fill="{PAPER}"/>',
            '<g font-family="Arial, Noto Sans CJK SC, sans-serif">',
        ]

    def add(self, element):
        self.parts.append(element)

    def text(self, x, y, s, size=15, color=INK, weight=400, anchor="start"):
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(self, x, y, x2, y2, color=GRID, w=1, dash=""):
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x:.2f}" x2="{x2:.2f}" y1="{y:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{w}"{attr}/>'
        )

    def rect(self, x, y, w, h, color, r=2):
        self.add(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'rx="{r}" fill="{color}"/>'
        )

    def circle(self, x, y, r, color):
        self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def diamond(self, x, y, r, color):
        self.add(f'<path d="M{x:.2f},{y - r:.2f}l{r},{r} -{r},{r} -{r},-{r}z" fill="{color}"/>')

    def finish(self):
        return "\n".join(self.parts + ["</g></svg>"])


def orders(s, st):
    p = Plot(770, 380, f"MiniMind · S={s} · prefill paired saving / 逐对节省时间 (µs)")
    p.text(12, 25, "A − B  (µs)", 17, INK, 700)
    p.circle(188, 19, 5.5, CORAL)
    p.text(201, 25, "AB · native first", 16, CORAL, 600)
    p.diamond(385, 19, 7, TEAL)
    p.text(398, 25, "BA · Triton first", 16, TEAL, 600)
    p.text(753, 25, f"S = {s}", 16, INK, 700, "end")
    lo, hi, step = (-60, 90, 30) if s == "128" else (-350, 250, 50)

    def x(i):
        return 78 + i * 22.5

    def y(v):
        return 326 - 266 * (v - lo) / (hi - lo)

    for v in range(lo, hi + 1, step):
        if s == "512" and v % 100 != 0:
            continue
        p.line(59, y(v), 751, y(v), INK if v == 0 else GRID, 1.6 if v == 0 else 1)
        p.text(49, y(v) + 5, str(v), 15, MUTED, anchor="end")
    for i in (0, 5, 10, 15, 20, 25, 29):
        p.text(x(i), 349, str(i), 16, MUTED, anchor="middle")
    p.text(413, 373, "Pair index / 配对序号", 15, MUTED, anchor="middle")
    for i, d in enumerate(st["delta"]):
        color = CORAL if i % 2 == 0 else TEAL
        p.line(x(i), y(0), x(i), y(d), color, 1.4)
        title = f"#{i} · {'AB' if i % 2 == 0 else 'BA'} · {d:+.3f} µs"
        p.add(f'<g data-pair="{i}" aria-label="{title}"><title>{title}</title>')
        if i % 2 == 0:
            p.circle(x(i), y(d), 5.5, color)
        else:
            p.diamond(x(i), y(d), 7, color)
        p.add(
            f'<rect x="{x(i) - 10:.2f}" y="43" width="20" height="289" '
            'fill="#1c4f67" fill-opacity="0" pointer-events="all"/></g>'
        )
    if s == "512":
        for i in (20, 28):
            d = st["delta"][i]
            p.text(x(i) - 11, y(d) + 5, f"{d:+.2f}", 15, CORAL, 600, "end")
    return p.finish()


def curve(s, r, amdahl):
    k, observed = r["rmsnorm"]["speedup"], r["prefill"]["gain_pct"]
    p = Plot(720, 340, f"MiniMind · S={s} · Amdahl · hypothetical gain / 吞吐情景")
    p.text(12, 24, "Δ tokens/s (%)", 16, INK, 700)
    p.text(705, 24, f"S = {s}     k = {k:.4f}×", 16, INK, 700, "end")

    # x maps f in percent, y maps throughput change in percent.
    def x(v):
        return 57 + 31.5 * v

    def y(v):
        return 284 - 20 * v

    for v in range(0, 13, 2):
        p.line(57, y(v), 687, y(v))
        p.text(45, y(v) + 5, f"{v}", 15, MUTED, anchor="end")
    for v in (0, 5, 10, 15, 20):
        p.text(x(v), 309, f"{v}%", 15, MUTED, anchor="middle")
    p.text(377, 333, "f  ·  Baseline share / 基线占比", 15, MUTED, 500, "middle")
    p.line(57, y(observed), 687, y(observed), CORAL, 2, "6 5")
    p.text(685, y(observed) - 9, f"obs. {observed:+.3f}%", 15, CORAL, 700, "end")
    xy = [(x(v / 10), y(100 * (amdahl(v / 1000, k) - 1))) for v in range(201)]
    coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in xy)
    p.add(f'<polyline points="{coords}" stroke="{TEAL}" fill="none" stroke-width="3.5"/>')
    proxy, gain = 100 * r["scenario"]["naive_f"], r["scenario"]["naive_gain_pct"]
    p.diamond(x(proxy), y(gain), 7, INK)
    p.text(x(proxy) - 16, y(gain) - 9, f"16× proxy  {gain:+.2f}%", 16, INK, 600, "end")
    x0, y0 = x(1), y(100 * (amdahl(0.01, k) - 1))
    p.add(
        f'<line data-guide="" x1="{x0}" x2="{x0}" y1="44" y2="284" '
        f'stroke="{BASE}" stroke-dasharray="3 4"/>'
    )
    p.add(
        f'<circle data-scenario="" cx="{x0}" cy="{y0:.2f}" r="7" '
        f'fill="{TEAL}" stroke="#fff" stroke-width="2"/>'
    )
    return p.finish()


def ten_cases(e02):
    p = Plot(860, 582, "E02 · 10 matched operator cases / 十组算子对照 · p50 (µs)")
    p.text(12, 24, "E02   /   p50 (µs)", 17, INK, 700)
    for i, (name, color) in enumerate((("eager", BASE), ("fused", TEAL))):
        p.rect(237 + i * 112, 12, 23, 11, color)
        p.text(267 + i * 112, 24, name, 16, color, 700)
    p.text(729, 24, "A / B", 15, INK, 700, "middle")
    p.text(811, 24, "Kernels", 15, INK, 700, "middle")

    def x(v):
        return 222 + v * 7.75

    for i in range(0, 51, 10):
        p.line(x(i), 49, x(i), 558)
        p.text(x(i), 576, str(i), 15, MUTED, anchor="middle")
    for j, (case, st) in enumerate(e02.items()):
        y = 72 + j * 51 + (14 if j > 4 else 0)
        dtype, shape, stride = case.split("-")
        p.text(12, y + 5, dtype.replace("float", "FP"), 15, INK, 700)
        p.text(64, y + 5, shape.replace("x", "×"), 15, INK, 500)
        p.text(175, y + 5, stride, 15, MUTED, 500)
        for offset, role, color in ((-9, "a", BASE), (9, "b", TEAL)):
            v = st[role + "50"]
            p.rect(x(0), y + offset - 5, x(v) - x(0), 10, color)
            p.text(x(v) + 7, y + offset + 5, f"{v:.2f}", 14, color, 600)
        p.text(729, y + 5, f"{st['speedup']:.2f}×", 16, TEAL, 700, "middle")
        counts = " → ".join(str(v["count"]) for v in st["methods"].values())
        p.text(811, y + 5, counts, 16, INK, 600, "middle")
    p.line(12, 309, 844, 309, GRID, 1.5)
    return p.finish()


def draw(out, mini, e02, amdahl):
    for s, r in mini.items():
        (out / f"order-{s}.svg").write_text(orders(s, r["prefill"]), encoding="utf-8")
        (out / f"amdahl-{s}.svg").write_text(curve(s, r, amdahl), encoding="utf-8")
    (out / "e02.svg").write_text(ten_cases(e02), encoding="utf-8")
