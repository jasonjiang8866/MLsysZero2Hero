"""Check the built guide in an offline Chromium context. No HTTP server or GPU required."""

import argparse
import os

from build import DEFAULT_OUT, GUIDE

# width, height, touch emulation, color scheme
PROFILES = (
    (1100, 900, False, "light"),
    (768, 1024, True, "light"),
    (360, 800, True, "light"),
    (320, 720, True, "dark"),
)
GAINS = {"128": ["+6.59%", "+6.62%", "+22.50%"], "512": ["+6.61%", "+6.50%", "+16.13%"]}


def check_layout(page):
    # An overflow:auto wrapper can conceal clipping from a page-level check.
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    overflow = page.locator(".tablewrap, #timeline, .kpi, .controls, .controls label").evaluate_all(
        """els => els.filter(el => el.scrollWidth > el.clientWidth + 1)
          .map(el => [el.id || el.className, el.clientWidth, el.scrollWidth, el.innerText])"""
    )
    assert not overflow, overflow
    assert page.locator("#timeline svg").is_visible()


def check_modes(page, length):
    page.select_option("#length", length)
    page.select_option("#workload", "prefill")
    # Check the option itself. The parent select stays enabled in both workloads.
    static_option = page.locator("#mode option[value=static_eager]")
    assert static_option.evaluate("option => option.matches(':enabled')")
    modes = ("eager", "static_eager", "graph")
    for mode, gain in zip(modes, GAINS[length], strict=True):
        page.select_option("#mode", mode)
        assert page.locator("#gain").inner_text() == gain
        assert page.locator("#removed").inner_text() == "112"
        assert page.locator("#pairs circle").count() == 30
        assert page.locator("#timeline svg [data-bin]").count() == 200
        assert page.locator("#compareRows tr.selected td").nth(3).text_content() == gain
        if mode == "graph":
            launches = page.locator("#countRows tr").first.locator("td").all_text_contents()
            assert launches[1:] == ["1", "1"]
        check_layout(page)

    page.select_option("#mode", "static_eager")
    page.select_option("#workload", "rmsnorm")
    assert page.locator("#mode").input_value() == "graph"
    assert static_option.evaluate("option => option.matches(':disabled')")
    assert page.locator("#mode").is_enabled()
    assert page.locator("#compareRows tr.selected").count() == 0
    for mode in ("eager", "graph"):
        page.select_option("#mode", mode)
        assert page.locator("#removed").inner_text() == "7"
        assert page.locator("#pairs circle").count() == 30
        check_layout(page)


def check_interactions(page, touch):
    page.select_option("#workload", "prefill")
    page.select_option("#length", "128")
    page.select_option("#mode", "graph")
    page.locator("#pair").fill("29")
    assert "BA" in page.locator("#pairValue").inner_text()
    page.locator("#pair").fill("0")
    assert "AB" in page.locator("#pairValue").inner_text()

    slider = page.locator("#bin")
    slider.press("End")
    assert page.locator("#binIndex").inner_text() == "100 / 100"
    page.locator("#zoom").fill("20")
    assert page.locator("#binIndex").inner_text() == "20 / 20"
    assert page.locator("#timeline [data-bin]").count() == 40
    target = page.locator('#timeline [data-bin="4"]').last
    if touch:
        target.tap()
    else:
        target.click()
    assert slider.input_value() == "5"
    assert page.locator("#binDetails").inner_text() in slider.get_attribute("aria-valuetext")
    cursors = page.locator("#timeline .cursor").evaluate_all(
        "lines => lines.map(line => line.getAttribute('x1'))"
    )
    assert len(cursors) == 2 and cursors[0] == cursors[1]
    slider.press("ArrowRight")
    assert slider.input_value() == "6"
    # Expanding the window must not change the selected interval or its counts.
    selection = page.locator("#binDetails").inner_text()
    page.locator("#zoom").fill("100")
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    bin_index = page.locator("#binIndex").inner_text()
    assert bin_index == "6 / 100", bin_index
    assert page.locator("#binDetails").inner_text() == selection
    page.locator("[data-predict=graph]").click()
    assert "Correct" in page.locator("#predictionFeedback").inner_text()
    page.locator("[data-answer=yes]").click()
    assert "112" in page.locator("#quizFeedback").inner_text()
    page.locator("#share").fill("100")
    page.locator("#localSpeed").fill("2")
    assert "2.000" in page.locator("#amdahlValue").inner_text()
    for summary in page.locator("details summary").all():
        summary.click()
    check_layout(page)


def check_profile(browser, html, profile, screenshots):
    width, height, touch, scheme = profile
    context = browser.new_context(
        viewport={"width": width, "height": height},
        is_mobile=touch,
        has_touch=touch,
        color_scheme=scheme,
        offline=True,
        service_workers="block",
    )
    errors, requests = [], []
    context.on("request", lambda req: requests.append(req.url))
    page = context.new_page()
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(5000)
    page.set_content(html)
    assert page.evaluate("window.innerWidth") == width
    for lang in ("zh", "en"):
        page.locator("#" + lang).click()
        assert page.locator("html").get_attribute("lang") == ("zh-CN" if lang == "zh" else "en")
        for length in GAINS:
            print(f"Checking width={width}, lang={lang}, S={length}", flush=True)
            check_modes(page, length)
        if screenshots and (width, lang) in ((1100, "en"), (360, "zh")):
            page.select_option("#workload", "prefill")
            page.select_option("#length", "128")
            page.select_option("#mode", "graph")
            page.screenshot(path=DEFAULT_OUT / f"graph-{width}-{lang}.png", full_page=True)
    check_interactions(page, touch)
    context.close()
    assert not errors, errors
    assert not requests, requests
    print(f"PASS {width}x{height} {scheme}, touch={touch}, 20 states, no requests or JS errors")


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", action="store_true", help="Save two review images")
    args = parser.parse_args()
    html = (DEFAULT_OUT / GUIDE).read_text(encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.environ.get("CHROMIUM"),
            headless=True,
            args=["--disable-gpu"],
        )
        print(f"Chromium {browser.version}")
        for profile in PROFILES:
            check_profile(browser, html, profile, args.screenshots)
        browser.close()


if __name__ == "__main__":
    main()
