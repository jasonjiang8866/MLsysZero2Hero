"""Optional real-browser acceptance; Playwright + Chromium, CPU only."""

import os

from build import DEFAULT_OUT, GUIDE


def main():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.environ.get("CHROMIUM"),
            headless=True,
        )
        page = browser.new_page(viewport={"width": 1100, "height": 900})
        errors = []
        requests = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda req: requests.append(req.url))
        page.set_content((DEFAULT_OUT / GUIDE).read_text(encoding="utf-8"))
        expected = {"128": ["+6.59%", "+6.62%", "+22.50%"], "512": ["+6.61%", "+6.50%", "+16.13%"]}
        states = 0
        for language in ("zh", "en"):
            page.locator("#" + language).click()
            for s in ("128", "512"):
                page.select_option("#length", s)
                page.select_option("#workload", "prefill")
                for m, g in zip(("eager", "static_eager", "graph"), expected[s], strict=True):
                    page.select_option("#mode", m)
                    assert page.locator("#gain").inner_text() == g
                    assert page.locator("#removed").inner_text() == "112"
                    assert page.locator("#pairs circle").count() == 30
                    assert page.locator("#timeline svg [data-bin]").count() == 200
                    page.locator("#pair").fill("29")
                    assert "BA" in page.locator("#pairValue").inner_text()
                    page.locator("#pair").fill("0")
                    assert "AB" in page.locator("#pairValue").inner_text()
                    if m == "graph":
                        assert page.locator("#countRows tr").first.locator(
                            "td"
                        ).all_text_contents()[1:] == ["1", "1"]
                    states += 1
                page.select_option("#workload", "rmsnorm")
                assert page.locator("#mode option[value=static_eager]").evaluate("(e)=>e.disabled")
                for m in ("eager", "graph"):
                    page.select_option("#mode", m)
                    assert page.locator("#removed").inner_text() == "7"
                    assert page.locator("#pairs circle").count() == 30
                    states += 1
        page.locator("[data-predict=graph]").click()
        assert "Correct" in page.locator("#predictionFeedback").inner_text()
        page.locator("[data-answer=yes]").click()
        assert "112" in page.locator("#quizFeedback").inner_text()
        page.locator("#zoom").fill("20")
        assert page.locator("#zoomLabel").inner_text() == "20%"
        page.locator("#share").fill("100")
        page.locator("#localSpeed").fill("2")
        assert "2.000" in page.locator("#amdahlValue").inner_text()
        page.set_viewport_size({"width": 360, "height": 800})
        for lang in ("zh", "en"):
            page.locator("#" + lang).click()
            page.select_option("#workload", "prefill")
            page.select_option("#mode", "static_eager")
            page.select_option("#workload", "rmsnorm")
            assert page.locator("#mode").input_value() == "graph"
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors, errors
        assert all(not x.startswith(("https://", "http://")) for x in requests), requests
        browser.close()
        print(
            f"PASS: {states} combinations, quiz, sliders and mobile width. "
            "No JS errors or external requests."
        )


if __name__ == "__main__":
    main()
