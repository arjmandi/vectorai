"""Optional end-to-end UI test using an installed Chrome."""

from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
(root / "tmp").mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    for width in (1250, 375):
        p = browser.new_page(viewport={"width": width, "height": 950})
        errors = []
        p.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
        p.goto((root / "output/Vectorai.html").as_uri())

        def check(name, p=p, width=width, errors=errors):
            assert not errors, errors
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
            p.screenshot(path=str(root / f"tmp/{name}{width}.png"), full_page=True)

        check("field")
        assert p.locator("#exactY").inner_text() == "-3.38906"
        p.select_option("#method", "rk")
        assert float(p.locator("#yError").inner_text()) < 0.001
        p.locator("#initial").fill("2")
        assert p.locator("#yError").inner_text() == "0"
        p.click("#reset")
        p.click('[data-view="archive"]')
        check("trace")
        assert p.locator("#readBytes").inner_text() == "3,423 B"
        p.click('[value="predictions"]')
        assert p.locator("#readBytes").inner_text() == "165 B"
        p.select_option("#quality", "3")
        assert p.locator("#maxErr").inner_text() == "0 mm"
        p.select_option("#record", "2024-9414290")
        p.click('[value="hourly_height"]')
        assert p.locator("#record").input_value() == "2023-9414290"
        p.click('[data-view="threshold"]')
        check("threshold")
        assert p.locator("#cross").inner_text() == "5,040 h"
        p.select_option("#charge", "296")
        assert p.locator("#cross").inner_text() == "6,480 h"
        p.select_option("#charge", "0")
        p.select_option("#scenario", "noise")
        assert p.locator("#cross").inner_text() == "10 mm"
        p.locator("#target").fill("2048")
        assert p.locator("#cross").inner_text() == "None"
        assert not errors, errors
        p.close()
    browser.close()
    print("All lab interactions passed on desktop and mobile.")
