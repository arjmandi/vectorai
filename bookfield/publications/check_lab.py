"""Optional local Chromium validation of the self-contained experiment viewer."""

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    (ROOT / "tmp").mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for width in [1280, 380]:
            err = []
            remote = []
            p = browser.new_page(viewport=dict(width=width, height=1000))
            p.on("pageerror", lambda e, err=err: err.append(str(e)))
            p.on(
                "request",
                lambda r, remote=remote: (
                    remote.append(r.url) if not r.url.startswith("file:") else None
                ),
            )
            p.goto((ROOT / "output/Book-field-lab.html").as_uri())

            def check(panel, p=p, err=err, remote=remote, width=width):
                assert not err, err
                assert not remote, remote
                assert p.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                p.screenshot(path=str(ROOT / f"tmp/view-{panel}-{width}.png"))

            assert not err, err
            assert "33 / 72" in p.inner_text("#qaStats")
            check("qa")
            p.select_option("#method", "flow")
            p.select_option("#nodes", "2")
            assert "2 / 72" in p.inner_text("#qaStats")
            p.select_option("#nodes", "33")
            assert "39 / 72" in p.inner_text("#qaStats")
            p.select_option("#method", "weighted")
            assert "43 / 72" in p.inner_text("#qaStats")
            p.select_option("#method", "learned")
            p.select_option("#nodes", "65537")
            p.select_option("#book", "oz")
            p.check("#damaged")
            p.locator("#sourceOpen summary").click()
            assert "i cannot do that" in p.inner_text("#gold")
            assert p.evaluate('data.oz.passages[44].latent.includes("i can do that")')
            p.click('[data-panel="scale"]')
            assert "3 / 18" in p.inner_text("#overviewNumbers")
            p.evaluate("window.scrollTo(0,0)")
            check("overview")
            assert "2 of 4" in p.inner_text("#synopsis")
            p.locator("#level").press("ArrowRight")
            p.locator("#level").press("ArrowRight")
            assert "Hatter" in p.text_content("#synopsis")
            p.select_option("#scaleBook", "oz")
            p.locator("#level").press("End")
            assert "48,546" in p.inner_text("#overviewNumbers")
            assert p.locator("#selected .passage").count() == 4
            p.click("#next")
            assert "5–8" in p.inner_text("#range")
            p.click("#prev")
            p.select_option("#allocation", "midpoint")
            p.click('[data-panel="field"]')
            p.evaluate("window.scrollTo(0,0)")
            check("field")
            p.select_option("#curve", "23")
            p.select_option("#fieldN", "5")
            assert p.locator("#plot circle").count() == 10
            p.select_option("#arrowType", "language")
            assert "0.0000" in p.inner_text("#trajectoryText")
            p.click('[data-panel="heads"]')
            p.evaluate("window.scrollTo(0,0)")
            check("heads")
            assert "2.89%" in p.inner_text("#headStats")
            p.select_option("#headBook", "oz")
            p.select_option("#distribution", "double_norm")
            assert "17.45%" in p.inner_text("#headStats")
            p.select_option("#distribution", "questions")
            p.select_option("#headN", "2")
            assert "85.06%" in p.inner_text("#headStats")
            assert p.locator("#headChart rect").count() == 36
            assert not err and not remote
            p.close()
        browser.close()
    print("All four views verified offline on desktop and phone.")


if __name__ == "__main__":
    main()
