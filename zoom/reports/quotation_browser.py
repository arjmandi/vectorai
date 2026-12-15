"""Check the self-contained field writer in offline Chrome with no browser state."""

import argparse
import json

from playwright.sync_api import sync_playwright

from .browser_check import DUMP, OUT, THEMES, WIDTHS, viewport
from .quotation import FILE


def tryout(page, width, theme, shots):
    page.set_viewport_size(dict(width=width, height=948))
    page.emulate_media(color_scheme=theme)
    page.goto(FILE.as_uri())
    page.set_default_timeout(5000)

    def e(v):
        return page.locator("#" + v)

    def val(v):
        return e(v).text_content()

    def change(n, v):
        e(n).evaluate(
            "(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}))}", str(v)
        )
        assert "Checked." in val("verified")

    def check(mode, element=None):
        viewport(page, "quotation-" + mode, width, theme, False)
        assert not page.evaluate("()=>/NaN|undefined|Infinity/.test(document.body.innerText)")
        if not shots or (theme, width) not in (("dark", 320), ("light", 375), ("light", 1440)):
            return
        path = str(DUMP / f"quotation-{width}-{theme}-{mode}.png")
        if element:
            e(element).screenshot(path=path)
        elif mode == "first":
            page.screenshot(path=path)

    assert not e("warning").is_visible(), val("warning")
    assert val("answer") == "Mara Wells · Peter Green", val("answer")
    check("first")
    e("previous").click()
    assert val("answer") == "Mara Wells"
    e("previous").click()
    assert val("answer") == "Withheld"
    e("next").click()
    e("next").click()
    assert val("answer") == "Mara Wells · Peter Green"
    e("use-standard").click()
    e("role").select_option("date of birth")
    assert val("answer") == "1986"
    e("role").select_option("director")
    assert "1 solver run" in val("work")
    e("sample").select_option("2")
    assert val("answer") == "Rome"
    change("steps", 0)
    assert val("answer") == "Paris · Rome" and val("exact") == "Rome"
    check("step", "view")
    for n in range(1, 9):
        change("steps", n)
    assert "9 solver runs" in val("work")
    assert val("answer") == "Rome"
    e("sample").select_option("3")
    assert val("answer") == "Jane and Rose"
    e("next").click()
    e("next").click()
    assert val("answer") == "Frank · Jane · Rose"
    assert "and" in val("excerpt") and e("excerpt").locator("mark.context").count() == 1
    e("tape").locator("button").nth(4).click()
    assert "Token 5" in val("numbers")
    check("split", "field")
    e("protect").uncheck()
    assert "and" not in val("excerpt")
    e("protect").check()
    e("free").click()
    change("price", 500)
    assert val("answer") != "Jane and Rose"
    e("sample").select_option("4")
    assert val("answer") == "Withheld"
    e("sample").select_option("5")
    assert val("answer") == "Peter Green" and not e("quote-warning").is_visible()
    e("sample").select_option("6")
    assert val("answer") == "Peter Green" and e("quote-warning").is_visible()
    check("negation", "view")
    page.locator("details").evaluate_all("ds=>ds.forEach(e=>e.open=true)")
    assert e("all").locator("button").count() == 25
    check("all")
    e("all").locator("button").last.click()
    assert e("role").input_value() == "spouse"
    e("source").fill("")
    assert not e("active").is_visible()
    e("submit").click()
    assert e("warning").is_visible()
    e("subject").fill("Dana Carter")
    e("source").fill("Dana Carter married journalist Tom Lee in 2002.")
    e("submit").click()
    assert val("answer") == "Tom Lee" and not e("warning").is_visible()
    e("source").fill('<script>window.injected=true</script> " <img src=x onerror=alert()>')
    e("submit").click()
    assert "<script>" in val("origin") and "undefined" == page.evaluate(
        "()=>typeof window.injected"
    )
    assert page.locator("img").count() == 0
    e("source").fill("example " * 330)
    e("submit").click()
    check("stress")
    assert e("tape").locator("button").count() == 330
    e("source").fill("not " * 520)
    e("submit").click()
    assert "Shorten" in val("warning") and not e("active").is_visible()
    e("sample").select_option("0")
    assert val("answer") == "Mara Wells · Peter Green"
    print(theme, width, "ok", flush=True)


def run(shots=True):
    DUMP.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: errors.append("Unexpected request") if r.url != FILE.as_uri() else None,
        )
        for theme in THEMES:
            for width in reversed(WIDTHS):
                tryout(page, width, theme, shots)
                assert not errors, errors
        report = {
            "engine": "Chrome",
            "version": browser.version,
            "widths": WIDTHS,
            "themes": THEMES,
            "errors": errors,
        }
        browser.close()
    (OUT / "quotation_browser.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-shots", action="store_true")
    args = p.parse_args()
    run(not args.no_shots)
