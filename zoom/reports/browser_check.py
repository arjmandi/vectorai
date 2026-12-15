"""Local-only independent smoke test of the distributable HTML in installed Chrome."""

import argparse
import json

from playwright.sync_api import sync_playwright

from .books import OUT, ROOT, WORKS
from .lab import FILE

DUMP = ROOT / "tmp" / "ui"
WIDTHS = (320, 375, 430, 700, 822, 1140, 1440)
THEMES = ("light", "dark")


def viewport(page, name, w, theme, shots):
    failed = page.evaluate("""() => {
      const bad=[];
      for (const x of document.querySelectorAll('body *')) {
        const r=x.getBoundingClientRect();
        if (r.width===0 || r.height===0) continue;
        if (r.right>innerWidth+1 || r.left< -1) bad.push([x.id,x.tagName,x.className,r.left,r.right]);
        if (x.matches('select, input, svg, svg *, #group-text')) continue;
        if (x.scrollWidth>x.clientWidth+2 && x.clientWidth) bad.push([x.id,x.tagName,x.className,'clipped',x.clientWidth,x.scrollWidth]);
      }
      return bad;
      }""")
    assert not failed, (w, theme, name, failed[:10])
    if shots and (w, theme) in ((320, "dark"), (375, "light"), (1440, "light")):
        page.screenshot(path=str(DUMP / f"screen-{w}-{theme}-{name}.png"))


def tryout(page, theme, width, shots):
    page.set_viewport_size(dict(width=width, height=920))
    page.emulate_media(color_scheme=theme)
    page.goto(FILE.as_uri())
    page.set_default_timeout(5000)

    def tab(k):
        return page.locator('[data-tab="' + k + '"]').click()

    def change(sel, value):
        page.locator(sel).evaluate(
            "(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}))}", value
        )

    def validate(name):
        viewport(page, name, width, theme, shots)

    assert "There isn’t any" in page.locator("#passage").text_content()
    validate("read")
    p = page.locator("#passage")
    prev = ""
    for n in (1, 7, 21, 39, 119, 256):
        field = page.locator("#amount")
        field.fill(str(n))
        field.press("Enter")
        now = p.text_content()
        assert len(now.split()) == n and prev in now
        prev = now
    page.locator("#whole").check()
    assert len(p.text_content().split()) == 160
    page.locator("#expand").click()
    assert len(p.text_content().split()) > 160
    page.locator("#whole").uncheck()
    page.locator('#quick button[data-n="21"]').click()
    assert len(p.text_content().split()) == 21
    query = page.locator("#query")
    query.fill("zzzzxyunknown")
    query.press("Enter")
    assert page.locator("#missing").is_visible()
    query.fill("Hatter witness")
    query.press("Enter")
    assert "Who Stole" in page.locator("#chapter-title").text_content()
    for key in WORKS:
        page.locator(".book-list").first.select_option(key)
        assert page.locator("#located").is_visible()
        assert len(p.text_content().split()) == 39
        change("#extent", 1000)
        assert "complete chapter" in page.locator("#edge").text_content()
        page.locator('#quick button[data-n="39"]').click()
    tab("overview")
    validate("overview")
    change("#bcap", 2048)
    change("#ccap", 24)
    page.locator("#protect").uncheck()
    page.locator("#busiest").click()
    assert "overrun" not in page.locator("#focus-note").text_content()
    assert "remain visible" in page.locator("#focus-note").text_content()
    assert page.locator("#highlights .pinned").count() > 0
    page.locator("#protect").check()
    assert "0 over" in page.locator("#focus-counts").text_content()
    page.locator("#return-book").click()
    assert page.locator("#focus").input_value() == "-1"
    tab("field")
    validate("field")
    assert "Decision changes" in page.locator("#calculation").text_content()
    page.locator('[data-n="256"]').last.click()
    assert "Same decision" in page.locator("#calculation").text_content()
    change("#threshold", 1000)
    assert "Hidden" in page.locator("#calculation").text_content()
    if page.locator("#block option").count() > 1:
        page.locator("#block").select_option(index=1)
        assert "Group 2" in page.locator("#group-note").text_content()
    tab("evidence")
    validate("results")
    assert "40.25%" in page.locator("#novel-data").text_content()
    page.locator('[data-cap="128"]').click()
    assert "14.94%" in page.locator("#novel-data").text_content()
    page.locator("#rival").select_option("fixed8")
    assert "4.240" in page.locator("#qa-note").text_content()
    assert "None" in page.locator("#gate").text_content()
    for k in range(3):
        page.locator("#inspect-" + str(k)).click()
    assert "Feasible" in page.locator("#gate").text_content()
    page.locator("#restore").click()
    assert "None" in page.locator("#gate").text_content()
    page.locator("#restore").scroll_into_view_if_needed()
    validate("certificate")
    page.locator("footer details").evaluate("e=>e.open=true")
    validate("sources")
    print(width, theme, "passed", flush=True)


def run(shots=True):
    DUMP.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: errors.append("External request") if not r.url.startswith("file:") else None,
        )
        for theme in THEMES:
            for width in WIDTHS:
                tryout(page, theme, width, shots)
                assert not errors, errors
        info = dict(
            engine="Chrome", version=browser.version, widths=WIDTHS, themes=THEMES, failed=errors
        )
        browser.close()
    (OUT / "browser_checks.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-shots", action="store_true")
    args = p.parse_args()
    run(not args.no_shots)
