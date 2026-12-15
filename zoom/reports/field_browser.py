"""Exercise the calculator in a browser with networking disabled. Uses Playwright and Chrome."""

import argparse
import json

from playwright.sync_api import sync_playwright

from .browser_check import DUMP, OUT, THEMES, WIDTHS, viewport


def validate(page, mode, width, theme, shots):
    viewport(page, "field-" + mode, width, theme, False)
    defects = page.locator("#chart svg").evaluate("""svg=>{
      const view=svg.getBoundingClientRect();
      let boxes=[];
      for(const txt of svg.querySelectorAll("text")){
        const a=txt.getBoundingClientRect();
        if(a.top<view.top-0.1||a.left<view.left-0.1||a.right>view.right+0.1||a.bottom>view.bottom+0.1)
          return ["outside",txt.textContent,a.left-view.left,a.right-view.right];
        for(const [b,t] of boxes)
          if(a.left<b.right&&a.right>b.left&&a.top<b.bottom&&a.bottom>b.top)
             return ["collision",txt.textContent,t];
        boxes.push([a,txt.textContent]);
      }
      if(/NaN|Infinity|undefined/.test(document.body.innerText+svg.innerHTML)) return ["numeric"];
      return [];
    }""")
    assert not defects, (width, theme, mode, defects)
    if shots and (theme, width) in (("dark", 320), ("light", 375), ("light", 1440), ("dark", 822)):
        if mode in ("solution", "slopes", "choices", "mobile", "bench"):
            if mode == "mobile" and width > 430:
                return
            if mode != "mobile" and width <= 430 and mode == "solution":
                return
            path = DUMP / f"field-{width}-{theme}-{mode}.png"
            if mode == "mobile":
                page.locator("#work").screenshot(path=str(path))
            elif mode in ("slopes", "solution"):
                page.locator(".plot").scroll_into_view_if_needed()
                page.screenshot(path=str(path))
            else:
                page.locator("#decision" if mode == "choices" else "#experiment").screenshot(
                    path=str(path)
                )


def tryout(page, theme, width, shots):
    page.set_viewport_size(dict(width=width, height=950))
    page.emulate_media(color_scheme=theme)
    page.goto((OUT / "Vectorai-Field.html").as_uri())
    page.set_default_timeout(5000)

    def val(i):
        return page.locator("#" + i).text_content()

    def change(i, v):
        page.locator("#" + i).evaluate(
            """(e,v)=>{
          e.value=v;
          e.dispatchEvent(new Event('input',{bubbles:true}));
        }""",
            str(v),
        )
        page.evaluate(
            "()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))"
        )

    def check(mode):
        validate(page, mode, width, theme, shots)

    assert val("exact").startswith("18.396"), val("exact")
    check("solution")
    check("mobile")
    page.locator('[data-view="slope"]').click()
    assert "61.8%" in val("interpretation") and "73.3%" in val("interpretation"), val(
        "interpretation"
    )
    check("slopes")
    change("depth", 300)
    assert val("chance") == "30.0%"
    page.locator("#chart").click(position=dict(x=105, y=110))
    assert val("chance") != "30.0%"
    page.locator("#compare").select_option("0")
    assert "and 1" in val("chart-name")
    page.locator('[data-view="trajectory"]').click()
    a = val("computed")
    change("steps", 16)
    assert a != val("computed")
    assert val("howmany") == "65,536 steps"
    check("large")
    page.locator("#engine input[value=law]").check()
    page.locator("#method input[value=mid]").check()
    change("steps", 10)
    assert val("deviation") == "<0.0001"
    change("odds", -4)
    check("low")
    change("odds", 4)
    check("high")
    page.locator("#scenario").select_option("1")
    assert "replaces 2" in val("difference"), val("difference")
    check("choices")
    change("steps", 6)
    assert not page.locator(".miss").count()
    page.locator("#scenario").select_option("2")
    check("bench")
    assert "replaces 2" in val("difference")
    page.locator("#choice-rows button").first.click()
    assert page.locator("#site").input_value() == "2"
    assert val("factor") == "1×"
    for j in (3, 4):
        page.locator("#scenario").select_option(str(j))
        page.locator('[data-view="slope"]').click()
        for v in (-4, 1.125, 4):
            change("odds", v)
            check(f"stress-{j}-{v}")
        page.locator("#restore").click()
        assert val("factor") == "1×"
    page.locator("details").evaluate_all("ds=>ds.forEach(e=>e.open=true)")
    check("sources")
    print(width, theme, "ok", flush=True)


def run(shots=True):
    DUMP.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: errors.append("External request") if not r.url.startswith("file:") else None,
        )
        for theme in THEMES:
            for width in reversed(WIDTHS):
                tryout(page, theme, width, shots)
                assert not errors, errors
        info = dict(
            engine="Chrome", version=browser.version, widths=WIDTHS, themes=THEMES, failed=errors
        )
        browser.close()
    (OUT / "field_browser.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-shots", action="store_true")
    args = p.parse_args()
    run(not args.no_shots)
