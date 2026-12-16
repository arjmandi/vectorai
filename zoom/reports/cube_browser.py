"""Local Chrome interaction, network and layout checks for the passage lab."""

import argparse
import json

from playwright.sync_api import sync_playwright

from .browser_check import DUMP, OUT, THEMES, WIDTHS, viewport
from .cube import FILE


def inspect(page, theme, width, name):
    viewport(page, name, width, theme, False)
    defects = page.evaluate("""() => {
      const bad=[];
      const nodes=Array.from(document.querySelectorAll('.node'));
      const boxes=nodes.map(n=>n.getBoundingClientRect());
      const display=document.querySelector('#surface').getBoundingClientRect();
      if(display.width<180||display.height<170) bad.push("small plot");
      for(let i=0;i<boxes.length;i++){
        const a=boxes[i];
        for(let j=0;j<i;j++){
          const b=boxes[j];
          if(a.left<b.right&&a.right>b.left&&a.top<b.bottom&&a.bottom>b.top) bad.push([i,j]);
        }
      }
      if(/NaN|Infinity|undefined/.test(document.body.innerText)) bad.push("number");
      if(document.querySelectorAll('#edges .reveal').length!==4) bad.push("edges");
      if(document.querySelectorAll('.node[aria-pressed=true]').length!==1) bad.push("selection");
      return bad;
      }""")
    assert not defects, (theme, width, name, defects)


def tryout(page, theme, width, shots):
    page.set_viewport_size(dict(width=width, height=930))
    page.emulate_media(color_scheme=theme)
    page.goto(FILE.as_uri(), wait_until="load")
    page.set_default_timeout(7000)
    page.locator("#moves .choice").first.wait_for()

    def view(selector):
        return page.locator("#" + selector)

    def label(selector):
        return view(selector).inner_text()

    def change(selector, value):
        view(selector).evaluate(
            """(el,v)=>{el.value=v;el.dispatchEvent(new Event('input'))}""", value
        )

    def shot(target):
        if shots and (theme, width) in (
            ("dark", 320),
            ("light", 375),
            ("light", 1440),
            ("dark", 822),
        ):
            path = str(DUMP / f"cube-{width}-{theme}-{target}.png")
            if target == "top":
                page.screenshot(path=path)
            else:
                view(target).screenshot(path=path)

    inspect(page, theme, width, "landing")
    assert view("case option").count() == 464
    assert view("edges line").count() == 32
    assert view("lattice button").count() == 16
    assert label("picked") == "ABCD"
    assert view("moves b.rise").count() >= 1
    assert "7,424" in label("cohort")
    shot("top")
    shot("field")
    shot("experiment")
    page.locator('.node[data-mask="0"]').click()
    assert label("picked") == "No passages"
    assert label("computed") == "0.000" and label("field-error") == "0"
    page.locator(".choice").first.click()
    assert label("picked") == "A"
    view("reset").click()
    view("example").click()
    original = view("case").input_value()
    view("next").click()
    assert view("case").input_value() != original
    view("prev").click()
    assert view("case").input_value() == original
    view("case").select_option("463")
    change("budget", 1)
    page.locator(".offer").first.click()
    assert int(label("bill").split()[0].replace(",", "")) <= int(view("budget").input_value())
    change("budget", 100000)
    view("source").select_option("actual")
    view("axes").select_option("1,3")
    for j in range(4):
        change("p" + str(j), [37, 62, 20, 73][j])
    view("rule").select_option("simpson")
    assert view("steps").is_disabled() and label("grid-error") == "0"
    assert label("field-error") == "0"
    assert label("exact") == label("measured") == label("computed")
    view("degree").select_option("2")
    view("surface").click(position=dict(x=45, y=50))
    page.wait_for_function("() => document.querySelector('#p1').value !== '62'")
    assert view("p3").input_value() != "73"
    assert view("p0").input_value() == "37"
    view("rule").select_option("left")
    change("steps", 16)
    assert label("nsteps") == "65,536 steps"
    view("source").select_option("direct")
    view("start").click()
    view("case").select_option("0")
    view("prev").click()
    assert view("case").input_value() == "463"
    page.locator("details").evaluate_all("ds=>ds.forEach(d=>d.open=true)")
    inspect(page, theme, width, "final")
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
    (OUT / "cube_browser.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-shots", action="store_true")
    args = parser.parse_args()
    run(not args.no_shots)
