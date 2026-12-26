"""Optional end-to-end viewer test. Run separately with Playwright and Chrome."""
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(page):
    canvas = page.locator("canvas")
    assert canvas.evaluate("""el => el.getContext('2d').getImageData(0, 0, el.width, el.height)
                              .data.filter((c,i) => i%4===3 && c>0).length > 10000""")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("[data-angle='0']").click()
    front = canvas.screenshot()
    page.locator("[data-angle='90']").click()
    assert front != canvas.screenshot()
    page.locator("#wire").click()
    page.locator("#dummy").click()
    assert page.locator("#dummy").get_attribute("aria-pressed") == "false"
    page.locator("#heat").click()
    assert page.locator("#legend").is_visible()
    page.locator("#play").click()
    page.wait_for_function("Number(document.getElementById('frame').value) < 90")
    page.wait_for_function("Number(document.getElementById('frame').value) === 90")
    assert page.locator("#play").inner_text() == "Пуск"
    assert not page.locator("#legend").is_visible()


def main():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        cli = [sys.executable, "-m", "pattern_inspector"]
        brief = "examples/brief.json"
        pattern = root / "skirt.json"
        pattern.write_bytes(subprocess.check_output([*cli, "draft", brief, "examples/layout.json"]))
        dest = root / "scene"
        subprocess.run([*cli, "simulate", pattern, brief, dest], check=True, stdout=subprocess.DEVNULL)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            for width, height in [(1280, 920), (390, 844)]:
                errors = []
                page = browser.new_page(viewport={"width": width, "height": height}, offline=True)
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto((dest / "viewer.html").as_uri())
                assert not errors, errors
                print("Canvas", page.locator("canvas").evaluate("el => [el.width, el.height]"))
                check(page)
                assert not errors, errors
                print(f"Offline viewer passed at {width} x {height}")
                page.close()
            browser.close()


if __name__ == "__main__":
    main()
