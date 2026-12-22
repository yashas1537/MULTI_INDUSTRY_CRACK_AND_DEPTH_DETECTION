r"""Take screenshots of every tab of the running app (uses the installed Microsoft Edge via Playwright).

Start the app first (start_app.bat), then run:
    .\.venv\Scripts\python.exe app\take_screenshots.py
Saves PNGs to results\app_tests\screenshots\
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/app_tests/screenshots"
URL = "http://127.0.0.1:7880/?__theme=light"
IMAGE = ROOT / "results/app_tests/physical_damage.jpg"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    analyse = "--no-analyse" not in sys.argv
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        pg = b.new_page(viewport={"width": 1400, "height": 900})
        pg.goto(URL)
        pg.wait_for_selector("text=Upload & Analyse", timeout=60000)
        pg.wait_for_timeout(2000)
        pg.screenshot(path=str(OUT / "1_upload_empty.png"), full_page=True)
        if analyse:
            pg.locator("input[type=file]").first.set_input_files(str(IMAGE))
            pg.wait_for_timeout(3000)
            pg.get_by_role("button", name="Analyse").first.click()
            pg.wait_for_selector("text=Analysis finished", timeout=400000)
            pg.wait_for_timeout(4000)
            pg.screenshot(path=str(OUT / "2_upload_result.png"), full_page=True)
        for i, tab in enumerate(["Review & Verify", "History", "Dashboard", "About"], 3):
            pg.get_by_role("tab", name=tab).click()
            pg.wait_for_timeout(3500)
            pg.screenshot(path=str(OUT / f"{i}_{tab.split()[0].lower()}.png"), full_page=True)
        b.close()
    for f in sorted(OUT.glob("*.png")):
        print(f.name)


if __name__ == "__main__":
    main()
