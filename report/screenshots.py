"""Rapor için arayüz ekran görüntüleri (Streamlit çalışırken):  python report/screenshots.py [--url http://localhost:8501]
Gerekenler: pip install playwright (sistemdeki Google Chrome kullanılır)."""
import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).parent / "img"


def wait_idle(page, extra=2.0):
    page.wait_for_selector('[data-testid="stApp"]')
    for _ in range(120):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(0.5)
    time.sleep(extra)


def pick(page, box, text):
    box.click()
    page.keyboard.type(text.split(" · ")[0])
    time.sleep(0.5)
    page.keyboard.press("Enter")


def shot(page, name, full=True):
    page.screenshot(path=str(OUT / name), full_page=full)
    print("saved", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--run", default=None, help="Results/Workflow ekranında seçilecek çalıştırma etiketi (metin)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        page = b.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)

        page.goto(a.url + "/")
        wait_idle(page, 4)
        shot(page, "gui_dataset.png", full=False)
        page.get_by_role("tab", name="Veri kalitesi").click()
        wait_idle(page, 1)
        shot(page, "gui_dataset_quality.png", full=False)

        page.goto(a.url + "/page_workflow")
        wait_idle(page, 4)
        if a.run:
            pick(page, page.locator('[data-testid="stSelectbox"]').last, a.run)
            wait_idle(page, 3)
        page.set_viewport_size({"width": 1440, "height": 1500})
        shot(page, "gui_workflow.png")
        page.set_viewport_size({"width": 1440, "height": 900})

        page.goto(a.url + "/page_results")
        wait_idle(page, 4)
        if a.run:
            pick(page, page.locator('[data-testid="stSelectbox"]').first, a.run)
            wait_idle(page, 3)
        shot(page, "gui_results.png", full=False)
        for tab, name in [("Confusion matrix", "gui_results_confusion.png"), ("Örnek tahminler", "gui_results_examples.png"),
                          ("Anlamlılık & CV", "gui_results_significance.png")]:
            page.get_by_role("tab", name=tab).click()
            wait_idle(page, 2)
            shot(page, name, full=False)
        b.close()


if __name__ == "__main__":
    main()
