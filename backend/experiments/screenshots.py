"""Chụp màn hình giao diện hệ thống đang chạy thật (FastAPI + React) bằng Playwright điều khiển Microsoft Edge.

Yêu cầu: đã chạy ffd.train + ffd.init_db, đã `npm install` và `npm run build` trong frontend/.
Chạy (từ backend/): python -m experiments.screenshots
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request

from ffd import config as C

from .common import FIG_DIR, log

API, WEB = "http://127.0.0.1:8000", "http://localhost:5173"


def _wait(url: str, timeout: float = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=3)
            return
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise TimeoutError(url)


def run() -> None:
    from playwright.sync_api import sync_playwright

    backend = C.PROJECT_ROOT / "backend"
    frontend = C.PROJECT_ROOT / "frontend"
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "ffd.api.main:app", "--port", "8000"], cwd=backend,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    web = subprocess.Popen("npm run preview -- --port 5173 --strictPort", cwd=frontend, shell=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait(f"{API}/api/health")
        _wait(WEB)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
            page.goto(WEB)
            page.wait_for_selector("text=Đang chấm lại giao dịch", timeout=60000)
            page.click("button:has-text('Chấm điểm'):not(.tab)")
            page.wait_for_selector("text=Lý do", timeout=60000)
            page.wait_for_timeout(800)
            page.screenshot(path=str(FIG_DIR / "fig_4_4_ui_score.png"), full_page=True)
            log("  Lưu hình fig_4_4_ui_score.png")

            page.click("button.tab:has-text('Cảnh báo')")
            page.wait_for_timeout(2500)
            page.screenshot(path=str(FIG_DIR / "fig_4_5_ui_alerts.png"), full_page=False)
            log("  Lưu hình fig_4_5_ui_alerts.png")

            page.click("button.tab:has-text('Mô hình')")
            page.wait_for_timeout(2000)
            page.screenshot(path=str(FIG_DIR / "fig_4_6_ui_model.png"), full_page=False)
            log("  Lưu hình fig_4_6_ui_model.png")

            page.click("button.tab:has-text('Chấm điểm giao dịch')")
            page.wait_for_selector("text=Đang chấm lại giao dịch", timeout=60000)
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(1500)  # chờ nạp xong giao dịch mẫu và lịch sử thẻ, tránh form bị ghi đè sau khi điền
            lat = page.locator("label:has-text('Vĩ độ merchant') input")
            lat.fill("9999999999999")
            page.click("button:has-text('Chấm điểm'):not(.tab)")
            page.wait_for_selector(".field-error", timeout=10000)
            page.wait_for_timeout(500)
            assert lat.input_value() == "9999999999999", lat.input_value()
            page.locator("section.panel").first.screenshot(path=str(FIG_DIR / "fig_4_7_ui_validation.png"))
            log("  Lưu hình fig_4_7_ui_validation.png")
            browser.close()
    finally:
        api.terminate()
        subprocess.run(f"taskkill /F /T /PID {web.pid}", shell=True, capture_output=True)


if __name__ == "__main__":
    run()
