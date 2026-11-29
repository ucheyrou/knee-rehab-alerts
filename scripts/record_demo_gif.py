"""Record the README GIF of the Gradio demo, with a headless browser.

Starts ``app/app.py``, drives it with Playwright (using the locally installed Google Chrome,
so no browser download), takes a screenshot after each step and assembles them into
``reports/figures/demo.gif``.

Usage::

    uv run --with playwright python scripts/record_demo_gif.py
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:7861"
OUT = ROOT / "reports/figures/demo.gif"
WIDTH = 1100  # output width; screenshots are taken at 1280 px and scaled down

# (what to do, how long the resulting frame stays on screen, in ms)
STEPS = [
    ("start", 4500),  # the app opens on a partial-range extension: red alert
    ("open", 900),
    ("Seated extension — correct (subject 27)", 4000),
    ("open", 900),
    ("Gait — correct (subject 11)", 3500),
    ("open", 900),
    ("Gait — hip abduction (subject 11)", 4500),
    ("toggle_emg", 4000),
    ("open", 900),
    ("Squat — weight shift (subject 27) #1", 5000),
]


def wait_for_server(timeout_s: float = 60.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            if urllib.request.urlopen(URL, timeout=2).status == 200:
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError("the demo did not start")


def main() -> None:
    env = os.environ | {
        "GRADIO_SERVER_PORT": URL.rsplit(":", 1)[1],
        "GRADIO_ANALYTICS_ENABLED": "False",
    }
    server = subprocess.Popen(
        [sys.executable, "app.py"],
        cwd=ROOT / "app",
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    frames: list[Image.Image] = []
    durations: list[int] = []
    try:
        wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900}, locale="en-US")
            page.goto(URL, wait_until="networkidle")
            page.wait_for_timeout(3000)
            dropdown = page.get_by_label("Example repetition")
            for action, hold in STEPS:
                if action == "open":
                    dropdown.click()
                    page.wait_for_timeout(500)
                elif action == "toggle_emg":
                    page.get_by_label("Use EMG").click()
                    page.wait_for_timeout(2500)
                elif action != "start":
                    page.get_by_role("option", name=action, exact=True).click()
                    page.mouse.move(5, 5)  # move away so no hover highlight lingers
                    page.wait_for_timeout(2500)
                shot = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
                height = round(shot.height * WIDTH / shot.width)
                frames.append(shot.resize((WIDTH, height), Image.LANCZOS))
                durations.append(hold)
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)

    # One palette for all frames: built from a montage, so red, green and amber all survive.
    montage = Image.new("RGB", (frames[0].width, frames[0].height * len(frames)))
    for k, f in enumerate(frames):
        montage.paste(f, (0, k * f.height))
    palette = montage.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(
        OUT, save_all=True, append_images=quantized[1:], duration=durations, loop=0, optimize=True
    )
    print(
        f"{len(frames)} frames, {sum(durations) / 1000:.1f} s, "
        f"{OUT.stat().st_size / 1e6:.2f} MB -> {OUT}"
    )


if __name__ == "__main__":
    main()
