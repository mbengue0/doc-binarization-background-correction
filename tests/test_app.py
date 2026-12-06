"""Smoke test for the live demo: run the app's function on a synthetic shadowed page.
Run before presenting:  PYTHONPATH=src python -m pytest -q tests/test_app.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_app_runs_on_shadowed_page():
    import app
    rng = np.random.default_rng(0)
    page = np.full((400, 600), 220, np.uint8)
    for y in range(40, 380, 30):
        page[y:y + 4, 40:560] = 40                      # "text lines", 4 px strokes
    yy, xx = np.mgrid[0:400, 0:600]
    shadow = 1 - 0.6 * np.exp(-((xx - 200) ** 2 + (yy - 200) ** 2) / (2 * 90 ** 2))
    img = np.clip(page * shadow + rng.normal(0, 3, page.shape), 0, 255).astype(np.uint8)
    rgb = np.stack([img] * 3, -1)
    gt = np.where(page < 128, 0, 255).astype(np.uint8)
    bg, corr, b_none, b_corr, info, path = app.run(rgb, "Grayscale closing", "Automatic (from stroke width)",
                                                   "Otsu", 12, 2.0, np.stack([gt] * 3, -1))
    assert b_corr.shape == img.shape and Path(path).exists()
    assert "Estimated stroke width" in info and "F-measure" in info
    # correction must beat plain Otsu on a shadowed page
    fm_none, fm_corr = [float(x) for x in info.split("ground truth**: ")[1].replace(" with correction", "")
                        .split(" without correction, ")]
    assert fm_corr > fm_none
