"""Demo: run the pipeline on one image and save every step.

  python scripts/demo.py path/to/photo.png --out demo_out
  python scripts/demo.py path/to/photo.png --method closing --sizing auto --threshold sauvola

Saves 1_input, 2_background, 3_corrected, 4_binary_no_correction, 5_binary_corrected
and a side-by-side panel. Uses the frozen settings in configs/frozen.yaml.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docbin import background, io, stroke, threshold  # noqa: E402


def label(img, text):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h = max(40, img.shape[0] // 25)
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (10, int(h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, h / 45, (25, 25, 25), max(1, h // 25), cv2.LINE_AA)
    return np.vstack([bar, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--method", default="closing", choices=list(background.METHODS))
    ap.add_argument("--sizing", default="auto", choices=["auto", "fixed"])
    ap.add_argument("--threshold", default="sauvola", choices=["otsu", "sauvola", "niblack"])
    ap.add_argument("--max-side", type=int, default=2500, help="downscale photos larger than this (SD7K) for speed")
    a = ap.parse_args()

    fz = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "frozen.yaml"))
    cfg = fz["corrected"][f"{a.method}+{a.threshold}"]
    tp = cfg["threshold_params"]
    tparams = {"window": tp["w"], "k": tp["k"]} if tp else {}

    g = io.load_gray(a.image)
    s = a.max_side / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    t0 = time.perf_counter()
    sw = stroke.estimate_stroke_width(g)["stroke_width"]
    r = background.auto_radius(sw, cfg["auto_factor"]) if a.sizing == "auto" else cfg["fixed_radius"]
    corr, bg = background.correct(g, a.method, r)
    b0 = io.text_mask_to_image(threshold.binarize(g, a.threshold, **tparams))
    b1 = io.text_mask_to_image(threshold.binarize(corr, a.threshold, **tparams))
    dt = time.perf_counter() - t0

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    steps = [("1_input", g, "input"), ("2_background", bg, f"background ({a.method}, r={r})"),
             ("3_corrected", corr, "corrected = input / background"),
             ("4_binary_no_correction", b0, f"{a.threshold}, no correction"),
             ("5_binary_corrected", b1, f"{a.threshold} after correction")]
    for name, im, _ in steps:
        cv2.imwrite(str(out / f"{name}.png"), im)
    cv2.imwrite(str(out / "panel.png"), np.hstack([label(im, t) for _, im, t in steps]))
    print(f"image {g.shape[1]}x{g.shape[0]}  stroke width {sw:.1f}px  -> {a.sizing} radius {r}px")
    print(f"processed in {dt:.2f}s; outputs in {out}/")


if __name__ == "__main__":
    main()
