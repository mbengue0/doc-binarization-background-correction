"""EXPLORATORY (decided after seeing the SD7K development selection, see
TUNING_PROTOCOL.md Amendment 4): PSNR restricted to text pixels.

Whole-page PSNR is dominated by paper pixels, so it rewards shadow removal even
when letters are faded. Here the text pixels are taken from the shadow-free
target (Otsu on the target, dilated by 1 px so stroke edges count), each
output is mapped to the target with the same global gain/offset as the
primary metric, and PSNR is computed on those pixels only.

Reads results/sd7k/test_outputs/, writes results/sd7k/test_text_psnr.csv.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docbin.metrics import fit_gain_offset  # noqa: E402

D = Path("results/sd7k/test_outputs")
man = pd.read_csv("data/sd7k/manifest.csv")
man = man[man.subset == "test"]
rows = []
for r in man.itertuples():
    stem = Path(r.name).stem
    tgt = cv2.imread(str(D / "target" / f"{stem}.png"), 0)
    _, m = cv2.threshold(tgt, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0
    outs = {"none-": D / "input" / f"{stem}.png"}
    for meth in ("closing", "median", "rolling_ball"):
        for sz in ("fixed", "auto"):
            outs[f"{meth}-{sz}"] = D / f"corr_{meth}_{sz}" / f"{stem}.png"
    for key, p in outs.items():
        pred = cv2.imread(str(p), 0)
        al = fit_gain_offset(pred, tgt)
        mse = np.mean((al[mask] - tgt[mask].astype(float)) ** 2)
        meth, sz = key.split("-")
        rows.append({"page": r.page, "name": r.name, "correction": meth if meth else "none",
                     "sizing": sz or "-", "text_frac": float(mask.mean()),
                     "psnr_text": float(10 * np.log10(255 ** 2 / mse))})
d = pd.DataFrame(rows)
d.loc[d.correction == "", "correction"] = "none"
d.to_csv("results/sd7k/test_text_psnr.csv", index=False)
pg = d.groupby(["correction", "sizing", "page"]).psnr_text.mean().reset_index()
print(pg.groupby(["correction", "sizing"]).psnr_text.agg(["mean", "median"]).round(2))
