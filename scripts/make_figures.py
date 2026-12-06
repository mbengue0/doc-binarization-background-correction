"""Figures for the report and slides -> results/figures/*.png (static, light background).

Colors (validated reference palette): no correction = gray, fixed = blue, automatic = orange.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docbin import background, io, threshold  # noqa: E402

OUT = Path("results/figures"); OUT.mkdir(parents=True, exist_ok=True)
GRAY, BLUE, ORANGE = "#9c9c9c", "#257de0", "#f47230"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})
T = pd.read_csv("results/test_dibco2017/per_image.csv", dtype={"image": str})


def fig_pipeline():
    """Input -> background -> corrected -> binary on DIBCO 2017 image 5 (crop)."""
    g = io.load_gray("data/dibco/2017/img/5.png")
    corr, bg = background.correct(g, "closing", 8)
    b0 = io.text_mask_to_image(threshold.sauvola(g, window=101, k=0.2))
    b1 = io.text_mask_to_image(threshold.sauvola(corr, window=101, k=0.2))
    y0, y1, x0, x1 = 0, 520, 0, 1300
    panels = [("1. Input (grayscale)", g), ("2. Background estimate\n(grayscale closing)", bg),
              ("3. Corrected = input / background", corr), ("4. Sauvola on corrected", b1)]
    fig, ax = plt.subplots(1, 4, figsize=(16, 2.9))
    for a, (t, im) in zip(ax, panels):
        a.imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255); a.set_title(t, fontsize=10); a.axis("off")
    fig.savefig(OUT / "fig_pipeline.png"); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.6))
    for a, (t, im) in zip(ax, [("Sauvola, no correction", b0), ("Sauvola after correction", b1)]):
        a.imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255); a.set_title(t); a.axis("off")
    fig.savefig(OUT / "fig_success_case.png"); plt.close(fig)


def fig_failure():
    """Image 3: dense thick handwriting leaks into the background estimate."""
    g = io.load_gray("data/dibco/2017/img/3.png"); gt = io.load_binary_gt("data/dibco/2017/gt/3.png")
    R = "results/test_dibco2017/binarized/"
    corr, bg = background.correct(g, "closing", 8)
    y0, y1, x0, x1 = 300, 800, 300, 1300
    ims = [("Input", g), ("Background estimate (r = 8):\ntext leaks in", bg), ("Corrected: strokes faded", corr),
           ("Ground truth", gt), ("Sauvola, no correction", cv2.imread(R + "none-sauvola/3.png", 0)),
           ("Sauvola after correction", cv2.imread(R + "closing-fixed-sauvola/3.png", 0))]
    fig, ax = plt.subplots(2, 3, figsize=(13, 5.2))
    for a, (t, im) in zip(ax.flat, ims):
        a.imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255); a.set_title(t, fontsize=10); a.axis("off")
    fig.savefig(OUT / "fig_failure_case.png"); plt.close(fig)


def fig_main_paired():
    p = T.pivot(index="image", columns="config", values="fm")
    d = (p["closing-auto-sauvola"] - p["closing-fixed-sauvola"]).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = [ORANGE if v > 0 else BLUE for v in d]
    ax.barh(range(len(d)), d.values, color=colors, height=0.7)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([f"image {i}" for i in d.index], fontsize=8)
    ax.set_xlabel("F-measure difference: automatic minus fixed (points)")
    ax.set_title("DIBCO 2017, closing + Sauvola: automatic better on 15 of 20 images\n"
                 "median +0.26 FM, Wilcoxon p = 0.09 (not significant)", fontsize=10, color=INK, loc="left")
    ax.text(0.98, 0.04, "orange = automatic better\nblue = fixed better", transform=ax.transAxes,
            ha="right", fontsize=8, color=INK2)
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "fig_main_comparison.png"); plt.close(fig)


def fig_overview():
    m = T.groupby("config").fm.mean()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for a, meth in zip(axes, ["closing", "median", "rolling_ball"]):
        x = np.arange(3)
        for j, (lab, col, key) in enumerate([("no correction", GRAY, "none-{t}"),
                                              ("fixed size", BLUE, meth + "-fixed-{t}"),
                                              ("automatic size", ORANGE, meth + "-auto-{t}")]):
            vals = [m[key.format(t=t)] for t in ("otsu", "sauvola", "niblack")]
            xs = x + (j - 1) * 0.22
            a.scatter(xs, vals, s=60, color=col, label=lab, zorder=3, edgecolor="white", lw=1.5)
            for bx, v in zip(xs, vals):
                a.text(bx, v + 0.6, f"{v:.1f}", ha="center", fontsize=7, color=INK2)
        a.set_xticks(x); a.set_xticklabels(["Otsu", "Sauvola", "Niblack"])
        a.set_title(meth.replace("_", "-") + " correction", fontsize=10); a.set_ylim(75, 88); a.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean F-measure, DIBCO 2017 (20 images)")
    axes[2].legend(fontsize=8, loc="upper right", frameon=False)
    fig.savefig(OUT / "fig_dibco_overview.png"); plt.close(fig)


def fig_time():
    m = T.groupby("config").time_s.median().sort_values()
    keep = [c for c in m.index if "sauvola" in c]
    m = m[keep]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cols = [GRAY if c.startswith("none") else (ORANGE if "-auto-" in c else BLUE) for c in m.index]
    ax.barh(range(len(m)), m.values, color=cols, height=0.65)
    ax.set_yticks(range(len(m))); ax.set_yticklabels([c.replace("-sauvola", "") for c in m.index], fontsize=8)
    for i, v in enumerate(m.values):
        ax.text(v + 0.01, i, f"{v:.2f} s", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("median processing time per image (s), Sauvola pipelines, DIBCO 2017")
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "fig_time.png"); plt.close(fig)


def fig_dev_curves():
    c = pd.read_csv("results/dev_tuning/fixed_vs_auto_curves.csv")
    g = c[c.pipeline == "closing+sauvola"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    f = g[g.sizing == "fixed"].sort_values("scale"); a_ = g[g.sizing == "auto"].sort_values("scale")
    ax[0].plot(f.scale, f.fm, "o-", color=BLUE, lw=2, ms=6); ax[0].set_xlabel("fixed radius (pixels)")
    ax[1].plot(a_.scale, a_.fm, "o-", color=ORANGE, lw=2, ms=6); ax[1].set_xlabel("automatic factor (radius = factor x stroke width)")
    ax[0].set_ylabel("mean F-measure (86 development images)")
    ax[0].set_title("Fixed size", fontsize=10, loc="left"); ax[1].set_title("Automatic size", fontsize=10, loc="left")
    fig.suptitle("Closing + Sauvola on development data: the automatic rule is less sensitive to its setting",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(OUT / "fig_dev_curves.png"); plt.close(fig)


def fig_stroke():
    s = pd.read_csv("results/dev_tuning/stroke_widths.csv", dtype={"image": str})
    v = pd.read_csv("results/dev_tuning/stroke_validation.csv", dtype={"image": str})
    s = s.merge(v[["year", "image", "gt_sw"]], on=["year", "image"])
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.scatter(s.gt_sw, s.stroke_width, s=28, color=BLUE, alpha=0.7, edgecolor="white", lw=0.8)
    ax.plot([0, 12], [0, 12], "--", color=INK2, lw=1); ax.set_xlim(0, 12); ax.set_ylim(0, 12)
    ax.set_xlabel("stroke width measured on ground truth (px)"); ax.set_ylabel("estimated from input (px)")
    ax.set_title(f"86 development images, mean error {(s.stroke_width - s.gt_sw).abs().mean():.2f} px",
                 fontsize=9, loc="left")
    fig.savefig(OUT / "fig_stroke_width.png"); plt.close(fig)


def fig_sd7k():
    """Zoomed SD7K test crops: Sauvola without and with closing correction (frozen settings)."""
    D = "results/sd7k/test_outputs/"
    cases = [("IMG_7899", (1350, 1750, 0, 700)), ("IMG_8170", (700, 1150, 300, 1100))]
    fig, ax = plt.subplots(2, 3, figsize=(15, 6.4))
    for i, (n, (y0, y1, x0, x1)) in enumerate(cases):
        for j, (sub, t) in enumerate([("input", "Shadowed photo"), ("bin_none", "Sauvola, no correction"),
                                      ("bin_closing_auto", "Sauvola after closing (automatic size)")]):
            im = cv2.imread(f"{D}{sub}/{n}.png", 0)
            ax[i, j].imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255); ax[i, j].axis("off")
            ax[i, j].set_title(f"{t}  ({n})" if j == 0 else t, fontsize=10)
    fig.savefig(OUT / "fig_sd7k_examples.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_pipeline, fig_failure, fig_main_paired, fig_overview, fig_time, fig_dev_curves, fig_stroke, fig_sd7k):
        f(); print("ok", f.__name__)
