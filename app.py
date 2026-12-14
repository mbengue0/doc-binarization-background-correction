"""Live demo: background correction + binarization on any document photo.

    pip install -r requirements.txt gradio
    python app.py            # then open http://127.0.0.1:7860

Upload a photo (or take one of a page with a hand shadow), choose the settings,
and see every step. Uses the same code and the frozen settings as the experiments
(configs/frozen.yaml). With a binary ground-truth image you also get the DIBCO
F-measure (needs doxapy).
"""
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from docbin import background, io, stroke, threshold  # noqa: E402

FROZEN = yaml.safe_load(open(ROOT / "configs" / "frozen.yaml"))
METHODS = {"Grayscale closing": "closing", "Median filter": "median", "Rolling ball": "rolling_ball"}
THRESHOLDS = {"Otsu": "otsu", "Sauvola": "sauvola", "Niblack": "niblack"}
MAX_SIDE = 2500


def defaults(method_label, thr_label):
    c = FROZEN["corrected"][f"{METHODS[method_label]}+{THRESHOLDS[thr_label]}"]
    return c["fixed_radius"], c["auto_factor"]


def to_gray(img):
    if img is None:
        return None
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    s = MAX_SIDE / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return g.astype(np.uint8)


try:  # Hugging Face ZeroGPU hardware refuses to start without a @spaces.GPU function.
    import spaces  # preinstalled there; absent locally
    _gpu = spaces.GPU(duration=30)
except ImportError:
    def _gpu(f):
        return f


@_gpu
def run(img, method_label, sizing, thr_label, fixed_r, factor, gt_img):
    g = to_gray(img)
    if g is None:
        raise gr.Error("Upload a document photo first.")
    meth, thr = METHODS[method_label], THRESHOLDS[thr_label]
    tp = FROZEN["corrected"][f"{meth}+{thr}"]["threshold_params"]
    tparams = {"window": tp["w"], "k": tp["k"]} if tp else {}

    t0 = time.perf_counter()
    sw = stroke.estimate_stroke_width(g)["stroke_width"]
    r = background.auto_radius(sw, factor) if sizing == "Automatic (from stroke width)" else int(fixed_r)
    corr, bg = background.correct(g, meth, r)
    b_corr = io.text_mask_to_image(threshold.binarize(corr, thr, **tparams))
    t_pipe = time.perf_counter() - t0
    # "without correction" uses the threshold settings tuned for no correction,
    # exactly as in the experiments (configs/frozen.yaml, baselines)
    bp = FROZEN["baselines"][thr]
    b_none = io.text_mask_to_image(threshold.binarize(g, thr, **({"window": bp["w"], "k": bp["k"]} if bp else {})))

    info = (f"**Image** {g.shape[1]} x {g.shape[0]} px  \n"
            f"**Estimated stroke width** {sw:.1f} px  \n"
            f"**Radius used** {r} px ({'automatic: ceil(' + f'{factor:g}' + ' x stroke width)' if sizing.startswith('Auto') else 'fixed'})  \n"
            f"**Time** {t_pipe:.2f} s (stroke width + correction + threshold)")

    if gt_img is not None:
        try:
            from docbin.metrics import dibco_metrics
            gt = to_gray(gt_img)
            if gt.shape != g.shape:
                gt = cv2.resize(gt, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
            gt = np.where(gt > 127, 255, 0).astype(np.uint8)
            m0, m1 = dibco_metrics(gt, b_none), dibco_metrics(gt, b_corr)
            info += (f"\n\n**F-measure vs ground truth**: {m0['fm']:.2f} without correction, "
                     f"{m1['fm']:.2f} with correction")
        except Exception as e:  # metrics are optional
            info += f"\n\n(F-measure not computed: {e})"

    out = ROOT / "demo_out"; out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "binary_corrected.png"), b_corr)
    return bg, corr, b_none, b_corr, info, str(out / "binary_corrected.png")


def examples():
    cands = ["data/sd7k/test/input/IMG_8170.png", "data/sd7k/test/input/IMG_7899.png",
             "data/dibco/2017/img/5.png", "data/dibco/2017/img/3.png"]
    found = [[str(ROOT / c)] for c in cands if (ROOT / c).exists()]
    # our own synthetic example (always shipped, also on the hosted demo)
    found += [[str(p)] for p in sorted((ROOT / "examples").glob("*.png"))]
    return found


with gr.Blocks(title="Document background correction demo") as demo:
    gr.Markdown("## Background correction for document binarization\n"
                "Upload a document photo with a shadow or uneven light, then press **Run**.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Document photo", type="numpy", height=360)
            method = gr.Dropdown(list(METHODS), value="Grayscale closing", label="Background estimate")
            sizing = gr.Radio(["Automatic (from stroke width)", "Fixed radius"],
                              value="Automatic (from stroke width)", label="Kernel size")
            thr = gr.Dropdown(list(THRESHOLDS), value="Sauvola", label="Threshold")
            r0, f0 = defaults("Grayscale closing", "Sauvola")
            fixed_r = gr.Slider(1, 60, value=r0, step=1, label="Fixed radius (px)")
            factor = gr.Slider(0.5, 8, value=f0, step=0.5, label="Automatic factor f")
            gt = gr.Image(label="Optional: ground-truth binary image (for F-measure)", type="numpy", height=120)
            go = gr.Button("Run", variant="primary")
        with gr.Column(scale=2):
            info = gr.Markdown()
            with gr.Row():
                o_bg = gr.Image(label="1. Background estimate", height=320)
                o_corr = gr.Image(label="2. Corrected = input / background", height=320)
            with gr.Row():
                o_none = gr.Image(label="Threshold WITHOUT correction", height=320)
                o_bin = gr.Image(label="Threshold AFTER correction", height=320)
            dl = gr.File(label="Download the corrected binary image")
    ex = examples()
    if ex:
        gr.Examples(ex, inputs=[inp], label="Examples (click one, then Run)")
    for c in (method, thr):
        c.change(defaults, [method, thr], [fixed_r, factor])
    go.click(run, [inp, method, sizing, thr, fixed_r, factor, gt], [o_bg, o_corr, o_none, o_bin, info, dl])

if __name__ == "__main__":
    demo.launch()
