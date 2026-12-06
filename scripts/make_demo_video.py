"""Build the silent demo video (1920x1080, 30 fps) -> results/demo/demo.mp4

Needs the outputs of scripts/demo.py for two SD7K test photos:
  python scripts/demo.py data/sd7k/test/input/IMG_8170.png --out results/demo/hand --threshold otsu
  python scripts/demo.py data/sd7k/test/input/IMG_7899.png --out results/demo/leaf --threshold otsu
Numbers on the results card are read from the results files, never typed.
"""
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
OUT = Path("results/demo")
BG, INK, INK2, BLUE = (250, 250, 250), (25, 25, 25), (102, 102, 102), (37, 125, 224)
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"
REPO = "github.com/mbengue0/doc-binarization-background-correction"


def font(size, weight="Regular"):
    return ImageFont.truetype(FONT.format(weight), size)


def canvas():
    return Image.new("RGB", (W, H), BG)


def fit(path, box_w, box_h, crop=None):
    im = Image.open(path).convert("RGB")
    if crop:
        im = im.crop(crop)
    s = min(box_w / im.width, box_h / im.height)
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def text(d, xy, s, size, weight="Regular", fill=INK, anchor="la"):
    d.text(xy, s, font=font(size, weight), fill=fill, anchor=anchor)


def header(d, kicker, title):
    text(d, (96, 70), kicker.upper(), 26, "SemiBold", BLUE)
    text(d, (96, 110), title, 52, "SemiBold")


class Scene:
    """Writes frames straight into one ffmpeg process -> one mp4 per scene."""

    def __init__(self, name):
        self.tmp = OUT / f"{name}.part.mp4"; self.final = OUT / f"{name}.mp4"
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                                   "-preset", "veryfast", "-pix_fmt", "yuv420p", str(self.tmp)], stdin=subprocess.PIPE)

    def hold(self, img, seconds):
        b = np.asarray(img, np.uint8).tobytes()
        for _ in range(int(seconds * FPS)):
            self.p.stdin.write(b)

    def fade(self, a, b, seconds):
        A = np.asarray(a, np.float32); B = np.asarray(b, np.float32); n = int(seconds * FPS)
        for i in range(n):
            t = (i + 1) / n; t = t * t * (3 - 2 * t)
            self.p.stdin.write((A * (1 - t) + B * t).astype(np.uint8).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() == 0:
            os.replace(self.tmp, self.final)
        return self.final


def s1_title():
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (96, 300), "IMAGE PROCESSING PROJECT", 28, "SemiBold", BLUE)
    text(d, (96, 350), "Simple background correction", 84, "SemiBold")
    text(d, (96, 450), "for document binarization under uneven lighting", 56, "Regular", INK2)
    text(d, (96, 600), "Does choosing the correction kernel from the text's stroke width", 36)
    text(d, (96, 650), "beat a fixed kernel size?", 36)
    text(d, (96, 900), "Mouhamadou Mbengue", 30, "Medium", INK2)
    sc = Scene("s1"); sc.fade(canvas(), im, 0.6); sc.hold(im, 4.4); return sc.close()


def two_up(left, ltxt, right, rtxt, kicker, title, note):
    im = canvas(); d = ImageDraw.Draw(im); header(d, kicker, title)
    for i, (p, t) in enumerate([(left, ltxt), (right, rtxt)]):
        x0 = 96 + i * 880
        pic = fit(p, 840, 760); im.paste(pic, (x0 + (840 - pic.width) // 2, 220))
        text(d, (x0 + 420, 1000), t, 28, "Medium", INK2, "ma")
    if note:
        text(d, (W - 96, 120), note, 26, "Regular", INK2, "ra")
    return im


def s2_problem():
    im = two_up(OUT / "hand/1_input.png", "Shadowed photo (SD7K test page)",
                OUT / "hand/4_binary_no_correction.png", "Otsu threshold, no correction",
                "The problem", "A shadow is mistaken for text", "")
    sc = Scene("s2"); sc.fade(canvas(), im, 0.5); sc.hold(im, 6.5); return sc.close()


def s3_pipeline():
    steps = [("1_input.png", "1. Input"), ("2_background.png", "2. Background estimate\n(grayscale closing)"),
             ("3_corrected.png", "3. Input / background"), ("5_binary_corrected.png", "4. Otsu threshold")]
    frames = []
    for k in range(1, 5):
        im = canvas(); d = ImageDraw.Draw(im); header(d, "The pipeline", "Estimate the background, divide it out, then threshold")
        for i, (f, t) in enumerate(steps[:k]):
            x0 = 96 + i * 440
            pic = fit(OUT / "hand" / f, 410, 620); im.paste(pic, (x0 + (410 - pic.width) // 2, 230))
            for j, line in enumerate(t.split("\n")):
                text(d, (x0 + 205, 880 + j * 38), line, 28, "Medium" if j == 0 else "Regular", INK if j == 0 else INK2, "ma")
            if i < k - 1:
                text(d, (x0 + 425, 520), "→", 48, "Regular", BLUE, "mm")
        frames.append(im)
    sc = Scene("s3"); sc.fade(canvas(), frames[0], 0.5); sc.hold(frames[0], 2.0)
    for a, b in zip(frames, frames[1:]):
        sc.fade(a, b, 0.6); sc.hold(b, 2.2)
    sc.hold(frames[-1], 2.0); return sc.close()


def s4_kernel():
    im = canvas(); d = ImageDraw.Draw(im)
    header(d, "Automatic size", "Thicker strokes get a larger kernel")
    import sys, yaml
    sys.path.insert(0, "src")
    from docbin import background, io, stroke
    f = yaml.safe_load(open("configs/frozen.yaml"))["corrected"]["closing+otsu"]["auto_factor"]
    rows = []
    for name in ("hand", "leaf"):
        sw = stroke.estimate_stroke_width(io.load_gray(OUT / name / "1_input.png"))["stroke_width"]
        rows.append((name, sw, f, background.auto_radius(sw, f)))
    for i, (name, sw, f, r) in enumerate(rows):
        y0 = 260 + i * 380
        src = Image.open(OUT / name / "1_input.png"); cw, ch = 520, 220
        cx, cy = src.width // 2 - cw // 2, int(src.height * 0.22)
        pic = fit(OUT / name / "1_input.png", 760, 320, (cx, cy, cx + cw, cy + ch)); im.paste(pic, (96, y0))
        text(d, (940, y0 + 40), f"Estimated stroke width  w = {sw:.1f} px", 40, "Medium")
        text(d, (940, y0 + 110), f"Closing radius  r = ceil({f:g} × w) = {r} px", 40, "Regular", BLUE)
        text(d, (940, y0 + 180), "w = 2 × median distance from the stroke centre line to its edge", 26, "Regular", INK2)
    sc = Scene("s4"); sc.fade(canvas(), im, 0.5); sc.hold(im, 7.5); return sc.close()


def s5_limits():
    im = two_up(OUT / "leaf/1_input.png", "Sharp-edged shadow",
                OUT / "leaf/5_binary_corrected.png", "Otsu after correction: text broken at the shadow edges",
                "Limits", "Correction is not perfect", "")
    sc = Scene("s5"); sc.fade(canvas(), im, 0.5); sc.hold(im, 6.5); return sc.close()


def s6_results():
    t = pd.read_csv("results/test_dibco2017/per_image.csv", dtype={"image": str})
    m = t.groupby("config").fm.mean(); w = pd.read_csv("results/test_dibco2017/wilcoxon.csv").iloc[0]
    piv = t.pivot(index="image", columns="config", values="fm")
    n_auto = int((piv["closing-auto-sauvola"] > piv["closing-fixed-sauvola"]).sum())
    n_otsu = int((piv["closing-fixed-otsu"] > piv["none-otsu"]).sum())
    im = canvas(); d = ImageDraw.Draw(im); header(d, "Results", "On test data never used for tuning")
    lines = [("DIBCO 2017, 20 images: automatic vs fixed size (closing + Sauvola, F-measure)", None),
             (f"{m['closing-auto-sauvola']:.2f} vs {m['closing-fixed-sauvola']:.2f}; automatic better on {n_auto} of 20 images", BLUE),
             (f"Wilcoxon p = {w.p_value:.2f}: not statistically significant", INK2),
             ("Background correction helps a global threshold a lot", None),
             (f"Otsu {m['none-otsu']:.1f} → {m['closing-fixed-otsu']:.1f} with closing; improved {n_otsu} of 20 images", BLUE),
             (f"Sauvola {m['none-sauvola']:.1f} → {m['closing-fixed-sauvola']:.1f}: little to correct", INK2)]
    sd = Path("results/sd7k/test_page_scores.csv")
    if sd.exists():
        s = pd.read_csv(sd).groupby(["correction", "sizing"]).psnr.mean()
        lines += [("SD7K shadow photos, 30 unseen pages (PSNR after exposure match)", None),
                  (f"no correction {s[('none', '-')]:.1f} dB → closing {s[('closing', 'fixed')]:.1f} dB", BLUE)]
    y = 230
    for s_, col in lines:
        if col is None:
            y += 20; text(d, (96, y), s_, 36, "SemiBold"); y += 60
        else:
            text(d, (130, y), s_, 34, "Regular", col); y += 56
    sc = Scene("s6"); sc.fade(canvas(), im, 0.5); sc.hold(im, 9.5); return sc.close()


def s7_end():
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (W // 2, 430), "Code, data lists and every result", 44, "SemiBold", INK, "ma")
    text(d, (W // 2, 520), REPO, 46, "Medium", BLUE, "ma")
    text(d, (W // 2, 640), "python scripts/demo.py your_photo.png", 34, "Regular", INK2, "ma")
    sc = Scene("s7"); sc.fade(canvas(), im, 0.5); sc.hold(im, 4.5); sc.fade(im, canvas(), 0.6); return sc.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f() for f in (s1_title, s2_problem, s3_pipeline, s4_kernel, s5_limits, s6_results, s7_end)]
    lst = OUT / "concat.txt"; lst.write_text("".join(f"file '{f.name}'\n" for f in files))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(OUT / "demo.part.mp4")], check=True)
    os.replace(OUT / "demo.part.mp4", OUT / "demo.mp4")
    print("wrote", OUT / "demo.mp4")
