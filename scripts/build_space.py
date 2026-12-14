"""Assemble the files for a Hugging Face Space -> dist/hf_space/ (upload its CONTENTS).

    python scripts/build_space.py

Contains only what app.py needs: app.py, src/docbin, configs/frozen.yaml, the
synthetic example page, a requirements file and a README whose header tells
Spaces to use Gradio and Python 3.12 (a version ZeroGPU also supports). No dataset images are included.
"""
import shutil
from pathlib import Path

import gradio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "hf_space"
REPO = "https://github.com/mbengue0/doc-binarization-background-correction"

README = f"""---
title: Document Background Correction
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: {gradio.__version__}
python_version: "3.12.12"
app_file: app.py
pinned: false
license: mit
short_description: Background correction for document binarization
---

Live demo of a CS 4814 (Computer Vision & Image Processing) research project:
classical background correction (closing, median, rolling ball) before Otsu,
Sauvola or Niblack thresholding, with the kernel size fixed or chosen from the
estimated stroke width. Upload a document photo with a shadow and press Run.

Code, data lists, experiments and report: {REPO}
"""

REQS = """numpy==2.5.3
scipy==1.18.1
scikit-image==0.26.0
opencv-python-headless==5.0.0.93
doxapy==0.9.9
PyYAML==6.0.3
"""


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "configs").mkdir(parents=True)
    shutil.copy(ROOT / "app.py", OUT / "app.py")
    shutil.copytree(ROOT / "src", OUT / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "configs" / "frozen.yaml", OUT / "configs" / "frozen.yaml")
    shutil.copytree(ROOT / "examples", OUT / "examples")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / "requirements.txt").write_text(REQS)
    print("wrote", OUT)
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(" ", p.relative_to(OUT))


if __name__ == "__main__":
    main()
