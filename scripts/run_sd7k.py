"""SD7K correction-quality experiment (see TUNING_PROTOCOL.md, Amendment 3).

  python scripts/run_sd7k.py --subset dev     # full radius/factor grid -> results/sd7k/dev_scores.csv
  python scripts/run_sd7k.py --subset select  # choose r*, f* per method  -> configs/frozen_sd7k.yaml
  python scripts/run_sd7k.py --subset test    # frozen values, timing, outputs for visual inspection
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docbin import background, io, stroke, threshold  # noqa: E402
from docbin.metrics import sd7k_metrics  # noqa: E402

DATA, OUT = Path("data/sd7k"), Path("results/sd7k")
FIXED_R = [3, 5, 8, 12, 16, 20, 25, 30, 40]
AUTO_F = [1, 1.5, 2, 3, 4, 5, 6, 8]
METHODS = ["closing", "median", "rolling_ball"]
TIE = 0.01


def load(rel):
    g = cv2.imread(str(DATA / rel), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def dev_one(r):
    inp, tgt = load(r["input"]), load(r["target"])
    sw = stroke.estimate_stroke_width(inp)["stroke_width"]
    base = {"page": r["page"], "name": r["name"], "stroke_width": sw}
    rows = [{**base, "correction": "none", "sizing": "-", "scale": np.nan, "radius": np.nan,
             **sd7k_metrics(inp, tgt)}]
    uses = {}
    for x in FIXED_R:
        uses.setdefault(x, []).append(("fixed", x))
    for f in AUTO_F:
        uses.setdefault(background.auto_radius(sw, f), []).append(("auto", f))
    for meth in METHODS:
        for rad, labels in sorted(uses.items()):
            corr, _ = background.correct(inp, meth, rad)
            m = sd7k_metrics(corr, tgt)
            for sizing, scale in labels:
                rows.append({**base, "correction": meth, "sizing": sizing, "scale": scale, "radius": rad, **m})
    return rows


def page_mean(d, keys):
    return d.groupby(keys + ["page"], dropna=False)[["psnr", "ssim", "psnr_raw", "ssim_raw"]].mean().reset_index()


def select():
    d = pd.read_csv(OUT / "dev_scores.csv")
    p = page_mean(d, ["correction", "sizing", "scale"])
    m = p.groupby(["correction", "sizing", "scale"], dropna=False).psnr.mean().reset_index()
    frozen = {"selected_on": f"{d.page.nunique()} SD7K development pages, mean page-level aligned PSNR"}
    for meth in METHODS:
        for sizing, key in (("fixed", "fixed_radius"), ("auto", "auto_factor")):
            g = m[(m.correction == meth) & (m.sizing == sizing)]
            best = g[g.psnr >= g.psnr.max() - TIE].sort_values("scale").iloc[0]
            frozen.setdefault(meth, {})[key] = float(best.scale) if sizing == "auto" else int(best.scale)
            frozen[meth][f"dev_psnr_{sizing}"] = round(float(best.psnr), 3)
    frozen["none_dev_psnr"] = round(float(m[m.correction == "none"].psnr.iloc[0]), 3)
    Path("configs/frozen_sd7k.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False))
    m.to_csv(OUT / "dev_curves.csv", index=False)
    print(yaml.safe_dump(frozen, sort_keys=False))


def test_one(args):
    r, fz, thr = args
    inp, tgt = load(r["input"]), load(r["target"])
    t0 = time.perf_counter(); sw = stroke.estimate_stroke_width(inp)["stroke_width"]; t_sw = time.perf_counter() - t0
    base = {"page": r["page"], "name": r["name"], "stroke_width": sw}
    rows = [{**base, "correction": "none", "sizing": "-", "radius": np.nan, "time_s": 0.0, **sd7k_metrics(inp, tgt)}]
    stem = Path(r["name"]).stem
    outdir = OUT / "test_outputs"
    io.save(outdir / "input" / f"{stem}.png", inp); io.save(outdir / "target" / f"{stem}.png", tgt)
    io.save(outdir / "bin_none" / f"{stem}.png", io.text_mask_to_image(threshold.binarize(inp, "sauvola", **thr)))
    for meth in METHODS:
        for sizing in ("fixed", "auto"):
            rad = fz[meth]["fixed_radius"] if sizing == "fixed" else background.auto_radius(sw, fz[meth]["auto_factor"])
            t0 = time.perf_counter(); corr, _ = background.correct(inp, meth, rad); t = time.perf_counter() - t0
            if sizing == "auto":
                t += t_sw
            rows.append({**base, "correction": meth, "sizing": sizing, "radius": rad, "time_s": t,
                         **sd7k_metrics(corr, tgt)})
            tag = f"{meth}_{sizing}"
            io.save(outdir / f"corr_{tag}" / f"{stem}.png", corr)
            io.save(outdir / f"bin_{tag}" / f"{stem}.png",
                    io.text_mask_to_image(threshold.binarize(corr, "sauvola", **thr)))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--subset", choices=["dev", "select", "test"], required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if a.subset == "select":
        return select()
    man = pd.read_csv(DATA / "manifest.csv")
    rows = man[man.subset == a.subset].to_dict("records")
    if a.subset == "dev":
        f = OUT / "dev_scores.csv"
        out = pd.read_csv(f).to_dict("records") if f.exists() else []  # resume
        done = {r["name"] for r in out}
        rows = [r for r in rows if r["name"] not in done]
        print(f"resuming with {len(done)} photos done", flush=True)
        with Pool(a.workers) as p:
            for i, res in enumerate(p.imap_unordered(dev_one, rows), 1):
                out += res; print(f"{i}/{len(rows)}", flush=True)
                pd.DataFrame(out).to_csv(f, index=False)  # save after every photo
    else:
        fz = yaml.safe_load(open("configs/frozen_sd7k.yaml"))
        thr = yaml.safe_load(open("configs/frozen.yaml"))["corrected"]["closing+sauvola"]["threshold_params"]
        out = []
        with Pool(a.workers) as p:
            for i, res in enumerate(p.imap_unordered(test_one, [(r, fz, thr) for r in rows]), 1):
                out += res; print(f"{i}/{len(rows)}", flush=True)
        d = pd.DataFrame(out); d.to_csv(OUT / "test_scores.csv", index=False)
        page_mean(d, ["correction", "sizing"]).to_csv(OUT / "test_page_scores.csv", index=False)


if __name__ == "__main__":
    main()
