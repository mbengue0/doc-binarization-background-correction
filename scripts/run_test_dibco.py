"""Final test on DIBCO 2017 with the frozen settings (configs/frozen.yaml).

Run ONCE, after configs/frozen.yaml is final. Writes results/test_dibco2017/:
  per_image.csv   20 images x 21 configurations: FM, pseudo-FM, PSNR, DRD, time, radius, stroke width
  summary.csv     mean / median per configuration
  wilcoxon.csv    main comparison (pre-declared) + exploratory comparisons
  binarized/<config>/<id>.png
Pseudo-FM uses the OFFICIAL DIBCO 2017 weight files (data/dibco/2017/weights).
Timing: pipeline.timed -> 1 warm-up, median of 3 runs, processing only.
"""
import sys
from pathlib import Path

import doxapy
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docbin import io, pipeline  # noqa: E402
from docbin.stats import paired_wilcoxon  # noqa: E402

D = Path("data/dibco/2017")
OUT = Path("results/test_dibco2017")


def thr_params(p):
    return {"window": int(p["w"]), "k": float(p["k"])} if p else {}


def configs(fz):
    for thr, p in fz["baselines"].items():
        yield {"name": f"none-{thr}", "correction": None, "sizing": None, "thr": thr, "tp": thr_params(p)}
    for key, v in fz["corrected"].items():
        meth, thr = key.split("+")
        for sizing in ("fixed", "auto"):
            yield {"name": f"{meth}-{sizing}-{thr}", "correction": meth, "sizing": sizing, "thr": thr,
                   "tp": thr_params(v["threshold_params"]), "fixed_radius": v["fixed_radius"],
                   "auto_factor": v["auto_factor"]}


def official_weights(doc_id, shape):
    rw = np.loadtxt(D / "weights" / f"{doc_id}_gt_RWeights.dat").ravel()
    pw = np.loadtxt(D / "weights" / f"{doc_id}_gt_PWeights.dat").ravel()
    assert rw.size == pw.size == shape[0] * shape[1]
    return list(pw), list(rw)


def main():
    fz = yaml.safe_load(open("configs/frozen.yaml"))
    man = pd.read_csv("data/dibco/manifest.csv", dtype={"id": str})
    ids = man[man.split == "test"].id.tolist()
    assert len(ids) == 20
    rows = []
    for doc in ids:
        g = io.load_gray(D / "img" / f"{doc}.png"); gt = io.load_binary_gt(D / "gt" / f"{doc}.png")
        pw, rw = official_weights(doc, gt.shape)
        for c in configs(fz):
            res, t = pipeline.timed(pipeline.run, g, c["correction"], c["sizing"], c["thr"], c["tp"],
                                    fixed_radius=c.get("fixed_radius"), auto_factor=c.get("auto_factor"))
            b = io.text_mask_to_image(res["mask"])
            io.save(OUT / "binarized" / c["name"] / f"{doc}.png", b)
            r = doxapy.calculate_performance(gt, b, pw, rw)
            rows.append({"image": doc, "config": c["name"], "correction": res["correction"],
                         "sizing": res["sizing"], "threshold": c["thr"], "radius": res.get("radius"),
                         "stroke_width": res.get("stroke_width"), "time_s": t,
                         "fm": r["fm"], "pseudo_fm": r["pseudo_fm"],
                         "psnr": float("inf") if r["psnr"] >= 1e300 else r["psnr"], "drd": r["drdm"]})
        print("done", doc, flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / "per_image.csv", index=False)
    summ = d.groupby("config")[["fm", "pseudo_fm", "psnr", "drd", "time_s"]].agg(["mean", "median"]).round(4)
    summ.to_csv(OUT / "summary.csv")

    piv = d.pivot(index="image", columns="config", values="fm")
    tests = [("MAIN (pre-declared)", "closing-fixed-sauvola", "closing-auto-sauvola")]
    for key in fz["corrected"]:
        meth, thr = key.split("+")
        if key != "closing+sauvola":
            tests.append(("exploratory: fixed vs auto", f"{meth}-fixed-{thr}", f"{meth}-auto-{thr}"))
        tests.append(("exploratory: correction vs none", f"{meth}-fixed-{thr}", f"none-{thr}"))
    w = [{"role": role, "a": a_, "b": b_, **paired_wilcoxon(piv[a_], piv[b_])} for role, a_, b_ in tests]
    pd.DataFrame(w).to_csv(OUT / "wilcoxon.csv", index=False)
    print(summ.to_string()); print(pd.DataFrame(w)[["role", "a", "b", "median_diff", "n_a_better",
                                                    "n_b_better", "n_zero_diff", "p_value"]].to_string())


if __name__ == "__main__":
    main()
