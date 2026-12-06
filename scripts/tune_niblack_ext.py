"""Amendment 2: extend the Niblack window grid (dev images only).
Reuses tune_dev.process with Sauvola disabled and the new Niblack grid;
Otsu rows (already in scores.csv.gz) are dropped.
Output: results/dev_tuning/scores_niblack_ext.csv.gz"""
import sys
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune_dev  # noqa: E402

tune_dev.SAUVOLA = []
tune_dev.NIBLACK = [(w, k) for w in (301, 401, 601) for k in (0.2, 0.4, 0.6, 1.0, 1.5, 2.0)]

if __name__ == "__main__":
    man = pd.read_csv(tune_dev.DATA / "manifest.csv")
    rows = man[man.split == "dev"].to_dict("records")
    assert all(r["year"] != 2017 for r in rows)
    rows.sort(key=lambda r: -r["height"] * r["width"])
    out = []
    with Pool(2) as p:
        for i, (res, sw) in enumerate(p.imap_unordered(tune_dev.process, rows), 1):
            out += [r for r in res if r["threshold"] == "niblack"]
            print(f"{i}/{len(rows)} {sw['year']}/{sw['image']}", flush=True)
    pd.DataFrame(out).to_csv("results/dev_tuning/scores_niblack_ext.csv.gz", index=False)
