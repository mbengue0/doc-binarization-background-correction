"""SD7K: group photos into pages, keep text pages, choose the experiment subset.

Why group: SD7K has ~19 photos of every page (different shadows). Grouping the
7,238 photos by page gives 380 pages, and 71 of the 73 official test pages also
appear in the official train split (646 train photos). We therefore split BY PAGE.

Steps
  1. Thumbnail of every clean (target) photo: grayscale, 48x64, cv2.INTER_AREA.
     (`--thumbs` can reuse a precomputed array in the same row order as
     `--hashes`; we checked that such an array matches our own thumbnails,
     mean correlation 0.983 on 12 sample photos.)
  2. Pages = connected groups of photos whose thumbnails correlate >= 0.95.
     The page count (380) is identical for thresholds 0.90-0.99.
  3. Text page = less than 1% of the page's median thumbnail is dark
     (< 0.6 x the 90th-percentile paper level). Removes comic/illustration
     pages and pages with large figures. 163 of 380 pages are text pages.
  4. Test pages: the 30 text pages of the official test split.
     Development pages: 20 pages drawn (seed 0) from the 133 text pages that
     never occur in the official test split.
     For each chosen page, 3 shadow versions drawn (seed 0) from that page's
     photos in its own split.

Outputs: data/sd7k/pages.csv (all photos with page id), data/sd7k/manifest.csv
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

CORR_THR, DARK_FRAC_MAX = 0.95, 0.01
N_DEV_PAGES, VERSIONS, SEED = 20, 3, 0


def make_thumbs(root: Path, photos: pd.DataFrame) -> np.ndarray:
    out = np.empty((len(photos), 64, 48), np.uint8)
    for i, r in enumerate(photos.itertuples()):
        g = cv2.imread(str(root / r.split / "target" / r.name), cv2.IMREAD_GRAYSCALE)
        out[i] = cv2.resize(g, (48, 64), interpolation=cv2.INTER_AREA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="SD7K folder with train/ and test/ (each input/ + target/)")
    ap.add_argument("--hashes", help="CSV listing photos (columns split,name) in thumbnail order")
    ap.add_argument("--thumbs", help="optional precomputed thumbnails (.npy, N x 64 x 48)")
    ap.add_argument("--out", default="data/sd7k")
    a = ap.parse_args()

    if a.hashes:
        photos = pd.read_csv(a.hashes)[["split", "name"]]
    else:
        root = Path(a.root)
        photos = pd.DataFrame([{"split": s, "name": p.name} for s in ("train", "test")
                               for p in sorted((root / s / "target").glob("*.png"))])
    t = np.load(a.thumbs) if a.thumbs else make_thumbs(Path(a.root), photos)
    assert len(t) == len(photos)

    z = t.reshape(len(t), -1).astype(np.float32)
    z -= z.mean(1, keepdims=True); z /= np.linalg.norm(z, axis=1, keepdims=True)
    _, page = connected_components(csr_matrix(z @ z.T >= CORR_THR), directed=False)
    photos["page"] = page

    rows = []
    for p, g in photos.groupby("page"):
        m = np.median(t[g.index].astype(float), axis=0)
        dark = float((m < 0.6 * np.percentile(m, 90)).mean())
        rows.append({"page": p, "dark_frac": dark, "is_text": dark < DARK_FRAC_MAX,
                     "in_official_test": bool((g.split == "test").any()),
                     "in_official_train": bool((g.split == "train").any())})
    pages = pd.DataFrame(rows)
    photos = photos.merge(pages, on="page")

    rng = np.random.default_rng(SEED)
    test_pages = sorted(pages[pages.is_text & pages.in_official_test].page)
    pool = sorted(pages[pages.is_text & ~pages.in_official_test].page)
    dev_pages = sorted(rng.choice(pool, size=N_DEV_PAGES, replace=False).tolist())
    sel = []
    for subset, plist, split in (("dev", dev_pages, "train"), ("test", test_pages, "test")):
        for p in plist:
            cand = photos[(photos.page == p) & (photos.split == split)].sort_values("name")
            pick = cand.iloc[sorted(rng.choice(len(cand), size=min(VERSIONS, len(cand)), replace=False))]
            for r in pick.itertuples():
                sel.append({"subset": subset, "page": p, "split": r.split, "name": r.name,
                            "input": f"{r.split}/input/{r.name}", "target": f"{r.split}/target/{r.name}"})
    man = pd.DataFrame(sel)
    assert not set(man[man.subset == "dev"].page) & set(man[man.subset == "test"].page)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    photos.to_csv(out / "pages.csv", index=False)
    man.to_csv(out / "manifest.csv", index=False)
    print(f"pages {photos.page.nunique()}, text pages {pages.is_text.sum()}, "
          f"official-test pages {pages.in_official_test.sum()} "
          f"(also in train: {(pages.in_official_test & pages.in_official_train).sum()})")
    print(man.groupby("subset").agg(pages=("page", "nunique"), photos=("name", "size")))


if __name__ == "__main__":
    main()
