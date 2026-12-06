# Development tuning protocol (written before running the tuning)

Data: the 86 development images (DIBCO 2009, H-DIBCO 2010, DIBCO 2011,
H-DIBCO 2012, DIBCO 2013, H-DIBCO 2014, H-DIBCO 2016). DIBCO 2017 is not
read during tuning.

Selection score: mean F-measure over the 86 images (each image counts once).
Ties (difference < 0.01 FM) go to the smaller window / radius / factor (cheaper).

## Grids

| Item | Values |
|---|---|
| Sauvola window w | 15, 31, 51, 101 |
| Sauvola k | 0.1, 0.2, 0.3, 0.5 (R = 128) |
| Niblack window w | 15, 31, 51, 101 |
| Niblack k | 0.2, 0.4, 0.6, 1.0 (T = mean - k * std) |
| Otsu | no parameters |
| Fixed radius r (all 3 corrections) | 3, 5, 8, 12, 16, 20, 25, 30, 40 |
| Automatic factor f (radius = ceil(f * stroke width)) | 1, 1.5, 2, 3, 4, 5 |

Radius meaning per method is in `src/docbin/background.py`.

## Rules

1. **Thresholding alone.** For Sauvola and Niblack choose (w, k) with the best
   mean FM on the uncorrected images.
2. **Correction + thresholding** (9 combinations). The threshold settings θ must
   be the same in the fixed and automatic arms (other settings held constant).
   For each θ compute best_fixed(θ) = max over r and best_auto(θ) = max over f.
   Choose θ* maximising (best_fixed(θ) + best_auto(θ)) / 2, i.e. settings that
   suit both arms equally. Then r* = best r under θ*, f* = best f under θ*.
3. **Main comparison** (fixed in advance): closing + Sauvola, fixed r* vs
   automatic f*, F-measure on DIBCO 2017, paired Wilcoxon signed-rank test
   (two-sided, zero differences split with 'zsplit').
4. After selection the values are written to `configs/frozen.yaml` and not
   changed before the DIBCO 2017 run.

Only FM, PSNR and DRD are computed during tuning (pseudo-FM needs per-image
weights and is ~25x slower); all four DIBCO metrics are computed on the test set.

---

## Amendment 1 (2026-11-22, after development round 1, before any test-set use)

Round 1 (scores kept in `results/dev_tuning_round1/`) revealed two problems on
development data. DIBCO 2017 had not been read.

1. **Stroke-width estimator underestimated on noisy pages** (e.g. 2012/H11:
   estimate 2 px, strokes ~6 px). Estimator variants were compared against the
   stroke width measured with the same distance/skeleton rule on the GT text
   masks of the 86 development images (`scripts/validate_stroke.py`,
   `results/dev_tuning/stroke_validation.csv`):

   | variant | mean abs. error | within 1 px | Spearman |
   |---|---|---|---|
   | round-1 rule: Sauvola w25 k0.2 mask | 1.19 px | 48% | 0.59 |
   | Otsu mask | 0.85 px | 66% | 0.81 |
   | **median-filter correction (r = 30) then Otsu mask** | **0.74 px** | 59% | **0.83** |

   New rule: the last row. Chosen over plain Otsu because a global threshold
   on an unevenly lit page turns shadows into large false "strokes"; the
   pre-correction removes slow illumination changes first. Note: the
   automatic rule therefore contains one fixed scale of its own (r = 30).

2. **Selected values at the edge of the grid** (Niblack w = 101, k = 1.0;
   median auto factor = 5; Sauvola w = 101). Grids extended:
   Sauvola/Niblack w add 151, 201; Niblack k add 1.5, 2.0; auto factor add 6, 8.

3. **Threshold comparison convention.** Text is now `gray <= T` (complement of
   scikit-image's `foreground = image > T`) for all three methods. With `<`,
   Otsu removed all text on a two-level image (threshold equals the text value).
   Effect on real scans is negligible but conventions are now consistent.

Example after the fix: 2012/H11 estimate 4.5 px (GT-measured 6.3 px; was 2.0 px).

Selection rules (1-4 above) are unchanged.

## Round 2 outcome (development data only)

Selection written to `configs/frozen.yaml` (candidate, not yet used on test data).
Main comparison (closing + Sauvola, w = 101, k = 0.2): fixed r = 8 -> dev FM 84.08;
automatic f = 1.5 -> dev FM 84.16. All three values are inside the grid.

Grid edges still reached:
* median correction: auto factor 8 and fixed r = 40 (median+Niblack). Curves are flat
  there (factor 6 -> 8: +0.04 FM), so the edge does not matter.
* Niblack window w = 201 (all pipelines). FM still rises with w (151 -> 201: +2.0 FM
  without correction). Niblack is therefore likely under-tuned within this grid.

Stroke-width estimator after Amendment 1: mean absolute error 0.74 px against the
GT-measured width; it still tends to underestimate thick strokes (6-8 px), see
`results/dev_tuning/stroke_width_vs_gt.png`.

## Amendment 2 (2026-12-06, before any test-set use)

Niblack's best window was at the grid edge (w = 201) and FM was still rising.
One extension is run: Niblack w in {301, 401, 601} with the same k grid
(0.2, 0.4, 0.6, 1.0, 1.5, 2.0), for all pipelines (no correction and the 3
corrections with every fixed radius / auto factor). Whatever is selected after
this extension is frozen, even if it is again at the edge (reported as a
limitation). No other grid changes.

## Amendment 3 (2026-12-06): SD7K design, fixed before any SD7K result is computed

**Leak in the official split.** Grouping SD7K's 7,238 photos by page (correlation
>= 0.95 between 48x64 grayscale thumbnails of the shadow-free photos) gives 380
pages; the count is identical for thresholds 0.90-0.99 and agrees with image
hashes. 71 of the 73 official test pages also occur in the official train split
(646 train photos). We therefore split by page (`scripts/prepare_sd7k.py`).

**Subset.** Text pages only (< 1% dark area on the clean page; 163 of 380 pages).
Test = the 30 text pages of the official test split (83 photos, up to 3 shadow
versions each). Development = 20 pages drawn with seed 0 from the 133 text pages
that never occur in the official test split (60 photos). Lists:
`data/sd7k/pages.csv`, `data/sd7k/manifest.csv`.

**Processing.** Grayscale, downscaled by 2 with cv2.INTER_AREA (about 1207 x 1852;
estimated stroke width ~4 px, similar to DIBCO). Same correction methods and the
same fixed-radius / auto-factor grids as DIBCO.

**Metrics** (correction quality only; SD7K has no binary text ground truth):
the shadow-free photo has a different exposure from the shadowed photo (e.g. paper
level 204 vs 216 in an unshadowed region), so each output is first mapped to the
target with one least-squares gain and offset per image (the same for every method
and for the uncorrected input). Primary: PSNR after this mapping. Also reported:
SSIM after mapping, and raw PSNR/SSIM without mapping.

**Selection.** For each correction method, fixed radius and auto factor chosen on the
development photos by mean page-level PSNR (mean of a page's versions first). Ties
< 0.01 dB go to the smaller value.

**Test.** Page-level scores (mean over a page's versions) on the 30 test pages.
Secondary, pre-declared comparison: closing fixed vs closing automatic, paired
Wilcoxon signed-rank on page-level PSNR (two-sided, zsplit). Binarization on SD7K
is inspected visually only (frozen DIBCO thresholds).

## Freeze (2026-12-06, before the DIBCO 2017 run)

After Amendment 2, `configs/frozen.yaml` was regenerated by `scripts/select_params.py`
and is frozen. Niblack's selected window is again at the grid edge (w = 601) for
every pipeline: with windows this large Niblack approaches a global mean-minus-k-std
threshold. Reported as a limitation, as decided in Amendment 2.
Main comparison: closing + Sauvola (w = 101, k = 0.2), fixed r = 8 vs automatic f = 1.5.

## Amendment 4 (2026-12-06): exploratory text-pixel PSNR on SD7K

Decided AFTER seeing the SD7K development selection and BEFORE seeing any SD7K
test score. The development selection preferred very small radii (closing r = 5;
rolling ball r = 3, the smallest value in the grid; auto factor 1.0 for rolling
ball, also the smallest). Whole-page PSNR is dominated by paper pixels, so it can
reward a kernel that removes the shadow while fading the letters. As an
exploratory, not pre-declared, check we also report PSNR on text pixels only
(text = Otsu on the shadow-free target, dilated by 1 px), after the same global
gain/offset mapping (`scripts/sd7k_text_metric.py`). The frozen SD7K settings and
the primary metric are unchanged.
