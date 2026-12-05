[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/TvvT0712-nb/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/TvvT0712-nb/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification

Entry for make.fun `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`:
classify an irregularly sampled vibration series and estimate when its
baseline changed. Python 3.13 standard library only.

## Run

`main.py` reads one JSON line per `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes one JSON line per `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`). Input: `timestamps`, `values`.
Output: `label`, `onset_time`.

## Method (all in log space)

1. **Inactive readings** split off by the largest multiplicative gap in
   the sorted values. **Glitches** (isolated readings > 1.0 from the local
   median on both sides) and **restart transients** flagged out of the
   baseline fits.
2. **Baseline series**: pooled 7-day 35th percentile of active readings,
   sampled daily (a 21-day median window when the 7-day one covers < 50%
   of the span, for sparse series). A separate 7-day 90th-percentile
   series feeds the spike detector.
3. **Rules A/B/C** (insufficient_data) first, with a recurrence check so a
   recurring level is not misread as a tail-only departure.
4. **One-split segmentation** (step vs constant-then-linear rise, SSE with
   a step preference, flat-pre split), with the confirmed-change
   constraints checked against raw active times. A change needs a
   significant improvement and a fit-based upward shift. Drift and
   duty-cycle guards (narrow and wide-window low quantiles) reject
   level changes the low operating level does not see. Rise vs step by
   fit comparison or a significant late-post slope; onset by extrapolating
   the fitted curve back to the pre level (quadratic for decelerating,
   line for linear/accelerating, the split for slow shallow rises) and a
   walk-back to the transition start for steps. Onset is the midpoint of
   the active readings straddling the estimated day.
5. **Spike detector** (only when no confirmed change): raw readings
   against a trailing baseline (10th percentile of the 90th-percentile
   series over 45 days). A spike is one excursion peaking above the
   baseline, returning at least half-way, multi-reading with a
   bracketed multi-day span, not recurring, not a restart transient.
   A missed-spike fallback catches long plateaus the segmenter reads
   as steps.

Deterministic, no network, no randomness, no clock. A 30,000-reading
input runs in ~0.7 s (cap 1.2 s).

## Local results

- 8/8 public dev examples pass (label + onset within tolerance).
- 46/47 synthetic stress cases pass (rules A/B/C, glitches, gaps, floors,
  restarts, step/rise/spike variants, noisy and sparse series, duty
  changes, two-level series, step-downs).
- 49/61 hard synthetic cases pass (slow/small rises, long ramps,
  short spikes, duty flips, early/late/sparse onsets).
