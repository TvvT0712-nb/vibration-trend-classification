[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/TvvT0712-nb/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/TvvT0712-nb/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification

Entry for the make.fun competition
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
(classify an irregularly sampled vibration series and estimate when its
baseline changed). Python 3.13 standard library only; no dependencies.

## Run

`main.py` reads one UTF-8 JSON line per `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes one JSON line per matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`). Input keys: `timestamps`,
`values`. Output keys: `label`, `onset_time`.

## Method (all in log space)

1. **Inactive readings** are split off by the largest multiplicative gap
   in the sorted values (floor readings are far below the active level).
2. **Glitches** (isolated readings deviating > log 4 from the local median
   on both sides) and **restart transients** (brief rise then decay) are
   flagged and kept out of the baseline fits; glitches still count for the
   insufficient-data rules.
3. **Baseline series**: a pooled 7-day 35th percentile of the active
   readings, sampled daily, kept from 2 readings per window so sparse
   series stay covered. A 7-day window spans the daily cycle, so the
   level it tracks is stable, while a genuine change still shows within
   a few days; the low quantile tracks the majority level even when a
   second operating level recurs with a changing duty cycle. A separate
   7-day 90th-percentile series feeds the spike detector (it stays on
   the upper level even when the cycle swings between two levels and
   sampling is sparse).
4. **Spike first**: an excursion above a trailing baseline (the 25th
   percentile of the 90th-percentile series, which strips its upward
   bias while staying on the high operating level of a two-level
   series) that peaks, then returns close to the baseline (judged on
   the median series, so a step cannot pass), is a single excursion
   (not recurring levels), with at least 3 elevated raw readings
   spanning >= 1 day, and not a restart transient.
5. **One-split segmentation** of the baseline series (step vs
   constant-then-linear rise, chosen by SSE with a step preference),
   with the confirmed-change constraints (≥6 readings before onset
   spanning ≥10 days, ≥7 at/after spanning ≥14 days) checked against the
   raw active times. A change needs a significant improvement and an
   upward shift ≥ max(0.15, 2.5σ). Rise vs step is decided by whether the
   post segment is still climbing after the transition (long baseline,
   short-post fallback); onset is the fitted curve extrapolated back to
   the pre level (quadratic for a decelerating rise, line for a linear
   or accelerating one, the split day for a slow shallow rise), and a
   walk-back to the transition start for a step. Onset is the midpoint
   of the active readings straddling the estimated day.
6. **insufficient_data** rules A (<15 active readings), B (active span
   < 14 days) and C (a clear upward departure only at the very end, with
   2–5 elevated readings and under 7 days from the departure midpoint)
   are applied exactly as specified; rule C is checked before the
   segmentation so a tail departure is not re-read as a step.

Deterministic, no network, no randomness, no clock. A 30,000-reading
input runs in ~0.5 s (cap 1.2 s).

## Local results

- 8/8 public dev examples pass (label + onset within the checker's
  tolerance).
- 47/47 synthetic stress cases pass (rules A/B/C, glitches, gaps, floor
  readings, restart transients, step/rise/spike variants, noisy and
  sparse series, duty-cycle changes, two-level series, step-downs),
  each with known ground truth and the checker's tolerance applied.
