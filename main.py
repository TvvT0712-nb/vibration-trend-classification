#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (v3).

Reads one UTF-8 JSON line per .in file in MAKEFUN_INPUT_DIR (default
/input) with keys `timestamps` and `values`, writes one JSON line per .out
file in MAKEFUN_OUTPUT_DIR (default /output) with the same stem, holding
`label` and `onset_time`.  Standard library only, deterministic, no
network, no clock.

Method (all in log space):
  1. Floor/inactive readings are split off by the largest multiplicative
     gap in the sorted values (3-step, so a few noise-dipped baseline
     readings cannot hide it), guarded so a few huge glitches cannot
     fake it; the gap must be at least 1.8x.
  2. Isolated glitches are flagged when a reading deviates strongly
     from the local medians on both sides; they still count for rules
     A/B but never drive a fit.
  3. Rules A/B (fewer than 15 active readings, or active span under
     14 days) give insufficient_data.
  4. The detection series is a pooled 7-day 35th percentile of the
     active readings (transient readings removed), sampled daily; a
     window is kept from 2 readings up so sparse series stay covered.
     When the 7-day series covers under half the span's days the
     series is sparse and a 21-day window is used instead, so the
     split does not land a month late.  The low quantile tracks the
     majority level even when a second operating level recurs with a
     changing duty cycle.
  5. Rule C is checked before the segmentation: a clear upward
     departure only at the very end, 2-5 elevated readings, last
     active time minus the midpoint between the last pre-departure
     active time and the first elevated tail time under 7 days,
     excluding restart transients, returns to an earlier high regime
     (a level that recurs through the series is not a departure) and
     lone glitches.
  6. One-split segmentation of the detection series (step vs
     constant-then-linear rise, chosen by SSE with a step preference).
     The split is the latest one whose pre segment is flat and whose
     fit is near-best: a wandering pre segment must not drag the
     split early, and a drift (a pre segment that slopes like the
     post) is not a change at all.  Shifts are read off the fitted
     curves, not off medians of the smoothed series, so a slow rise
     is not understated; the bar is a significance bar on the fitted
     shift.  A change needs a significant improvement and an upward
     shift.  Rise vs step is decided by the fit comparison and by a
     regression slope over the last 25 post days (after the
     transition): a rise keeps climbing, a step (or a finite ramp)
     is flat there.
  7. Onset: for a step, walk back from the split to where the series
     first leaves the pre level (the transition start, not its end),
     up to 30 days back so a long ramp is dated at its start; for a
     rise, extrapolate the fitted curve back to the pre level (the
     quadratic for a decelerating rise, the line for a linear or
     accelerating one), clamped close to the split so a noisy fit
     cannot date the onset weeks early; for a spike, the first
     clearly elevated reading of the excursion.
  8. A spike is found from the raw readings against a trailing
     baseline (the 25th percentile of a 90th-percentile series,
     which stays on the high operating level of a two-level series):
     a group of readings well above that baseline, multi-day, a
     single excursion, returning at least half-way to the baseline,
     and not a restart transient.  The spike check runs after the
     segmentation, so a late rise or a spike on top of a step is not
     mistaken for a spike; a long plateau the segmenter reads as a
     step is still caught by the return test inside the segmentation.
  9. Otherwise no_change.
"""

import bisect
import json
import math
import os
import sys

MIN_SHIFT = 0.12              # smallest log shift that can count as a change
SPIKE_BACK = 0.5              # end level must be back >= half the peak rise


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def qsorted(s, q):
    """q-th quantile of an already sorted list."""
    n = len(s)
    if n == 0:
        return 0.0
    return s[max(0, math.ceil(q * n) - 1)]


def med_sorted(s):
    """Median of an already sorted list (averages the two middle values
    for even n).  Do NOT use qsorted(s, 0.5): it returns the lower
    middle value."""
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    return qsorted(sorted(xs), q)


def mad_sigma(xs):
    """Robust sigma of xs (1.4826 * MAD), 0 when degenerate."""
    if not xs:
        return 0.0
    c = median(xs)
    return 1.4826 * median([abs(x - c) for x in xs])


def detect_floor_cut(values):
    """Cut value: readings <= cut are inactive floor readings (None if
    none).  The floor cluster sits far below the active values: the
    largest multiplicative gap between consecutive sorted values whose
    lower value is at most a quarter of the 90th percentile (so a few
    huge glitches at the top cannot fake a floor) and whose ratio is
    at least 1.8 (3-step, so noise-dipped baseline readings between
    the clusters do not hide the gap)."""
    s = sorted(values)
    n = len(s)
    if n < 8:
        return None
    # the cap uses the 80th percentile: a few huge glitches at the
    # top inflate p90 and let the gap detector mistake the genuine
    # cluster's top for a floor, while a lower percentile would sit
    # inside a majority-floor cluster and hide a real floor
    p80 = s[min(n - 1, int(0.8 * n))]
    cap = 0.25 * p80
    best_ratio = 1.8
    best = None
    for i in range(n - 1):
        lo = s[i]
        if lo <= 0.0 or lo > cap:
            if lo > cap:
                break
            continue
        r = s[min(n - 1, i + 3)] / lo
        if r > best_ratio:
            best_ratio = r
            best = lo
    return best


def flag_glitches(ts, ys):
    """Indices whose log value deviates > 1.0 from the local median
    on both sides (same sign).  A step reading agrees with one side, a
    lone spike/dip with neither.  Edges use the single available side.
    The bar is 1.0, not log(4): an oracle glitch is ~1.2 log units,
    and a 1.39 bar lets a cluster of them (1.18, 1.26, 1.40 within
    2.5 days) confirm each other through the rolling median and pass
    as a spike.  A 0.6 bar was tried and is too low: it flags
    legitimate noisy readings (2.4 sigma at sigma 0.25) and corrupts
    the smoother.  1.0 is ~4 sigma for a noisy series, and a genuine
    spike's readings agree with at least one side, so it does not
    flag them."""
    n = len(ys)
    bad = set()
    for i in range(n):
        left = [ys[j] for j in range(max(0, i - 5), i)]
        right = [ys[j] for j in range(i + 1, min(n, i + 6))]
        dl = dr = None
        if left:
            dl = ys[i] - median(left)
        if right:
            dr = ys[i] - median(right)
        if dl is not None and dr is not None:
            if dl * dr > 0 and abs(dl) > 1.0 and abs(dr) > 1.0:
                bad.add(i)
        elif dl is not None and abs(dl) > 1.0:
            bad.add(i)
        elif dr is not None and abs(dr) > 1.0:
            bad.add(i)
    return bad


def _thin(vals, cap=400):
    """Deterministically thin a sorted window list to at most `cap`
    entries (keep every m-th).  Only engages on very dense inputs,
    where a full window would make the sliding medians too slow for
    the 1.2 s cap; a 400-reading quantile is as accurate as the full
    one for every threshold this program uses."""
    if len(vals) <= cap:
        return vals
    m = (len(vals) + cap - 1) // cap
    return vals[::m]


def flag_transients(at, ay, keep):
    """Indices that are part of a brief rise-then-decay transient.

    A reading is transient when it sits well above the medians of
    the readings 1-10 days before it and 3-10 days after it, while
    those two medians agree with each other: the level dips back to
    where it was.  A step is not flagged (its after-median is the new
    level) and a slow rise is not flagged (its readings are never
    that far above the before-median)."""
    n = len(at)
    bad = set()
    kept = [i for i in range(n) if keep[i]]
    b_vals = []
    a_vals = []
    b_lo = 0
    b_hi = 0
    a_lo = 0
    a_hi = 0
    for p in range(len(kept)):
        i = kept[p]
        t = at[i]
        while b_hi < len(kept) and at[kept[b_hi]] <= t - 1.0:
            bisect.insort(b_vals, ay[kept[b_hi]])
            b_hi += 1
        while b_lo < b_hi and at[kept[b_lo]] < t - 10.0:
            j = bisect.bisect_left(b_vals, ay[kept[b_lo]])
            if j < len(b_vals) and b_vals[j] == ay[kept[b_lo]]:
                b_vals.pop(j)
            b_lo += 1
        while a_hi < len(kept) and at[kept[a_hi]] <= t + 10.0:
            bisect.insort(a_vals, ay[kept[a_hi]])
            a_hi += 1
        while a_lo < a_hi and at[kept[a_lo]] < t + 3.0:
            j = bisect.bisect_left(a_vals, ay[kept[a_lo]])
            if j < len(a_vals) and a_vals[j] == ay[kept[a_lo]]:
                a_vals.pop(j)
            a_lo += 1
        if len(b_vals) < 3 or len(a_vals) < 3:
            continue
        bm = med_sorted(_thin(b_vals))
        am = med_sorted(_thin(a_vals))
        if abs(am - bm) > 0.2:
            continue
        if ay[i] - bm > math.log(1.35) and ay[i] - am > math.log(1.35):
            bad.add(i)
    return bad


def smooth_series(at, ay, keep, half=3.0, min_n=2, q=0.35):
    """Pooled 2*half+1 day q-th quantile of the active readings,
    sampled daily.  Returns (days, values).  A 7-day window spans the
    daily cycle, so the level it tracks is stable, while a genuine
    change still shows within a few days.  Days whose window holds too
    few readings are skipped; min_n=2 keeps sparse series covered."""
    kept = [i for i in range(len(at)) if keep[i]]
    if not kept:
        return [], []
    d0 = int(math.floor(at[kept[0]]))
    d1 = int(math.floor(at[kept[-1]]))
    vals = []
    lo = 0
    hi = 0
    days = []
    out = []
    for d in range(d0, d1 + 1):
        while hi < len(kept) and at[kept[hi]] <= d + half:
            bisect.insort(vals, ay[kept[hi]])
            hi += 1
        while lo < len(kept) and at[kept[lo]] < d - half:
            j = bisect.bisect_left(vals, ay[kept[lo]])
            if j < len(vals) and vals[j] == ay[kept[lo]]:
                vals.pop(j)
            lo += 1
        if len(vals) >= min_n:
            days.append(float(d))
            out.append(qsorted(_thin(vals), q))
    return days, out


def _sse_const(n, sy, syy):
    if n <= 0:
        return 0.0
    v = syy - sy * sy / n
    return v if v > 0.0 else 0.0


def _sse_lin(n, sx, sy, sxx, sxy, syy):
    if n <= 1:
        return 0.0
    c = _sse_const(n, sy, syy)
    d = sxx - sx * sx / n
    if d <= 1e-12:
        return c
    num = sxy - sx * sy / n
    r = c - num * num / d
    return r if r > 0.0 else 0.0


def _fit_quad(xs, ys):
    """Least-squares y = a + b*(x-mx) + c*(x-mx)^2; returns (mx, a, b, c)
    or None when degenerate."""
    n = len(xs)
    if n < 4:
        return None
    mx = sum(xs) / n
    X = [x - mx for x in xs]
    s1 = sum(X)
    s2 = sum(x * x for x in X)
    s3 = sum(x ** 3 for x in X)
    s4 = sum(x ** 4 for x in X)
    t0 = sum(ys)
    t1 = sum(X[i] * ys[i] for i in range(n))
    t2 = sum(X[i] * X[i] * ys[i] for i in range(n))
    a = [[float(n), s1, s2], [s1, s2, s3], [s2, s3, s4]]
    b = [t0, t1, t2]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(a[r][c]))
        if abs(a[p][c]) < 1e-12:
            return None
        a[c], a[p] = a[p], a[c]
        b[c], b[p] = b[p], b[c]
        for r in range(c + 1, 3):
            f = a[r][c] / a[c][c]
            for cc in range(c, 3):
                a[r][cc] -= f * a[c][cc]
            b[r] -= f * b[c]
    coef = [0.0] * 3
    for r in (2, 1, 0):
        coef[r] = (b[r] - sum(a[r][cc] * coef[cc] for cc in range(r + 1, 3))) / a[r][r]
    return mx, coef[0], coef[1], coef[2]


def _sse_quad(xs, ys):
    """SSE of the least-squares quadratic through (xs, ys)."""
    fit = _fit_quad(xs, ys)
    if fit is None:
        return None
    mx, a, b, c = fit
    sse = 0.0
    for x, y in zip(xs, ys):
        u = x - mx
        d = y - (a + b * u + c * u * u)
        sse += d * d
    return sse


def _sse_line(xs, ys):
    """SSE of the least-squares line through (xs, ys)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return sum((y - my) ** 2 for y in ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    a = my - b * mx
    return sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))


def _slope(xs, ys):
    """Least-squares slope of ys against xs (0.0 when degenerate)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _line_fit(xs, ys):
    """(intercept, slope) of the least-squares line, or (None, None)."""
    n = len(xs)
    if n < 2:
        return None, None
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return None, None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - b * mx, b


def _line_cross(xs, ys, level):
    """Day where the least-squares line through (xs, ys) reaches
    level, or None when the slope is not positive."""
    a, b = _line_fit(xs, ys)
    if a is None or b <= 0.0:
        return None
    return (level - a) / b


def _quad_cross(xs, ys, level):
    """Day where the least-squares quadratic through (xs, ys) rises
    through `level`, or None.  Extrapolating the fitted curve back to
    the pre level finds the knee of a bending rise, where a split
    search only sees the flat early part."""
    fit = _fit_quad(xs, ys)
    if fit is None:
        return None
    mx, a, b, c = fit
    if abs(c) < 1e-12:
        return None
    disc = b * b - 4.0 * c * (a - level)
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    u2 = (-b + sq) / (2.0 * c)
    return mx + u2


class Segmenter:
    """Best step / rise splits of a series, with the confirmed-change
    count/span constraints checked against the raw active readings.

    The split is the LATEST one whose pre segment is flat (its level
    moves under 0.25 over the pre segment) and whose fit is within
    25% of the best SSE: a wandering pre segment must not drag the
    split early, and the last day the pre level holds is the onset's
    best anchor.  When no split has a flat pre segment, the best-SSE
    split is used and the caller judges drift from the slopes."""

    def __init__(self, xs, ys, at):
        self.xs = xs
        self.ys = ys
        self.at = at          # raw active times (incl. glitches), sorted
        n = len(xs)
        self.px = [0.0] * (n + 1)
        self.py = [0.0] * (n + 1)
        self.pxx = [0.0] * (n + 1)
        self.pxy = [0.0] * (n + 1)
        self.pyy = [0.0] * (n + 1)
        for i in range(n):
            self.px[i + 1] = self.px[i] + xs[i]
            self.py[i + 1] = self.py[i] + ys[i]
            self.pxx[i + 1] = self.pxx[i] + xs[i] * xs[i]
            self.pxy[i + 1] = self.pxy[i] + xs[i] * ys[i]
            self.pyy[i + 1] = self.pyy[i] + ys[i] * ys[i]

    def _stats(self, a, b):
        return (b - a, self.px[b] - self.px[a], self.py[b] - self.py[a],
                self.pxx[b] - self.pxx[a], self.pxy[b] - self.pxy[a],
                self.pyy[b] - self.pyy[a])

    def _slope_ab(self, a, b):
        n, sx, sy, sxx, sxy, syy = self._stats(a, b)
        if n < 2:
            return 0.0
        d = sxx - sx * sx / n
        if d <= 1e-12:
            return 0.0
        return (sxy - sx * sy / n) / d

    def valid(self, day):
        """Confirmed-change constraints for a split at this day."""
        k = bisect.bisect_left(self.at, day)
        if k < 6 or len(self.at) - k < 7:
            return False
        # spans measured from the split DAY, not the adjacent readings:
        # a gap right at the split must not make every split invalid
        if day - self.at[0] < 10.0:
            return False
        if self.at[-1] - day < 14.0:
            return False
        return True

    def best(self):
        """(sse0, step(sse, k), rise(sse, k), k_flat) over valid
        splits, or None.  k_flat is the latest valid split whose pre
        segment is flat and whose better fit is within 10% of the
        best; None when no split qualifies.  Taking the LATEST such
        split (not the best-SSE one) keeps an early wander from
        dating the change; the 10% bar keeps a slow rise from
        pushing the split far past the onset (a slow rise's pre
        stays "flat" for a long time, but its fit worsens quickly
        once the split passes the onset)."""
        n = len(self.xs)
        if n < 4:
            return None
        n0, sx0, sy0, sxx0, sxy0, syy0 = self._stats(0, n)
        sse0 = _sse_const(n0, sy0, syy0)
        cands = []
        for k in range(1, n):
            if not self.valid(self.xs[k]):
                continue
            n1, sx1, sy1, sxx1, sxy1, syy1 = self._stats(0, k)
            n2, sx2, sy2, sxx2, sxy2, syy2 = self._stats(k, n)
            ss = _sse_const(n1, sy1, syy1) + _sse_const(n2, sy2, syy2)
            sr = _sse_const(n1, sy1, syy1) + _sse_lin(n2, sx2, sy2, sxx2, sxy2, syy2)
            cands.append((min(ss, sr), ss, sr, k))
        if not cands:
            return None
        best_sse = min(c[0] for c in cands)
        bs = min(cands, key=lambda c: c[1])
        br = min(cands, key=lambda c: c[2])
        k_flat = None
        for _, _, _, k in cands:
            # pre segment flat: its level moves under 0.25 over it
            pre_move = abs(self._slope_ab(0, k)) * (self.xs[k - 1] - self.xs[0])
            if pre_move <= 0.25:
                sse_k = min([c[0] for c in cands if c[3] == k])
                if sse_k <= 1.10 * best_sse:
                    k_flat = k  # cands are in increasing k: last one wins
        return sse0, (bs[1], bs[3]), (br[2], br[3]), k_flat


def _rolling_median(vals, w):
    n = len(vals)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def check_rule_c(at, ay, aglitch, sigma):
    """Rule C: clear upward departure only at the very end.

    at/ay are the active readings (log values), aglitch the glitch
    flags.  Returns True when the tail (2-5 elevated readings, last
    active time minus the midpoint between the last pre-departure
    active time and the first elevated tail time under 7 days)
    qualifies, excluding restart transients, returns to an earlier
    high regime and lone glitches.  A level that recurs through the
    series (a substantial share of earlier readings sit at the tail
    level) is a recurring operating level, not a departure."""
    n = len(at)
    if n < 15:
        return False
    base_vals = [ay[i] for i in range(max(0, n - 8)) if i not in aglitch]
    if len(base_vals) < 6:
        return False
    base = median(base_vals)
    delta = max(0.4, 4.0 * sigma)
    j = n - 1
    tail = []
    while j >= 0:
        if j in aglitch:
            j -= 1
            continue
        if ay[j] > base + delta:
            tail.append(j)
            j -= 1
        else:
            break
    tail.reverse()
    if not (2 <= len(tail) <= 5):
        return False
    pre_idx = [i for i in range(tail[0]) if i not in aglitch][-6:]
    if len(pre_idx) < 2:
        return False
    if median([ay[i] for i in pre_idx]) > base + 0.5 * delta:
        return False
    first_tail_t = at[tail[0]]
    last_pre_t = max(t for t in at[:tail[0]])
    last_t = at[-1]
    if last_t - 0.5 * (last_pre_t + first_tail_t) >= 7.0:
        return False
    if len(tail) >= 3:
        half = len(tail) // 2
        early = median([ay[i] for i in tail[:half]])
        late = median([ay[i] for i in tail[half:]])
        if early - late > 0.5 * (early - base):
            return False
    tail_level = median([ay[i] for i in tail])
    # recurring level: a substantial share of the earlier readings
    # already sit at the tail level -> the tail is that level coming
    # back, not a new departure
    earlier = [ay[i] for i in range(tail[0]) if i not in aglitch]
    if earlier:
        at_level = sum(1 for y in earlier if abs(y - tail_level) < 0.25)
        if at_level >= max(5, 0.15 * len(earlier)):
            return False
    for i in range(0, max(0, tail[0] - 4)):
        if i in aglitch:
            continue
        if abs(ay[i] - tail_level) < 0.25:
            run = 0
            k = i
            while k < tail[0] and k not in aglitch and abs(ay[k] - tail_level) < 0.25:
                run += 1
                k += 1
            if run >= 5:
                return False
            break
    return True


def _trail_baseline(sx, sy):
    """Trailing baseline of the 90th-percentile series: the 10th
    percentile of the series over [x-45, x-3].  It tracks the level
    the peak series sits on (the high operating level of a two-level
    series, not the low one a median trail would pick), while the low
    quantile strips off the 90th percentile's own upward bias from
    the daily cycle and noise (the 90th percentile of a noisy window
    sits ~0.15 above the level, which would swallow a small spike).
    The 45-day window keeps a long plateau from lifting the trail:
    a 28-day bump still leaves the window mostly at the base level.
    (A 25th percentile was tried: it fixes one short wander's false
    spike but breaks two long wanders, so the 10th stays.)
    Returns a list the same length as sx, None where the window
    holds under 4 values."""
    n = len(sx)
    trail = [None] * n
    vals = []
    lo = 0
    hi = 0
    for i in range(n):
        while hi < n and sx[hi] <= sx[i] - 3.0:
            bisect.insort(vals, sy[hi])
            hi += 1
        while lo < n and sx[lo] < sx[i] - 45.0:
            j = bisect.bisect_left(vals, sy[lo])
            if j < len(vals) and vals[j] == sy[lo]:
                vals.pop(j)
            lo += 1
        if len(vals) >= 4:
            trail[i] = qsorted(vals, 0.10)
    return trail


def detect_spike(sx_sp, sy_sp, sx_med, sy_med, ts, vs, at, ay, keep,
                 floor_cut, sigma):
    """Spike detector: raw readings against a trailing baseline.

    The baseline is the trailing 25th percentile of a 90th-percentile
    series (it stays on the high operating level of a two-level
    series).  A spike is a group of kept raw readings well above
    that baseline: the peak must clear max(0.25, 2.5*sigma), the
    group must be multi-reading and multi-day, a single excursion
    (recurring levels produce several groups), returning at least
    half-way to the baseline, and not a restart transient (not
    preceded within 3 days by floor readings or a >=4 day gap).
    Returns (onset, diag) or None."""
    n = len(sx_sp)
    if n < 8:
        return None
    trail = _trail_baseline(sx_sp, sy_sp)
    # baseline at each raw reading: the trail of the last peak-series
    # day at or before it
    peak_thresh = max(0.25, 2.5 * sigma)
    group_thresh = max(0.08, 1.0 * sigma)
    best = None       # (peak_elev, reading index)
    base_at = {}
    for j in range(len(at)):
        if not keep[j]:
            continue
        i = bisect.bisect_right(sx_sp, at[j]) - 1
        if i < 0 or trail[i] is None:
            continue
        base_at[j] = trail[i]
        elev = ay[j] - trail[i]
        if best is None or elev > best[0]:
            best = (elev, j)
    if best is None or best[0] < peak_thresh:
        return None
    peak_elev, pj = best
    # groups of readings above the (lower) group threshold.  A group
    # breaks on a reading back at the baseline (>=0.5 day after the
    # last group reading): a recurring level's high readings are 2
    # days apart with baseline readings between them, and without the
    # baseline break they merge into one long group that looks like
    # a single excursion.  A genuine spike's readings stay above the
    # threshold throughout (a dip to baseline inside a spike would
    # be a 6-sigma noise event).  The 0.5-day bar (not 1.0) catches
    # clustered glitches: three glitches 1.2 days apart with baseline
    # readings 0.5 days after each one are three excursions, not one
    # spike.  A bare time gap does NOT break a group: a plateau with
    # a 3-day hole in the readings is one excursion, not two, and
    # there is no baseline reading in the hole to say otherwise.
    groups = []
    cur = []
    for j in sorted(base_at):
        elev_j = ay[j] - base_at[j]
        if elev_j > group_thresh:
            cur.append(j)
        elif cur and at[j] - at[cur[-1]] >= 0.5 and elev_j < 0.05:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    js_sorted = sorted(base_at)

    def exc_span(g):
        # the excursion's span, bracketed by the baseline readings
        # around it.  The readings' own span understates a spike
        # when the readings cluster (three elevated readings on one
        # day of a 4-day spike) or a gap hides most of it; the
        # bracketed span is the excursion's true extent.  Falls back
        # to the readings' own span at the series edges.
        before = None
        after = None
        # the last baseline reading before the group
        i = bisect.bisect_left(js_sorted, g[0]) - 1
        while i >= 0:
            j = js_sorted[i]
            if ay[j] - base_at[j] < 0.05:
                before = j
                break
            i -= 1
        # the first baseline reading after the group
        i = bisect.bisect_right(js_sorted, g[-1])
        while i < len(js_sorted):
            j = js_sorted[i]
            if ay[j] - base_at[j] < 0.05:
                after = j
                break
            i += 1
        if before is not None and after is not None:
            return at[after] - at[before]
        return at[g[-1]] - at[g[0]] if len(g) >= 2 else 0.0

    def sig(g):
        # a recurring level's groups peak like the main one; a noise
        # group's peak (two readings just over the group threshold)
        # does not, and must not count as a second excursion.  The
        # bar is 0.30, not 0.35: a wandering series' excursions peak
        # around 0.30-0.38, and with a 0.35 bar only the largest
        # counts, so a wander reads as one excursion (a spike).  A
        # genuine spike's noise groups peak near the group threshold
        # (~2 sigma), so 0.30 stays above them.
        if len(g) < 2:
            return False
        span = exc_span(g)
        pk = max(ay[j] - base_at[j] for j in g)
        return span >= 0.8 and pk >= max(0.30, 0.5 * peak_elev,
                                         2.5 * sigma)

    sig_groups = [g for g in groups if sig(g)]
    if len(sig_groups) >= 2:
        return None
    grp = None
    for g in groups:
        if pj in g:
            grp = g
            break
    if grp is None:
        return None
    span = exc_span(grp)
    if len(grp) >= 3:
        if span < 0.8:
            return None
    elif len(grp) == 2:
        # two readings a day apart at half a log unit are a spike,
        # not noise (5 sigma each); a single reading is not, the
        # brief requires a multi-reading excursion.  The span is
        # the bracketed excursion span, so a nominal day apart can
        # read 0.8 on jittered reading times
        if span < 0.8 or peak_elev < 0.5:
            return None
    else:
        return None
    # return test on the median series: the level after the excursion
    # must be back near the baseline (a step stays high)
    end_day = at[grp[-1]]
    end_vals = [sy_med[k] for k in range(len(sx_med)) if sx_med[k] > end_day]
    if len(end_vals) < 3:
        return None
    end_med = median(end_vals[-min(8, len(end_vals)):])
    i = bisect.bisect_right(sx_sp, end_day) - 1
    base_end = trail[i] if i >= 0 and trail[i] is not None else base_at[grp[-1]]
    if end_med - base_end > max(SPIKE_BACK * peak_elev, 0.15, 2.0 * sigma):
        return None
    # the level after the excursion must match the level before it:
    # a drop followed by a return to normal looks like a spike to a
    # trailing baseline (the "spike" is the recovery), but the level
    # before the excursion is the drop level, not the base
    start_day = at[grp[0]]
    pre_vals = [sy_med[k] for k in range(len(sx_med))
                if start_day - 14.0 <= sx_med[k] < start_day]
    if len(pre_vals) >= 3:
        pre_level = median(pre_vals)
        if abs(end_med - pre_level) > max(SPIKE_BACK * peak_elev, 0.15, 2.0 * sigma):
            return None
    # confirmed-change constraints, against the raw active times
    start_day = at[grp[0]]
    k = bisect.bisect_left(at, start_day)
    pre = at[:k]
    post = at[k:]
    if len(pre) < 6 or len(post) < 7:
        return None
    if pre[-1] - pre[0] < 10.0 or post[-1] - post[0] < 14.0:
        return None
    # not a restart transient: a >=4 day gap since the previous raw
    # reading when the series has a floor (a restart after an inactive
    # period).  A bare gap with no floor is just a hole in the
    # readings, not a restart, so the gap check needs a floor.  A
    # sustained floor period just before the excursion is also a
    # restart: most readings in the 3 days before are floor readings.
    # A single isolated floor reading is not a restart -- a series
    # with floor readings scattered through it (like the dev spike
    # case, one floor reading 1.4 days before the spike) is still a
    # genuine spike, so one floor reading must not kill it.
    prev = [i for i in range(len(ts)) if ts[i] < start_day]
    if floor_cut is not None and prev and start_day - ts[prev[-1]] >= 4.0:
        return None
    if floor_cut is not None:
        near = [i for i in prev if ts[i] >= start_day - 3.0]
        n_floor = sum(1 for i in near if vs[i] <= floor_cut)
        if len(near) >= 2 and n_floor >= 2 and n_floor * 2 >= len(near):
            return None
    onset = bracket_onset(at, keep, start_day)
    return onset, {"spike_peak": round(peak_elev, 3),
                   "spike_base": round(base_at[grp[0]], 3)}


def quad_onset(bins, anchor_day, seg):
    """Best constant-then-quadratic split.  Follows an accelerating
    rise to its knee.  Returns the split day or None.  Searches all
    valid splits (the anchor only centres the search window in the
    caller); a late split's anchor is itself late for a slow rise,
    so a narrow window around it would miss the knee."""
    n = len(bins)
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    best = None
    for k in range(1, n):
        if not seg.valid(xs[k]):
            continue
        pre = ys[:k]
        if len(pre) < 6 or len(ys) - k < 4:
            continue
        mpre = sum(pre) / len(pre)
        sse_pre = sum((y - mpre) ** 2 for y in pre)
        sq = _sse_quad(xs[k:], ys[k:])
        if sq is None:
            continue
        tot = sse_pre + sq
        if best is None or tot < best[0]:
            best = (tot, k)
    if best is None:
        return None
    return xs[best[1]]


def bracket_onset(at, keep, day):
    """Midpoint of the active non-glitch readings straddling `day`."""
    before = None
    after = None
    for i in range(len(at)):
        if not keep[i]:
            continue
        if at[i] < day:
            before = at[i]
        elif after is None:
            after = at[i]
            break
    if before is not None and after is not None:
        return 0.5 * (before + after)
    if after is not None:
        return after
    if before is not None:
        return before
    return day


def _slope_se(xs, ys):
    """(slope, standard error of the slope) of the least-squares
    line through (xs, ys)."""
    n = len(xs)
    if n < 3:
        return 0.0, float("inf")
    a, b = _line_fit(xs, ys)
    if a is None:
        return 0.0, float("inf")
    mx = sum(xs) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return 0.0, float("inf")
    sse = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return b, math.sqrt(sse / max(1, n - 2) / sxx)


def build_bins(ts, ys, keep):
    """Daily bins of kept readings: (x, y, count, t_first, t_last).

    x is the mean time in the bin, y the 75th percentile of the log
    values (the upper operating level).  Used for the quadratic onset
    refit."""
    groups = {}
    for i in range(len(ts)):
        if not keep[i]:
            continue
        d = int(math.floor(ts[i]))
        groups.setdefault(d, []).append(i)
    bins = []
    for d in sorted(groups):
        idx = groups[d]
        xs = [ts[i] for i in idx]
        bins.append((sum(xs) / len(xs), quantile([ys[i] for i in idx], 0.75),
                     len(idx), xs[0], xs[-1]))
    return bins


def analyze(ts, vs):
    """Full analysis.  Returns (label, onset, diagnostics dict)."""
    diag = {}
    n = len(ts)
    if n == 0:
        return "insufficient_data", None, diag
    cut = detect_floor_cut(vs)
    diag["floor_cut"] = cut
    active = [i for i in range(n) if (cut is None or vs[i] > cut) and vs[i] > 0]
    diag["n_active"] = len(active)
    if len(active) < 15:
        return "insufficient_data", None, diag
    at = [ts[i] for i in active]
    av = [vs[i] for i in active]
    diag["active_span"] = at[-1] - at[0]
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None, diag
    ay = [math.log(v) for v in av]
    glitch = flag_glitches(at, ay)
    diag["n_glitch"] = len(glitch)
    keep = [i not in glitch for i in range(len(at))]
    bins = build_bins(at, ay, keep)
    diag["n_bins"] = len(bins)
    # transient readings (brief rise then decay) would inflate the
    # long smoother's upper quantile; drop them from it only
    transient = flag_transients(at, ay, keep)
    diag["n_transient"] = len(transient)
    keep_long = [keep[i] and i not in transient for i in range(len(at))]
    sx, sy = smooth_series(at, ay, keep_long, half=3.0, q=0.35)
    diag["n_smooth"] = len(sx)
    # sparse fallback: a 7-day window that covers under half the
    # span's days leaves the split a month late; a 21-day window
    # holds enough readings per window to date the change.  Use the
    # median there, not the 35th percentile: a lower quantile of a
    # wide window lags a slow rise by days, the median of a
    # symmetric window over a linear trend does not
    if len(sx) >= 8 and sx[-1] > sx[0]:
        cover = len(sx) / (sx[-1] - sx[0] + 1.0)
        if cover < 0.5:
            sx2, sy2 = smooth_series(at, ay, keep_long, half=10.0, q=0.5)
            if len(sx2) >= 8:
                sx, sy = sx2, sy2
                diag["sparse_fallback"] = True
    if len(sx) < 8:
        if check_rule_c(at, ay, glitch, mad_sigma(ay)):
            return "insufficient_data", None, diag
        return "no_change", None, diag
    # noise scale from the daily bins (residuals to a 5-bin rolling
    # median); the smoothed series itself is piecewise constant, so
    # its own MAD would read 0
    by = [b[1] for b in bins]
    bm = _rolling_median(by, 5)
    sigma = mad_sigma([by[i] - bm[i] for i in range(len(by))])
    diag["sigma"] = round(sigma, 4)
    # --- rule C before the segmentation: a departure only at the very
    # end (2-5 elevated readings) is insufficient data, and the
    # segmenter would otherwise re-read the tail as a step/rise
    if check_rule_c(at, ay, glitch, sigma):
        diag["rule_c"] = True
        return "insufficient_data", None, diag
    # --- one-split segmentation of the smoothed baseline
    seg = Segmenter(sx, sy, at)
    got = seg.best()
    if got is not None:
        sse0, (sse_step_b, k_step_b), (sse_rise_b, k_rise_b), k_flat = got
        if k_flat is not None:
            k = k_flat
        elif sse_step_b <= sse_rise_b:
            k = k_step_b
        else:
            k = k_rise_b
        n1, sx1, sy1, sxx1, sxy1, syy1 = seg._stats(0, k)
        n2, sx2, sy2, sxx2, sxy2, syy2 = seg._stats(k, len(sx))
        ss_k = _sse_const(n1, sy1, syy1) + _sse_const(n2, sy2, syy2)
        sr_k = _sse_const(n1, sy1, syy1) + _sse_lin(n2, sx2, sy2, sxx2, sxy2, syy2)
        sse_best = min(ss_k, sr_k)
        pre_mean = sy1 / n1 if n1 else 0.0
        post_mean = sy2 / n2 if n2 else 0.0
        post_x = sx[k:]
        post_y = sy[k:]
        a_post, b_post = _line_fit(post_x, post_y)
        if a_post is None:
            a_post, b_post = post_mean, 0.0
        if ss_k <= 1.15 * sr_k:
            kind = "step"
            shift_step = post_mean - pre_mean
            shift_rise = (a_post + b_post * sx[-1]) - pre_mean
            # a slow rise's post mean understates its total change
            # (the post is still climbing), so the shift is the
            # larger of the step and rise measures, each with its
            # own standard error
            if shift_rise > shift_step:
                shift = shift_rise
                mx_post = sum(post_x) / len(post_x)
                sxx_post = sum((x - mx_post) ** 2 for x in post_x)
                se_line = sigma * math.sqrt(1.0 / max(1, n2) + (sx[-1] - mx_post) ** 2 / sxx_post) if sxx_post > 1e-12 else sigma
                se_shift = math.sqrt(se_line ** 2 + sigma ** 2 / max(1, n1))
            else:
                shift = shift_step
                se_shift = sigma * math.sqrt(1.0 / max(1, n1) + 1.0 / max(1, n2))
        else:
            kind = "rise"
            mx_post = sum(post_x) / len(post_x)
            sxx_post = sum((x - mx_post) ** 2 for x in post_x)
            se_line = sigma * math.sqrt(1.0 / max(1, n2) + (sx[-1] - mx_post) ** 2 / sxx_post) if sxx_post > 1e-12 else sigma
            shift = (a_post + b_post * sx[-1]) - pre_mean
            se_shift = math.sqrt(se_line ** 2 + sigma ** 2 / max(1, n1))
        improve = (sse0 - sse_best) / sse0 if sse0 > 1e-12 else 0.0
        diag.update({"kind": kind, "split_day": round(sx[k], 1),
                     "improve": round(improve, 3), "shift": round(shift, 3),
                     "l_pre": round(pre_mean, 3),
                     "l_end": round(a_post + b_post * sx[-1], 3),
                     "post_rise": round(b_post * (sx[-1] - sx[k]), 3)})
        thresh = max(MIN_SHIFT, 3.0 * se_shift)
        if improve >= 0.30 and shift >= thresh:
            diag["sse"] = [round(sse0, 3), round(ss_k, 3), round(sr_k, 3)]
            diag["k_split"] = round(sx[k], 1)
            diag["k_flat"] = round(sx[k_flat], 1) if k_flat is not None else None
            diag["k_best"] = [round(sx[k_step_b], 1), round(sx[k_rise_b], 1)]
            rejected = False
            # drift rejection: the pre segment slopes like the post.
            # A genuine change has a flat pre (or a pre that moves
            # far less than the post); a drift slopes from the start.
            # Measured on the pre segment itself, so a late split
            # (which swallows rise days into the pre) does not hide
            # it: the pre's total move is compared with the shift.
            pre_slope = seg._slope_ab(0, k)
            pre_span = sx[k - 1] - sx[0]
            pre_move = pre_slope * pre_span
            diag["pre_move"] = round(pre_move, 3)
            if (pre_slope > 0 and pre_move > 1.5 * sigma
                    and pre_move > 0.6 * shift):
                diag["no_change_reason"] = "drift"
                rejected = True
            # a drift's best split lands very early (the line fits
            # from the start, so the pre is only just long enough to
            # qualify) with a small post slope and a small shift; a
            # genuine early rise slopes steeply after its onset
            if (pre_span < 15.0 and b_post < 0.004 and shift < 0.35
                    and pre_slope > 0):
                diag["no_change_reason"] = "drift-early"
                rejected = True
            # duty guard: a change the low quantile does not see is
            # a duty change, not a level change.  A genuine step or
            # rise moves every operating level; a duty flip (more
            # hours at the high level, same levels) moves only the
            # median, the low quantile stays put.  A soft floor's
            # duty drift fails the same way.
            sx_lo, sy_lo = smooth_series(at, ay, keep_long, half=3.0, q=0.10)
            if len(sx_lo) >= 8:
                lo_pre = [y for x, y in zip(sx_lo, sy_lo) if x < sx[k]]
                lo_post = [y for x, y in zip(sx_lo, sy_lo) if x >= sx[k]]
                if len(lo_pre) >= 4 and len(lo_post) >= 4:
                    low_shift = (sum(lo_post) / len(lo_post)
                                 - sum(lo_pre) / len(lo_pre))
                    diag["low_shift"] = round(low_shift, 3)
                    if low_shift < max(0.10, 0.30 * shift):
                        diag["no_change_reason"] = "duty"
                        rejected = True
            # wide-window low guard: a 7-day low quantile flips when
            # the high duty passes ~65% (2/7 -> 5/7), so a majority
            # duty flip passes the narrow guard.  A 15-day window's
            # 5th percentile still sees low readings at 5/7 duty (4
            # low readings per window), so it stays put on a duty
            # flip while rising (lagged) on a genuine level change.
            # Only when the post is long enough for the window to
            # clear (a late rise's 16-20 day post never settles, so
            # the guard would fire on a genuine rise).  The bar is
            # 22 days: a duty flip's 24-day post clears it, a late
            # rise's 16-20 day post does not.
            if sx[-1] - sx[k] >= 22.0:
                sx_w, sy_w = smooth_series(at, ay, keep_long, half=7.0, q=0.05)
                if len(sx_w) >= 8:
                    w_pre = [y for x, y in zip(sx_w, sy_w) if x < sx[k]]
                    # the late post only: a 15-day window lags a step by a
                    # week, so the full-post mean is dragged down and a
                    # small genuine step reads like a duty flip.  The last
                    # 20 days have cleared the window, so the low level
                    # there is the settled level: it moves on a genuine
                    # change and stays put on a duty flip.
                    w_post = [y for x, y in zip(sx_w, sy_w)
                              if x >= sx[-1] - 20.0]
                    if len(w_pre) >= 4 and len(w_post) >= 4:
                        w_shift = (sum(w_post) / len(w_post)
                                   - sum(w_pre) / len(w_pre))
                        diag["wide_low_shift"] = round(w_shift, 3)
                        if w_shift < max(0.10, 0.30 * shift):
                            diag["no_change_reason"] = "duty-wide"
                            rejected = True
            # pre-drift check for steps: a slow drift is not a step
            if kind == "step":
                pre_y = sy[:k]
                pre_span = sx[k - 1] - sx[0]
                q1p = [pre_y[i] for i in range(len(pre_y))
                       if sx[i] >= sx[k - 1] - 0.25 * pre_span]
                q0p = [pre_y[i] for i in range(len(pre_y))
                       if sx[k - 1] - 0.5 * pre_span <= sx[i] < sx[k - 1] - 0.25 * pre_span]
                pre_drift = (median(q1p) - median(q0p)) if q1p and q0p else 0.0
                if abs(pre_drift) > max(0.5 * shift, 2.5 * sigma):
                    rejected = True
            if not rejected:
                # spike the detector would miss: the end level is back
                # near the pre level while the raw peak is far above it
                # (a long plateau the segmenter reads as a step).  The
                # peak is measured over the first 10 post days, not the
                # whole post: a brief spike at the split is diluted out
                # of the whole-post quantile, and a spike 20 days after
                # the split is a transient on an already-changed level
                # (a step), not the change itself.  The peak comes from
                # the raw readings: the smoothed median dilutes a brief
                # spike (and the transient filter strips it out of the
                # smoother altogether).  But a raw peak must be a NEW
                # excursion, not a recurring level: it has to clear the
                # pre-change raw 90th percentile by a real margin, or a
                # duty flip's high operating level fakes a spike.  The
                # end level comes from the smoothed series, so a
                # duty-sensitive raw median does not fake a return.
                near_raw = [ay[i] for i in range(len(at))
                            if keep[i] and sx[k] <= at[i] <= sx[k] + 10.0]
                post_raw = [ay[i] for i in range(len(at))
                            if keep[i] and at[i] >= sx[k]]
                pre_raw = [ay[i] for i in range(len(at))
                           if keep[i] and at[i] < sx[k]]
                peak_src = near_raw if len(near_raw) >= 3 else post_raw
                end_vals = [y for x, y in zip(sx, sy) if x > sx[-1] - 8.0]
                if peak_src and end_vals and pre_raw:
                    # the peak is the median of the top 3 readings, not
                    # the 90th percentile: a single noise reading in the
                    # first post days (0.52 on a 0.22 step) inflates the
                    # 90th percentile and fakes a partial recovery, while
                    # a genuine spike's peak is sustained over several
                    # readings so its top 3 stay high
                    top = sorted(peak_src, reverse=True)[:3]
                    peak_raw = median(top)
                    pre_peak = quantile(pre_raw, 0.9)
                    end_med = median(end_vals)
                    elev = peak_raw - pre_mean
                    # the peak must clear the settled end level by a real
                    # margin, not just noise above it: a small step's
                    # first post days read a few sigma high and would
                    # otherwise fake a partial recovery
                    if (elev >= thresh and end_med - pre_mean < SPIKE_BACK * elev
                            and peak_raw - end_med > max(0.20, 2.5 * thresh)
                            and peak_raw - pre_peak > max(0.20, 2.5 * thresh)):
                        onset = bracket_onset(at, keep, sx[k])
                        onset = min(max(onset, ts[0]), ts[-1])
                        return "spike_recovery", round(onset, 4), diag
                # rise vs step: the fit comparison, or a significant
                # slope over the last 25 post days (after the
                # transition, so a finite ramp reads as a step)
                late_x = [x for x in post_x if x >= sx[-1] - 25.0]
                late_y = [y for x, y in zip(post_x, post_y) if x >= sx[-1] - 25.0]
                if len(late_x) < 8:
                    late_x, late_y = post_x, post_y
                late_slope, late_se = _slope_se(late_x, late_y)
                late_span = late_x[-1] - late_x[0] if len(late_x) >= 2 else 0.0
                late_sig = (late_slope > 0 and
                            late_slope * late_span > max(0.20, 3.5 * late_se * late_span))
                h = len(post_x) // 2
                s1 = _slope(post_x[:h], post_y[:h])
                s2 = _slope(post_x[h:], post_y[h:])
                _, se_post = _slope_se(post_x, post_y)
                # no settled test here: a "settled second half" test was
                # tried twice (a significance bar, then a late-rise ratio)
                # and both times it called genuine decelerating rises steps
                # while leaving some ramps rises -- a decel rise's late
                # slope is small but real, a ramp's is noise, and the two
                # are indistinguishable at this noise level.  Ramps read as
                # rises; that is the accepted cost of not mislabelling
                # decelerating rises.
                is_rise = (ss_k > 1.35 * sr_k and b_post > 3.0 * se_post) or late_sig
                if is_rise:
                    # A bending rise defeats a split search: the flat
                    # early part of an accelerating rise (or the flat tail
                    # of a decelerating one) looks like pre-change level,
                    # so any split lands off the knee.  Extrapolate the
                    # fitted curve back to the pre level instead.
                    slope_all = _slope(post_x, post_y)
                    if s1 > 0.005 and s2 < 0.85 * s1:
                        # decelerating: a line is meaningless on a concave
                        # post.  Extrapolate the fitted quadratic only
                        # when it genuinely fits better than a line;
                        # cross-check with the constant-then-quadratic
                        # split, which is robust when the quad extrapolates
                        sq = _sse_quad(post_x, post_y)
                        sl = _sse_line(post_x, post_y)
                        cross = None
                        if sq is not None and sl > 0 and sq < 0.7 * sl:
                            cross = _quad_cross(post_x, post_y, pre_mean)
                        qday = quad_onset(bins, sx[k], seg)
                        if cross is None:
                            cross = qday if qday is not None else sx[k]
                        elif qday is not None and abs(qday - cross) > 5.0:
                            cross = qday
                        cross = min(max(cross, sx[k] - 40.0), sx[k] + 15.0)
                        onset = bracket_onset(at, keep, cross)
                    elif sigma > 0.15:
                        # noisy series: the line fit is unstable, the
                        # constant-then-quadratic split on the daily bins
                        # is the stabler anchor
                        qday = quad_onset(bins, sx[k], seg)
                        cross = qday if qday is not None else sx[k]
                        cross = min(max(cross, sx[k] - 15.0), sx[k] + 15.0)
                        onset = bracket_onset(at, keep, cross)
                    elif s1 > 0.005 and s2 > 1.18 * s1:
                        # accelerating: the chord of a convex curve crosses
                        # the pre level late, so extend the line fit before
                        # the split; the flat early part pulls the crossing
                        # back to the knee.  The extension is capped at
                        # 40% of the post span: a fixed 20 days is right
                        # for a long post (the stress accel case lands on
                        # its knee) but doubles a short post with flat pre
                        # and drags a late rise's crossing 10 days early.
                        # (A quadratic extrapolation was tried: it
                        # overshoots on accel rises, 51.3 vs 45.3.)
                        ext = min(20.0, 0.4 * (sx[-1] - sx[k]))
                        ex = [x for x in sx if x >= sx[k] - ext]
                        ey = [y for x, y in zip(sx, sy) if x >= sx[k] - ext]
                        cross = _line_cross(ex, ey, pre_mean)
                        if cross is None:
                            cross = sx[k]
                        cross = min(max(cross, sx[k] - 20.0), sx[k] + 15.0)
                        onset = bracket_onset(at, keep, cross)
                    elif (slope_all > 0.0015
                            and slope_all * (post_x[-1] - post_x[0]) > 0.12):
                        # linear or accelerating rise with a
                        # well-determined line: the onset is where the
                        # fitted post line reaches the pre level.  Fit
                        # only the days clearly above the pre level, so a
                        # flat pre-rise stretch the split swallowed does
                        # not drag the line.  If the crossing lands more
                        # than 8 days from the split, the line fit is
                        # unreliable (a wander steepened it) and the
                        # split, the direct constant-then-line fit, is
                        # the better estimate.
                        tx = [x for x, y in zip(post_x, post_y)
                              if y >= pre_mean + 0.2 * shift]
                        ty = [y for x, y in zip(post_x, post_y)
                              if y >= pre_mean + 0.2 * shift]
                        if len(tx) >= 8:
                            cross = _line_cross(tx, ty, pre_mean)
                        else:
                            cross = _line_cross(post_x, post_y, pre_mean)
                        if cross is None:
                            cross = sx[k]
                        # for a fast rise the split is the direct fit and
                        # a crossing far from it means the line was
                        # steepened by a wander; for a slow rise the split
                        # is legitimately late (a slow pre stays "flat"),
                        # so only apply the anchor when the split is well
                        # determined (within 2 days of a best split -- a
                        # coarse sparse smoother's split is not).  A slow
                        # rise whose split IS well determined and whose
                        # crossing lands far from it has the same problem
                        # (the shallow line extrapolates wildly), so the
                        # anchor applies there too.
                        if ((abs(sx[k] - sx[k_step_b]) <= 2.0
                             or abs(sx[k] - sx[k_rise_b]) <= 2.0)
                                and abs(cross - sx[k]) > 8.0):
                            cross = sx[k]
                        cross = min(max(cross, sx[k] - 12.0), sx[k] + 12.0)
                        onset = bracket_onset(at, keep, cross)
                    else:
                        # slow shallow rise: neither extrapolation is
                        # stable, the split day is the best estimate
                        onset = bracket_onset(at, keep, sx[k])
                else:
                    # step: walk back from the split to where the smoothed
                    # series first leaves the pre level (the transition
                    # start, not its end, so a ramp's onset is its start);
                    # stop on two consecutive days at the pre level so a
                    # single noise dip does not cut the walk short, and
                    # never walk back more than 30 days (a pre-onset bump
                    # must not drag the onset into the flat past)
                    margin = max(0.04, 0.5 * sigma)
                    # the walk-back baseline is the pre level.  The
                    # whole-pre mean is wrong when the pre is not flat:
                    # a floor period early in the pre drags the mean down
                    # (the walk then runs through the flat pre-transition
                    # days), and a pre-drift raises the level just before
                    # the transition (the walk then runs back through the
                    # drift).  In either case the baseline is the higher
                    # of the whole-pre mean and the pre level just before
                    # the transition (the median of the last 10 pre
                    # smoother values).  But a recent median is wrong
                    # when the split is late and the "pre" tail already
                    # contains the transition (a ramp's pre tail rises
                    # into the split): then the recent median is the
                    # transition's level, not the base, and the walk
                    # stops before the transition starts.  So the recent
                    # median is used only when the pre tail is flat; a
                    # rising or falling tail means the split is late and
                    # the whole-pre mean is the baseline.
                    pre_recent = sy[max(0, k - 10):k]
                    walk_base = pre_mean
                    if len(pre_recent) >= 4:
                        tail_slope = _slope(sx[max(0, k - 10):k], pre_recent)
                        tail_span = (sx[k - 1] - sx[max(0, k - 10)]
                                     if len(pre_recent) >= 2 else 0.0)
                        if (abs(tail_slope) * tail_span
                                <= max(0.05, 1.0 * sigma)):
                            walk_base = max(pre_mean, median(pre_recent))
                    dep = k
                    while (dep - 2 >= 0 and sx[dep] > sx[k] - 30.0
                            and sy[dep - 1] > walk_base + margin):
                        if sy[dep - 2] <= walk_base + margin:
                            break
                        dep -= 1
                    onset = bracket_onset(at, keep, sx[dep])
                onset = min(max(onset, ts[0]), ts[-1])
                return ("sustained_rise" if is_rise else "step_stable"), \
                    round(onset, 4), diag
        else:
            diag["no_change_reason"] = ("improve" if improve < 0.30 else "shift")
            diag["improve"] = round(improve, 3)
            diag["shift"] = round(shift, 3)
            diag["thresh"] = round(thresh, 3)
    # --- no confirmed change: spike detector.  It runs after the
    # segmentation, so a late rise or a spike on top of a step is not
    # mistaken for a spike.
    sx_sp, sy_sp = smooth_series(at, ay, keep, half=3.0, min_n=4, q=0.9)
    if len(sx_sp) >= 8:
        sp = detect_spike(sx_sp, sy_sp, sx, sy, ts, vs, at, ay, keep, cut, sigma)
        if sp is not None:
            onset, sdiag = sp
            diag.update(sdiag)
            onset = min(max(onset, ts[0]), ts[-1])
            return "spike_recovery", round(onset, 4), diag
    return "no_change", None, diag


def classify(ts, vs):
    label, onset, _ = analyze(ts, vs)
    return label, onset


def process_file(text):
    data = json.loads(text.strip().splitlines()[0])
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                text = f.read()
            result = process_file(text)
        except Exception:
            result = {"label": "no_change", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
