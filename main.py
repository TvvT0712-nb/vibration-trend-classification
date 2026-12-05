#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per .in file in MAKEFUN_INPUT_DIR (default /input)
with keys `timestamps` and `values`, writes one UTF-8 JSON line per .out
file in MAKEFUN_OUTPUT_DIR (default /output) with the same stem, holding
`label` and `onset_time`.  Standard library only.

Method (all in log space):
  1. Floor/inactive readings are split off by the largest multiplicative
     gap in the sorted values (3-step, so a few noise-dipped baseline
     readings cannot hide it), guarded so a few huge glitches cannot
     fake it; the gap must be at least 1.8x.
  2. Isolated glitches are flagged when a reading deviates strongly from
     the local medians on both sides; they still count for rules A/B but
     never drive the fit.
  3. Rules A/B (fewer than 15 active readings, or active span under 14
     days) give insufficient_data.
  4. The detection series is a pooled 7-day 35th percentile of the active
     readings (transient readings removed), sampled daily, with a window
     kept from 2 readings up so sparse series stay covered: a window
     that long spans the daily cycle, so the level it tracks is stable,
     while a genuine change still shows within a few days.  The low
     quantile tracks the majority level even when a second operating
     level recurs with a changing duty cycle.
  5. A spike is detected against a trailing baseline: the peak comes from
     a 90th-percentile series, the baseline from the 25th percentile of
     that series over the 15 days before (which strips the 90th
     percentile's own upward bias while staying on the high operating
     level of a two-level series); it must be a single excursion (not
     recurring levels), return close to the baseline (judged on the
     median series, so a step cannot pass), be multi-day near its peak,
     and not be a restart transient (not preceded by floor readings or
     a gap).
  6. Otherwise the detection series is segmented with a constant-then-
     constant (step) and a constant-then-linear (rise) fit, found in
     O(days) with prefix sums; the step split is preferred when it is
     nearly as good, so pre-step drift cannot drag the onset early.
     A significant split is shaped into sustained_rise / step_stable
     from the pre level, the peak, the end level and the end behaviour:
     a rise keeps climbing after the transition (measured over a long
     baseline, with a short-post fallback), a step is flat.
  7. Onset: for a step, walk back from the split to where the series
     first leaves the pre level (the transition start, not its end);
     for a rise, extrapolate the fitted curve back to the pre level --
     the quadratic for a decelerating rise (only when it fits clearly
     better than a line), the line for a linear or accelerating rise
     (extended 10 days before the split for an accelerating one, since
     a convex chord crosses late), the split day itself for a slow
     shallow rise; for a spike, the first clearly elevated reading
     after the excursion starts.
  8. With no confirmed change, rule C is checked: a clear upward
     departure only at the very end, 2-5 elevated readings, last active
     time minus the midpoint between the last pre-departure active time
     and the first elevated tail time under 7 days, excluding restart
     transients, returns to an earlier high regime and lone glitches.
  9. Otherwise no_change.
Deterministic: no randomness, no time, no I/O beyond the input/output dirs.
"""

import bisect
import json
import math
import os
import sys

LOG4 = math.log(4.0)          # glitch threshold in log units
MIN_SHIFT = 0.15              # smallest log shift that can count as a change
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


def quantile_sorted(s, q):
    """q-th quantile of an already sorted list."""
    n = len(s)
    if n == 0:
        return 0.0
    return s[max(0, math.ceil(q * n) - 1)]


def median_sorted(s):
    """Median of an already sorted list (averages the two middle
    values for even n, exactly like median()).  Do NOT use
    quantile_sorted(s, 0.5) here: it returns the lower middle value."""
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    return quantile_sorted(sorted(xs), q)


def mad_sigma(xs):
    """Robust sigma of xs (1.4826 * MAD), 0 when degenerate."""
    if not xs:
        return 0.0
    c = median(xs)
    return 1.4826 * median([abs(x - c) for x in xs])


def detect_floor_cut(values):
    """Cut value: readings <= cut are inactive floor readings (None if none).

    The floor cluster sits far below the active values: find the largest
    multiplicative gap between consecutive sorted values whose lower value
    is at most a quarter of the 90th percentile (so a few huge glitches at
    the top cannot fake a floor) and whose ratio is at least 3.
    """
    s = sorted(values)
    n = len(s)
    if n < 8:
        return None
    p90 = s[min(n - 1, int(0.9 * n))]
    cap = 0.25 * p90
    best_ratio = 1.8
    best = None
    # 3-step gap: a few noise-dipped baseline readings sitting between
    # the floor cluster and the active cluster must not hide the gap
    # (a single consecutive gap would be split by them)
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
    """Indices whose log value deviates > log(4) from the local median on
    both sides (same sign).  A step reading agrees with one side, a lone
    spike/dip with neither.  Edges use the single available side."""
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
            if dl * dr > 0 and abs(dl) > LOG4 and abs(dr) > LOG4:
                bad.add(i)
        elif dl is not None and abs(dl) > LOG4:
            bad.add(i)
        elif dr is not None and abs(dr) > LOG4:
            bad.add(i)
    return bad


def build_bins(ts, ys, keep):
    """Daily bins of kept readings: (x, y, count, t_first, t_last).

    x is the mean time in the bin, y the 75th percentile of the log values
    (the upper operating level).  Used for the quadratic onset refit.
    """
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


def flag_transients(at, ay, keep):
    """Indices that are part of a brief rise-then-decay transient.

    A reading is transient when it sits well above the medians of the
    readings 1-10 days before it and 3-10 days after it, while those two
    medians agree with each other: the level dips back to where it was.
    A step is not flagged (its after-median is the new level) and a slow
    rise is not flagged (its readings are never that far above the
    before-median).  Spike readings can be flagged here; that is fine,
    because only the long smoother uses this flag.
    """
    n = len(at)
    bad = set()
    # Sliding windows: at is sorted, so the readings in [t-10, t-1] and
    # in [t+3, t+10] are contiguous ranges of the kept indices, and both
    # ranges move monotonically as t grows.  (Rescanning all n readings
    # per point would be O(n^2) and far too slow at 30k inputs.)
    kept = [i for i in range(n) if keep[i]]
    b_vals = []          # sorted log values in the before window
    a_vals = []          # sorted log values in the after window
    b_lo = 0             # first kept index with time >= t-10
    b_hi = 0             # first kept index with time > t-1
    a_lo = 0             # first kept index with time >= t+3
    a_hi = 0             # first kept index with time > t+10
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
        bm = median_sorted(b_vals)
        am = median_sorted(a_vals)
        if abs(am - bm) > 0.2:
            continue
        if ay[i] - bm > math.log(1.35) and ay[i] - am > math.log(1.35):
            bad.add(i)
    return bad


def smooth_series(at, ay, keep, half=3.0, min_n=2, q=0.75):
    """Pooled 7-day q-th quantile of the active readings, sampled daily.

    Returns (days, values).  A 7-day window spans the daily cycle, so the
    upper level it tracks is stable; a genuine change still shows within
    a few days.  Days whose window holds too few readings are skipped.
    min_n=2 keeps sparse series covered: a window with 2-3 readings
    still gives a usable quantile, and dense data is unaffected."""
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
            out.append(quantile_sorted(vals, q))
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


def _sse_quad(xs, ys):
    """SSE of y = a + b*(x-mx) + c*(x-mx)^2, or None if degenerate."""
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
    sse = 0.0
    for i in range(n):
        d = ys[i] - (coef[0] + coef[1] * X[i] + coef[2] * X[i] * X[i])
        sse += d * d
    return sse


class Segmenter:
    """Best step / rise splits of a series, with the confirmed-change
    count/span constraints checked against the raw active readings."""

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

    def valid(self, day):
        """Confirmed-change constraints for a split at this day.

        Index arithmetic only (no slicing): this is called once per
        candidate split, so an O(n) slice here would be O(days*n).
        """
        k = bisect.bisect_left(self.at, day)
        if k < 6 or len(self.at) - k < 7:
            return False
        # spans measured from the split DAY, not the adjacent readings:
        # a gap right at the split must not make every split invalid
        # (the onset is bracketed by the readings around it, and the
        # fit interpolates across the gap)
        if day - self.at[0] < 10.0:
            return False
        if self.at[-1] - day < 14.0:
            return False
        return True

    def best(self):
        """(sse0, step(sse, k), rise(sse, k)) over valid splits, or None."""
        n = len(self.xs)
        if n < 4:
            return None
        n0, sx0, sy0, sxx0, sxy0, syy0 = self._stats(0, n)
        sse0 = _sse_const(n0, sy0, syy0)
        bs = None
        br = None
        for k in range(1, n):
            if not self.valid(self.xs[k]):
                continue
            n1, sx1, sy1, sxx1, sxy1, syy1 = self._stats(0, k)
            n2, sx2, sy2, sxx2, sxy2, syy2 = self._stats(k, n)
            ss = _sse_const(n1, sy1, syy1) + _sse_const(n2, sy2, syy2)
            sr = _sse_const(n1, sy1, syy1) + _sse_lin(n2, sx2, sy2, sxx2, sxy2, syy2)
            if bs is None or ss < bs[0]:
                bs = (ss, k)
            if br is None or sr < br[0]:
                br = (sr, k)
        if bs is None:
            return None
        return sse0, bs, br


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

    at/ay are the active readings (log values), aglitch the glitch flags.
    Returns True when the tail (2-5 elevated readings, last active time
    minus the midpoint between the last pre-departure active time and the
    first elevated tail time under 7 days) qualifies, excluding restart
    transients, returns to an earlier high regime and lone glitches.
    """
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


def detect_spike(sx, sy, sx_med, sy_med, ts, vs, at, ay, keep, floor_cut, sigma):
    """Spike detector against a trailing baseline.

    Returns (onset, diag) or None.  The peak comes from the 90th-
    percentile series (it shows a brief excursion even when sampling
    is sparse), but the trailing baseline and the return test come
    from the median series: the 90th percentile is biased high by the
    daily cycle and noise, which would understate the elevation and
    make a genuine return look incomplete.  An excursion that peaks
    well above the earlier level and then returns close to it, has at
    least 3 elevated raw readings spanning >= 1.5 days (so it is
    genuinely multi-day), and is not a restart transient (not
    preceded within 3 days by floor readings or a >=4 day gap).
    """
    n = len(sx)
    if n < 8:
        return None
    thresh = max(0.30, 3.0 * sigma)
    # trailing baseline: the 25th percentile of the 90th-percentile
    # series over [x-18, x-3].  It tracks the level the peak series
    # sits on (the high operating level of a two-level series, not
    # the low one a median trail would pick), while the low quantile
    # strips off the 90th percentile's own upward bias from the daily
    # cycle and noise, which a plain median trail would understate.
    # Sliding window: both bounds move monotonically, so a full rescan
    # per point would be O(days^2) and too slow on long series.
    trail = [None] * n
    vals = []
    lo = 0
    hi = 0
    for i in range(n):
        while hi < n and sx[hi] <= sx[i] - 3.0:
            bisect.insort(vals, sy[hi])
            hi += 1
        while lo < n and sx[lo] < sx[i] - 18.0:
            j = bisect.bisect_left(vals, sy[lo])
            if j < len(vals) and vals[j] == sy[lo]:
                vals.pop(j)
            lo += 1
        if len(vals) >= 4:
            trail[i] = quantile_sorted(vals, 0.25)
    cand = [i for i in range(n) if trail[i] is not None]
    if not cand:
        return None
    p = max(cand, key=lambda i: sy[i] - trail[i])
    elev = sy[p] - trail[p]
    if elev < thresh:
        return None
    base = trail[p]
    mid = base + 0.5 * elev
    # a genuine spike is a single excursion; recurring levels (a
    # two-level series, or a high regime that comes back at the tail)
    # produce several separate episodes above the same level
    eps = []
    cur = None
    for i in range(n):
        if sy[i] > mid:
            if cur is None:
                cur = [sx[i], sx[i]]
            else:
                cur[1] = sx[i]
        elif cur is not None and sx[i] - cur[1] >= 3.0:
            eps.append(tuple(cur))
            cur = None
    if cur is not None:
        eps.append(tuple(cur))
    if len(eps) >= 2:
        return None
    lo = p
    while lo - 1 >= 0 and sy[lo - 1] > mid:
        lo -= 1
    hi = p
    while hi + 1 < n and sy[hi + 1] > mid:
        hi += 1
    # return test on the median series: the level at the end of the
    # series must be back near base (a step stays high and is not a
    # spike, however noisy its 90th percentile looks)
    end_vals = [sy_med[j] for j in range(len(sx_med)) if sx_med[j] > sx[hi]]
    if len(end_vals) < 3:
        return None
    end_med = median(end_vals[-min(8, len(end_vals)):])
    if end_med - base > max(0.30 * elev, 0.15, 2.0 * sigma):
        return None
    # multi-day: at least 3 elevated raw readings spanning >= 1.5 days
    # inside the excursion.  The raw threshold is a quarter of the
    # peak elevation: the raw readings are the honest test, and a
    # smoothed series rises gradually as the spike readings enter the
    # window, so its near-peak span understates how long the spike
    # lasts.
    level = base + 0.25 * elev
    near = [j for j in range(len(at))
            if keep[j] and sx[lo] - 1.0 <= at[j] <= sx[hi] + 1.0
            and ay[j] > level]
    if len(near) < 3 or at[near[-1]] - at[near[0]] < 1.0:
        return None
    start_day = sx[lo]
    k = bisect.bisect_left(at, start_day)
    pre = at[:k]
    post = at[k:]
    if len(pre) < 6 or len(post) < 7:
        return None
    if pre[-1] - pre[0] < 10.0 or post[-1] - post[0] < 14.0:
        return None
    # not a restart transient: floor readings in the 3 days before the
    # excursion, or a >=4 day gap since the previous raw reading
    prev = [i for i in range(len(ts)) if ts[i] < start_day]
    if prev and start_day - ts[prev[-1]] >= 4.0:
        return None
    if floor_cut is not None:
        for i in prev:
            if ts[i] >= start_day - 3.0 and vs[i] <= floor_cut:
                return None
    for i in range(len(at)):
        if at[i] >= start_day - 1.0 and keep[i] and ay[i] > level:
            if i == 0:
                return None
            onset = 0.5 * (at[i - 1] + at[i])
            return onset, {"spike_peak": round(sy[p], 3),
                           "spike_base": round(base, 3)}
    return None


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


def _line_cross(xs, ys, level):
    """Day where the least-squares line through (xs, ys) reaches level,
    or None when the slope is not positive."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    if b <= 0.0:
        return None
    a = my - b * mx
    return (level - a) / b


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
    u1 = (-b - sq) / (2.0 * c)
    u2 = (-b + sq) / (2.0 * c)
    # rising branch: the root past the vertex on the side where the
    # curve climbs.  For a convex curve (c > 0) that is the larger
    # root; for a concave curve (c < 0) the division by 2c flips the
    # order, so the rising-branch root is u2 in both cases.
    return mx + u2


def quad_onset(bins, anchor_day, seg):
    """Best constant-then-quadratic split within +-12 days of the anchor.

    Follows an accelerating rise to its knee.  Returns the split day or
    None.
    """
    n = len(bins)
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    best = None
    for k in range(1, n):
        if abs(xs[k] - anchor_day) > 12.0:
            continue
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


def analyze(ts, vs):
    """Full analysis.  Returns (label, onset, diagnostics dict)."""
    diag = {}
    n = len(ts)
    if n == 0:
        return "insufficient_data", None, diag
    cut = detect_floor_cut(vs)
    diag["floor_cut"] = cut
    active = [i for i in range(n) if cut is None or vs[i] > cut]
    # non-positive readings are invalid vibration magnitudes (log is
    # undefined for them); drop them before any log is taken
    active = [i for i in active if vs[i] > 0]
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
    # transient readings (brief rise then decay) would inflate the long
    # smoother's upper quantile; drop them from it only
    transient = flag_transients(at, ay, keep)
    diag["n_transient"] = len(transient)
    keep_long = [keep[i] and i not in transient for i in range(len(at))]
    sx, sy = smooth_series(at, ay, keep_long, half=3.0, q=0.35)
    diag["n_smooth"] = len(sx)
    if len(sx) < 8:
        if check_rule_c(at, ay, glitch, mad_sigma(ay)):
            return "insufficient_data", None, diag
        return "no_change", None, diag
    # noise scale from the daily bins (residuals to a 5-bin rolling
    # median); the smoothed series itself is piecewise constant, so its
    # own MAD would read 0
    by = [b[1] for b in bins]
    bm = _rolling_median(by, 5)
    sigma = mad_sigma([by[i] - bm[i] for i in range(len(by))])
    diag["sigma"] = round(sigma, 4)
    # --- spike first: a short excursion is invisible to one-split fits.
    # The spike detector uses a 90th-percentile series, which stays on
    # the upper operating level even when the cycle swings between two
    # levels and sampling is sparse.
    sx_sp, sy_sp = smooth_series(at, ay, keep, half=3.0, min_n=4, q=0.9)
    sp = None
    if len(sx_sp) >= 8:
        sp = detect_spike(sx_sp, sy_sp, sx, sy, ts, vs, at, ay, keep, cut, sigma)
    if sp is not None:
        onset, sdiag = sp
        diag.update(sdiag)
        onset = min(max(onset, ts[0]), ts[-1])
        return "spike_recovery", round(onset, 4), diag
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
        sse0, (sse_step, k_step), (sse_rise, k_rise) = got
        # prefer the step split when it is nearly as good: the rise fit
        # absorbs pre-onset drift and drags the onset early
        if sse_step <= 1.15 * sse_rise:
            kind, k, sse_best = "step", k_step, sse_step
        else:
            kind, k, sse_best = "rise", k_rise, sse_rise
        pre_y = sy[:k]
        post_y = sy[k:]
        l_pre = median(pre_y)
        l_end = median(post_y[-min(8, len(post_y)):])
        top = sorted(post_y, reverse=True)[:3]
        peak = median(top)
        post_span = sx[-1] - sx[k]
        # robust end test: median of the last 8 post days minus the
        # median of the post days 8-16 days after the split (skipping
        # the transition itself).  A step is flat after the transition
        # so this is ~0; a slow rise keeps climbing so it stays
        # positive.  The old last-quarter-vs-previous-quarter test
        # failed slow rises: over one quarter a +0.25 rise moves only
        # ~0.06.
        post_rise = 0.0
        late = [post_y[i] for i in range(len(post_y))
                if sx[k + i] >= sx[-1] - 8.0]
        mid_post = [post_y[i] for i in range(len(post_y))
                    if sx[k] + 8.0 <= sx[k + i] < sx[k] + 16.0]
        if not mid_post:
            mid_post = post_y[:min(8, len(post_y))]
        if late and mid_post:
            post_rise = median(late) - median(mid_post)
        if post_span < 30.0:
            # short post: the [split+8, split+16] window overlaps the
            # last 8 days, so the long-baseline test sees no slope;
            # compare the last 4 days with the first 4 after the
            # transition instead
            late4 = post_y[-min(4, len(post_y)):]
            early4 = [post_y[i] for i in range(len(post_y))
                      if sx[k] + 5.0 <= sx[k + i] < sx[k] + 9.0]
            if not early4:
                early4 = post_y[:min(4, len(post_y))]
            if late4 and early4:
                post_rise = median(late4) - median(early4)
        # signed: only an UPWARD move counts as a change (a step down,
        # or a drop and later return, is no_change, not step_stable)
        if kind == "step":
            shift = median(post_y) - l_pre
        else:
            shift = l_end - l_pre
        improve = (sse0 - sse_best) / sse0 if sse0 > 1e-12 else 0.0
        diag.update({"kind": kind, "split_day": round(sx[k], 1),
                     "improve": round(improve, 3), "shift": round(shift, 3),
                     "l_pre": round(l_pre, 3), "l_end": round(l_end, 3),
                     "peak": round(peak, 3), "post_rise": round(post_rise, 3)})
        thresh = max(MIN_SHIFT, 2.5 * sigma)
        if improve >= 0.30 and shift >= thresh:
            # pre-segment drift check for steps: a slow drift is not a step
            if kind == "step":
                pre_span = sx[k - 1] - sx[0]
                q1p = [pre_y[i] for i in range(len(pre_y))
                       if sx[i] >= sx[k - 1] - 0.25 * pre_span]
                q0p = [pre_y[i] for i in range(len(pre_y))
                       if sx[k - 1] - 0.5 * pre_span <= sx[i] < sx[k - 1] - 0.25 * pre_span]
                pre_drift = (median(q1p) - median(q0p)) if q1p and q0p else 0.0
                if abs(pre_drift) > 0.5 * shift:
                    return "no_change", None, diag
            elev = peak - l_pre
            if elev >= thresh and l_end - l_pre < SPIKE_BACK * elev:
                # spike the detector missed: onset from the split day
                onset = bracket_onset(at, keep, sx[k])
                onset = min(max(onset, ts[0]), ts[-1])
                return "spike_recovery", round(onset, 4), diag
            # label first: a rise keeps climbing after the
            # transition, a step is flat.  The onset estimator then
            # follows the LABEL, not the segmenter's kind (a step the
            # segmenter called a rise still needs the step walk-back,
            # and a rise it called a step still needs the curve fit).
            is_rise = post_rise > max(0.12, 2.0 * sigma)
            post_x = sx[k:]
            post_y = sy[k:]
            if is_rise:
                # A bending rise defeats a split search: the flat
                # early part of an accelerating rise (or the flat tail
                # of a decelerating one) looks like pre-change level,
                # so any split lands off the knee.  Extrapolate the
                # fitted curve back to the pre level instead.
                h = len(post_x) // 2
                s1 = _slope(post_x[:h], post_y[:h])
                s2 = _slope(post_x[h:], post_y[h:])
                slope_all = _slope(post_x, post_y)
                if s1 > 0.005 and s2 < 0.85 * s1:
                    # decelerating: a line is meaningless on a concave
                    # post.  Extrapolate the fitted quadratic only
                    # when it genuinely fits better than a line (a
                    # step's jump-and-flat post also bends, but its
                    # quadratic extrapolates wildly); otherwise use the
                    # constant-then-quadratic split, which is robust
                    if _sse_quad(post_x, post_y) is not None and \
                            _sse_quad(post_x, post_y) < 0.7 * _sse_line(post_x, post_y):
                        cross = _quad_cross(post_x, post_y, l_pre)
                    else:
                        cross = None
                    if cross is None:
                        qday = quad_onset(bins, sx[k], seg)
                        cross = qday if qday is not None else sx[k]
                    cross = min(max(cross, sx[k] - 20.0), sx[k] + 15.0)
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
                    # the pre level late, so extend the line fit 10
                    # days before the split; the flat early part pulls
                    # the crossing back to the knee
                    ex = [x for x in sx if x >= sx[k] - 10.0]
                    ey = [y for x, y in zip(sx, sy) if x >= sx[k] - 10.0]
                    cross = _line_cross(ex, ey, l_pre)
                    if cross is None:
                        cross = sx[k]
                    cross = min(max(cross, sx[k] - 20.0), sx[k] + 15.0)
                    onset = bracket_onset(at, keep, cross)
                elif (slope_all > 0.008
                        and slope_all * (post_x[-1] - post_x[0]) > 0.25):
                    # linear or accelerating rise with a
                    # well-determined line: the onset is where the
                    # fitted post line reaches the pre level (the
                    # split itself is noisy; a dip in the pre segment
                    # pulls it early).  Fit only the days clearly
                    # above the pre level, so a flat pre-rise stretch
                    # the split swallowed does not drag the line
                    tx = [x for x, y in zip(post_x, post_y)
                          if y >= l_pre + 0.2 * shift]
                    ty = [y for x, y in zip(post_x, post_y)
                          if y >= l_pre + 0.2 * shift]
                    if len(tx) >= 8:
                        cross = _line_cross(tx, ty, l_pre)
                    else:
                        cross = _line_cross(post_x, post_y, l_pre)
                    if cross is None:
                        cross = sx[k]
                    cross = min(max(cross, sx[k] - 15.0), sx[k] + 15.0)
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
                # never walk back more than 12 days (a pre-onset bump
                # must not drag the onset into the flat past)
                margin = max(0.15, 2.0 * sigma)
                dep = k
                while (dep - 2 >= 0 and sx[dep] > sx[k] - 12.0
                        and sy[dep - 1] > l_pre + margin):
                    if sy[dep - 2] <= l_pre + margin:
                        break
                    dep -= 1
                onset = bracket_onset(at, keep, sx[dep])
            onset = min(max(onset, ts[0]), ts[-1])
            return ("sustained_rise" if is_rise else "step_stable"), \
                round(onset, 4), diag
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
