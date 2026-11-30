#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per .in file in MAKEFUN_INPUT_DIR (default /input)
with keys `timestamps` and `values`, writes one UTF-8 JSON line per .out
file in MAKEFUN_OUTPUT_DIR (default /output) with the same stem, holding
`label` and `onset_time`.  Standard library only.

Method (all in log space):
  1. Floor/inactive readings are split off by the largest multiplicative
     gap in the sorted values, guarded so a few huge glitches cannot fake
     it.
  2. Isolated glitches are flagged when a reading deviates strongly from
     the local medians on both sides; they still count for rules A/B but
     never drive the fit.
  3. Rules A/B (fewer than 15 active readings, or active span under 14
     days) give insufficient_data.
  4. The detection series is a pooled 7-day 75th percentile of the active
     readings (transient readings removed), sampled daily: a window that
     long spans the daily cycle, so the upper operating level it tracks
     is stable, while a genuine change still shows within a few days.
  5. A spike is detected against a trailing baseline: an excursion that
     peaks well above the earlier level and then returns more than
     halfway back, is multi-day near its peak, and is not a restart
     transient (not preceded by floor readings or a gap).
  6. Otherwise the detection series is segmented with a constant-then-
     constant (step) and a constant-then-linear (rise) fit, found in
     O(days) with prefix sums; the step split is preferred when it is
     nearly as good, so pre-step drift cannot drag the onset early.
     A significant split is shaped into sustained_rise / step_stable from
     the pre level, the peak, the end level and the end behaviour.
  7. Onset: for a step, the midpoint of the active readings straddling
     the split day; for a rise, a constant-then-quadratic refit near the
     anchor (the quadratic follows an accelerating rise to its knee);
     for a spike, the first clearly elevated reading after the excursion
     starts.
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
    best_ratio = 3.0
    best = None
    for i in range(n - 1):
        lo = s[i]
        if lo <= 0.0 or lo > cap:
            if lo > cap:
                break
            continue
        r = s[i + 1] / lo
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


def smooth_series(at, ay, keep, half=3.0, min_n=4, q=0.75):
    """Pooled 7-day q-th quantile of the active readings, sampled daily.

    Returns (days, values).  A 7-day window spans the daily cycle, so the
    upper level it tracks is stable; a genuine change still shows within
    a few days.  Days whose window holds too few readings are skipped.
    """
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
        if self.at[k - 1] - self.at[0] < 10.0:
            return False
        if self.at[-1] - self.at[k] < 14.0:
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


def detect_spike(sx, sy, ts, vs, at, ay, keep, floor_cut, sigma):
    """Spike detector against a trailing baseline.

    Returns (onset, diag) or None.  An excursion of the smoothed baseline
    that peaks well above the earlier level and then returns more than
    halfway back, has at least 3 elevated raw readings spanning >= 1.5
    days (so it is genuinely multi-day), and is not a restart transient
    (not preceded within 3 days by floor readings or a >=4 day gap).
    """
    n = len(sx)
    if n < 8:
        return None
    thresh = max(0.35, 4.0 * sigma)
    # trailing baseline: median of the smoothed values over [x-18, x-3],
    # via a sliding window (the window bounds move monotonically, so a
    # full rescan per point would be O(n^2))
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
            trail[i] = median_sorted(vals)
    cand = [i for i in range(n) if trail[i] is not None]
    if not cand:
        return None
    p = max(cand, key=lambda i: sy[i] - trail[i])
    elev = sy[p] - trail[p]
    if elev < thresh:
        return None
    base = trail[p]
    mid = base + 0.5 * elev
    lo = p
    while lo - 1 >= 0 and sy[lo - 1] > mid:
        lo -= 1
    hi = p
    while hi + 1 < n and sy[hi + 1] > mid:
        hi += 1
    after = sy[hi + 1:]
    if len(after) < 3:
        return None
    if median(after[-min(8, len(after)):]) > mid:
        return None
    # multi-day: at least 3 elevated raw readings spanning >= 1.5 days
    # inside the excursion.  (A smoothed series rises gradually as the
    # spike readings enter the window, so its near-peak span understates
    # how long the spike lasts; the raw readings are the honest test.)
    near = [j for j in range(len(at))
            if keep[j] and sx[lo] - 1.0 <= at[j] <= sx[hi] + 1.0
            and ay[j] > mid]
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
    level = base + 0.5 * elev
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
    sx, sy = smooth_series(at, ay, keep_long, half=3.0)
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
    sx_sp, sy_sp = smooth_series(at, ay, keep, half=3.0, q=0.9)
    sp = None
    if len(sx_sp) >= 8:
        sp = detect_spike(sx_sp, sy_sp, ts, vs, at, ay, keep, cut, sigma)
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
        # robust end test: median of the last quarter of the post segment
        # minus the median of the quarter before it (medians ignore dips)
        q1 = [post_y[i] for i in range(len(post_y))
              if sx[k + i] >= sx[-1] - 0.25 * post_span]
        q0 = [post_y[i] for i in range(len(post_y))
              if sx[-1] - 0.5 * post_span <= sx[k + i] < sx[-1] - 0.25 * post_span]
        end_diff = median(q1) - median(q0) if q1 and q0 else 0.0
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
                     "peak": round(peak, 3), "end_diff": round(end_diff, 3)})
        thresh = max(MIN_SHIFT, 4.0 * sigma)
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
            if kind == "rise":
                # decelerating rise? the post segment's second-half slope
                # well below its first-half slope means the rise bends
                # down, and the segmenter's linear split lands early;
                # only then does the quadratic refit help
                post_x = sx[k:]
                post_y = sy[k:]
                h = len(post_x) // 2
                s1 = _slope(post_x[:h], post_y[:h])
                s2 = _slope(post_x[h:], post_y[h:])
                if s1 > 0.0 and s2 < 0.85 * s1:
                    qday = quad_onset(bins, sx[k], seg)
                    anchor = qday if qday is not None else sx[k]
                    # the quadratic refit can jump too early (its
                    # shallow early part matches noise); keep it near
                    # the segmenter's split
                    anchor = min(max(anchor, sx[k] - 6.0), sx[k] + 12.0)
                else:
                    anchor = sx[k]
                onset = bracket_onset(at, keep, anchor)
            else:
                onset = bracket_onset(at, keep, sx[k])
            onset = min(max(onset, ts[0]), ts[-1])
            if end_diff > max(0.12, 2.0 * sigma):
                return "sustained_rise", round(onset, 4), diag
            return "step_stable", round(onset, 4), diag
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
