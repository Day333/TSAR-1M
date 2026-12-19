"""Temporal split of a raw series into [train][gap][val][gap][test]."""
def merge_runs(labels, max_gap=2):
    """Return contiguous runs of 1s as (start, end) inclusive."""
    runs, start, last = [], None, None
    for i, v in enumerate(labels):
        if v:
            if start is None:
                start = i
            last = i
        elif start is not None and i - last > max_gap:
            runs.append((start, last))
            start = last = None
    if start is not None:
        runs.append((start, last))
    return runs


def _run_weight(runs, gap):
    """How much a set of anomaly runs is worth, in (roughly) usable windows."""
    return sum(min(e - s + 1, gap) + gap for s, e in runs)


def _two_way(n, labels, gap, min_region, share, want, min_first=0, min_second=0):
    """Cut [0, n) into [first][gap][second]."""
    runs = merge_runs(labels)
    if not runs:
        cut = int(round(n * share))
        cut = max(min_region, min(cut, n - gap - min_region))
        if cut < min_region or n - (cut + gap) < min_region:
            return None, "first", "too short for a gap split"
        return cut, None, "no anomaly: %.0f%% temporal cut" % (100.0 * share)

    total = _run_weight(runs, gap)
    ok = lambda c: c >= min_region and n - (c + gap) >= min_region
    short = lambda k: max(0, min_first - k) + max(0, min_second - (len(runs) - k))
    cands = []
    a, b = runs[0][0], runs[-1][1]
    c = b + 1 + gap
    cands.append((short(len(runs)), abs(1.0 - want), 0, c if ok(c) else None, "first",
                  "anomalies -> first" + ("" if ok(c) else " (whole range)")))
    c = a - gap - gap
    cands.append((short(0), abs(0.0 - want), 1, c if ok(c) else None, "second",
                  "anomalies -> second" + ("" if ok(c) else " (whole range)")))
    for k in range(1, len(runs)):
        lo, hi = runs[k - 1][1] + 1, runs[k][0]
        c = max(lo, (lo + hi - gap) // 2)
        if ok(c):
            frac = _run_weight(runs[:k], gap) / total
            cands.append((short(k), abs(frac - want), 2, c, None, "runs split %d/%d" % (k, len(runs))))
    _, _, _, cut, side, note = min(cands, key=lambda x: (x[0], x[1], x[2]))
    return (cut, None, note) if cut is not None else (None, side, note)


class SplitAllocator:
    """Keeps the anomalies of all series of a source close to train:val:test."""

    def __init__(self, val_frac, test_frac, n_series=None):
        self.share = {"train": 1.0 - val_frac - test_frac, "val": val_frac, "test": test_frac}
        self.alloc = {k: 0.0 for k in self.share}
        self.used = {k: False for k in self.share}
        self.single = n_series == 1

    def _deficit(self, k, weight):
        total = sum(self.alloc.values()) + weight
        return max(0.0, self.share[k] * total - self.alloc[k])

    def plan(self, weight, first, others):
        """(want, min_first_runs, min_second_runs) for a cut between `first` and `others`."""
        others = [k for k in others if self.share[k] > 0]
        if not others:
            return 1.0, 0, 0
        d_first = self._deficit(first, weight)
        d_other = sum(self._deficit(k, weight) for k in others)
        if d_first + d_other > 0:
            want = d_first / (d_first + d_other)
        else:
            want = self.share[first] / (self.share[first] + sum(self.share[k] for k in others))
        min_first = min_second = 0
        if self.used["train"] or self.single:
            min_second = sum(1 for k in others if not self.used[k])
            if not self.used[first]:
                min_first = 1
        return want, min_first, min_second

    def add(self, split, weight):
        self.alloc[split] += weight
        if weight:
            self.used[split] = True


def _weight(labels, lo, hi, gap):
    return _run_weight(merge_runs(labels[lo:hi]), gap)


def plan_regions(n, labels, gap, allocator, min_region, val_frac, test_frac):
    """Split one series into [train][gap][val][gap][test]; returns (regions, notes)."""
    rest = val_frac + test_frac
    weight = _weight(labels, 0, n, gap)
    rest_splits = [k for k in ("val", "test") if allocator.share[k] > 0]
    want, mf, ms = allocator.plan(weight, "train", rest_splits) if weight else (1.0, 0, 0)

    cut, side, note = _two_way(n, labels, gap, min_region, 1.0 - rest, want, mf, ms)
    notes = [note]
    if cut is None and side == "first":
        allocator.add("train", weight)
        return [("train", 0, n)], notes
    regions = [("train", 0, cut)] if cut is not None else []
    if cut is not None:
        allocator.add("train", _weight(labels, 0, cut, gap))
    lo = cut + gap if cut is not None else 0
    if len(rest_splits) < 2:
        sp = rest_splits[0] if rest_splits else "test"
        allocator.add(sp, _weight(labels, lo, n, gap))
        return regions + [(sp, lo, n)], notes
    sub = labels[lo:]
    w2 = _weight(sub, 0, len(sub), gap)
    want2, mf2, ms2 = allocator.plan(w2, "val", ["test"]) if w2 else (1.0, 0, 0)
    c2, side2, note2 = _two_way(n - lo, sub, gap, min_region, val_frac / rest, want2, mf2, ms2)
    notes.append("val/test: " + note2)
    if c2 is None:
        sp = "val" if side2 == "first" else "test"
        allocator.add(sp, w2)
        return regions + [(sp, lo, n)], notes
    allocator.add("val", _weight(sub, 0, c2, gap))
    allocator.add("test", _weight(sub, c2 + gap, len(sub), gap))
    return regions + [("val", lo, lo + c2), ("test", lo + c2 + gap, n)], notes


def which_region(i, w, regions):
    """Name of the region that fully contains window [i, i+w), else None."""
    for name, lo, hi in regions:
        if lo <= i and i + w <= hi:
            return name
    return None
