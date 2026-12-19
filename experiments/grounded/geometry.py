"""Where each image patch lies on the series, for the images drawn by dataset/drawing/."""
import numpy as np

SAMPLES = 16
MERGE = 2


def auto_period(vals):
    """The period dataset/drawing/render_period_fold.py folds a window by (FFT peak; 1 without a clear peak)."""
    x = np.asarray(vals, dtype=float)
    n = len(x)
    if n < 8:
        return 1
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x))
    if len(spec) < 3:
        return 1
    spec[0] = 0.0
    k = int(np.argmax(spec))
    if k <= 0 or spec[k] < 2.0 * np.median(spec[1:]) + 1e-12:
        return 1
    return max(2, min(int(round(n / float(k))), n // 2))


def patch_points(grid_h, grid_w, width, height):
    """x, y (patches, SAMPLES**2) of sample points inside each patch, in original-image pixels, processor order."""
    rows, cols = [], []
    for br in range(grid_h // MERGE):
        for bc in range(grid_w // MERGE):
            for ir in range(MERGE):
                for ic in range(MERGE):
                    rows.append(br * MERGE + ir)
                    cols.append(bc * MERGE + ic)
    rows, cols = np.asarray(rows, dtype=float), np.asarray(cols, dtype=float)
    off = (np.arange(SAMPLES) + 0.5) / SAMPLES
    oy, ox = np.meshgrid(off, off, indexing="ij")
    xs = (cols[:, None] + ox.ravel()[None]) * width / grid_w
    ys = (rows[:, None] + oy.ravel()[None]) * height / grid_h
    return xs, ys


def spread(pos, valid, n):
    """(patches, n): share of each patch's sample points that fall on position 0..n-1."""
    out = np.zeros((pos.shape[0], n), dtype=np.float32)
    pos = np.clip(pos.astype(int), 0, n - 1)
    r = np.broadcast_to(np.arange(pos.shape[0])[:, None], pos.shape)
    np.add.at(out, (r[valid], pos[valid]), 1.0)
    return out / pos.shape[1]


def line_plot(xs, ys, length, box):
    """box = (x of the first time step, x of the last, top of the axes, bottom of the axes) in image pixels."""
    x0, x1, top, bottom = box
    t = np.rint((xs - x0) / max(x1 - x0, 1e-6) * (length - 1))
    valid = (t >= 0) & (t <= length - 1) & (ys >= top) & (ys <= bottom)
    return spread(t, valid, length)


def period_fold(xs, ys, width, height, values):
    length = len(values)
    period = max(1, min(auto_period(values), length))
    pad = (-length) % period
    columns = (length + pad) // period
    col = np.floor(xs / width * columns)
    row = np.floor(ys / height * period)
    t = col * period + row - pad
    return spread(np.clip(t, 0, length - 1), np.ones_like(t, dtype=bool), length)


def fusion(xs, ys, width, height, length):
    u = np.floor((xs % (width / 2)) / (width / 2) * length)
    v = np.floor((ys % (height / 2)) / (height / 2) * length)
    ok = np.ones_like(u, dtype=bool)
    return (spread(u, ok, length) + spread(v, ok, length)) / 2


def matrix(xs, ys, width, height, channels):
    i = np.floor(ys / height * channels)
    j = np.floor(xs / width * channels)
    ok = np.ones_like(i, dtype=bool)
    return (spread(i, ok, channels) + spread(j, ok, channels)) / 2


def assign(name, grid_hw, size_wh, series, box=None):
    """(time share (patches x T) or None, channel share (patches x C) or None) of one image."""
    (grid_h, grid_w), (width, height) = grid_hw, size_wh
    xs, ys = patch_points(grid_h, grid_w, width, height)
    channels, length = series.shape
    if name == "line_plot":
        return (line_plot(xs, ys, length, box) if box is not None else None), None
    if name == "period_fold":
        return period_fold(xs, ys, width, height, series[0]), None
    if name == "fusion":
        return fusion(xs, ys, width, height, length), None
    if name == "matrix":
        return None, matrix(xs, ys, width, height, channels)
    raise ValueError("unknown image %s" % name)
