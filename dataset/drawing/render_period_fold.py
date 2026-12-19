"""Render univariate windows as period-folded grayscale images (period_fold.jpg).

python dataset/drawing/render_period_fold.py --all --split all --figure-root <root>
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def auto_period(vals):
    """Estimate the dominant period with an FFT; fall back to P=1."""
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
    if k <= 0:
        return 1
    if spec[k] < 2.0 * np.median(spec[1:]) + 1e-12:
        return 1
    p = int(round(n / float(k)))
    return max(2, min(p, n // 2))


def render_one(rec, out_path, args, stem, split, idx):
    obs = rec.get("Observation")
    if not isinstance(obs, (list, tuple)):
        raise ValueError("univariate Observation is not a list")
    vals = np.asarray([float(v) for v in obs], dtype=float)
    if len(vals) < 2:
        raise ValueError("window is too short")

    if str(args.period).lower() == "auto":
        period = auto_period(vals)
    else:
        period = int(args.period)
    period = max(1, min(period, len(vals)))

    x = vals - vals.mean()
    std = np.sqrt(np.var(x) + 1e-5) / float(args.norm_const)
    x = x / std

    pad = (-len(x)) % period
    if pad:
        x = np.pad(x, (pad, 0), mode="edge")
    x_2d = x.reshape(-1, period).T

    fig, ax = plt.subplots(figsize=(6, 4), dpi=args.dpi)
    ax.imshow(x_2d, cmap=args.cmap, aspect="auto",
              interpolation="nearest")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    common.save_fig(fig, out_path, args.dpi)


def main():
    ap = argparse.ArgumentParser(
        description="Render univariate windows as period-folded grayscale images")
    common.add_common_args(
        ap, os.path.join(common.REPO_ROOT, "data", "TSAR-1M", "uni"))
    ap.add_argument("--period", default="auto",
                    help="period P, or 'auto' to estimate it with an FFT")
    ap.add_argument("--norm-const", type=float, default=0.4,
                    help="the standard deviation is divided by this (default: 0.4)")
    ap.add_argument("--cmap", default="gray", help="matplotlib colormap")
    args = ap.parse_args()
    return common.run(args, render_one, "period_fold")


if __name__ == "__main__":
    sys.exit(main())
