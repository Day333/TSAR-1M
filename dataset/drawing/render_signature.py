"""Render multivariate windows as signature matrices of channel inner products (matrix.jpg).

python dataset/drawing/render_signature.py --all --split all --figure-root <root>
"""
import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def render_one(rec, out_path, args, stem, split, idx):
    obs = rec.get("Observation")
    channels = common.extract_channels(obs)
    if len(channels) < 2:
        raise ValueError("need at least 2 channels")

    x = np.asarray([vals for _, vals in channels], dtype=float)
    if x.ndim != 2 or min(x.shape) < 2:
        raise ValueError("cannot build a channel matrix")
    n, width = x.shape

    if args.normalize:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo = np.nanmin(x, axis=1, keepdims=True)
            hi = np.nanmax(x, axis=1, keepdims=True)
        x = (x - lo) / (hi - lo + 1e-6)

    raw = str(args.scales).strip().lower()
    if raw in ("", "0", "window", "full"):
        scales = [width]
    else:
        scales = []
        for item in raw.split(","):
            if item.strip():
                s = int(item)
                if 1 <= s <= width:
                    scales.append(s)
        if not scales:
            scales = [width]
        scales = sorted(set(scales))

    matrices = []
    for s in scales:
        w = x[:, -s:]
        valid = ~np.isnan(w)
        w = np.where(valid, w, 0.0)
        count = valid.astype(float) @ valid.T.astype(float)
        matrices.append((s, np.dot(w, w.T) / np.maximum(count, 1.0)))

    panel = max(4.5, min(8.0, 0.06 * n + 3.0))
    fig, axes = plt.subplots(1, len(matrices),
                             figsize=(panel * len(matrices), panel),
                             dpi=args.dpi, squeeze=False)
    for ax, (s, matrix) in zip(axes[0], matrices):
        ax.imshow(matrix, cmap=args.cmap, aspect="equal",
                  interpolation="nearest")
        ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0)
    common.save_fig(fig, out_path, args.dpi)


def main():
    ap = argparse.ArgumentParser(
        description="Render multivariate windows as MSCRED signature matrices")
    common.add_common_args(
        ap, os.path.join(common.REPO_ROOT, "data", "TSAR-1M", "multi"))
    ap.add_argument("--scales", default="0",
                    help="comma-separated sub-window scales; "
                         "0 = the whole preprocessed window (default)")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false",
                    help="use raw values instead of per-sensor min-max")
    ap.add_argument("--cmap", default="viridis", help="matplotlib colormap")
    ap.set_defaults(normalize=True)
    args = ap.parse_args()
    return common.run(args, render_one, "matrix")


if __name__ == "__main__":
    sys.exit(main())
