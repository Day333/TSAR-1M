"""Render univariate windows as a 2x2 fusion of RP, GASF, MTF and GADF images (fusion.jpg).

python dataset/drawing/render_fusion.py --all --split all --figure-root <root>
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

VALID_NAMES = ("RP", "GASF", "MTF", "GADF")


def resize_image(img, size):
    """Resize a 2-D float image to (size, size) with bilinear interpolation."""
    if img.shape[0] == size and img.shape[1] == size:
        return img
    from PIL import Image
    pil = Image.fromarray(np.asarray(img, dtype=np.float32), mode="F")
    pil = pil.resize((size, size), Image.BILINEAR)
    return np.asarray(pil)


def build_images(vals, image_size, mtf_bins, rp_percent, rp_threshold=0.0):
    """Return {name: 2-D array} for GASF, GADF, MTF and RP."""
    from pyts.image import (GramianAngularField, MarkovTransitionField,
                            RecurrencePlot)

    x = np.asarray(vals, dtype=float).reshape(1, -1)
    gasf = GramianAngularField(
        image_size=image_size, sample_range=(-1, 1), method="summation")
    gadf = GramianAngularField(
        image_size=image_size, sample_range=(-1, 1), method="difference")
    mtf = MarkovTransitionField(
        image_size=image_size, n_bins=mtf_bins, strategy="quantile")
    if rp_threshold and rp_threshold > 0:
        rp = RecurrencePlot(threshold=float(rp_threshold))
    else:
        rp = RecurrencePlot(threshold="point", percentage=rp_percent)
    rp_img = rp.fit_transform(x)[0]
    if rp_img.shape[0] != image_size:
        rp_img = resize_image(rp_img, image_size)
    return {
        "GASF": gasf.fit_transform(x)[0],
        "GADF": gadf.fit_transform(x)[0],
        "MTF": mtf.fit_transform(x)[0],
        "RP": rp_img,
    }


def render_one(rec, out_path, args, stem, split, idx):
    obs = rec.get("Observation")
    if not isinstance(obs, (list, tuple)):
        raise ValueError("univariate Observation is not a list")
    vals = [float(v) for v in obs]
    if len(vals) < 4:
        raise ValueError("window is too short for image transformations")

    image_size = args.image_size or len(vals)
    image_size = max(2, min(int(image_size), len(vals)))
    images = build_images(vals, image_size, args.mtf_bins, args.rp_percent,
                          getattr(args, "rp_threshold", 0.0))

    order = args.order_names
    top = np.hstack([images[order[0]], images[order[1]]])
    bottom = np.hstack([images[order[2]], images[order[3]]])
    fused = np.vstack([top, bottom])

    fig, ax = plt.subplots(figsize=(6, 6), dpi=args.dpi)
    ax.imshow(fused, cmap=args.cmap, aspect="equal",
              interpolation="nearest")

    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    common.save_fig(fig, out_path, args.dpi)


def main():
    ap = argparse.ArgumentParser(
        description="Render univariate windows as 2x2 GASF/GADF/MTF/RP fusion")
    common.add_common_args(
        ap, os.path.join(common.REPO_ROOT, "data", "TSAR-1M", "uni"))
    ap.add_argument("--order", default="RP,GASF,MTF,GADF",
                    help="four names, row-major: top-left,top-right,"
                         "bottom-left,bottom-right")
    ap.add_argument("--image-size", type=int, default=0,
                    help="size of each of the four images; 0 = window length")
    ap.add_argument("--mtf-bins", type=int, default=4,
                    help="number of quantile bins for MTF")
    ap.add_argument("--rp-percent", type=float, default=10.0,
                    help="RecurrencePlot percentage threshold")
    ap.add_argument("--rp-threshold", type=float, default=0.0,
                    help="fixed RP distance threshold; 0 = use --rp-percent")
    ap.add_argument("--cmap", default="viridis", help="matplotlib colormap")
    args = ap.parse_args()

    names = [s.strip().upper() for s in args.order.split(",") if s.strip()]
    if len(names) != 4 or set(names) != set(VALID_NAMES):
        ap.error("--order must be a permutation of RP,GASF,MTF,GADF")
    args.order_names = names
    return common.run(args, render_one, "fusion")


if __name__ == "__main__":
    sys.exit(main())
