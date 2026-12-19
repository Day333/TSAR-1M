"""Render windows as line plots (line_plot.jpg): one line per channel, multivariate channels z-scored.

python dataset/drawing/render_figures.py --one
python dataset/drawing/render_figures.py --all --split all --figure-root <root>
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

DATA_DIRS = [os.path.join(common.REPO_ROOT, "data", "TSAR-1M", kind) for kind in ("uni", "multi")]


def render_one(rec, out_path, args, stem=None, split=None, idx=None):
    obs = rec.get("Observation")
    channels = common.extract_channels(obs)
    if not channels:
        raise ValueError("cannot parse Observation")
    labels = getattr(args, "label_map", None)
    if labels:
        channels = [(labels.get(name, name), vals) for name, vals in channels]

    is_multi = isinstance(obs, (str, dict)) or len(channels) > 1
    if is_multi and getattr(args, "normalize", True):
        channels = [(name, common.zscore(vals)) for name, vals in channels]
        ylabel = "Normalized Value"
    else:
        ylabel = "Value"

    fig, ax = plt.subplots(figsize=(6, 3), dpi=args.dpi)
    for name, vals in channels:
        ax.plot(range(len(vals)), vals, linewidth=1.1, label=name)
    ax.set_xlabel("Time Step", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(common.source_title(rec), fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, linewidth=0.3, alpha=0.35)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if len(channels) > 4:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6, frameon=False)
    else:
        ax.legend(loc="best", fontsize=7, frameon=False, ncol=min(2, len(channels)))
    fig.tight_layout()
    common.save_fig(fig, out_path, args.dpi)


def json_files(args):
    dirs = [args.data_dir] if args.data_dir else DATA_DIRS
    if args.source:
        name = args.source if args.source.endswith(".json") else args.source + ".json"
        for d in dirs:
            if os.path.isfile(os.path.join(d, name)):
                return [os.path.join(d, name)]
        raise SystemExit("ERROR: json not found: %s" % name)
    return [f for d in dirs if os.path.isdir(d) for f in common.find_json_files(d, None)]


def main():
    ap = argparse.ArgumentParser(description="Render windows as line plots")
    common.add_common_args(ap, None, dpi=80)
    ap.add_argument("--no_normalize", "--no-normalize", dest="normalize", action="store_false",
                    help="plot raw values for multivariate channels (default: z-score each channel)")
    ap.add_argument("--labels", default="",
                    help='rename channels in the legend, e.g. "col_0=Air Temperature,col_1=Sea Level"')
    args = ap.parse_args()
    args.label_map = {k.strip(): v.strip() for k, v in
                      (item.split("=", 1) for item in args.labels.split(",") if "=" in item)}
    files = json_files(args) if (args.one or args.source or args.all) else None
    return common.run(args, render_one, "line_plot", files)


if __name__ == "__main__":
    sys.exit(main())
