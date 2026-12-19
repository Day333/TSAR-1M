"""Pixel box of the axes in every TSAR-1M line plot, for geometry.line_plot.

python experiments/grounded/line_geometry.py --data <local TSAR-1M folder> --out <geometry folder>
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "dataset", "drawing"))
import matplotlib
matplotlib.use("Agg")
import common
import render_figures

ARGS = SimpleNamespace(dpi=80, normalize=True, label_map=None)


def box(rec):
    found = {}

    def measure(fig, path, dpi):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tight = fig.get_tightbbox(renderer)
        ax = fig.axes[0]
        n = len(common.extract_channels(rec["Observation"])[0][1])
        left, top_edge = tight.x0 * dpi, tight.y1 * dpi
        axes = ax.get_window_extent(renderer)
        found["box"] = (float(ax.transData.transform((0, 0))[0] - left),
                        float(ax.transData.transform((n - 1, 0))[0] - left),
                        float(top_edge - axes.y1), float(top_edge - axes.y0),
                        float(tight.width * dpi), float(tight.height * dpi))
        matplotlib.pyplot.close(fig)

    common.save_fig = measure
    render_figures.render_one(rec, None, ARGS)
    return found["box"]


def work(item):
    key, source, obs = item
    try:
        return (key,) + box({"Source": source, "Observation": obs})
    except Exception as e:
        print("skipped %s: %s" % (key, e), flush=True)
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", nargs="+", default=["uni", "multi"])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = ["key", "x0", "x1", "top", "bottom", "width", "height"]
    for kind in args.kinds:
        for split in args.splits:
            path = os.path.join(args.out, "%s-%s.parquet" % (kind, split))
            if os.path.exists(path):
                print("exists: %s" % path, flush=True)
                continue
            items = []
            for f in sorted(glob.glob(os.path.join(args.data, "data", kind, "%s-*.parquet" % split))):
                t = pq.read_table(f, columns=["Dataset", "Index", "Source", "Observation"]).to_pylist()
                items += [("%s/%s" % (r["Dataset"], r["Index"]), r["Source"], r["Observation"]) for r in t]
            with Pool(args.workers) as pool:
                rows = [r for r in pool.imap(work, items, chunksize=256) if r]
            table = pa.table({n: [r[i] for r in rows] for i, n in enumerate(names)})
            pq.write_table(table, path + ".tmp")
            os.replace(path + ".tmp", path)
            print("%s: %d of %d records -> %s" % (kind + "-" + split, len(rows), len(items), path), flush=True)


if __name__ == "__main__":
    main()
