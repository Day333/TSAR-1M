"""Write the image paths of each record into the label files under <root>.

python dataset/drawing/link_figures.py TSAR-1M-claude-haiku-5-5
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

METHODS = {"uni": ("line_plot", "period_fold", "fusion"), "multi": ("line_plot", "matrix")}


def main():
    ap = argparse.ArgumentParser(description="Write image paths into the label files")
    ap.add_argument("root", help="folder with uni/ and multi/ label files and the figures/ folder")
    args = ap.parse_args()

    total = {"records": 0, "complete": 0, "partial": 0, "none": 0}
    for jf in sorted(glob.glob(os.path.join(args.root, "uni", "*.json")) +
                     glob.glob(os.path.join(args.root, "multi", "*.json"))):
        stem = os.path.splitext(os.path.basename(jf))[0]
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = {"records": 0, "complete": 0, "partial": 0, "none": 0}
        for split, recs in data.items():
            for idx, rec in recs.items():
                if not rec:
                    continue
                kind = "multi" if isinstance(rec.get("Observation"), (str, dict)) else "uni"
                figs = {}
                for method in METHODS[kind]:
                    rel = common.output_rel(split, kind, idx, method, False, stem).replace(os.sep, "/")
                    if os.path.isfile(os.path.join(args.root, rel)):
                        figs[method] = rel
                count["records"] += 1
                if not figs:
                    count["none"] += 1
                    continue
                count["complete" if len(figs) == len(METHODS[kind]) else "partial"] += 1
                rec["Figures"] = figs
                if "line_plot" in figs:
                    rec["FigurePath"] = figs["line_plot"]
        tmp = jf + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        os.replace(tmp, jf)
        for k in total:
            total[k] += count[k]
        print("  %-60s %s" % (os.path.relpath(jf, args.root), count), flush=True)
    print("total: %s" % total)
    return 0 if total["partial"] == 0 and total["none"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
