"""Shared helpers of the drawing scripts.

Images go to <figure root>/figures/<train|val|test>/<uni|multi>/<dataset>/<idx>/<method>.jpg
"""
import glob
import json
import multiprocessing
import os
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
SPLITS = ("TSAD_train", "TSAD_val", "TSAD_test")


def parse_multivariate(obs):
    """Parse '"ch1": [1, 2]; "ch2": [3, 4]' into [(ch1, [1,2]), (ch2, [3,4])]."""
    pairs = re.findall(r'["\']([^"\']+)["\']\s*:\s*\[([^\]]*)\]', obs)
    out = []
    for name, vals in pairs:
        out.append((name, [float(x) for x in vals.split(",") if x.strip()]))
    return out


def extract_channels(obs):
    """Return [(name, values)] for univariate or multivariate Observation."""
    if isinstance(obs, dict):
        return [(str(k), [float(x) for x in v]) for k, v in obs.items()]
    if isinstance(obs, str):
        return parse_multivariate(obs)
    if isinstance(obs, (list, tuple)):
        return [("Series", [float(x) for x in obs])]
    return []


def zscore(values):
    """Standardize one channel; constant channels become all zeros."""
    ok = [v for v in values if v == v]
    if not ok:
        return list(values)
    mean = sum(ok) / float(len(ok))
    var = sum((v - mean) ** 2 for v in ok) / float(len(ok))
    std = var ** 0.5
    return [((v - mean) / std if var > 0 else 0.0) if v == v else v for v in values]


def source_title(rec, stem=None, split=None, idx=None, extra=None):
    """Only the Source field is shown on the figure title."""
    return "Source: %s" % rec.get("Source", "")


def add_common_args(ap, default_data_dir, dpi=37):
    """dpi 37 makes the 6-inch pixel-matrix images about 222 px; render_figures.py uses 80 (480x240 line plots)."""
    ap.add_argument("--one", action="store_true",
                    help="one record per selected json (visual test mode)")
    ap.add_argument("--source", default=None,
                    help="one dataset (json stem, e.g. yahoo, TAO)")
    ap.add_argument("--all", action="store_true",
                    help="every dataset, all records")
    ap.add_argument("--data-dir", default=default_data_dir,
                    help="directory containing preprocessed json files")
    ap.add_argument("--split", default="TSAD_test",
                    choices=("TSAD_train", "TSAD_val", "TSAD_test", "all"),
                    help="which split to draw (default: TSAD_test)")
    ap.add_argument("--figure-root", "--out-root", dest="figure_root",
                    default=REPO_ROOT,
                    help="root directory for figures/")
    ap.add_argument("--dpi", type=int, default=dpi)
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (default 1)")
    ap.add_argument("--overwrite", action="store_true",
                    help="draw images that already exist again (default: skip them, so a run can resume)")
    return ap


def find_json_files(data_dir, source):
    if source:
        name = source if source.endswith(".json") else source + ".json"
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            raise SystemExit("ERROR: json not found: %s" % path)
        return [path]
    files = sorted(glob.glob(os.path.join(data_dir, "*.json")))
    if not files:
        raise SystemExit("ERROR: no *.json under %s" % data_dir)
    return files


def iter_records(data, split, one):
    splits = SPLITS if split == "all" else (split,)
    for sp in splits:
        for idx, rec in data.get(sp, {}).items():
            if not rec:
                continue
            yield sp, idx, rec
            if one:
                return


def dataset_name(stem):
    """Dodgers_all_label_by_model -> Dodgers; yahoo -> yahoo."""
    return re.split(r"_(?:all|train|val|test)_label_by_", stem)[0]


def output_rel(split, kind, idx, method, one, stem):
    """Return the relative output path for one image."""
    folder = split.replace("TSAD_", "")
    return os.path.join("figures", folder, kind, dataset_name(stem),
                        str(idx), "%s.jpg" % method)


def save_fig(fig, path, dpi):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


_JOB = None


def _init_worker(render_one, args):
    global _JOB
    _JOB = (render_one, args)
    warnings.filterwarnings("ignore")


def _render_task(task):
    out_path, rec, stem, split, idx = task
    render_one, args = _JOB
    try:
        render_one(rec, out_path, args, stem, split, idx)
        return None
    except Exception as exc:
        return "%s[%s] %s: %s" % (stem, split, idx, exc)


def run(args, render_one, method, files=None):
    if args.source and args.all:
        raise SystemExit("ERROR: --source and --all cannot be used together")
    if not (args.one or args.source or args.all):
        raise SystemExit("ERROR: choose --one, --source NAME, or --all")
    one = bool(args.one)
    if files is None:
        files = find_json_files(args.data_dir, args.source)
    workers = max(1, getattr(args, "workers", 1))
    pool = multiprocessing.get_context("fork").Pool(workers, _init_worker, (render_one, args)) if workers > 1 else None
    if pool is None:
        _init_worker(render_one, args)
    n_ok = n_fail = n_skip = 0
    try:
        for jf in files:
            stem = os.path.splitext(os.path.basename(jf))[0]
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as exc:
                n_fail += 1
                print("  [skip] %s: cannot read json: %s" % (stem, exc))
                continue
            tasks, skipped = [], 0
            for split, idx, rec in iter_records(data, args.split, one):
                kind = "multi" if isinstance(rec.get("Observation"), (str, dict)) else "uni"
                out_path = os.path.join(args.figure_root, output_rel(split, kind, idx, method, one, stem))
                if not getattr(args, "overwrite", False) and os.path.exists(out_path):
                    skipped += 1
                    continue
                tasks.append((out_path, {"Observation": rec.get("Observation"), "Source": rec.get("Source", "")},
                              stem, split, idx))
            del data
            results = pool.imap_unordered(_render_task, tasks, chunksize=32) if pool else map(_render_task, tasks)
            done = failed = 0
            for err in results:
                if err:
                    failed += 1
                    print("  [skip] " + err, flush=True)
                else:
                    done += 1
            n_ok, n_fail, n_skip = n_ok + done, n_fail + failed, n_skip + skipped
            print("  %-24s %d image(s), %d already there, %d failed" % (stem, done, skipped, failed), flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    print("rendered: %d   already there: %d   failed: %d" % (n_ok, n_skip, n_fail))
    print("output root: %s" % os.path.abspath(args.figure_root))
    return 0 if n_fail == 0 else 1
