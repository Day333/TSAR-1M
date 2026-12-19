"""Cut the univariate sources under data/Uni/ into labeled windows.

Each raw series is split in time into train / val / test regions with a gap between them, so no window crosses
two splits.  Output: data/TSAR-1M/uni/<source>.json

python dataset/preprocess/preprocess_uni.py --list
python dataset/preprocess/preprocess_uni.py --source GAIA
python dataset/preprocess/preprocess_uni.py --verify
"""
import argparse
import glob
import json
import os
import random
import sys
from array import array
from collections import Counter

from split_utils import SplitAllocator, plan_regions, which_region

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
DATA_ROOT = os.path.join(REPO_ROOT, "data")
PROCESSED_DIR = os.path.join(DATA_ROOT, "TSAR-1M", "uni")

DATA_EXTS = {".csv", ".out", ".txt", ".tsv"}

SPLITS = ("train", "val", "test")

UNI_SOURCES = {
    "yahoo":                   dict(source="Server-YAHOO",                window=32,  stride=1),
    "UCR":                     dict(source="Machine-System",              window=64,  stride=1),
    "IOPS_KPI":                dict(source="Server-IOPS",                 window=64,  stride=1),
    "MBA-ECG_and_MITDB":       dict(source="Healthcare-ECG",              window=128, stride=1),
    "TODS_and_NAB-artificial": dict(source="Artificial",                  window=64,  stride=1),
    "SensorScope":             dict(source="Environment-Sensor",          window=64,  stride=1),
    "NAB-Cloudwatch":          dict(source="AIOps-Amazon_CloudWatch",     window=32,  stride=1),
    "NAB-Tweets":              dict(source="Twitter-Ticker_Symbol",       window=32,  stride=1),
    "MGAB":                    dict(source="IoT-Utilization",             window=32,  stride=1),
    "NAB-Traffic":             dict(source="Traffic-Traffic_Flow",        window=32,  stride=1),
    "NAB-Exchange":            dict(source="Finance-Exchange",            window=32,  stride=1),
    "Dodgers":                 dict(source="Traffic-Freeway_Dodgers",     window=128, stride=1),
    "Stock":                   dict(source="Finance-Stock_Trading",       window=32,  stride=1),
    "NEK":                     dict(source="Network-Equipment_KPI",       window=64,  stride=1),
    "SED":                     dict(source="Machine-NASA_Engine_Disk",    window=128, stride=1),
    "Power":                   dict(source="Energy-Power_Demand",         window=128, stride=1),
    "WSD":                     dict(source="Server-Web_Service_KPI",      window=32,  stride=1),
    "GAIA":                    dict(source="AIOps-GAIA",                  window=32,  stride=1),
    "TSB-UAD-Artificial":      dict(source="Synthetic-UCR_Composite",     window=128, stride=1),
    "LEAD":                    dict(source="Energy-Building_Electricity", window=32,  stride=1),
}


def read_value_label(path):
    """Read a raw file into (values, labels)."""
    vals, labs = array("d"), array("b")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split(",")
            if len(parts) < 2:
                continue
            try:
                v = float(parts[0])
                l = int(float(parts[-1]))
            except ValueError:
                continue
            vals.append(v)
            labs.append(1 if l else 0)
    return vals, labs


def walk_files(root):
    """Data files under root, recursing into sub-directories."""
    out, skipped = [], []
    for dirpath, _dirs, filenames in os.walk(root):
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            path = os.path.join(dirpath, fn)
            if os.path.splitext(fn)[1].lower() not in DATA_EXTS:
                skipped.append(path)
                continue
            out.append(path)
    return sorted(out), sorted(skipped)


class Reservoir:
    """Uniform reservoir sampling, one pass, memory O(k)."""

    def __init__(self, k, rng):
        self.k = max(0, k)
        self.rng = rng
        self.items = []
        self.seen = 0

    def offer(self, item):
        self.seen += 1
        if self.k == 0:
            return
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.k:
                self.items[j] = item

    def offer_lazy(self, make_item):
        """Same as offer(), but build the item only when it is actually kept."""
        self.seen += 1
        if self.k == 0:
            return
        if len(self.items) < self.k:
            self.items.append(make_item())
        else:
            j = self.rng.randrange(self.seen)
            if j < self.k:
                self.items[j] = make_item()


def build(args):
    if args.source not in UNI_SOURCES:
        sys.exit("ERROR: unknown source '%s'. Known: %s"
                 % (args.source, ", ".join(sorted(UNI_SOURCES))))
    cfg = UNI_SOURCES[args.source]
    rng = random.Random(args.seed)

    src_dir = os.path.join(DATA_ROOT, "Uni", args.source)
    if not os.path.isdir(src_dir):
        sys.exit("ERROR: source directory not found: %s" % src_dir)
    files, skipped = walk_files(src_dir)
    if not files:
        sys.exit("ERROR: no data files under %s" % src_dir)

    windows = ([int(x) for x in str(args.windows).split(",") if x.strip()]
               if args.windows else [cfg["window"]])
    stride = args.stride or cfg["stride"]
    gap = args.gap if args.gap > 0 else max(windows)
    out_path = args.out or os.path.join(PROCESSED_DIR, "%s.json" % args.source)

    print("source        : %s" % args.source)
    print("input dir     : %s" % src_dir)
    print("files         : %d" % len(files))
    if skipped:
        print("skipped files : %d (not %s)"
              % (len(skipped), "/".join(sorted(DATA_EXTS))))
    print("Source field  : %s" % cfg["source"])
    print("seg length    : %s" % windows)
    print("stride        : %d" % stride)
    print("split         : temporal per file, gap=%d, train:val:test = %.3f:%.3f:%.3f"
          % (gap, 1.0 - args.val_frac - args.test_frac, args.val_frac, args.test_frac))

    if args.val_frac < 0 or args.test_frac < 0 or args.val_frac + args.test_frac >= 1.0:
        sys.exit("ERROR: need --val_frac >= 0, --test_frac >= 0 and their sum < 1")
    active = [sp for sp in SPLITS if sp != "val" or args.val_frac > 0]
    take_all = args.n_total is None
    keys = [(sp, w, lab) for sp in active for w in windows for lab in ("Anomaly", "Normal")]

    def scan(res):
        """One pass over every file; offers each eligible window to res[(split, w, label)]."""
        allocator = SplitAllocator(args.val_frac, args.test_frac, n_series=len(files))
        n_drop, n_points, split_notes = Counter(), 0, Counter()
        for fi, path in enumerate(files, 1):
            vals, labs = read_value_label(path)
            n = len(vals)
            n_points += n
            if n < windows[0]:
                continue

            regions, notes = plan_regions(n, labs, gap, allocator, min(windows),
                                          args.val_frac, args.test_frac)
            for note in notes:
                split_notes[note] += 1

            fname = os.path.basename(path)
            pre = array("i", [0]) * (n + 1)
            for i in range(n):
                pre[i + 1] = pre[i] + labs[i]

            for w in windows:
                if n < w:
                    continue
                for i in range(0, n - w + 1, stride):
                    split = which_region(i, w, regions)
                    if split is None:
                        continue
                    c = pre[i + w] - pre[i]
                    r = c / float(w)
                    if r > args.max_seg_anomaly:
                        n_drop[(split, w)] += 1
                        continue
                    lab = "Normal" if r == 0.0 else "Anomaly"
                    res[(split, w, lab)].offer_lazy(
                        lambda i=i, w=w, lab=lab:
                        (list(vals[i:i + w]), fname, i, lab, tuple(labs[i:i + w])))

            if fi % 50 == 0:
                print("  scanning %d/%d   (points so far: %d)" % (fi, len(files), n_points))
        return n_drop, n_points, split_notes

    quotas = {}
    if take_all:
        print("budget        : all eligible anomaly windows, at most %d samples" % args.max_samples)
        counter = {k: Reservoir(0, rng) for k in keys}
        scan(counter)
        for sp in active:
            for w in windows:
                a = counter[(sp, w, "Anomaly")].seen
                quotas[(sp, w, "Anomaly")] = a
                quotas[(sp, w, "Normal")] = int(a * (1.0 - args.anomaly_frac) / args.anomaly_frac)
        full = sum(quotas.values())
        if full > args.max_samples:
            r = args.max_samples / float(full)
            quotas = {k: int(v * r) for k, v in quotas.items()}
        n_split = {sp: sum(quotas[(sp, w, lab)] for w in windows for lab in ("Anomaly", "Normal"))
                   for sp in active}
        n_total = sum(n_split.values())
    else:
        n_total = args.n_total
        n_split = {"test": int(round(n_total * args.test_frac)),
                   "val": int(round(n_total * args.val_frac)) if "val" in active else 0}
        n_split["train"] = n_total - n_split["test"] - n_split["val"]
        for split in active:
            total = n_split[split]
            base = total // len(windows)
            q = {w: base for w in windows}
            q[windows[0]] += total - base * len(windows)
            for w in windows:
                aq = int(round(q[w] * args.anomaly_frac))
                quotas[(split, w, "Anomaly")] = aq
                quotas[(split, w, "Normal")] = q[w] - aq

    print("target total  : %d  (%s)"
          % (n_total, " + ".join("%s %d" % (sp, n_split[sp]) for sp in active)))
    print("anomaly frac  : %.1f%%" % (args.anomaly_frac * 100))
    print("normal floor  : %.1f%%  (stop dropping normals below this)"
          % (args.min_normal_frac * 100))
    print()

    res = {k: Reservoir(quotas[k], rng) for k in keys}
    n_drop, n_points, split_notes = scan(res)

    print()
    print("total points  : %d" % n_points)
    print("split plans   :")
    for note, cnt in split_notes.most_common(8):
        print("   %5d  %s" % (cnt, note))
    print("candidate pool (stride=%d):" % stride)
    print("   %-6s %-8s %14s %14s %14s"
          % ("split", "window", "anomaly segs", "normal segs", "dropped >80%"))
    for split in active:
        for w in windows:
            print("   %-6s %-8d %14d %14d %14d"
                  % (split, w, res[(split, w, "Anomaly")].seen,
                     res[(split, w, "Normal")].seen, n_drop[(split, w)]))

    selected = {sp: [] for sp in active}
    for split in active:
        for w in windows:
            selected[split] += list(res[(split, w, "Anomaly")].items)
            selected[split] += list(res[(split, w, "Normal")].items)

    seen_global, deduped, n_dup = set(), {}, 0
    for split in active:
        uniq = []
        for item in selected[split]:
            key = (len(item[0]), tuple(item[0]))
            if key in seen_global:
                n_dup += 1
                continue
            seen_global.add(key)
            uniq.append(item)
        deduped[split] = uniq
    if n_dup:
        print("\ndedup         : removed %d duplicate segment(s)" % n_dup)

    def enforce_ratio(records, split):
        n_anom = sum(1 for it in records if it[3] == "Anomaly")
        if not records:
            print("  WARNING %s: no windows selected" % split)
            return
        if n_anom == 0:
            print("  WARNING %s: no anomalous windows -- this split is all normal" % split)
            return
        min_norm = max(1, int(round(len(records) * args.min_normal_frac)))
        removed = 0
        while (len(records) > n_anom
               and n_anom / float(len(records)) <= args.anomaly_frac
               and (len(records) - n_anom) > min_norm):
            for j, it in enumerate(records):
                if it[3] == "Normal":
                    records.pop(j)
                    removed += 1
                    break
            else:
                break
        ratio = n_anom / float(len(records))
        if removed:
            print("  %-5s : dropped %d normal window(s) to push the anomaly "
                  "ratio up" % (split, removed))
        if ratio <= args.anomaly_frac:
            print("  WARNING %s: anomaly ratio %.2f%% is not > %.0f%% "
                  "(not enough anomalous windows; normals kept at the floor)"
                  % (split, 100.0 * ratio, 100.0 * args.anomaly_frac))

    for split in active:
        enforce_ratio(deduped[split], split)
        rng.shuffle(deduped[split])

    def build_split(records, split):
        return {
            str(i): {
                "Observation": seg,
                "Label": lab,
                "Source": cfg["source"],
                "FigurePath": "figures/%s/uni/%d.jpg" % (split, i),
                "MaskLabel": [1 if v else 0 for v in mask],
            }
            for i, (seg, fname, off, lab, mask) in enumerate(records)
        }

    result = {"TSAD_" + sp: build_split(deduped[sp], sp) for sp in active}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)

    allrec = [r for recs in result.values() for r in recs.values()]
    lab = Counter(r["Label"] for r in allrec)
    wcnt = Counter(len(r["Observation"]) for r in allrec)
    print("\nwritten       : %s" % os.path.abspath(out_path))
    for name, recs in result.items():
        lc = Counter(r["Label"] for r in recs.values())
        print("  %-11s : %d   anomaly %.2f%%"
              % (name, len(recs), 100.0 * lc["Anomaly"] / max(1, len(recs))))
    print("  Label dist  : %s" % dict(lab))
    print("  anomaly     : %.2f%%" % (100.0 * lab["Anomaly"] / max(1, len(allrec))))
    print("  seg lengths : %s" % dict(sorted(wcnt.items())))
    for name in result:
        for r in result[name].values():
            if r["Label"] == "Anomaly":
                print("  mask sample : %s  (len=%d)" % (r["MaskLabel"], len(r["MaskLabel"])))
                break


def _peek(path, head=3, label_scan=2000):
    lines, cols, labs = [], Counter(), set()
    total = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            total += 1
            s = line.strip()
            if not s:
                continue
            parts = s.split(",")
            cols[len(parts)] += 1
            if len(parts) >= 2 and total <= label_scan:
                labs.add(parts[-1].strip())
            if len(lines) < head:
                lines.append(s)
    return lines, total, cols, labs


def inspect_data(args):
    print("raw data root: %s" % os.path.join(DATA_ROOT, "Uni"))
    names = [args.source] if args.source else sorted(UNI_SOURCES)
    for name in names:
        d = os.path.join(DATA_ROOT, "Uni", name)
        if not os.path.isdir(d):
            print("\n--- Uni/%s : [NOT FOUND]" % name)
            continue
        files = []
        for dp, _dn, fns in os.walk(d):
            files += [os.path.join(dp, f) for f in sorted(fns)
                      if not f.startswith(".")]
        print("\n--- Uni/%s : %d files ---" % (name, len(files)))
        if not files:
            print("    [EMPTY] no data placed yet")
            continue
        print("    extensions : %s"
              % dict(Counter(os.path.splitext(f)[1].lower() or "(no ext)"
                             for f in files)))
        seen = set()
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in seen:
                continue
            seen.add(ext)
            print("    sample     : %s" % os.path.relpath(f, d))
            try:
                lines, total, cols, labs = _peek(f)
            except OSError as e:
                print("       -> cannot read: %s" % e)
                continue
            print("       lines %d | column counts %s | last-column values %s"
                  % (total, dict(cols), sorted(labs)[:6]))
            for ln in lines:
                print("         %s" % ln[:100])


REQUIRED_FIELDS = ("Observation", "Label", "Source", "FigurePath", "MaskLabel")
VALID_LABELS = {"Normal", "Anomaly"}


def _check_one(path):
    problems = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception as e:
        return False, ["cannot load: %s" % e], {}
    if not isinstance(d, dict):
        return False, ["top level is not an object"], {}
    if "TSAD_test" not in d:
        problems.append("missing top-level key 'TSAD_test' -- the labeling script "
                        "would process nothing")
    for k in d:
        if k not in ("TSAD_train", "TSAD_val", "TSAD_test"):
            problems.append("unexpected top-level key %r" % k)

    st = {"train": 0, "val": 0, "test": 0, "labels": Counter(), "lengths": Counter(),
          "masks": Counter(), "source": Counter(), "null": 0}
    for split in ("TSAD_train", "TSAD_val", "TSAD_test"):
        for idx, rec in d.get(split, {}).items():
            if rec is None:
                st["null"] += 1
                continue
            st[split.replace("TSAD_", "")] += 1
            miss = [k for k in REQUIRED_FIELDS if k not in rec]
            if miss:
                if len(problems) < 6:
                    problems.append("%s[%s] missing fields %s" % (split, idx, miss))
                continue
            obs = rec["Observation"]
            if not isinstance(obs, list):
                if len(problems) < 6:
                    problems.append("%s[%s] Observation is %s, expected list "
                                    "(univariate)" % (split, idx, type(obs).__name__))
            else:
                st["lengths"][len(obs)] += 1
            if rec["Label"] not in VALID_LABELS and len(problems) < 6:
                problems.append("%s[%s] Label=%r not in %s"
                                % (split, idx, rec["Label"], sorted(VALID_LABELS)))
            st["labels"][rec["Label"]] += 1
            st["source"][rec["Source"]] += 1

            mask = rec.get("MaskLabel")
            if not isinstance(mask, list):
                if len(problems) < 6:
                    problems.append("%s[%s] MaskLabel is %s, expected list"
                                    % (split, idx, type(mask).__name__))
                continue
            st["masks"][len(mask)] += 1
            if isinstance(obs, list) and len(mask) != len(obs) and len(problems) < 6:
                problems.append("%s[%s] MaskLabel length %d != Observation length %d"
                                % (split, idx, len(mask), len(obs)))
            if set(mask) - {0, 1} and len(problems) < 6:
                problems.append("%s[%s] MaskLabel has values other than 0/1"
                                % (split, idx))
            if rec["Label"] == "Normal" and 1 in mask and len(problems) < 6:
                problems.append("%s[%s] Label=Normal but MaskLabel contains 1"
                                % (split, idx))
            if rec["Label"] == "Anomaly" and 1 not in mask and len(problems) < 6:
                problems.append("%s[%s] Label=Anomaly but MaskLabel is all 0"
                                % (split, idx))

    st["total"] = st["train"] + st["val"] + st["test"]
    if st["null"]:
        problems.append("%d record(s) are null" % st["null"])
    if st["total"] and st["labels"]["Anomaly"] / st["total"] <= 0.80:
        problems.append("anomaly ratio %.4f%% is not above 80%%"
                        % (100.0 * st["labels"]["Anomaly"] / st["total"]))
    return (not problems), problems, st


def verify_outputs(args):
    files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*.json")))
    if args.source:
        files = [f for f in files
                 if os.path.basename(f) == "%s.json" % args.source]
    if not files:
        sys.exit("no *.json found under %s" % PROCESSED_DIR)

    print("=" * 105)
    print("%-30s %8s %8s %8s %8s %8s %-20s %s"
          % ("dataset", "total", "train", "val", "test", "anom%", "seg lengths", "status"))
    print("=" * 105)
    ok_all = True
    for path in files:
        ok, probs, st = _check_one(path)
        name = os.path.basename(path)[:-5]
        tot = st.get("total", 0)
        anom = (100.0 * st["labels"]["Anomaly"] / tot) if tot else 0.0
        print("%-30s %8d %8d %8d %8d %7.2f%% %-20s %s"
              % (name, tot, st.get("train", 0), st.get("val", 0), st.get("test", 0), anom,
                 str(sorted(st["lengths"])) if st.get("lengths") else "-",
                 "OK" if ok else "FAIL"))
        if not ok:
            ok_all = False
            for q in probs:
                print("      ! %s" % q)
    print("=" * 105)

    print("\nOVERALL: %s" % ("all univariate outputs pass the contract check"
                             if ok_all else
                             "SOME FILES FAILED -- see the '!' lines above"))
    sys.exit(0 if ok_all else 1)


def parse_args():
    p = argparse.ArgumentParser(
        description="Preprocess a UNIVARIATE source from data/Uni/ into "
                    "labeling-input json",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", help="source folder name under data/Uni/")
    p.add_argument("--list", action="store_true", help="list known sources and exit")
    p.add_argument("--inspect", action="store_true",
                   help="scan the raw files under data/Uni/ and report their format")
    p.add_argument("--verify", action="store_true",
                   help="check data/TSAR-1M/uni/*.json against the labeling contract")
    p.add_argument("--out", default=None,
                   help="output json path (default data/TSAR-1M/uni/<source>.json)")

    p.add_argument("--windows", default=None,
                   help="override the source's segment length (comma separated); "
                        "default = the one length configured per source")
    p.add_argument("--max_seg_anomaly", type=float, default=0.80,
                   help="drop a segment if its anomalous-point ratio exceeds this")
    p.add_argument("--anomaly_frac", type=float, default=0.80,
                   help="fraction of anomalous segments")
    p.add_argument("--n_total", type=int, default=None,
                   help="fixed number of windows per source "
                        "(default: keep every eligible anomalous window, up to --max_samples)")
    p.add_argument("--max_samples", type=int, default=67000,
                   help="at most this many samples per source (anomaly + normal)")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--stride", type=int, default=None,
                   help="override the source's sliding step; default = the step configured per source")
    p.add_argument("--val_frac", type=float, default=0.1,
                   help="validation fraction of the sample budget "
                        "(default 0.1 -> train:val:test = 8:1:1; 0 = no val split)")
    p.add_argument("--test_frac", type=float, default=0.1,
                   help="test fraction of the sample budget (default 0.1)")
    p.add_argument("--gap", type=int, default=0,
                   help="points between two adjacent regions; 0 = max(windows). "
                        "Windows never cross the gap.")
    p.add_argument("--min_normal_frac", type=float, default=0.05,
                   help="stop dropping normal windows below this fraction of the "
                        "selected samples, so a split cannot become 100%% anomalous")

    a = p.parse_args()
    if a.list:
        print("Known univariate sources (folder under data/Uni/ -> Source field):")
        for k in sorted(UNI_SOURCES):
            print("   %-26s %s" % (k, UNI_SOURCES[k]["source"]))
        sys.exit(0)
    if not a.source and not (a.list or a.inspect or a.verify):
        p.error("--source is required (or use --list / --inspect / --verify)")
    return a


if __name__ == "__main__":
    _a = parse_args()
    if _a.inspect:
        inspect_data(_a)
    elif _a.verify:
        verify_outputs(_a)
    else:
        build(_a)
