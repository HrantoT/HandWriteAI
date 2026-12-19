"""Merge a downloaded summary.csv (e.g. from Colab / Drive) into results/summary.csv.

Key = (model, dataset). Rows whose key is already in the target are skipped (kept as they are),
unless --replace is given, in which case the downloaded row replaces the existing one in place.
New keys are appended in the order they appear in the downloaded file.

    python src/merge_results.py <downloaded summary.csv> [--target results/summary.csv] [--replace]
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation import SUMMARY_FIELDS  # noqa: E402

DEFAULT_TARGET = ROOT / "results" / "summary.csv"


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _key(row):
    return (row["model"], row["dataset"])


def merge(source, target=DEFAULT_TARGET, replace=False):
    """Merge source into target. Returns (added, replaced, skipped) counts."""
    source, target = Path(source), Path(target)
    old = _read(target) if target.exists() else []
    index = {_key(r): i for i, r in enumerate(old)}
    added = replaced = skipped = 0
    for row in _read(source):
        missing = [c for c in ("model", "dataset") if not row.get(c)]
        if missing:
            raise ValueError(f"{source}: row without {missing}: {row}")
        k = _key(row)
        if k in index:
            if replace:
                old[index[k]] = row
                replaced += 1
            else:
                skipped += 1
        else:
            index[k] = len(old)
            old.append(row)
            added += 1
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore", restval="",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(old)
    return added, replaced, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source")
    ap.add_argument("--target", default=str(DEFAULT_TARGET))
    ap.add_argument("--replace", action="store_true", help="overwrite rows with the same model + dataset")
    a = ap.parse_args(argv)
    added, replaced, skipped = merge(a.source, a.target, a.replace)
    print(f"added {added}, replaced {replaced}, skipped (already present) {skipped} -> {a.target}")


if __name__ == "__main__":
    main()
