import csv
from pathlib import Path
from collections import Counter

base = Path("outputs/prepared")

def load(name):
    with open(base / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

for v in ["A", "B", "C"]:
    source = load(f"dataset_{v}.csv")

    split_rows = []
    for s in ["train", "validation", "internal_test"]:
        split_rows.extend(load(f"dataset_{v}_{s}.csv"))

    src = Counter(r["pair_id"] for r in source)
    dst = Counter(r["pair_id"] for r in split_rows)

    missing = src - dst
    extra = dst - src

    duplicated = {
        k: n for k, n in dst.items() if n > 1
    }

    print(f"\n===== Dataset {v} =====")
    print("Source:", len(source))
    print("Split total:", len(split_rows))
    print("Missing:", sum(missing.values()))
    print("Extra:", sum(extra.values()))
    print("Duplicated IDs:", len(duplicated))
    print("Duplicate occurrences:", sum(n-1 for n in duplicated.values()))
    print("Pair identity consistent:", src == dst)

    if missing:
        print("Missing examples:", list(missing.items())[:5])

    if extra:
        print("Extra examples:", list(extra.items())[:5])

    if duplicated:
        print("Duplicate examples:", list(duplicated.items())[:5])
