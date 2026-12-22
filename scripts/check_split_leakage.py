import csv
from pathlib import Path

base = Path("outputs/prepared")

splits = ["train", "validation", "internal_test"]

for version in ["A", "B", "C"]:
    print(f"\n===== Dataset {version} =====")

    data = {}

    for split in splits:
        path = base / f"dataset_{version}_{split}.csv"

        with open(path, encoding="utf-8-sig") as f:
            data[split] = list(csv.DictReader(f))

    for field in ["image_id", "group_id"]:
        sets = {
            s: {r[field] for r in data[s] if r.get(field)}
            for s in splits
        }

        print(f"\n{field}:")

        for i, a in enumerate(splits):
            for b in splits[i+1:]:
                overlap = sets[a] & sets[b]

                print(
                    f"{a} vs {b}: "
                    f"{len(overlap)} overlapping"
                )

    print("Image counts:", {
        s: len({r["image_id"] for r in data[s]})
        for s in splits
    })
