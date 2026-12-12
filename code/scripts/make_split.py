"""Fixed validation split: 20% of train.csv, stratified by skill, seed 42 -> data/val_ids.csv."""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import DATA, load_train  # noqa: E402

SEED, FRAC = 42, 0.2


def main():
    by_skill = defaultdict(list)
    for r in load_train():
        by_skill[r["skill"]].append(r["id"])
    rng = random.Random(SEED)
    val = []
    for skill in sorted(by_skill):
        ids = sorted(by_skill[skill])
        rng.shuffle(ids)
        val += [(i, skill) for i in ids[: round(len(ids) * FRAC)]]
    DATA.mkdir(exist_ok=True)
    with open(DATA / "val_ids.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "skill"])
        w.writerows(val)
    print(f"val: {len(val)} rows, {len({s for _, s in val})} skills")


if __name__ == "__main__":
    main()
