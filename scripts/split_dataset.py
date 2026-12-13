#!/usr/bin/env python3
"""Split the merged dataset (cracked + uncracked tiles) into train/val/test 80/10/10, without leakage.

    python scripts/split_dataset.py --source E:/.../DATASETS/asawhole --dry-run       # counts only
    python scripts/split_dataset.py --source E:/.../DATASETS/asawhole --output E:/.../DATASETS/split_v3

Source layout: <source>/<class>/{images,masks} for any number of class folders (here Crack and
Noncrack); images and masks are paired by name (_mask / _label suffixes ignored, as in data.py).
Output: <output>/{train,val,test}/{images,masks} (the layout train.py reads) + split_manifest.csv
(split, image, mask, class, has_crack, dataset, group, seed) + split_summary.csv.

How it splits (the old split_dataset.py shuffled single tiles, so tiles of one photo ended up in
train AND test, which makes the test score optimistic):
1. Group: tiles that come from the same photo, or from the same area of a face, never get
   separated. Own surveys (<face>_r####_c####) are cut into blocks of --block x --block tiles
   (default 8 x 8 = about 2 x 2 m of a face at 256 px tiles), so every face still appears in all
   three splits; public datasets cropped from larger photos are grouped by photo (CRACK500,
   Rissbilder, Volker, GAPS384, Eugen Muller, DeepCrack "11116-3", ...); other images are their
   own group.
2. Stratify: inside every dataset, groups are dealt (largest first, ties in a seeded random
   order) to the split that is furthest below its share of crack tiles AND of crack-free tiles.
   So each dataset, and the cracked/uncracked ratio, is split about 80/10/10.
Whether a tile has a crack is read from its mask (mask pixels > 127), not from the folder name;
masks that contradict their folder are listed (cracked folder, empty mask and the reverse).
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from data import IMAGE_EXTENSIONS, normalized_stem  # noqa: E402

SPLITS = ("train", "val", "test")
OWN_TILE = re.compile(r"^(?P<source>.+?)_r(?P<row>\d+)_c(?P<col>\d+)$")
# (dataset, pattern on the lower-case stem; group = "photo" capture, else the whole stem)
DATASETS = [
    ("CRACK500", r"^crack500_(?P<photo>\d+_\d+|img_\d+)_"),
    ("Rissbilder", r"^rissbilder_for_florian_(?P<photo>[^_]+)_"),
    ("Volker", r"^volker_(?P<photo>[^_]+)_"),
    ("GAPS384", r"^gaps384_(?P<photo>[a-z]+_\d+)_"),
    ("Eugen Muller", r"^eugen_muller_(?P<photo>[^_]+)_"),
    ("CrackTree200", r"^cracktree"),
    ("CFD", r"^cfd_"),
    ("SUT-Crack", r"^sut_"),
    ("Sylvie Chambon", r"^sylvie"),
    ("NCCD-PF", r"^image_\d+$"),
    ("DeepCrack", r"^(?P<photo>\d{4,}|img_?\d+|7q3a\d+)(-\d+)?$"),
    ("numbered PNG tiles", r"^(?P<photo>\d+)_(?P<index>\d+)$"),
]
PATTERNS = [(name, re.compile(pattern)) for name, pattern in DATASETS]


def dataset_and_group(stem: str, block: int, run: int) -> tuple[str, str]:
    own = OWN_TILE.match(stem)
    if own:
        source = own.group("source")
        dataset = "EH104" if source.startswith("eh104") else \
            "RAMA8 F3-F8" if re.fullmatch(r"f\d", source) else \
            "RAMA8 " + source.split("-")[0][6:] if source.startswith("rama8_") else \
            "Towers" if re.match(r"^\d\d_", source) else source
        # r####_c#### are tile indices; 5 digits (type_a_front_r05632_c09472) are pixel offsets of 256 px tiles
        row, col = (int(own.group(k)) // (256 if len(own.group(k)) >= 5 else 1) for k in ("row", "col"))
        return dataset, f"{source}|{row // block}_{col // block}"
    for dataset, pattern in PATTERNS:
        match = pattern.search(stem)
        if match:
            groups = match.groupdict()
            if "index" in groups:   # 1_034.png: unknown origin; consecutive indices are kept together
                return dataset, f"{dataset}|{groups['photo']}|{int(groups['index']) // run}"
            return dataset, f"{dataset}|{groups.get('photo') or stem}"
    return "other", stem


def own_dataset(source: str) -> str:
    s = source.lower()
    return "EH104" if "eh104" in s else \
        "RAMA8 F3-F8" if re.fullmatch(r"rama8_f\d", s) else \
        "RAMA8 " + s.split("-")[0][6:].upper() if s.startswith("rama8_") else \
        "Pier 11" if s.startswith("11_pier") else \
        "Towers" if s.startswith("kcp_") or re.match(r"^\d\d_", s) else source


def index_dataset_and_group(row: dict, block: int, run: int) -> tuple[str, str]:
    """Tiles described by an index.csv (COMBINED 512 from scripts/combine_512_datasets.py).

    own tiles: x, y are pixel offsets; group = block x block areas of 256 px (8 -> 2048 px, the same
    area of a face as for split_v3); public tiles: the original file name decides dataset and photo."""
    if row["dataset"] == "own" and row["x"] != "":
        side = 256 * block
        return own_dataset(row["source"]), f"{row['source']}|{int(row['x']) // side}_{int(row['y']) // side}"
    return dataset_and_group(normalized_stem(Path(row["original_file"])).lower(), block, run)


def collect(source: Path) -> list[dict]:
    tiles = []
    for class_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        images, masks = class_dir / "images", class_dir / "masks"
        if not images.is_dir() or not masks.is_dir():
            continue

        def index(folder: Path) -> dict[str, Path]:
            return {normalized_stem(p): p for p in sorted(folder.iterdir())
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
        image_index, mask_index = index(images), index(masks)
        unpaired = sorted(set(image_index) ^ set(mask_index))
        if unpaired:
            print(f"{class_dir.name}: {len(unpaired)} files without a partner, left out (e.g. {unpaired[:3]})")
        for stem in sorted(set(image_index) & set(mask_index)):
            tiles.append({"stem": stem, "class": class_dir.name, "image": image_index[stem],
                          "mask": mask_index[stem]})
    if not tiles:
        raise SystemExit(f"No <class>/images + <class>/masks folders with pairs under {source}")
    duplicates = [stem for stem, n in Counter(t["stem"] for t in tiles).items() if n > 1]
    if duplicates:
        raise SystemExit(f"{len(duplicates)} names occur in two class folders, e.g. {duplicates[:3]}")
    return tiles


def has_crack(mask_path: Path) -> bool:
    mask = cv2.imdecode(np.fromfile(str(mask_path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise SystemExit(f"Cannot read mask {mask_path}")
    return bool((mask > 127).any())


def assign(tiles: list[dict], ratios: tuple[float, ...], seed: int) -> None:
    """Deal the groups of every dataset to the splits (see the module docstring)."""
    rng = random.Random(seed)
    by_dataset: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for tile in tiles:
        by_dataset[tile["dataset"]][tile["group"]].append(tile)
    for dataset in sorted(by_dataset):
        groups = list(by_dataset[dataset].values())
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)   # stable: equal sizes stay in the shuffled order
        totals = np.array([sum(t["has_crack"] for g in groups for t in g),
                           sum(not t["has_crack"] for g in groups for t in g)], float)
        filled = np.zeros((len(SPLITS), 2))
        targets = np.outer(ratios, totals)
        scale = np.where(totals > 0, 1 / np.maximum(totals, 1), 0)   # shares of the dataset's crack / free tiles
        for group in groups:
            counts = np.array([sum(t["has_crack"] for t in group), sum(not t["has_crack"] for t in group)], float)
            # the split where adding the group increases the squared distance to the target shares least
            cost = [((((filled[s] + counts - targets[s]) * scale) ** 2) - ((filled[s] - targets[s]) * scale) ** 2).sum()
                    for s in range(len(SPLITS))]
            best = int(np.argmin(cost))
            filled[best] += counts
            for tile in group:
                tile["split"] = SPLITS[best]


def summary(tiles: list[dict]) -> list[dict]:
    rows = []
    for dataset in sorted({t["dataset"] for t in tiles}) + ["ALL"]:
        chosen = [t for t in tiles if dataset in ("ALL", t["dataset"])]
        row = {"dataset": dataset, "tiles": len(chosen), "groups": len({t["group"] for t in chosen}),
               "crack_free_%": round(100 * sum(not t["has_crack"] for t in chosen) / len(chosen), 1)}
        for split in SPLITS:
            part = [t for t in chosen if t["split"] == split]
            row[f"{split}_%"] = round(100 * len(part) / len(chosen), 1)
            row[f"{split}_crack"] = sum(t["has_crack"] for t in part)
            row[f"{split}_free"] = sum(not t["has_crack"] for t in part)
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="folder with <class>/images and <class>/masks")
    parser.add_argument("--output", type=Path, help="new folder for the split (must not exist)")
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block", type=int, default=8, help="own-survey tiles: group = block x block tiles")
    parser.add_argument("--run", type=int, default=25, help="1_034.png-style tiles: group = runs of N indices")
    parser.add_argument("--dry-run", action="store_true", help="print the split, write nothing")
    args = parser.parse_args()
    if not args.dry_run and not args.output:
        parser.error("--output is needed (or --dry-run)")
    if args.output and args.output.exists():
        parser.error(f"{args.output} exists: choose a new folder, a split is never overwritten")
    ratios = tuple(r / sum(args.ratios) for r in args.ratios)

    tiles = collect(args.source)
    index = {}
    index_csv = args.source / "index.csv"
    if index_csv.is_file():
        with index_csv.open(newline="", encoding="utf-8") as handle:
            index = {normalized_stem(Path(r["file"])): r for r in csv.DictReader(handle) if "dataset" in r}
        if index:
            print(f"grouping from {index_csv} ({len(index)} rows)")
    print(f"{len(tiles)} pairs; reading masks ...", flush=True)
    for i, tile in enumerate(tiles):
        tile["has_crack"] = has_crack(tile["mask"])
        row = index.get(tile["stem"])
        tile["dataset"], tile["group"] = (index_dataset_and_group(row, args.block, args.run) if row else
                                          dataset_and_group(tile["stem"], args.block, args.run))
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(tiles)}", flush=True)
    folder_classes = Counter(t["class"] for t in tiles)
    for name in folder_classes:
        crack_folder = not re.search(r"non|no_?crack|uncrack|free|neg", name, re.IGNORECASE)
        odd = [t["image"].name for t in tiles if t["class"] == name and t["has_crack"] != crack_folder]
        if odd:
            print(f"NOTE {name}: {len(odd)} tiles whose mask {'is empty' if crack_folder else 'has crack pixels'} "
                  f"(kept; split by the mask), e.g. {odd[:3]}")
    assign(tiles, ratios, args.seed)

    rows = summary(tiles)
    columns = list(rows[0])
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in columns}
    print("  ".join(c.rjust(widths[c]) for c in columns))
    for row in rows:
        print("  ".join(str(row[c]).rjust(widths[c]) for c in columns))
    leaks = [g for g, splits in _splits_per_group(tiles).items() if len(splits) > 1]
    assert not leaks, leaks[:3]
    print(f"groups split across train/val/test: 0 | seed {args.seed} | block {args.block}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0

    for split in SPLITS:
        for kind in ("images", "masks"):
            (args.output / split / kind).mkdir(parents=True)
    with (args.output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "image", "mask", "class", "has_crack", "dataset", "group", "seed"])
        for tile in sorted(tiles, key=lambda t: (SPLITS.index(t["split"]), t["stem"])):
            mask_name = f"{tile['image'].stem}_mask{tile['mask'].suffix}"   # pairs with the image by name
            shutil.copy2(tile["image"], args.output / tile["split"] / "images" / tile["image"].name)
            shutil.copy2(tile["mask"], args.output / tile["split"] / "masks" / mask_name)
            writer.writerow([tile["split"], tile["image"].name, mask_name, tile["class"], int(tile["has_crack"]),
                             tile["dataset"], tile["group"], args.seed])
    with (args.output / "split_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Written: {args.output} (split_manifest.csv, split_summary.csv). The source is unchanged.")
    return 0


def _splits_per_group(tiles: list[dict]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for tile in tiles:
        result[tile["group"]].add(tile["split"])
    return result


if __name__ == "__main__":
    raise SystemExit(main())
