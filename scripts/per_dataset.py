"""Which datasets of the mixed crack dataset does the final model do well or badly on?

    python scripts/per_dataset.py --per-tile runs/per_tile_20261121 --datasets E:/.../crackdetection/DATASETS

Reads <split>_per_tile.csv (train_deepcrack.py evaluate --per-tile) of the final model, names the dataset of
every tile from its file name, and writes to the --per-tile folder:
  per_dataset.csv     pooled IoU / F1 / precision / recall / F1 at 2 px per dataset; held-out (val + test) and train
  tiles_to_check.csv  every tile with its dataset, split, scores and original image path, worst first:
                      the tiles where the model and the label disagree most (candidates to map again)
Held-out tiles (val + test) give the fair ranking; train tiles were learned, so a train tile that still scores
low is a strong hint that its label (crack map) does not match the image.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd

OWN = "own (bridge / tower drone survey)"
PUBLIC = "public"
# (dataset, origin, file-name pattern) in matching order
DATASETS = [
    ("CRACK500", PUBLIC, r"^crack500_"),
    ("Rissbilder (Florian)", PUBLIC, r"^rissbilder"),
    ("Volker", PUBLIC, r"^volker_"),
    ("GAPS384", PUBLIC, r"^gaps384_"),
    ("CrackTree200", PUBLIC, r"^cracktree"),
    ("CFD", PUBLIC, r"^cfd_"),
    ("Eugen Muller", PUBLIC, r"^eugen"),
    ("Sylvie Chambon", PUBLIC, r"^sylvie"),
    ("NCCD-PF", PUBLIC, r"^image_\d+$"),
    ("SUT-Crack", PUBLIC, r"^sut_"),
    ("DeepCrack (Liu 2019)", PUBLIC, r"^(\d+-\d+|\d+|img_?\d+(-\d+)?|7q3a\d+-\d+)$"),
    ("numbered PNG tiles (1_034.png style)", PUBLIC + "?", r"^\d+_\d+$"),
    ("EH104", OWN, r"^eh104_"),
    ("RAMA8 faces F3-F8", OWN, r"^f\d_r\d+_c\d+$"),
    ("RAMA8 west face", OWN, r"^rama8_west"),
    ("RAMA8 east face", OWN, r"^rama8_east"),
    ("Towers 01-06", OWN, r"^0\d_[ew]tower"),
    ("type_a_front", OWN, r"^type_a_front"),
]
PATTERNS = [(name, origin, re.compile(pattern, re.IGNORECASE)) for name, origin, pattern in DATASETS]


def dataset_of(name: str) -> tuple[str, str]:
    for dataset, origin, pattern in PATTERNS:
        if pattern.search(name):
            return dataset, origin
    return "other", "?"


def sub_source(name: str, dataset: str) -> str:
    """Finer group inside our own datasets: the face / photo the tile was cut from."""
    match = re.match(r"^(?P<source>.*?)[_\-]r\d+[_\-]c\d+$", name, re.IGNORECASE)
    return match.group("source") if match and dataset != "EH104" else dataset


def pooled(frame: pd.DataFrame) -> dict[str, float]:
    tp, fp, fn = frame.tp.sum(), frame.fp.sum(), frame.fn.sum()
    pred, gt, pred_hit, gt_hit = frame.pred_pixels.sum(), frame.gt_pixels.sum(), frame.pred_hit.sum(), frame.gt_hit.sum()
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    tol_p, tol_r = pred_hit / max(1, pred), gt_hit / max(1, gt)
    return {"tiles": len(frame), "crack_%": 100 * gt / max(1, frame.pixels.sum()),
            "iou": tp / max(1, tp + fp + fn), "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "precision": precision, "recall": recall,
            "f1_2px": 2 * tol_p * tol_r / max(1e-12, tol_p + tol_r),
            "tiles_iou_below_0.3": int(((frame.iou < 0.3) & (frame.gt_pixels > 0)).sum())}


def image_paths(root: Path, names: set[str]) -> dict[str, str]:
    """Original image file of each tile (first match outside the split and the merged folder)."""
    found: dict[str, str] = {}
    skip = {"split_80_10_10", "asawhole"}
    for top in sorted(os.listdir(root)):
        if top in skip or not (root / top).is_dir():
            continue
        for dirpath, _, files in os.walk(root / top):
            if "mask" in dirpath.lower():
                continue
            for file in files:
                stem = file.rsplit(".", 1)[0]
                if stem.lower() in names and stem.lower() not in found:
                    found[stem.lower()] = str(Path(dirpath) / file)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-tile", required=True, help="folder with train/val/test_per_tile.csv")
    parser.add_argument("--datasets", help="DATASETS folder, to add the original image path of each tile")
    args = parser.parse_args()
    folder = Path(args.per_tile)
    tiles = pd.concat([pd.read_csv(folder / f"{split}_per_tile.csv").assign(split=split)
                       for split in ("train", "val", "test") if (folder / f"{split}_per_tile.csv").exists()])
    tiles[["dataset", "origin"]] = [dataset_of(n) for n in tiles.name]
    tiles["source"] = [sub_source(n, d) for n, d in zip(tiles.name, tiles.dataset)]

    rows = []
    for (dataset, origin), group in tiles.groupby(["dataset", "origin"]):
        held = group[group.split != "train"]
        row = {"dataset": dataset, "origin": origin}
        row.update({f"heldout_{k}": v for k, v in pooled(held).items()} if len(held) else {})
        row.update({f"train_{k}": v for k, v in pooled(group[group.split == "train"]).items()})
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("heldout_iou")
    table.round(4).to_csv(folder / "per_dataset.csv", index=False)

    sources = []
    for (dataset, source), group in tiles[tiles.origin == OWN].groupby(["dataset", "source"]):
        held = group[group.split != "train"]
        sources.append({"dataset": dataset, "source": source, **{f"heldout_{k}": v for k, v in pooled(held).items()},
                        "train_iou": pooled(group[group.split == "train"])["iou"]})
    pd.DataFrame(sources).sort_values("heldout_iou").round(4).to_csv(folder / "per_own_source.csv", index=False)

    # Tiles to check: crack in the label or in the prediction, worst IoU first (train tiles are learned: low = suspect)
    check = tiles[(tiles.gt_pixels > 0) | (tiles.pred_pixels > 0)].copy()
    check["f1"] = 2 * check.tp / (2 * check.tp + check.fp + check.fn).clip(lower=1)
    check["missed_crack_px"], check["extra_crack_px"] = check.fn, check.fp
    # A label of a few pixels is usually the end of a crack cut by the tile border (it continues in the next
    # tile): IoU 0 there says nothing about the crack map, so these tiles go to the end of the list.
    check["small_label"] = (check.gt_pixels > 0) & (check.gt_pixels < 100)
    if args.datasets:
        paths = image_paths(Path(args.datasets), set(check.name.str.lower()))
        check["original_image"] = check.name.str.lower().map(paths).fillna("")
    columns = ["name", "dataset", "origin", "source", "split", "iou", "f1", "gt_pixels", "pred_pixels",
               "missed_crack_px", "extra_crack_px", "small_label"] + (["original_image"] if args.datasets else [])
    check.sort_values(["small_label", "iou", "gt_pixels"], ascending=[True, True, False])[columns].round(4).to_csv(
        folder / "tiles_to_check.csv", index=False)

    shown = table[["dataset", "origin", "heldout_tiles", "heldout_crack_%", "heldout_iou", "heldout_f1",
                   "heldout_precision", "heldout_recall", "heldout_f1_2px", "train_iou"]]
    print(shown.round(3).to_string(index=False))
    print(f"\nwritten: {folder / 'per_dataset.csv'}, {folder / 'per_own_source.csv'}, {folder / 'tiles_to_check.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
