"""Contact sheet of tiles: image | label (red) | final-model prediction (green) | both (yellow = agree).

    python scripts/label_check_sheet.py --tiles runs/per_tile_20261121/tiles_to_check.csv --data DATASETS/split_80_10_10
        --checkpoint .../seed_0/best.pt --dataset "RAMA8 faces F3-F8" --count 8 --out sheet.png

Takes the worst tiles of one dataset (lowest IoU among tiles with a sizeable labelled crack) from
tiles_to_check.csv, so the crack maps that disagree with the image can be looked at before mapping them again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiles", required=True)
    parser.add_argument("--data", required=True, help="split folder with train/val/test images and masks")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--code", default=str(Path(__file__).resolve().parents[2] / "deepcrackfinal"))
    parser.add_argument("--dataset", help="the worst tiles of this dataset (or pass --names)")
    parser.add_argument("--names", nargs="+", help="these tiles (names as in tiles_to_check.csv), any dataset")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--min-crack", type=int, default=500, help="labelled crack pixels a tile needs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    sys.path.insert(0, args.code)
    import train_deepcrack as dc

    tiles = pd.read_csv(args.tiles)
    if args.names:
        chosen = tiles[tiles.name.isin([name.lower() for name in args.names])]
        args.dataset = ", ".join(sorted(set(chosen.dataset)))
    elif args.dataset:
        chosen = tiles[(tiles.dataset == args.dataset) & (tiles.gt_pixels >= args.min_crack)]
        chosen = chosen.sort_values("iou").head(args.count)
    else:
        raise SystemExit("Pass --dataset or --names")
    if chosen.empty:
        raise SystemExit("No such tiles in " + args.tiles)
    pairs = {}
    for split in ("train", "val", "test"):
        pairs.update({name: (image, mask) for name, image, mask in dc.pairs_in(Path(args.data) / split)})
    model, recipe, threshold = dc.load_checkpoint(args.checkpoint, torch.device("cpu"))
    rows = []
    for row in chosen.itertuples():
        image, mask = dc.read_pair(*pairs[row.name])
        probability = dc.predict_probability(model, dc.to_tensors(image).unsqueeze(0), recipe, False)[0, 0].numpy()
        pred = probability >= threshold
        label = mask.astype(bool)

        def paint(base, where, color):
            out = base.copy()
            out[where] = color
            return out

        both = image.copy()
        both[label & ~pred] = (255, 0, 0)
        both[pred & ~label] = (0, 255, 0)
        both[label & pred] = (255, 255, 0)
        panels = [image, paint(image, label, (255, 0, 0)), paint(image, pred, (0, 255, 0)), both]
        size = 256
        panels = [cv2.resize(p, (size, size), interpolation=cv2.INTER_NEAREST) for p in panels]
        strip = np.concatenate([np.pad(p, ((4, 4), (4, 4), (0, 0)), constant_values=255) for p in panels], 1)
        caption = np.full((22, strip.shape[1], 3), 255, np.uint8)
        cv2.putText(caption, f"{row.name} ({row.split})  IoU {row.iou:.2f}  label {int(row.gt_pixels)} px  "
                    f"pred {int(row.pred_pixels)} px", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        rows.append(np.concatenate([caption, strip], 0))
    header = np.full((26, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(header, f"{args.dataset}: image | label (red) | prediction (green) | both (yellow = agree)",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    sheet = np.concatenate([header, *rows], 0)
    cv2.imwrite(args.out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"{len(rows)} tiles -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
