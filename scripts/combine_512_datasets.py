"""Combine the resized public dataset (public dataset_512) with the own 512 tiles (DATASET 512).

Output layout (same as DATASET 512):
    <out>/cracked/{images,masks}
    <out>/uncracked/{images,masks}
    <out>/index.csv   file,class,dataset,source,original_file,x,y,size,crack_pixels

- Sources are only read; files are copied, nothing is moved or deleted.
- Public tiles are put in cracked/uncracked by their mask (any pixel > 0 = cracked).
- All images are written as .png (public .jpg images are decoded once and saved as png),
  masks are binarised to 0/255.
- DATASET 512/_to_delete and image files without a mask are skipped (listed in skipped.csv).

Usage:
    python scripts/combine_512_datasets.py --public "<...>/public dataset_512" --own "<...>/DATASET 512" --out "<...>/COMBINED 512"
"""
import argparse
import csv
import os
import shutil
import sys

import numpy as np
from PIL import Image


def binarise(mask_path):
    a = np.array(Image.open(mask_path).convert("L"))
    return (a > 127).astype(np.uint8) * 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True)
    ap.add_argument("--own", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if os.path.exists(args.out) and os.listdir(args.out):
        sys.exit(f"output folder is not empty: {args.out}")
    for cls in ("cracked", "uncracked"):
        for sub in ("images", "masks"):
            os.makedirs(os.path.join(args.out, cls, sub), exist_ok=True)

    rows, skipped, seen = [], [], set()

    def add(img_path, mask_path, name, dataset, source, original, x="", y="", cls=None):
        if name in seen:
            sys.exit(f"name collision: {name}")
        seen.add(name)
        m = binarise(mask_path)
        n = int((m > 0).sum())
        if cls is None:
            cls = "cracked" if n > 0 else "uncracked"
        im = Image.open(img_path)
        if im.size != m.shape[::-1]:
            skipped.append((img_path, f"size mismatch image {im.size} mask {m.shape[::-1]}"))
            seen.discard(name)
            return
        dst_img = os.path.join(args.out, cls, "images", name)
        if img_path.lower().endswith(".png"):
            shutil.copy2(img_path, dst_img)
        else:
            im.convert("RGB").save(dst_img)
        Image.fromarray(m).save(os.path.join(args.out, cls, "masks", name))
        rows.append([name, cls, dataset, source, original, x, y, im.size[0], n])

    # public dataset (resized + padded to 512, renamed public_dataset_XXXX)
    orig = {}
    rm = os.path.join(args.public, "rename_map.csv")
    if os.path.exists(rm):
        with open(rm, newline="") as f:
            for r in csv.DictReader(f):
                orig[os.path.splitext(r["new_image"])[0]] = r["original_image"]
    pi, pm = os.path.join(args.public, "images"), os.path.join(args.public, "masks")
    masks = {os.path.splitext(f)[0]: f for f in os.listdir(pm)}
    for f in sorted(os.listdir(pi)):
        stem = os.path.splitext(f)[0]
        if stem not in masks:
            skipped.append((os.path.join(pi, f), "no mask"))
            continue
        add(os.path.join(pi, f), os.path.join(pm, masks[stem]), stem + ".png",
            "public", "public_dataset", orig.get(stem, f))

    # own tiles (keep their cracked/uncracked class and index.csv info)
    info = {}
    idx = os.path.join(args.own, "index.csv")
    if os.path.exists(idx):
        with open(idx, newline="") as f:
            for r in csv.DictReader(f):
                info[r["file"]] = r
    for cls in ("cracked", "uncracked"):
        oi, om = os.path.join(args.own, cls, "images"), os.path.join(args.own, cls, "masks")
        masks = {os.path.splitext(f)[0]: f for f in os.listdir(om)}
        for f in sorted(os.listdir(oi)):
            stem = os.path.splitext(f)[0]
            if stem not in masks:
                skipped.append((os.path.join(oi, f), "no mask"))
                continue
            r = info.get(stem + ".png", {})
            add(os.path.join(oi, f), os.path.join(om, masks[stem]), stem + ".png",
                "own", r.get("source", stem.rsplit("_x", 1)[0]), f, r.get("x", ""), r.get("y", ""), cls=cls)

    with open(os.path.join(args.out, "index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "dataset", "source", "original_file", "x", "y", "size", "crack_pixels"])
        w.writerows(rows)
    with open(os.path.join(args.out, "skipped.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "reason"])
        w.writerows(skipped)

    from collections import Counter
    c = Counter((r[2], r[1]) for r in rows)
    for k in sorted(c):
        print(f"{k[0]:7s} {k[1]:10s} {c[k]}")
    print(f"total {len(rows)}, skipped {len(skipped)} (see skipped.csv)")


if __name__ == "__main__":
    main()
