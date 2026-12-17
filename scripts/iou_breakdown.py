"""Why does one test IoU differ from another? Break a pooled test IoU down by tile type, origin and dataset.

    python scripts/iou_breakdown.py \
        --per-tile runs/final_combined512_20261216/eval/test_seed2_per_tile.csv \
        --manifest "E:/.../DRPUCNHETDATASET/COMBINED 512 split/split_manifest.csv" \
        --compare runs/per_tile_20261121/test_per_tile.csv

--per-tile   <split>_per_tile.csv of the model to explain (train_deepcrack.py evaluate --per-tile; columns name,
             tp, fp, fn, gt_pixels, ...). Pooled IoU = sum TP / sum (TP + FP + FN) over all tiles, so every dataset
             counts by its crack pixels and crack-free tiles add only false positives.
--manifest   split_manifest.csv of a grouped split (columns split, image, dataset, has_crack); names each tile's
             dataset and whether it has a crack. Without it the dataset is guessed from the file name
             (per_dataset.dataset_of) and crack-free tiles are those with gt_pixels == 0.
--compare    optional per-tile CSV of a second model / test set (e.g. the 16 Nov random-split run); its dataset is
             guessed from the file name. Prints the same tables for it and two counterfactuals: each model's
             IoU if its own/public data had the other test set's share of crack pixels.
--out        optional folder for the tables as CSV (breakdown_by_origin.csv, breakdown_by_dataset.csv, ...).

Own data = the drone survey sets (EH104, Pier 11, RAMA8 *, Towers); everything else is public.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from data import normalized_stem  # noqa: E402
from per_dataset import dataset_of  # noqa: E402

OWN_MANIFEST = {"EH104", "Pier 11", "RAMA8 EAST", "RAMA8 F3-F8", "RAMA8 WEST", "Towers"}


def key_of(name: str) -> str:
    return normalized_stem(Path(name))


def pooled(f: pd.DataFrame) -> dict:
    tp, fp, fn = int(f.tp.sum()), int(f.fp.sum()), int(f.fn.sum())
    return {"tiles": len(f), "iou": tp / max(1, tp + fp + fn), "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn), "tp": tp, "fp": fp, "fn": fn, "crack_px": int(f.gt_pixels.sum())}


def fmt(d: dict) -> str:
    return ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items())


def table(f: pd.DataFrame, key: str) -> pd.DataFrame:
    """Pooled scores per group, with each group's share of all crack pixels and of all false positives."""
    rows = []
    for group, g in f.groupby(key):
        r = pooled(g)
        r["crack_px_share_%"] = 100 * r["crack_px"] / max(1, f.gt_pixels.sum())
        r["fp_share_%"] = 100 * r["fp"] / max(1, f.fp.sum())
        rows.append({key: group, **r})
    return pd.DataFrame(rows).sort_values("iou").round(4)


def load(per_tile: Path, manifest: Path | None) -> pd.DataFrame:
    f = pd.read_csv(per_tile)
    f["key"] = f.name.map(key_of)
    if manifest is not None:
        m = pd.read_csv(manifest)
        split = f"{per_tile.stem.split('_')[0]}"
        if split in set(m.split):
            m = m[m.split == split]
        m = m.assign(key=m.image.map(key_of)).drop_duplicates("key")
        f = f.merge(m[["key", "dataset", "has_crack"]], on="key", how="left")
        missing = f.dataset.isna()
        if missing.any():
            sys.exit(f"{missing.sum()} tiles not in the manifest, e.g. {f[missing].name.head(3).tolist()}")
        f["origin"] = f.dataset.map(lambda d: "own" if d in OWN_MANIFEST else "public")
    else:
        guess = f.key.map(dataset_of)
        f["dataset"] = guess.map(lambda g: g[0])
        f["origin"] = guess.map(lambda g: "own" if g[1].startswith("own") else "public")
        f["has_crack"] = (f.gt_pixels > 0).astype(int)
    return f


def mix_iou(f: pd.DataFrame, weights: dict) -> float:
    """Pooled IoU if each origin kept its TP/FP/FN per crack pixel but had the given share of crack pixels."""
    tp = fp = fn = 0.0
    for origin, w in weights.items():
        g = f[f.origin == origin]
        if g.gt_pixels.sum() == 0:
            continue
        s = w / g.gt_pixels.sum()
        tp, fp, fn = tp + g.tp.sum() * s, fp + g.fp.sum() * s, fn + g.fn.sum() * s
    return tp / max(1e-9, tp + fp + fn)


def report(f: pd.DataFrame, title: str, out: Path | None, prefix: str) -> pd.DataFrame:
    crack, free = f[f.has_crack == 1], f[f.has_crack == 0]
    print(f"\n=== {title} ===")
    print("all tiles     ", fmt(pooled(f)))
    print("cracked only  ", fmt(pooled(crack)))
    if len(free):
        print(f"crack-free tiles: {len(free)}, {(free.fp > 0).sum()} with any FP; their FP pixels "
              f"{int(free.fp.sum())} = {100 * free.fp.sum() / max(1, f.fp.sum()):.1f} % of all FP")
    tables = {"by_origin": table(f, "origin"), "by_dataset": table(f, "dataset"),
              "by_origin_cracked": table(crack, "origin")}
    for name, t in tables.items():
        print(f"\n{name.replace('_', ' ')}\n{t.to_string(index=False)}")
        if out is not None:
            t.to_csv(out / f"{prefix}breakdown_{name}.csv", index=False)
    return crack


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-tile", type=Path, required=True)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.out is not None:
        a.out.mkdir(parents=True, exist_ok=True)

    f = load(a.per_tile, a.manifest)
    crack = report(f, str(a.per_tile), a.out, "")
    if a.compare is None:
        return

    t = load(a.compare, None)
    t_crack = report(t, f"compare: {a.compare}", a.out, "compare_")
    w = (f.groupby("origin").gt_pixels.sum() / f.gt_pixels.sum()).to_dict()
    wt = (t.groupby("origin").gt_pixels.sum() / t.gt_pixels.sum()).to_dict()
    print("\n=== counterfactual mix ===")
    print("crack-pixel share  main:", {k: round(v, 3) for k, v in w.items()},
          " compare:", {k: round(v, 3) for k, v in wt.items()})
    print(f"compare model at the main own/public mix: IoU {mix_iou(t, w):.4f} (actual {pooled(t)['iou']:.4f}; "
          f"cracked only {pooled(t_crack)['iou']:.4f})")
    print(f"main model (cracked tiles) at the compare mix: IoU {mix_iou(crack, wt):.4f} "
          f"(actual cracked only {pooled(crack)['iou']:.4f})")


if __name__ == "__main__":
    main()
