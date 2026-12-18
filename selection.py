"""Detailed results for choosing the baseline model, written by make_report.py.

They need the split manifest of the dataset (split_manifest.csv from scripts/split_dataset.py),
which names, for every tile, its dataset and its group: the photo, or the 8 x 8-tile face block,
it was cut from. Without the manifest these tables are skipped.

  <split>_iou_by_dataset        pooled IoU per dataset, with "Own surveys" and "Public" rows
                                (mean ± std over seeds): where each model works, and where it fails
  <split>_false_alarm_by_dataset  % of crack-free tiles with a false crack, per dataset
  significance_<split>_groups   best model vs each other: Wilcoxon signed-rank on per-GROUP IoU,
                                Holm-corrected. Tiles of one photo are not independent, so the
                                per-tile test (n ~ 2,900) finds "significant" gaps far too easily;
                                per group (n ~ 400) is the honest unit.
  selection_<split>             one row per model: every selection criterion with its rank, and
                                the mean rank (accuracy, thin cracks, own data, false alarms, cost)
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

import results as res
from data import normalized_stem

# own drone surveys: <face>_r####_c#### (split_v3) or <face>_x#####_y##### (Combined 512, pixel offsets)
OWN_TILE = re.compile(r"^.+?_(r\d+_c\d+|x\d+_y\d+)$", re.IGNORECASE)
OWN, PUBLIC = "Own surveys", "Public"


def load_manifest(data_root: Path | None) -> dict[str, dict[str, str]] | None:
    path = Path(data_root) / "split_manifest.csv" if data_root else None
    if path is None or not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "dataset" not in rows[0]:
        return None   # manifest of the old random split: no dataset / group columns
    return {normalized_stem(Path(r["image"])): {"dataset": r["dataset"], "group": r["group"]} for r in rows}


def tile_frame(results: res.Results, split: str, manifest: dict[str, dict[str, str]]) -> pd.DataFrame:
    frames = []
    for run in results.runs:
        if split in run.per_tile:
            frame = run.per_tile[split][["name", "height", "width", "tp", "fp", "fn"]].copy()
            frame["model"], frame["seed"] = run.model, run.seed
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    tiles = pd.concat(frames, ignore_index=True)
    info = tiles["name"].map(manifest)
    tiles["dataset"] = [i["dataset"] if isinstance(i, dict) else "unknown" for i in info]
    tiles["group"] = [i["group"] if isinstance(i, dict) else n for i, n in zip(info, tiles["name"])]
    tiles["origin"] = [OWN if OWN_TILE.match(n) else PUBLIC for n in tiles["name"]]
    tiles["clean"] = (tiles["tp"] + tiles["fn"]) == 0
    tiles["alarm"] = tiles["clean"] & (tiles["fp"] > 0.001 * tiles["height"] * tiles["width"])
    return tiles


def _pooled_iou(frame: pd.DataFrame) -> float:
    tp, fp, fn = frame["tp"].sum(), frame["fp"].sum(), frame["fn"].sum()
    return float(tp / (tp + fp + fn)) if tp + fp + fn > 0 else float("nan")


def _mean_std(values: list[float]) -> str:
    values = [v for v in values if np.isfinite(v)]
    if not values:
        return "-"
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


def per_dataset(tiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(IoU table, false-alarm table, numeric mean IoU per model x area) with datasets as columns."""
    areas = [(OWN, tiles["origin"] == OWN), (PUBLIC, tiles["origin"] == PUBLIC)]
    areas += [(d, tiles["dataset"] == d) for d in sorted(tiles["dataset"].unique())]
    iou_rows, alarm_rows, numeric = [], [], {}
    for model in tiles["model"].unique():
        mine = tiles[tiles["model"] == model]
        label = res.info(model)["label"]
        iou_row, alarm_row, numeric[model] = {"Model": label}, {"Model": label}, {}
        for area, mask in areas:
            part = mine[mask[mine.index]]
            per_seed = [_pooled_iou(s) for _, s in part.groupby("seed")]
            iou_row[area] = _mean_std(per_seed)
            numeric[model][area] = float(np.nanmean(per_seed)) if per_seed and np.isfinite(per_seed).any() else np.nan
            clean = part[part["clean"]]
            if len(clean):
                alarm_row[area] = _mean_std([100 * s["alarm"].mean() for _, s in clean.groupby("seed")])
        iou_rows.append(iou_row)
        alarm_rows.append(alarm_row)
    counts = {"Model": "(tiles: cracked / crack-free)"}
    one_run = tiles[(tiles["model"] == tiles["model"].iloc[0]) & (tiles["seed"] == tiles["seed"].iloc[0])]
    for area, mask in areas:
        part = one_run[mask[one_run.index]]
        counts[area] = f"{int((~part['clean']).sum())} / {int(part['clean'].sum())}"
    iou = pd.DataFrame([counts] + iou_rows)
    alarm = pd.DataFrame(alarm_rows).dropna(axis=1, how="all")
    return iou, alarm, pd.DataFrame(numeric).T


def group_significance(tiles: pd.DataFrame, best: str) -> pd.DataFrame:
    """Best vs each model: Wilcoxon on pooled IoU per group (groups with a crack; mean over seeds)."""
    from scipy.stats import wilcoxon

    sums = tiles.groupby(["model", "seed", "group"])[["tp", "fp", "fn"]].sum()
    sums = sums[(sums["tp"] + sums["fn"]) > 0]
    sums["iou"] = sums["tp"] / (sums["tp"] + sums["fp"] + sums["fn"])
    per_group = sums["iou"].groupby(["model", "group"]).mean().unstack("model").dropna()
    rows = []
    for model in per_group.columns:
        if model == best:
            continue
        diff = per_group[best] - per_group[model]
        p = float(wilcoxon(per_group[best], per_group[model]).pvalue) if len(diff) >= 6 and not np.allclose(diff, 0) \
            else float("nan")
        rows.append({"best": res.info(best)["label"], "other": res.info(model)["label"], "other_name": model,
                     "n_groups": len(diff), "groups_best_wins_%": round(100 * float((diff > 0).mean()), 1),
                     "median_diff_iou": round(float(diff.median()), 4), "p_value": p})
    table = pd.DataFrame(rows)
    if len(table):   # Holm step-down over the comparisons with the best model
        order = table["p_value"].fillna(1).sort_values().index
        adjusted, running = {}, 0.0
        for rank, index in enumerate(order):
            running = max(running, min(1.0, (len(order) - rank) * float(table.loc[index, "p_value"])
                                       if np.isfinite(table.loc[index, "p_value"]) else 1.0))
            adjusted[index] = running
        table["p_holm"] = pd.Series(adjusted)
        table["significant (Holm p<0.05)"] = table["p_holm"] < 0.05
    return table


def selection_table(summary: pd.DataFrame, by_area: pd.DataFrame) -> pd.DataFrame:
    """Every criterion of the choice with its rank (1 = best); mean rank over the criteria."""
    frame = summary.set_index("model")
    criteria = {   # column -> (values, higher is better)
        "IoU": (frame["iou"], True),
        "Tol-F1@2px": (frame["tol_f1_2"], True),
        "clDice": (frame["cldice"], True),
    }
    if "cracked_iou" in frame and frame["cracked_iou"].notna().any():
        criteria["IoU cracked tiles"] = (frame["cracked_iou"], True)
    if OWN in by_area:
        criteria["IoU own surveys"] = (by_area[OWN].reindex(frame.index), True)
        criteria["IoU public"] = (by_area[PUBLIC].reindex(frame.index), True)
    if "clean_false_alarm_rate" in frame and frame["clean_false_alarm_rate"].notna().any():
        criteria["False alarm %"] = (100 * frame["clean_false_alarm_rate"], False)
    criteria["Time (ms)"] = (frame["time_ms"], False)
    criteria["Params (M)"] = (frame["params_m"], False)
    table = pd.DataFrame({"Model": frame["label"]})
    ranks = []
    for name, (values, higher) in criteria.items():
        table[name] = values.round(4 if values.abs().max() <= 1 else 1)
        rank = values.rank(ascending=not higher, method="min")
        table[f"rank {name}"] = rank.astype("Int64")
        ranks.append(rank)
    accuracy = [r for n, r in zip(criteria, ranks) if n not in ("Time (ms)", "Params (M)")]
    table["mean rank (accuracy)"] = pd.concat(accuracy, axis=1).mean(axis=1).round(2)
    table["mean rank (all)"] = pd.concat(ranks, axis=1).mean(axis=1).round(2)
    return table.sort_values(["mean rank (accuracy)", "rank IoU"]).reset_index(drop=True)


def write_selection(results: res.Results, summary: pd.DataFrame, split: str, data_root: Path | None, tables: Path,
                    write_table) -> list[str]:
    """Write the tables of this module for one split; return report lines."""
    manifest = load_manifest(data_root)
    if manifest is None:
        return [f"\n(per-dataset / per-group tables skipped: no split_manifest.csv with dataset + group columns "
                f"under {data_root})"]
    tiles = tile_frame(results, split, manifest)
    if tiles.empty:
        return []
    lines = []
    iou, alarm, by_area = per_dataset(tiles)
    write_table(iou, tables, f"{split}_iou_by_dataset",
                f"Pooled {split} IoU per dataset (mean ± std over seeds); first row: tiles with / without a crack.")
    if len(alarm.columns) > 1:
        write_table(alarm, tables, f"{split}_false_alarm_by_dataset",
                    f"Share (%) of crack-free {split} tiles where the model predicts a crack (> 0.1 % of the tile).")
    lines.append(f"\n{split.upper()} IoU BY DATASET (pooled; mean ± std over seeds)")
    lines.append(iou.to_string(index=False))

    selection = selection_table(summary, by_area)
    write_table(selection, tables, f"selection_{split}",
                f"Selection criteria on {split}, rank 1 = best; mean rank over the accuracy criteria and over all.")
    lines.append(f"\nSELECTION CRITERIA ({split}; rank 1 = best)")
    lines.append(selection.to_string(index=False))

    best = summary.sort_values("iou", ascending=False).iloc[0]["model"]
    significance = group_significance(tiles, best)
    if len(significance):
        write_table(significance.drop(columns=["other_name"]), tables, f"significance_{split}_groups",
                    f"Wilcoxon signed-rank on per-group {split} IoU (photo / face block), best model vs each, "
                    "Holm-corrected.")
        lines.append(f"\nWILCOXON ON PER-GROUP {split.upper()} IoU, Holm-corrected (the unit of independence "
                     "is the photo / face block, not the tile)")
        lines.append(significance.drop(columns=["other_name"]).to_string(index=False))
        tied = significance[~significance["significant (Holm p<0.05)"]]["other"].tolist()
        lines.append(f"Not distinguishable from {res.info(best)['label']} at group level: "
                     f"{', '.join(tied) if tied else 'none'}.")
    return lines
