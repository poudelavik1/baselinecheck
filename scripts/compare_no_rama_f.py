"""DeepCrack trained with vs. without the RAMA8 face tiles F3-F8 (same validation set for both).

    python scripts/compare_no_rama_f.py                   # RUNS_ROOT from the environment / slurm/env.sh
    python scripts/compare_no_rama_f.py --runs-root <dir> --split val

Reads <RUNS_ROOT>/{benchmark,no_rama_f}/deepcrack/seed_<n>/eval/<split>_per_tile.csv (evaluate.py) and
history.csv, and writes to <RUNS_ROOT>/no_rama_f/comparison/:
  summary.csv      per run: best val IoU (training curve) and pooled IoU / F1 / precision / recall / AP
  groups.csv       pooled scores per tile group (RAMA8 F3-F8, other own tiles, public) per run, + mean/std
  per_dataset.csv  pooled IoU per dataset, mean of the seeds, both trainings side by side
  report.md        the tables above in short, with the differences
  comparison.png   IoU per tile group, mean +- std of the seeds
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

import metrics  # noqa: E402

# dataset of a tile from its file name (as in scripts/per_dataset.py)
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


TRAININGS = {"benchmark": "All training tiles", "no_rama_f": "Without RAMA8 F3-F8"}
RAMA_F = re.compile(r"^f[3-8]_r\d+_c\d+$", re.IGNORECASE)
GROUPS = ["All validation tiles", "RAMA8 F3-F8", "Other own tiles", "Public datasets"]
TOLERANCES = [2]


def group_of(name: str) -> str:
    if RAMA_F.search(name):
        return "RAMA8 F3-F8"
    return "Other own tiles" if dataset_of(name)[1] == OWN else "Public datasets"


def read_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key not in ("name", "group"):
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    pass
    return rows


def pooled(records: list[dict]) -> dict:
    tp, fp, fn = (sum(r[k] for r in records) for k in ("tp", "fp", "fn"))
    out = {"tiles": len(records), **metrics.scores(tp, fp, fn)}
    try:
        full = metrics.pooled_metrics(records, TOLERANCES)
        out.update({k: full[k] for k in full if k.startswith(("tol_", "false_alarm", "clean"))})
    except (KeyError, TypeError):
        pass
    return out


def best_val_iou(run: Path) -> float:
    history = run / "history.csv"
    if not history.exists():
        return math.nan
    frame = pd.read_csv(history)
    column = next((c for c in ("val_iou", "val/iou", "iou_val") if c in frame), None)
    return float(frame[column].max()) if column else math.nan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", default=os.environ.get("RUNS_ROOT"))
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    if not args.runs_root:
        raise SystemExit("Set --runs-root or RUNS_ROOT")
    runs_root = Path(args.runs_root)
    out = runs_root / "no_rama_f" / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    summary, group_rows, dataset_rows = [], [], []
    for protocol, label in TRAININGS.items():
        for seed in args.seeds:
            run = runs_root / protocol / "deepcrack" / f"seed_{seed}"
            per_tile = run / "eval" / f"{args.split}_per_tile.csv"
            if not per_tile.exists():
                print(f"[missing] {per_tile}")
                continue
            records = read_records(per_tile)
            metrics_json = json.loads((run / "eval" / f"{args.split}_metrics.json").read_text(encoding="utf-8"))
            overall = pooled(records)
            summary.append({"training": label, "seed": seed, "finished": (run / "FINISHED").exists(),
                            "best_val_iou_curve": best_val_iou(run), "threshold": metrics_json.get("threshold"),
                            "ap": metrics_json.get("ap"), **{k: overall[k] for k in ("iou", "f1", "precision", "recall")}})
            for group in GROUPS:
                subset = records if group == GROUPS[0] else [r for r in records if group_of(r["name"]) == group]
                if subset:
                    group_rows.append({"training": label, "seed": seed, "group": group, **pooled(subset)})
            by_dataset: dict[str, list[dict]] = {}
            for r in records:
                name = "RAMA8 F3-F8" if RAMA_F.search(r["name"]) else dataset_of(r["name"])[0]
                by_dataset.setdefault(name, []).append(r)
            for name, subset in by_dataset.items():
                dataset_rows.append({"training": label, "seed": seed, "dataset": name, **pooled(subset)})

    if not summary:
        raise SystemExit("No evaluated runs found: run evaluate.py --split val first")
    summary_df, groups_df, datasets_df = pd.DataFrame(summary), pd.DataFrame(group_rows), pd.DataFrame(dataset_rows)
    summary_df.round(4).to_csv(out / "summary.csv", index=False)

    cols = [c for c in ["iou", "f1", "precision", "recall", "tol_f1_2", "tol_precision_2", "tol_recall_2"] if c in groups_df]
    stats = groups_df.groupby(["group", "training"])[cols].agg(["mean", "std"])
    stats.columns = [f"{a}_{b}" for a, b in stats.columns]
    stats = stats.reset_index()
    stats.round(4).to_csv(out / "groups.csv", index=False)
    per_dataset = datasets_df.groupby(["dataset", "training"]).agg(tiles=("tiles", "first"), iou=("iou", "mean")).reset_index()
    wide = per_dataset.pivot(index="dataset", columns="training", values="iou")
    wide.insert(0, "tiles", per_dataset.groupby("dataset")["tiles"].first())
    labels = list(TRAININGS.values())
    if all(label in wide for label in labels):
        wide["difference"] = wide[labels[1]] - wide[labels[0]]
    wide.sort_values("tiles", ascending=False).round(4).to_csv(out / "per_dataset.csv")

    # report
    lines = [f"# DeepCrack: all training tiles vs. without RAMA8 F3-F8 ({args.split})", "",
             "Same model, recipe and validation set; only the RAMA8 face tiles F3-F8 are left out of training "
             "(about 6,600 of 22,938 training tiles). Scores are pooled over tiles at the threshold chosen on val; "
             "mean +- std over the seeds.", "", "## Per tile group", "",
             "| Tile group | Tiles | " + " | ".join(f"{l} IoU" for l in labels) + " | Difference |",
             "|---|---|" + "---|" * len(labels) + "---|"]
    for group in GROUPS:
        rows = stats[stats.group == group].set_index("training")
        if rows.empty:
            continue
        tiles = int(groups_df[groups_df.group == group]["tiles"].iloc[0])
        cells = [f"{rows.loc[l, 'iou_mean']:.3f} +- {0 if math.isnan(rows.loc[l, 'iou_std']) else rows.loc[l, 'iou_std']:.3f}"
                 if l in rows.index else "-" for l in labels]
        diff = (f"{rows.loc[labels[1], 'iou_mean'] - rows.loc[labels[0], 'iou_mean']:+.3f}"
                if all(l in rows.index for l in labels) else "-")
        lines.append(f"| {group} | {tiles} | " + " | ".join(cells) + f" | {diff} |")
    try:
        per_run = summary_df.round(4).to_markdown(index=False)
    except ImportError:   # to_markdown needs tabulate
        per_run = "\n".join(["```", summary_df.round(4).to_string(index=False), "```"])
    lines += ["", "## Per run", "", per_run, "",
              "Per dataset: per_dataset.csv. Group F1 / precision / recall: groups.csv."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.8))
        width, colors = 0.38, ["#2F5597", "#C55A11"]
        shown = [g for g in GROUPS if g in set(stats.group)]
        for i, label in enumerate(labels):
            part = stats[stats.training == label].set_index("group").reindex(shown)
            xs = [k + (i - 0.5) * width for k in range(len(shown))]
            ax.bar(xs, part.iou_mean, width, yerr=part.iou_std.fillna(0), capsize=4, color=colors[i], label=label)
            for x, v in zip(xs, part.iou_mean):
                if not math.isnan(v):
                    ax.text(x, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(shown)), shown)
        ax.set_ylabel("Validation IoU (mean ± std of the runs)")
        ax.set_title("DeepCrack trained with and without the RAMA8 F3-F8 tiles")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "comparison.png", dpi=200)
    except ImportError:
        pass
    print("\n".join(lines))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
