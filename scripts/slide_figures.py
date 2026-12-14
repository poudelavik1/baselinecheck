"""Slide figures (16:9, large text) of the benchmark training so far, from the history.csv files only.

    python scripts/slide_figures.py --runs runs/v3_20261206/benchmark --out report/figures/slides_v3_20261206

A model counts as complete when all its seeds have FINISHED; runs still training are shown separately.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.registry import REGISTRY, family_label  # noqa: E402

FAMILY_COLORS = {"CNN": "#0072B2", "Transformer": "#E69F00", "Mamba": "#009E73", "crack-specific": "#D55E00",
                 "my-existing": "#CC79A7", "auto-configured": "#777777"}
SIZE = (13.33, 7.5)
# Label offsets (points) in the accuracy-vs-time scatter where neighbours would overlap.
LABEL_OFFSETS = {"unet_r50": (-12, 8), "upernet_convnext_t": (6, 10), "segformer_b2": (9, 2),
                 "unet_effb4": (9, -10), "hairline_unet": (9, -6), "unet_r34_scse": (-12, -6),
                 "unet_convnext_t": (8, -16)}


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 20, "axes.titleweight": "bold",
        "axes.labelsize": 16, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
        "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.3, "pdf.fonttype": 42,
    })


def load(root: Path) -> tuple[pd.DataFrame, dict[tuple[str, int], pd.DataFrame]]:
    rows, histories = [], {}
    for path in sorted(root.glob("*/seed_*/history.csv")):
        model, seed = path.parent.parent.name, int(path.parent.name.split("_")[1])
        history = pd.read_csv(path)
        if history.empty or model not in REGISTRY:
            continue
        histories[(model, seed)] = history
        best = history.loc[history["val_iou"].idxmax()]
        rows.append({"model": model, "seed": seed, "finished": (path.parent / "FINISHED").exists(),
                     "best_iou": best["val_iou"], "best_f1": best["val_f1"], "best_epoch": int(best["epoch"]),
                     "epochs": int(history["epoch"].max()), "min_per_epoch": history["seconds"].median() / 60})
    return pd.DataFrame(rows), histories


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    done = runs[runs["finished"]]
    summary = done.groupby("model").agg(mean=("best_iou", "mean"), std=("best_iou", "std"), n=("seed", "count"),
                                        f1=("best_f1", "mean"), min_per_epoch=("min_per_epoch", "mean"))
    summary["label"] = [REGISTRY[m].label for m in summary.index]
    summary["family"] = [REGISTRY[m].family for m in summary.index]
    return summary.sort_values("mean", ascending=False)


def save(figure: plt.Figure, out: Path, name: str) -> None:
    figure.savefig(out / f"{name}.png", bbox_inches="tight")
    figure.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)
    print(out / f"{name}.png")


def family_legend(axis: plt.Axes, families: list[str], **kwargs) -> None:
    handles = [Patch(color=FAMILY_COLORS[f], label=family_label(f)) for f in families]
    axis.legend(handles=handles, frameon=False, **kwargs)


def fig_ranking(summary: pd.DataFrame, runs: pd.DataFrame, out: Path, note: str) -> None:
    table = summary.iloc[::-1]
    figure, axis = plt.subplots(figsize=SIZE)
    y = np.arange(len(table))
    colors = [FAMILY_COLORS[f] for f in table["family"]]
    axis.barh(y, table["mean"], xerr=table["std"], color=colors, alpha=0.85, height=0.7,
              error_kw={"elinewidth": 1.2, "capsize": 3, "ecolor": "#333333"})
    for i, model in enumerate(table.index):
        axis.text(table["mean"].iloc[i] + table["std"].fillna(0).iloc[i] + 0.004, i, f"{table['mean'].iloc[i]:.3f}",
                  va="center", fontsize=12)
    labels = list(table["label"])
    axis.set_yticks(y, labels)
    axis.get_yticklabels()[-1].set_fontweight("bold")
    low = max(0.0, np.floor((table["mean"].min() - 0.05) * 20) / 20)
    axis.set_xlim(low, table["mean"].max() + 0.04)
    axis.set_xlabel("Best validation IoU (mean ± std of 3 training runs)")
    axis.set_title(f"Baseline benchmark: {len(table)} models ranked")
    axis.grid(axis="y", visible=False)
    family_legend(axis, [f for f in FAMILY_COLORS if f in set(table["family"])], loc="lower right")
    figure.text(0.01, -0.02, note, fontsize=11, color="#555555")
    save(figure, out, "01_ranking_val_iou")


def mean_curve(histories: dict, model: str, column: str) -> pd.Series:
    curves = [h.set_index("epoch")[column] for (m, _), h in histories.items() if m == model]
    return pd.concat(curves, axis=1).mean(axis=1)


def fig_curves(summary: pd.DataFrame, histories: dict, out: Path, top: int = 6) -> None:
    models = list(summary.index[:top])
    cmap = plt.get_cmap("tab10")
    figure, axis = plt.subplots(figsize=SIZE)
    for i, model in enumerate(models):
        curve = mean_curve(histories, model, "val_iou").rolling(3, min_periods=1).mean()
        bold = i == 0
        axis.plot(curve.index, curve.values, lw=3.2 if bold else 2.0, color=cmap(i),
                  label=f"{summary.loc[model, 'label']}  ({summary.loc[model, 'mean']:.3f})", zorder=3 if bold else 2)
    axis.axvline(30, color="#888888", ls="--", lw=1)
    axis.text(30.5, axis.get_ylim()[0] + 0.005, "min. 30 epochs", color="#666666", fontsize=12)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation IoU (average of 3 runs, smoothed)")
    axis.set_title(f"Validation IoU during training: top {top} models")
    axis.set_xlim(1, 80)
    axis.legend(frameon=False, loc="lower right")
    save(figure, out, "02_val_iou_curves_top")


def fig_speed(summary: pd.DataFrame, out: Path) -> None:
    figure, axis = plt.subplots(figsize=SIZE)
    for model, row in summary.iterrows():
        axis.scatter(row["min_per_epoch"], row["mean"], s=160, color=FAMILY_COLORS[row["family"]],
                     edgecolor="black", linewidth=0.6, zorder=3)
        axis.annotate(row["label"], (row["min_per_epoch"], row["mean"]), xytext=LABEL_OFFSETS.get(model, (7, 4)), va="center",
                      textcoords="offset points", fontsize=11,
                      ha="right" if LABEL_OFFSETS.get(model, (1, 0))[0] < 0 else "left", fontweight="bold" if model == summary.index[0] else "normal")
    axis.set_xscale("log")
    ticks = [1, 2, 4, 8, 16]
    axis.set_xticks([t for t in ticks if t <= summary["min_per_epoch"].max() * 1.5], minor=False)
    axis.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axis.set_xlabel("Training time per epoch (min, one A6000, log scale)")
    axis.set_ylabel("Best validation IoU (mean of 3 runs)")
    axis.set_title("Accuracy vs. training cost")
    family_legend(axis, [f for f in FAMILY_COLORS if f in set(summary["family"])], loc="lower right")
    save(figure, out, "03_accuracy_vs_training_time")


def fig_winner(summary: pd.DataFrame, histories: dict, out: Path) -> None:
    model = summary.index[0]
    figure, axis = plt.subplots(figsize=SIZE)
    # Only the run with the highest best validation IoU.
    runs = [(h["val_iou"].max(), h) for (m, _), h in histories.items() if m == model]
    h = max(runs, key=lambda run: run[0])[1]
    axis.plot(h["epoch"], h["train_iou"], color="#0072B2", lw=2.5, label="Training IoU")
    axis.plot(h["epoch"], h["val_iou"], color="#D55E00", lw=2.5, label="Validation IoU")
    best = h.loc[h["val_iou"].idxmax()]
    axis.scatter(best["epoch"], best["val_iou"], s=160, color="#D55E00", edgecolor="black", linewidth=1.2, zorder=3,
                 label=f"Best model: epoch {int(best['epoch'])}, validation IoU {best['val_iou']:.3f}")
    axis.annotate(f"{best['val_iou']:.3f}", (best["epoch"], best["val_iou"]), xytext=(0, 12),
                  textcoords="offset points", ha="center", fontsize=13, fontweight="bold")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("IoU")
    axis.set_title(f"{summary.loc[model, 'label']}: training vs validation IoU")
    axis.legend(frameon=False, loc="lower right")
    figure.text(0.01, -0.02, "Training IoU: augmented 256 px crops, current weights, averaged over the epoch. "
                "Validation IoU: un-augmented full images, averaged (EMA) weights. So validation can be higher.", fontsize=11, color="#555555")
    save(figure, out, "04_winner_train_vs_val")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    setup()
    args.out.mkdir(parents=True, exist_ok=True)
    runs, histories = load(args.runs)
    summary = summarize(runs)
    pending = sorted({REGISTRY[m].label for m in runs.loc[~runs["finished"], "model"]})
    missing = sorted(spec.label for spec in REGISTRY.values()
                     if spec.name not in set(runs["model"]) and not spec.external)
    parts = ([f"Still training: {', '.join(pending)}"] if pending else []) + \
        ([f"Not started yet: {', '.join(missing)}"] if missing else [])
    note = ".  ".join(parts) if parts else "All models complete."
    fig_ranking(summary, runs, args.out, note)
    complete = summary[summary["n"] >= 3]
    fig_curves(complete, histories, args.out)
    fig_speed(complete, args.out)
    fig_winner(complete, histories, args.out)
    summary.round(4).to_csv(args.out / "summary.csv")
    print(note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
