"""Label-check sheets for a benchmark run: image | label | prediction | overlap | probability.

    python scripts/label_check_benchmark.py --run $RUNS_ROOT/benchmark/deepcrack/seed_0 \
        --pattern '^f[3-8]_r' --title "RAMA8 F3-F8" --out sheets/rama_f      # writes <out>_worst.png, <out>_random.png
    python scripts/label_check_benchmark.py ... --split train --pattern '^eh104_'

Per row: the image; the label in red; the prediction (at the run's val threshold) in green; both together
(yellow = label and prediction agree, red = labelled but not predicted, green = predicted but not labelled);
and the crack probability (black 0 -> white 1, with the threshold level marked in the caption).
Two sheets: the worst tiles (lowest IoU among tiles with at least --min-crack labelled pixels) and a random
sample of such tiles (what a typical tile looks like). Runs on the CPU in a few minutes; no GPU needed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cfg  # noqa: E402
import data  # noqa: E402
import engine  # noqa: E402
from models import build_model  # noqa: E402

SIZE = 256


def load(run: Path):
    engine.use_offline_weights()
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_model(config["model"], pretrained=False, config=config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    metrics = run / "eval" / "val_metrics.json"
    threshold = json.loads(metrics.read_text(encoding="utf-8"))["threshold"] if metrics.exists() else 0.5
    return model, config, float(threshold)


@torch.no_grad()
def probability_of(model, config, image: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    return engine.predict(model, tensor, config, False)[0, 0].numpy()


def row_image(name: str, split: str, image, label, probability, threshold: float) -> np.ndarray:
    pred = probability >= threshold
    label = label.astype(bool)

    def paint(where, color):
        out = image.copy()
        out[where] = color
        return out

    both = image.copy()
    both[label & ~pred] = (255, 0, 0)
    both[pred & ~label] = (0, 255, 0)
    both[label & pred] = (255, 255, 0)
    prob = np.repeat((probability * 255).clip(0, 255).astype(np.uint8)[..., None], 3, 2)
    panels = [image, paint(label, (255, 0, 0)), paint(pred, (0, 255, 0)), both, prob]
    panels = [cv2.resize(p, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) for p in panels]
    strip = np.concatenate([np.pad(p, ((3, 3), (3, 3), (0, 0)), constant_values=255) for p in panels], 1)
    tp, fp, fn = int((label & pred).sum()), int((pred & ~label).sum()), int((label & ~pred).sum())
    iou = tp / max(1, tp + fp + fn)
    on_label = float(probability[label].mean()) if label.any() else 0.0
    caption = np.full((22, strip.shape[1], 3), 255, np.uint8)
    text = (f"{name} ({split}, {image.shape[1]}x{image.shape[0]})   IoU {iou:.2f}   label {int(label.sum())} px   "
            f"pred {int(pred.sum())} px   mean prob on label {on_label:.2f}   max prob {probability.max():.2f}")
    cv2.putText(caption, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([caption, strip], 0)


def sheet(rows: list[np.ndarray], title: str, out: Path) -> None:
    header = np.full((44, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(header, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(header, "image | label (red) | prediction (green) | both: yellow = agree, red = missed, "
                "green = extra | probability (white = 1)", (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1,
                cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(np.concatenate([header, *rows], 0), cv2.COLOR_RGB2BGR))
    print(f"{len(rows)} tiles -> {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder with best.pt (and eval/val_metrics.json)")
    parser.add_argument("--data-root", default=None, help="Default: $DATA_ROOT")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--pattern", required=True, help="regex on the tile name, e.g. '^f[3-8]_r'")
    parser.add_argument("--title", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--min-crack", type=int, default=300, help="labelled crack pixels a tile needs")
    parser.add_argument("--max-scan", type=int, default=400, help="tiles predicted to find the worst ones")
    parser.add_argument("--out", required=True, help="output prefix: <out>_worst.png, <out>_random.png")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    run, root = Path(args.run), cfg.data_root(args.data_root)
    model, config, threshold = load(run)
    pattern = re.compile(args.pattern, re.IGNORECASE)
    pairs = [p for p in data.collect_pairs(root, args.split) if pattern.search(p[0])]
    def label_pixels(mask_path: Path) -> int:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        return int((mask >= (1 if mask.max() <= 1 else 128)).sum())   # same rule as data.read_pair

    candidates = [p for p in pairs if label_pixels(p[2]) >= args.min_crack]
    print(f"{args.title}: {len(pairs)} {args.split} tiles, {len(candidates)} with >= {args.min_crack} label px; "
          f"threshold {threshold:.3f}")
    if not candidates:
        raise SystemExit("No tiles to show")
    rng = random.Random(0)
    scan = candidates if len(candidates) <= args.max_scan else rng.sample(candidates, args.max_scan)

    scored = []
    for name, image_path, mask_path in scan:
        image, mask = data.read_pair(image_path, mask_path)
        probability = probability_of(model, config, image)
        pred, label = probability >= threshold, mask.astype(bool)
        iou = (label & pred).sum() / max(1, (label | pred).sum())
        scored.append((iou, name, image, mask, probability))
    scored.sort(key=lambda item: item[0])
    worst = scored[:args.count]
    sample = rng.sample(scored, min(args.count, len(scored)))
    out = Path(args.out)
    for label_text, chosen in (("worst", worst), ("random", sample)):
        rows = [row_image(name, args.split, image, mask, probability, threshold)
                for _, name, image, mask, probability in chosen]
        mean_iou = np.mean([item[0] for item in scored])
        sheet(rows, f"{args.title}, {args.split}: {label_text} {len(rows)} of {len(scored)} tiles with a crack label "
                    f"(mean tile IoU {mean_iou:.2f}, threshold {threshold:.2f})",
              out.with_name(f"{out.name}_{args.split}_{label_text}.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
