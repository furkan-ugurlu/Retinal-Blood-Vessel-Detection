"""Train and compare all methods on the same test images.

    python evaluate.py                      # expects ./Data_DRIVE
    python evaluate.py --data path/to/DRIVE
"""
import argparse
import json
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vessel.classical import Forest, Original
from vessel.data import load_training_folder
from vessel.metrics import best_threshold, scores
from vessel.unet import UNetModel

COLUMNS = ["Dice", "Sensitivity", "Specificity", "Precision", "Accuracy", "AUC"]


def error_map(truth, predicted, fov):
    """White: vessel found. Red: false alarm. Blue: missed vessel."""
    image = np.zeros((*truth.shape, 3), np.uint8)
    image[truth & predicted] = (255, 255, 255)
    image[~truth & predicted] = (230, 60, 50)
    image[truth & ~predicted] = (60, 130, 255)
    image[~fov] = 0
    return image


def evaluate(predict, test):
    """Run one method on the test images. Returns per-image scores, maps and timing."""
    rows, maps, seconds = [], [], []
    for sample in test:
        start = time.perf_counter()
        binary, probability = predict(sample)
        seconds.append(time.perf_counter() - start)
        rows.append(scores(sample.truth, binary, probability, sample.fov))
        maps.append(binary)
    return rows, maps, float(np.mean(seconds))


def thresholded(model, validation):
    threshold = best_threshold([model.probability(s) for s in validation], validation)

    def predict(sample):
        probability = model.probability(sample)
        return (probability > threshold) & sample.fov, probability

    return predict, threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="Data_DRIVE", help="folder that contains training/")
    parser.add_argument("--out", default="results")
    parser.add_argument("--iterations", type=int, default=2000, help="U-Net training steps")
    parser.add_argument("--test-count", type=int, default=5, help="last N images are held out")
    parser.add_argument("--val-count", type=int, default=3, help="images used to pick thresholds")
    args = parser.parse_args()

    samples = load_training_folder(args.data)
    if len(samples) <= args.test_count + args.val_count:
        parser.error(f"need more than {args.test_count + args.val_count} annotated images")
    test = samples[-args.test_count:]
    development = samples[:-args.test_count]
    train, validation = development[:-args.val_count], development[-args.val_count:]
    names = lambda group: ", ".join(s.name for s in group)
    print(f"train: {names(train)}\nvalidation: {names(validation)}\ntest: {names(test)}")

    results, maps, notes = {}, {}, {}

    def record(name, predict):
        rows, predicted, seconds = evaluate(predict, test)
        results[name] = {"per_image": {s.name: r for s, r in zip(test, rows)},
                         "mean": {c: float(np.mean([r[c] for r in rows])) for c in COLUMNS},
                         "seconds_per_image": seconds}
        maps[name] = predicted
        print(f"  {name}: Dice {results[name]['mean']['Dice']:.4f}", flush=True)

    print("\nBaseline")
    record("No vessels at all", lambda s: (np.zeros_like(s.fov), np.zeros(s.fov.shape)))

    for name, fix in (("Original project", False), ("Original + filter fix", True)):
        print(f"\n{name}")
        # The original trained on every non-test image and used no validation set.
        record(name, Original(fix_filter=fix).fit(development).predict)

    print("\nRandom forest")
    predict, notes["Random forest threshold"] = thresholded(Forest().fit(train), validation)
    record("Random forest", predict)

    print("\nU-Net")
    predict, notes["U-Net threshold"] = thresholded(UNetModel(args.iterations).fit(train), validation)
    record("U-Net", predict)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as handle:
        json.dump({"test_images": [s.name for s in test], "unet_iterations": args.iterations,
                   "notes": notes, "methods": results}, handle, indent=2)

    lines = [f"Mean over test images {names(test)}, inside the field of view.", "",
             "| Method | " + " | ".join(COLUMNS) + " | Seconds per image |",
             "|---|" + "---:|" * (len(COLUMNS) + 1)]
    for name, result in results.items():
        cells = " | ".join(f"{result['mean'][c]:.4f}" for c in COLUMNS)
        lines.append(f"| {name} | {cells} | {result['seconds_per_image']:.2f} |")
    with open(os.path.join(args.out, "results.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # Picture for the README: first test image, not a hand-picked best one.
    sample = test[0]
    panels = [("Input", sample.rgb), ("Ground truth", sample.truth)]
    panels += [(n, error_map(sample.truth, maps[n][0], sample.fov))
               for n in ("Original project", "Random forest", "U-Net")]
    figure, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.6))
    for axis, (title, image) in zip(axes, panels):
        axis.imshow(image, cmap="gray")
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle(f"Test image {sample.name}.  White: found   Red: false alarm   Blue: missed")
    figure.tight_layout()
    figure.savefig(os.path.join(args.out, "comparison.png"), dpi=130)
    print(f"\nSaved {args.out}/results.md, results.json and comparison.png")


if __name__ == "__main__":
    main()
