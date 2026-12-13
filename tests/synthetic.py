"""Draw fake fundus images in the DRIVE folder layout. For testing the code only."""
import os

import cv2
import numpy as np
from PIL import Image


def make_dataset(root, count=8, size=(180, 170), seed=0):
    rng = np.random.default_rng(seed)
    folders = {k: os.path.join(root, "training", k) for k in ("images", "mask", "1st_manual")}
    for folder in folders.values():
        os.makedirs(folder, exist_ok=True)
    h, w = size
    for number in range(21, 21 + count):
        fov = np.zeros((h, w), np.uint8)
        cv2.circle(fov, (w // 2, h // 2), min(h, w) // 2 - 6, 255, -1)
        truth = np.zeros((h, w), np.uint8)
        for _ in range(7):
            point = np.array([w / 2, h / 2])
            angle = rng.uniform(0, 2 * np.pi)
            thickness = int(rng.integers(2, 6))
            for _ in range(12):
                angle += rng.normal(0, 0.3)
                step = point + 9 * np.array([np.cos(angle), np.sin(angle)])
                cv2.line(truth, tuple(point.astype(int)), tuple(step.astype(int)), 255, thickness)
                point = step
        truth[fov == 0] = 0
        green = 150.0 - 55 * (truth > 0) + rng.normal(0, 8, (h, w))
        rgb = np.stack([green + 50, green, green - 60], axis=-1)
        rgb[fov == 0] = 0
        cv2.imwrite(os.path.join(folders["images"], f"{number}_training.tif"),
                    cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        Image.fromarray(fov).save(os.path.join(folders["mask"], f"{number}_training_mask.gif"), optimize=False)
        Image.fromarray(truth).save(os.path.join(folders["1st_manual"], f"{number}_manual1.gif"), optimize=False)


if __name__ == "__main__":
    import sys
    make_dataset(sys.argv[1])
