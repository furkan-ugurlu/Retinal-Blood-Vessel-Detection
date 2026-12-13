"""Load DRIVE images, field-of-view (FOV) masks and manual annotations."""
import glob
import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class Sample:
    name: str
    rgb: np.ndarray    # H x W x 3, uint8
    fov: np.ndarray    # H x W, bool
    truth: np.ndarray  # H x W, bool


def load_training_folder(data_dir):
    """Return the annotated DRIVE images, sorted by number and cropped to the FOV."""
    root = os.path.join(data_dir, "training")
    paths = sorted(glob.glob(os.path.join(root, "images", "*_training.tif")))
    if not paths:
        raise FileNotFoundError(f"No *_training.tif images in {os.path.join(root, 'images')}")

    samples = []
    for path in paths:
        number = os.path.basename(path).split("_")[0]
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        fov = np.array(Image.open(os.path.join(root, "mask", f"{number}_training_mask.gif")).convert("L")) > 127
        truth = np.array(Image.open(os.path.join(root, "1st_manual", f"{number}_manual1.gif")).convert("L")) > 127
        ys, xs = np.nonzero(fov)
        crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        samples.append(Sample(number, rgb[crop], fov[crop], truth[crop]))
    return samples
