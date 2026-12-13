# Retinal Blood Vessel Segmentation (DRIVE)

Finds blood vessels in colour fundus photographs and compares hand-crafted image features with a small U-Net on the same test images. It started as my Computer Vision course project, a re-implementation of Hashemzadeh & Adlpour Azar (2019).

## What I found when I revisited it

My first version reported 0.856 accuracy. Its own sensitivity and specificity imply that vessels are about 13% of the pixels, so marking **no pixel at all** as a vessel would score about 0.870. Accuracy was hiding a weak result: fewer than half of the pixels it marked were really vessels (precision 0.47).

Two causes I found in the code:

1. **The Gabor filter looked for bright lines, but vessels are dark.** On a drawn test line it scored the vessel 1-5 out of 255, against 254-255 after inverting the image. Nine of the 13 features come from this filter.
2. **The decision tree could not correct false alarms.** It only re-classified pixels that Fuzzy C-Means had marked as background.

## Methods compared

| Method | What it is |
|---|---|
| No vessels at all | Reference point that any real method must beat |
| Original project | 13 features, Fuzzy C-Means + decision tree |
| Original + filter fix | Same, with only the nine Gabor maps corrected |
| Random forest | 12 corrected features, no clustering step |
| U-Net | Small three-level U-Net on the green channel, trained on 64x64 patches |

## Results

`python evaluate.py` writes the comparison table to `results/results.md` and an error picture to `results/comparison.png` (white: found, red: false alarm, blue: missed).

The new methods have not been measured on DRIVE yet. My original version, test images 36-40:

| Sensitivity | Specificity | Accuracy | Precision | AUC |
|---:|---:|---:|---:|---:|
| 0.6661 | 0.8846 | 0.8561 | 0.4702 | 0.8270 |

## Run it

1. Get the [DRIVE](https://drive.grand-challenge.org/) dataset and place it next to the scripts:

```
Data_DRIVE/training/
    images/       21_training.tif ... 40_training.tif
    1st_manual/   21_manual1.gif ... 40_manual1.gif
    mask/         21_training_mask.gif ... 40_training_mask.gif
```

2. Install and run (Python 3.10 or newer):

```bash
git clone https://github.com/furkan-ugurlu/Retinal-Blood-Vessel-Detection.git
cd Retinal-Blood-Vessel-Detection
pip install -r requirements.txt
python evaluate.py
```

A full run takes a few minutes on a CPU; no GPU is needed.

`python cv_final_project.py` still runs the original script and shows its step-by-step figures.

## How the evaluation is kept fair

- Images 36-40 are used only for testing. No setting is chosen on them.
- The random forest and U-Net train on images 21-32 and pick their threshold on 33-35.
- The two original variants train on 21-35, as the course project did.
- All metrics count only pixels inside the field of view.

## Limitations

- Five test images from one dataset is a small test. A difference of a point or two may be chance.
- The split is my own, so the numbers are not directly comparable with published DRIVE results.
- Nothing here has been checked on other cameras or clinical data. It is not a medical tool.

## Code

```
evaluate.py           train, compare, save table and picture
vessel/               data loading, features, models, metrics
tests/                checks that run on drawn images, no dataset needed (python -m pytest)
cv_final_project.py   the original course project, unchanged
```

## Citation

This project is a re-implementation of the following paper:

> M. Hashemzadeh and B. Adlpour Azar, "Retinal blood vessel extraction employing effective image features and combination of supervised and unsupervised machine learning methods," *Artificial Intelligence in Medicine*, vol. 95, pp. 1–15, 2019. https://doi.org/10.1016/j.artmed.2019.03.001

The images come from the DRIVE dataset:

> J. Staal, M. D. Abràmoff, M. Niemeijer, M. A. Viergever, and B. van Ginneken, "Ridge-based vessel segmentation in color images of the retina," *IEEE Transactions on Medical Imaging*, vol. 23, no. 4, pp. 501–509, 2004. https://doi.org/10.1109/TMI.2004.825627

```bibtex
@article{hashemzadeh2019retinal,
  title   = {Retinal blood vessel extraction employing effective image features and combination of supervised and unsupervised machine learning methods},
  author  = {Hashemzadeh, Mahdi and Adlpour Azar, Baharak},
  journal = {Artificial Intelligence in Medicine},
  volume  = {95},
  pages   = {1--15},
  year    = {2019},
  doi     = {10.1016/j.artmed.2019.03.001}
}

@article{staal2004ridge,
  title   = {Ridge-based vessel segmentation in color images of the retina},
  author  = {Staal, Joes and Abr{\`a}moff, Michael D. and Niemeijer, Meindert and Viergever, Max A. and van Ginneken, Bram},
  journal = {IEEE Transactions on Medical Imaging},
  volume  = {23},
  number  = {4},
  pages   = {501--509},
  year    = {2004},
  doi     = {10.1109/TMI.2004.825627}
}
```
