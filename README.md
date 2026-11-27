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

---

# Retinal Blood Vessel Extraction (DRIVE)

This is my Computer Vision final project. It segments blood vessels in color fundus images by combining hand-crafted image features with a hybrid of unsupervised (Fuzzy C-Means) and supervised (Decision Tree) classification, following Hashemzadeh & Adlpour Azar (2019).

## Pipeline

1. **Preprocessing:** crop each image to its Field of View (FOV). Then extract the green (RGB), luma (YCrCb) and lightness (LAB) channels and enhance each one with CLAHE (clip limit 2.0, 8×8 tiles).
2. **Feature extraction (13 features per pixel):**
   - **Gabor (9):** maximum response over 12 orientations, for wavelengths λ ∈ {9, 10, 11} on each of the G, Y and L channels
   - **Enhanced G channel (1)**
   - **Top-Hat (1):** morphological top-hat on the inverted G channel with linear structuring elements (length 21, 8 directions)
   - **Shade Correction (1):** absolute difference from a median-filtered background (25×25)
   - **Bit Plane Slicing (1):** sum of the two most significant bit planes of the G channel
3. **Decorrelation:** StandardScaler followed by PCA with all 13 components kept.
4. **Hybrid classification:**
   - Fuzzy C-Means (c = 2, m = 2) clusters the pixels of each test image. The smaller cluster is labeled as vessel.
   - A Decision Tree is trained on 10,000 random FOV pixels per training image. It re-classifies the pixels that FCM labeled as non-vessel.
5. **Post-processing:** an eroded FOV mask removes false responses along the FOV border.

## Dataset

The `Data_DRIVE/` folder holds the [DRIVE](https://drive.grand-challenge.org/) dataset:

```
Data_DRIVE/
├── training/
│   ├── images/       # 21–40 _training.tif  (color fundus images)
│   ├── 1st_manual/   # 21–40 _manual1.gif   (ground-truth vessel annotations)
│   └── mask/         # 21–40 _training_mask.gif (FOV masks)
└── test/
    ├── images/       # 01–20 _test.tif
    └── mask/         # 01–20 _test_mask.gif
```

The DRIVE test set has no manual annotations in this folder. For that reason, the 20 training images are split into **15 for training** (21–35) and **5 for testing** (36–40).

## Installation

```bash
git clone <this-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

## Usage

```bash
python cv_final_project.py
```

The script:
- trains on images 21–35 and prints per-image metrics for images 36–40
- prints a table comparing the average Sensitivity, Specificity, Accuracy, PPV and AUC with the values reported in the paper
- shows figures for the last test image that mirror the paper's figures: raw and CLAHE channels, all 9 Gabor responses, binarized Gabor maps, Top-Hat, Shade Correction, bit planes, and the FCM, hybrid and final segmentations next to the ground truth

## Results

These are the results on test images 36–40 (random seed 42):

| Metric      | This implementation | Paper (DRIVE) |
|-------------|--------------------:|--------------:|
| Sensitivity | 0.6661 | 0.7830 |
| Specificity | 0.8846 | 0.9800 |
| Accuracy    | 0.8561 | 0.9531 |
| PPV         | 0.4702 | 0.8594 |
| AUC         | 0.8270 | 0.9752 |

This implementation does not reach the paper's numbers. The main differences are:
- a standard scikit-learn Decision Tree is used in place of the paper's root-guided decision tree
- training uses only 15 images
- FCM runs per image, without any tuning

## Project Structure

```
.
├── cv_final_project.py   # Full pipeline: features, training, evaluation, visualization
├── requirements.txt
├── Data_DRIVE/           # DRIVE dataset You can Access to Data From that link "https://drive.grand-challenge.org/"
└── README.md
```
