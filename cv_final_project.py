"""
Retinal blood vessel extraction on the DRIVE dataset.

Re-implementation of:
    Hashemzadeh, M., & Adlpour Azar, B. (2019). Retinal blood vessel extraction
    employing effective image features and combination of supervised and
    unsupervised machine learning methods. Artificial Intelligence in Medicine,
    95, 1-15. https://doi.org/10.1016/j.artmed.2019.03.001

Pipeline: FOV crop -> CLAHE (G, Y, L channels) -> 13 features (9 Gabor, G,
Top-Hat, Shade Correction, Bit Plane Slicing) -> StandardScaler + PCA ->
hybrid Fuzzy C-Means + Decision Tree classification -> FOV border masking.
"""

import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import skfuzzy as fuzz
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Data_DRIVE', 'training')
IMG_DIR = os.path.join(BASE_DIR, 'images')
MASK_DIR = os.path.join(BASE_DIR, 'mask')
MANUAL_DIR = os.path.join(BASE_DIR, '1st_manual')

SPLIT_INDEX = 15            # First 15 images for training, remaining 5 for testing
SAMPLES_PER_IMAGE = 10000   # Random pixels sampled per training image (as in the paper)
GABOR_WAVELENGTHS = [9, 10, 11]
RANDOM_SEED = 42


# =============================================================================
# 1. PREPROCESSING
# =============================================================================

def load_data(img_path, mask_path, manual_path):
    """Load the RGB image, FOV mask, and binary ground-truth segmentation."""
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    mask = np.array(Image.open(mask_path))
    manual = (np.array(Image.open(manual_path)) > 127).astype(np.uint8)
    return img, mask, manual


def crop_fov(image, mask, manual):
    """Crop the image to the Field of View (FOV) bounding box to reduce computation."""
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return image, mask, manual
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    crop = (slice(y_min, y_max + 1), slice(x_min, x_max + 1))
    return image[crop], mask[crop], manual[crop]


def get_channels_raw_and_enhanced(image):
    """Extract the G, Y and L channels and enhance each one with CLAHE."""
    g = image[:, :, 1]
    y = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    l = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 0]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return (g, y, l), (clahe.apply(g), clahe.apply(y), clahe.apply(l))


def load_sample(img_path):
    """Load a training image with its mask and ground truth, crop to FOV, and enhance."""
    fn = os.path.basename(img_path)
    msk_path = os.path.join(MASK_DIR, fn.replace('_training.tif', '_training_mask.gif'))
    man_path = os.path.join(MANUAL_DIR, fn.replace('_training.tif', '_manual1.gif'))

    img, mask, manual = load_data(img_path, msk_path, man_path)
    img, mask, manual = crop_fov(img, mask, manual)
    raw_chs, enh_chs = get_channels_raw_and_enhanced(img)
    return fn, img, mask, manual, raw_chs, enh_chs


# =============================================================================
# 2. FEATURE EXTRACTION
# =============================================================================

def get_max_gabor_response(img, wavelength):
    """Maximum Gabor response over 12 orientations (0-165 deg, step 15), psi = 0."""
    gamma = 0.5
    bandwidth = 1
    sigma = (wavelength / np.pi) * np.sqrt(np.log(2) / 2) * ((2**bandwidth + 1) / (2**bandwidth - 1))
    ksize = int(6 * sigma) | 1

    responses = []
    for theta_deg in range(0, 180, 15):
        kernel = cv2.getGaborKernel((ksize, ksize), sigma, np.deg2rad(theta_deg),
                                    wavelength, gamma, psi=0, ktype=cv2.CV_32F)
        responses.append(cv2.filter2D(img, cv2.CV_32F, kernel))

    max_res = np.max(np.stack(responses, axis=0), axis=0)
    # Negative responses are kept; min-max normalization handles the range.
    return cv2.normalize(max_res, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def auto_threshold_paper_method(img):
    """Binarize a Gabor response: add the Laplacian to fill hollow vessel centers,
    then threshold at the histogram-weighted mean intensity."""
    laplacian = np.abs(cv2.Laplacian(img, cv2.CV_64F)).astype(np.uint8)
    combined = cv2.add(img, laplacian)

    hist, _ = np.histogram(combined.ravel(), bins=256, range=(0, 256))
    thresh_val = np.dot(np.arange(256), hist) / combined.size

    _, binary = cv2.threshold(combined, thresh_val, 255, cv2.THRESH_BINARY)
    return binary


def get_rotated_structuring_element(length, angle_deg):
    """Linear structuring element of the given length and angle for the Top-Hat transform."""
    size = length + 2
    se = np.zeros((size, size), dtype=np.uint8)
    center = (size // 2, size // 2)
    angle_rad = np.deg2rad(angle_deg)
    x_off = int(round((length / 2) * np.cos(angle_rad)))
    y_off = int(round((length / 2) * np.sin(angle_rad)))
    cv2.line(se, (center[0] - x_off, center[1] - y_off),
             (center[0] + x_off, center[1] + y_off), 1, 1)
    return se


def extract_features(g_enh, y_enh, l_enh):
    """Compute the 13 feature maps used in the paper.

    Returns the feature maps (list) and a dict of intermediate images for plotting.
    """
    visuals = {}

    # 1. Gabor features: 3 channels x 3 wavelengths = 9 maps
    gabor_feats = []
    for img_ch, name in zip([g_enh, y_enh, l_enh], ['G', 'Y', 'L']):
        for wl in GABOR_WAVELENGTHS:
            resp = get_max_gabor_response(img_ch, wl)
            gabor_feats.append(resp)
            visuals[f'Gabor_{name}_{wl}'] = resp
            # Binary visualization only for the G channel to keep figures readable
            if name == 'G':
                visuals[f'Binary_{wl}'] = auto_threshold_paper_method(resp)

    # 2. Top-Hat (TH) on the inverted G channel: 8 directions (0-157.5 deg, step 22.5), length 21
    g_inv = 255 - g_enh
    th_responses = []
    for angle in np.arange(0, 180, 22.5):
        kernel = get_rotated_structuring_element(21, angle)
        opened = cv2.morphologyEx(g_inv, cv2.MORPH_OPEN, kernel)
        th_responses.append(cv2.subtract(g_inv, opened))
    th_feat = np.max(np.stack(th_responses, axis=0), axis=0)
    visuals['TH'] = th_feat

    # 3. Shade Corrected (SC): difference from a median-filtered background
    sc_feat = cv2.absdiff(g_enh, cv2.medianBlur(g_enh, 25))
    visuals['SC'] = sc_feat

    # 4. Bit Plane Slicing (BPS): sum of the two most significant bit planes
    bps_feat = cv2.add(cv2.bitwise_and(g_enh, 128), cv2.bitwise_and(g_enh, 64))
    visuals['BPS'] = bps_feat

    feature_maps = gabor_feats + [g_enh, th_feat, sc_feat, bps_feat]
    return feature_maps, visuals


# =============================================================================
# 3. CLASSIFICATION
# =============================================================================

def hybrid_predict(X_pca, clf):
    """Hybrid FCM + Decision Tree classification.

    FCM (c=2, m=2) labels the minority cluster as vessel. Pixels FCM labels as
    non-vessel are re-classified by the Decision Tree.
    Returns (fcm_labels, hybrid_labels, vessel_probability).
    """
    _, u, _, _, _, _, _ = fuzz.cluster.cmeans(X_pca.T, c=2, m=2.0, error=1e-6, maxiter=200)
    fcm_labels = np.argmax(u, axis=0)
    if np.sum(fcm_labels == 1) > np.sum(fcm_labels == 0):
        fcm_labels = 1 - fcm_labels

    labels = fcm_labels.copy()
    proba = fcm_labels.astype(float)  # FCM vessels get probability 1
    non_ves = np.where(fcm_labels == 0)[0]
    if len(non_ves) > 0:
        dt_proba = clf.predict_proba(X_pca[non_ves])[:, 1]
        proba[non_ves] = dt_proba
        labels[non_ves] = (dt_proba > 0.5).astype(int)

    return fcm_labels, labels, proba


def eroded_fov(mask):
    """Erode the FOV mask to suppress false positives along the FOV border."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    return cv2.erode(mask, kernel)


def to_image(values, mask):
    """Place per-pixel values (FOV pixels only) back into a full-size image."""
    out = np.zeros(mask.shape, dtype=np.asarray(values).dtype)
    out[mask > 0] = values
    return out


# =============================================================================
# 4. MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)

    all_files = sorted(glob.glob(os.path.join(IMG_DIR, '*.tif')))
    train_files = all_files[:SPLIT_INDEX]
    test_files = all_files[SPLIT_INDEX:]
    print(f"Training on {len(train_files)} images, Testing on {len(test_files)} images.")

    # ---------------------------------------------------------
    # PHASE 1: TRAINING
    # ---------------------------------------------------------
    print("\n--- Training Phase ---")
    X_train_samples, y_train_samples = [], []

    for img_path in train_files:
        fn, _, mask, manual, _, enh_chs = load_sample(img_path)
        feature_maps, _ = extract_features(*enh_chs)

        # Use only pixels inside the FOV
        X_img = np.column_stack([f[mask > 0] for f in feature_maps])
        y_img = manual[mask > 0]

        if len(X_img) > SAMPLES_PER_IMAGE:
            idx = np.random.choice(len(X_img), SAMPLES_PER_IMAGE, replace=False)
            X_img, y_img = X_img[idx], y_img[idx]
        X_train_samples.append(X_img)
        y_train_samples.append(y_img)
        print(f"  Processed: {fn}")

    X_train = np.vstack(X_train_samples)
    y_train = np.concatenate(y_train_samples)
    print(f"  Total training samples: {len(X_train)}")
    print(f"  Vessel pixels: {np.sum(y_train == 1)}, Non-vessel: {np.sum(y_train == 0)}")

    scaler = StandardScaler()
    pca = PCA(n_components=13)  # Keep all 13 components: decorrelate, do not reduce
    clf = DecisionTreeClassifier(max_depth=10, min_samples_split=20,
                                 min_samples_leaf=10, random_state=RANDOM_SEED)

    print("  Fitting models...")
    X_pca = pca.fit_transform(scaler.fit_transform(X_train))
    clf.fit(X_pca, y_train)
    print("Training complete.")

    # ---------------------------------------------------------
    # PHASE 2: TESTING
    # ---------------------------------------------------------
    print("\n--- Testing Phase ---")
    metrics = {'Acc': [], 'Sen': [], 'Spe': [], 'AUC': [], 'PPV': []}
    all_y_true, all_y_prob = [], []

    for img_path in test_files:
        fn, _, mask, manual, _, enh_chs = load_sample(img_path)
        feature_maps, _ = extract_features(*enh_chs)
        X_full = np.column_stack([f[mask > 0] for f in feature_maps])
        X_pca_test = pca.transform(scaler.transform(X_full))

        _, labels, proba = hybrid_predict(X_pca_test, clf)

        # Post-processing: remove responses on the FOV border
        fov = eroded_fov(mask) > 0
        result_binary = to_image(labels.astype(np.uint8), mask) * fov
        result_prob = to_image(proba, mask) * fov

        # Evaluate only inside the FOV
        y_true = manual[mask > 0]
        y_pred = result_binary[mask > 0]
        y_prob = result_prob[mask > 0]
        all_y_true.extend(y_true)
        all_y_prob.extend(y_prob)

        tn, fp, fn_count, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sen = tp / (tp + fn_count) if (tp + fn_count) > 0 else 0  # Sensitivity (TPR)
        spe = tn / (tn + fp) if (tn + fp) > 0 else 0              # Specificity (TNR)
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0              # Precision
        acc = accuracy_score(y_true, y_pred)
        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = 0.5

        metrics['Sen'].append(sen)
        metrics['Spe'].append(spe)
        metrics['Acc'].append(acc)
        metrics['PPV'].append(ppv)
        metrics['AUC'].append(auc)
        print(f"  {fn}: Acc={acc:.4f} | Sen={sen:.4f} | Spe={spe:.4f} | PPV={ppv:.4f} | AUC={auc:.4f}")

    # ---------------------------------------------------------
    # TABLE 1: AVERAGE RESULTS VS. PAPER
    # ---------------------------------------------------------
    paper = {'Sen': 0.7830, 'Spe': 0.9800, 'Acc': 0.9531, 'PPV': 0.8594, 'AUC': 0.9752}
    names = {'Sen': 'Sensitivity', 'Spe': 'Specificity', 'Acc': 'Accuracy', 'PPV': 'PPV', 'AUC': 'AUC'}

    print("\n" + "=" * 70)
    print("TABLE 1: PERFORMANCE MEASURES (AVERAGE OVER TEST SET)")
    print("=" * 70)
    print(f"{'Metric':<15} | {'Mean Value':<15} | {'Paper (DRIVE)':<20}")
    print("-" * 70)
    for key in ['Sen', 'Spe', 'Acc', 'PPV', 'AUC']:
        print(f"{names[key]:<15} | {np.mean(metrics[key]):<15.4f} | {paper[key]:.4f}")
    print("-" * 70)
    print(f"{'Overall AUC':<15} | {roc_auc_score(all_y_true, all_y_prob):.4f}")
    print("=" * 70)

    # ---------------------------------------------------------
    # PHASE 3: VISUALIZATION (last test image)
    # ---------------------------------------------------------
    print("\nGenerating visualizations...")
    _, img, mask, manual, raw_chs, enh_chs = load_sample(test_files[-1])
    feature_maps, visuals = extract_features(*enh_chs)
    X_full = np.column_stack([f[mask > 0] for f in feature_maps])
    X_pca_vis = pca.transform(scaler.transform(X_full))

    fcm_labels_vis, labels_vis, _ = hybrid_predict(X_pca_vis, clf)
    fcm_img = to_image(fcm_labels_vis.astype(np.uint8) * 255, mask)
    hybrid_img = to_image(labels_vis.astype(np.uint8) * 255, mask)
    final_res = cv2.bitwise_and(hybrid_img, hybrid_img, mask=eroded_fov(mask))

    def show_row(images, titles, figsize):
        plt.figure(figsize=figsize)
        for i, (im, title) in enumerate(zip(images, titles), start=1):
            plt.subplot(1, len(images), i)
            plt.imshow(im, cmap='gray')
            plt.title(title)
            plt.axis('off')
        plt.tight_layout()
        plt.show()

    # Fig 3: raw channels
    show_row([*raw_chs, img], ["Fig 3a: G Raw", "Fig 3b: Y Raw", "Fig 3c: L Raw", "Original"], (15, 4))

    # Fig 4: CLAHE-enhanced channels
    show_row(enh_chs, ["Fig 4a: G CLAHE", "Fig 4b: Y CLAHE", "Fig 4c: L CLAHE"], (12, 4))

    # All 9 Gabor responses (3 channels x 3 wavelengths)
    plt.figure(figsize=(15, 12))
    plt.suptitle("Gabor Filter Responses (3 Channels x 3 Wavelengths)", fontsize=16)
    plot_idx = 1
    for ch in ['G', 'Y', 'L']:
        for wl in GABOR_WAVELENGTHS:
            plt.subplot(3, 3, plot_idx)
            plt.imshow(visuals[f'Gabor_{ch}_{wl}'], cmap='gray')
            plt.title(f"Channel: {ch} | λ = {wl}")
            plt.axis('off')
            plot_idx += 1
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # Leave room for the title
    plt.show()

    # Fig 6: binarized Gabor responses (G channel)
    show_row([visuals[f'Binary_{wl}'] for wl in GABOR_WAVELENGTHS],
             [f"Fig 6{c}: Binary (λ={wl})" for c, wl in zip('abc', GABOR_WAVELENGTHS)], (12, 4))

    # Fig 7 & 8: Top-Hat and Shade Corrected
    show_row([visuals['TH'], visuals['SC']], ["Fig 7: Top-Hat Transform", "Fig 8: Shade Corrected"], (10, 5))

    # Fig 9: Bit Plane Slicing on the enhanced G channel
    input_bps = enh_chs[0]
    plt.figure(figsize=(15, 6))
    plt.suptitle("Fig 9: Bit Plane Slicing Analysis", fontsize=14)
    panels = [(input_bps, "(a) Input Image")]
    ordinals = ['1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th']
    for i in range(8):
        plane = (cv2.bitwise_and(input_bps, 2 ** i) > 0).astype(np.uint8) * 255
        panels.append((plane, f"({chr(ord('b') + i)}) {ordinals[i]} Bit"))
    panels.append((visuals['BPS'], "(j) Sum of 7th & 8th"))
    for i, (im, title) in enumerate(panels, start=1):
        plt.subplot(2, 5, i)
        plt.imshow(im, cmap='gray')
        plt.title(title)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

    # Fig 10-12: FCM, hybrid, final result vs. ground truth
    show_row([fcm_img, hybrid_img, final_res, manual * 255],
             ["Fig 10: FCM", "Fig 11: Hybrid", "Fig 12: Final", "Ground Truth"], (15, 4))

    print("\nVisualization complete!")
