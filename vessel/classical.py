"""The two classical methods: a random forest on fixed features, and the original pipeline."""
import matplotlib
matplotlib.use("Agg")

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import cv_final_project as original
from vessel.features import WAVELENGTHS, feature_matrix, gabor_response, line_channels

SAMPLES_PER_IMAGE = 10000


def _pick(rng_choice, n):
    return rng_choice(n, min(n, SAMPLES_PER_IMAGE), replace=False)


class Forest:
    """Random forest on the 12 features in vessel/features.py."""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.model = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_leaf=20,
                                            n_jobs=-1, random_state=seed)

    def fit(self, samples):
        xs, ys = [], []
        for sample in samples:
            x, y = feature_matrix(sample), sample.truth[sample.fov]
            idx = _pick(self.rng.choice, len(x))
            xs.append(x[idx])
            ys.append(y[idx])
        self.model.fit(np.vstack(xs), np.concatenate(ys))
        return self

    def probability(self, sample):
        out = np.zeros(sample.fov.shape, np.float32)
        out[sample.fov] = self.model.predict_proba(feature_matrix(sample))[:, 1]
        return out


class Original:
    """The course-project pipeline (FCM + decision tree), calling cv_final_project.py.

    With fix_filter=True only the nine Gabor maps change: dark vessels are inverted
    and the kernels have zero mean. Everything else stays as it was.
    """

    def __init__(self, fix_filter=False, seed=42):
        self.fix_filter = fix_filter
        self.seed = seed
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=13)
        self.tree = DecisionTreeClassifier(max_depth=10, min_samples_split=20,
                                           min_samples_leaf=10, random_state=seed)

    def _features(self, sample):
        mask = sample.fov.astype(np.uint8) * 255
        _, enhanced = original.get_channels_raw_and_enhanced(sample.rgb)
        maps, _ = original.extract_features(*enhanced)
        if self.fix_filter:
            fixed = [gabor_response(c, w) for c in line_channels(sample.rgb, sample.fov)
                     for w in WAVELENGTHS]
            maps[:9] = [((m - m.min()) / (np.ptp(m) + 1e-6) * 255).astype(np.uint8) for m in fixed]
        return np.column_stack([m[mask > 0] for m in maps])

    def fit(self, samples):
        np.random.seed(self.seed)  # same random sequence as the original script
        xs, ys = [], []
        for sample in samples:
            x, y = self._features(sample), sample.truth[sample.fov].astype(np.uint8)
            if len(x) > SAMPLES_PER_IMAGE:
                idx = _pick(np.random.choice, len(x))
                x, y = x[idx], y[idx]
            xs.append(x)
            ys.append(y)
        x = self.pca.fit_transform(self.scaler.fit_transform(np.vstack(xs)))
        self.tree.fit(x, np.concatenate(ys))
        return self

    def predict(self, sample):
        """Return (binary map, probability map)."""
        x = self.pca.transform(self.scaler.transform(self._features(sample)))
        _, labels, proba = original.hybrid_predict(x, self.tree)
        mask = sample.fov.astype(np.uint8) * 255
        keep = original.eroded_fov(mask) > 0
        binary = original.to_image(labels.astype(np.uint8), mask).astype(bool) & keep
        return binary, original.to_image(proba, mask) * keep
