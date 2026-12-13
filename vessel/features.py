"""Hand-crafted features. Every map is built so that a HIGH value means "vessel-like"."""
import cv2
import numpy as np

WAVELENGTHS = (9, 10, 11)
ORIENTATIONS = range(0, 180, 15)


def fill_outside(channel, fov):
    """Replace pixels outside the FOV with the mean inside, to avoid a false edge at the border."""
    out = channel.copy()
    out[~fov] = int(channel[fov].mean())
    return out


def line_channels(rgb, fov):
    """Green, luma and lightness channels, contrast-enhanced and INVERTED (vessels become bright)."""
    channels = (rgb[:, :, 1],
                cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0],
                cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0])
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return [255 - clahe.apply(fill_outside(c, fov)) for c in channels]


def gabor_response(channel, wavelength):
    """Strongest response over all orientations to a bright line."""
    sigma = (wavelength / np.pi) * np.sqrt(np.log(2) / 2) * 3  # bandwidth of one octave
    size = int(6 * sigma) | 1
    best = None
    for degrees in ORIENTATIONS:
        kernel = cv2.getGaborKernel((size, size), sigma, np.deg2rad(degrees),
                                    wavelength, 0.5, psi=0, ktype=cv2.CV_32F)
        kernel -= kernel.mean()  # flat regions must give zero response
        response = cv2.filter2D(channel, cv2.CV_32F, kernel)
        best = response if best is None else np.maximum(best, response)
    return best


def top_hat(channel, length=21):
    """Thin bright structures: what a straight-line opening removes, over 8 directions."""
    best = np.zeros_like(channel)
    centre = length // 2 + 1
    for degrees in np.arange(0, 180, 22.5):
        element = np.zeros((length + 2, length + 2), np.uint8)
        dx = int(round(length / 2 * np.cos(np.deg2rad(degrees))))
        dy = int(round(length / 2 * np.sin(np.deg2rad(degrees))))
        cv2.line(element, (centre - dx, centre - dy), (centre + dx, centre + dy), 1, 1)
        opened = cv2.morphologyEx(channel, cv2.MORPH_OPEN, element)
        best = np.maximum(best, cv2.subtract(channel, opened))
    return best


def feature_matrix(sample):
    """One row per FOV pixel, 12 columns, each standardised within the image."""
    channels = line_channels(sample.rgb, sample.fov)
    maps = [gabor_response(c, w) for c in channels for w in WAVELENGTHS]
    green = channels[0]
    background = cv2.medianBlur(green, 25)
    maps += [green, top_hat(green), green.astype(np.float32) - background]

    matrix = np.column_stack([m[sample.fov] for m in maps]).astype(np.float32)
    matrix -= matrix.mean(axis=0)
    matrix /= matrix.std(axis=0) + 1e-6
    return matrix
