"""Pixel-level ink detection for scanned book pages.

These methods intentionally do NOT create text-line rectangles or broaden the
mask to fill line gaps; those are independent, later geometry operations.
"""

import cv2
import numpy as np


def _estimate_paper(gray, scale, kernel_size):
    # Closing the downsampled scan fills dark strokes before interpolation.
    reduced = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    paper = cv2.morphologyEx(reduced, cv2.MORPH_CLOSE, kernel)
    return cv2.resize(
        paper,
        (gray.shape[1], gray.shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )


def detect_ink(gray, method='legacy'):
    """Return a binary candidate-ink mask.

    Parameters
    ----------
    gray : numpy.ndarray
        Single-channel uint8 scan.
    method : str, optional
        Use ``legacy``, ``strict``, or ``background`` to compare pixels against
        estimated paper brightness. Use ``adaptive`` or ``sauvola`` for local
        thresholding, or ``stroke-core`` to retain high-contrast stroke
        interiors. Defaults to ``legacy``.

    Returns
    -------
    numpy.ndarray
        uint8 mask with values of 0 or 1.

    Raises
    ------
    ValueError
        If the input has the wrong shape or dtype, or the method is unknown.
    """
    if method == 'stroke-core':
        return detect_stroke_cores(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('gray must be 2D uint8')

    if method in ('legacy', 'strict'):
        paper = _estimate_paper(gray, scale=0.25, kernel_size=19)
        threshold = 28 if method == 'legacy' else 36
        drop = paper.astype(np.int16) - gray.astype(np.int16)
        return (drop > threshold).astype(np.uint8)
    if method == 'adaptive':
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        ink = cv2.adaptiveThreshold(
            smooth,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            39,
            14,
        )
        return (ink > 0).astype(np.uint8)
    if method == 'sauvola':
        pixels = gray.astype(np.float32)
        mean = cv2.boxFilter(pixels, -1, (39, 39), normalize=True)
        squares = cv2.boxFilter(pixels * pixels, -1, (39, 39), normalize=True)
        deviation = np.sqrt(np.maximum(0, squares - mean * mean))
        threshold = mean * (1 + 0.23 * (deviation / 128 - 1))
        return (pixels < threshold).astype(np.uint8)
    if method == 'background':
        paper = _estimate_paper(gray, scale=0.35, kernel_size=21)
        drop = paper.astype(np.int16) - gray.astype(np.int16)
        return (drop > 20).astype(np.uint8)
    raise ValueError(f'Unknown ink detector: {method}')


def detect_stroke_cores(
    gray,
    low_floor=29,
    local_fraction=0.58,
    local_window=7,
    strong_threshold=62,
):
    """Identify ink interiors using local contrast and dark seed pixels.

    Separates ink from bright antialiasing halos and retains weaker strokes
    with a meaningful local intensity drop. Pixel inclusion uses
    the illumination-corrected darkness relative to the strongest nearby ink,
    rather than the darkness of the darkest portion of an entire character.

    Parameters
    ----------
    gray : ndarray
        Source grayscale page, before enhancement.
    low_floor : int
        Minimum darkness relative to local paper for any retained pixel.
    local_fraction : float
        Minimum ink darkness as a fraction of the strongest ink nearby.
    local_window : int
        Window width used to compare within a small stroke neighborhood.
    strong_threshold : int
        Absolute threshold establishing reliably dark ink seed regions.

    Returns
    -------
    ndarray
        Binary mask of detected ink interiors. Original pixels are unchanged.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('gray must be 2D uint8')
    paper = _estimate_paper(gray, scale=0.25, kernel_size=19)
    drop = np.maximum(0, paper.astype(np.float32) - gray.astype(np.float32))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (local_window, local_window))
    local_peak = cv2.dilate(drop, k)
    # The local fraction removes faint fringes bordering dark ink.
    candidate = (drop >= low_floor) & (drop >= local_fraction * local_peak)
    # An isolated gray paper speck can satisfy the relative test; require a
    # connected dark seed, or a locally credible smaller stroke with structure.
    strong = drop >= strong_threshold
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), 8)
    seed_labels = np.unique(labels[strong & candidate])
    accepted = np.zeros(count, np.uint8)
    accepted[seed_labels] = 1
    accepted[0] = 0
    # For faint, completely disconnected strokes, allow coherent groups of
    # multiple pixels with moderate local contrast, not 1-pixel noise.
    sizes = np.bincount(labels.ravel(), minlength=count)
    local_seed = (drop >= 44) & candidate
    weak_ids = np.unique(labels[local_seed])
    accepted[weak_ids[sizes[weak_ids] >= 5]] = 1
    accepted[0] = 0
    return accepted[labels]
