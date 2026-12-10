"""Display helpers with no Qt dependency: circular mask, grey window,
8-bit conversion and the projection thumbnail with the slice line."""

import numpy as np

from .preprocessing import bin2d


def circular_mask(shape: tuple[int, ...], radius_percent: float = 100.0) -> np.ndarray:
    """True inside a circle centred on the image whose radius is
    `radius_percent` of half the image width (100 % touches the image edges)."""
    ny, nx = shape[-2:]
    radius = 0.5 * min(ny, nx) * radius_percent / 100.0
    yy, xx = np.ogrid[:ny, :nx]
    return (yy - (ny - 1) / 2) ** 2 + (xx - (nx - 1) / 2) ** 2 <= radius ** 2


def apply_circular_mask(data: np.ndarray, radius_percent: float = 100.0) -> np.ndarray:
    """Zero everything outside the circle (works on one slice or a whole volume).

    Voxels outside the inscribed circle are seen by only part of the rotation,
    so their values are not trustworthy; the Nikon software blanks them too."""
    if not np.isfinite(radius_percent) or not (0 < radius_percent <= 100):
        raise ValueError("Mask radius must be between 0 and 100 %.")
    mask = circular_mask(data.shape, radius_percent)
    return np.where(mask, data, 0).astype(data.dtype, copy=False)


def auto_window(
    image: np.ndarray,
    radius_percent: float = 100.0,
    low_percentile: float = 2.0,
    high_percentile: float = 99.8,
) -> tuple[float, float]:
    """Grey window (lo, hi) from the pixels inside the mask. The top is a high
    percentile (not 2 x the 99th as used for saving), so a small dense feature
    still reaches white but a few hot pixels do not stretch the scale."""
    values = image[circular_mask(image.shape, radius_percent)]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(values, [low_percentile, high_percentile])
    lo, hi = float(lo), float(hi)
    if hi <= lo:
        hi = lo + max(abs(lo) * 0.1, 1e-6)
    return lo, hi


def to_display_uint8(image: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError("Grey window needs max greater than min.")
    scaled = (image.astype(np.float32) - lo) / (hi - lo) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def slice_sharpness(image: np.ndarray) -> float:
    """Energy (sum of squares) inside a circle of 45 % of the image width. A
    correct COR makes the object compact and its edges sharp, which gives the
    highest value; a wrong COR smears it out. A hint only: check by eye."""
    values = image[circular_mask(image.shape, 90.0)].astype(np.float64)
    return float(np.sum(values ** 2))


def projection_thumbnail_base(
    image: np.ndarray,
    max_height: int = 320,
) -> tuple[np.ndarray, int]:
    """Small RGB copy of a raw projection (no lines). Returns (uint8 array of
    shape (h, w, 3), shrink factor). Build it once, then draw lines on it with
    draw_thumbnail_lines every time the slice line moves."""
    if image.ndim != 2:
        raise ValueError("Projection must be a 2D image.")

    factor = max(1, int(np.ceil(image.shape[0] / max_height)))
    small = bin2d(image.astype(np.float32), factor)

    positive = small[small > 0]
    if positive.size:
        lo, hi = np.percentile(positive, [1, 99])
    else:
        lo, hi = 0.0, 1.0
    if hi <= lo:
        hi = lo + 1.0

    grey = to_display_uint8(small, float(lo), float(hi))
    return np.ascontiguousarray(np.stack([grey, grey, grey], axis=-1)), factor


def draw_thumbnail_lines(
    base: np.ndarray,
    factor: int,
    row: int | None = None,
    cor_column: float | None = None,
) -> np.ndarray:
    """Copy of `base` with a red line at detector row `row` (counted from the
    top, full-resolution pixels) and an optional cyan line at column
    `cor_column`."""
    rgb = base.copy()
    height, width = rgb.shape[:2]

    if row is not None:
        line = int(np.clip(round(row / factor), 0, height - 1))
        rgb[max(0, line - 1):line + 1, :] = (255, 40, 90)
    if cor_column is not None:
        column = int(np.clip(round(cor_column / factor), 0, width - 1))
        rgb[:, column:column + 1] = (0, 220, 220)

    return np.ascontiguousarray(rgb)


def projection_thumbnail(
    image: np.ndarray,
    row: int | None = None,
    cor_column: float | None = None,
    max_height: int = 260,
) -> tuple[np.ndarray, int]:
    """Thumbnail with the lines already drawn (see the two functions above)."""
    base, factor = projection_thumbnail_base(image, max_height)
    return draw_thumbnail_lines(base, factor, row, cor_column), factor
