from pathlib import Path

import numpy as np
import tifffile

# Transmission is never allowed below this value before taking the log.
# A dead / fully opaque pixel therefore becomes "very dense" (-ln(1e-4) = 9.2)
# instead of "air", which is what the old code (attenuation = 0) made it.
MIN_TRANSMISSION = 1e-4


def bin2d(image: np.ndarray, factor: int = 1) -> np.ndarray:
    """Average `factor` x `factor` blocks. Edge rows/columns that do not fill a
    whole block are dropped."""
    if image.ndim != 2:
        raise ValueError("image must be a 2D array.")
    if int(factor) != factor or factor < 1:
        raise ValueError("Binning factor must be a positive integer.")
    factor = int(factor)
    if factor == 1:
        return image

    height = (image.shape[0] // factor) * factor
    width = (image.shape[1] // factor) * factor
    if height == 0 or width == 0:
        raise ValueError("Binning factor is larger than the image.")

    blocks = image[:height, :width].astype(np.float32, copy=False).reshape(
        height // factor, factor, width // factor, factor
    )
    return blocks.mean(axis=(1, 3), dtype=np.float32)


def log_transform(
    projection: np.ndarray,
    i0: float = 60000.0,
    flat: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    min_transmission: float = MIN_TRANSMISSION,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a raw projection to line integrals  p = -ln(I / I0).

    If `flat` is given the transmission is (I - dark) / (flat - dark),
    otherwise it is I / i0.

    Returns (attenuation, invalid_mask). invalid_mask marks pixels that were
    not usable as measured:
      * non-finite pixels get attenuation 0 (they carry no information),
      * pixels with transmission <= 0 are clipped to `min_transmission`
        (they are opaque, not air).
    """
    if projection.ndim != 2:
        raise ValueError("projection must be a 2D image.")
    if not np.isfinite(i0) or i0 <= 0:
        raise ValueError("Reference intensity i0 must be positive and finite.")
    if not np.isfinite(min_transmission) or not (0 < min_transmission < 1):
        raise ValueError("min_transmission must be in (0, 1).")

    image = projection.astype(np.float32)

    if flat is not None:
        if flat.shape != image.shape:
            raise ValueError("flat must have the same shape as the projection.")
        dark_image = 0.0 if dark is None else dark
        if dark is not None and dark.shape != image.shape:
            raise ValueError("dark must have the same shape as the projection.")
        transmission = (image - dark_image) / np.maximum(flat - dark_image, 1.0)
    else:
        transmission = image / np.float32(i0)

    non_finite = ~np.isfinite(transmission)
    invalid_mask = non_finite | (transmission <= 0)

    safe = np.where(non_finite, np.float32(1.0), transmission)
    safe = np.maximum(safe, np.float32(min_transmission))
    attenuation = (-np.log(safe)).astype(np.float32)

    return attenuation, invalid_mask


def load_reference_image(path: str | Path, binning: int = 1) -> np.ndarray:
    """Load and bin a flat-field or dark-field image (float32)."""
    return bin2d(tifffile.imread(path).astype(np.float32), binning)


def load_attenuation(
    source: str | Path | np.ndarray,
    i0: float = 60000.0,
    binning: int = 1,
    flat: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    beam_hardening: float = 0.0,
) -> np.ndarray:
    """Read one raw projection (file path or 2D array), bin it and return line
    integrals. `flat` / `dark` must already be binned (load_reference_image).
    `beam_hardening` c > 0 applies the polynomial correction p + c*p^2 to the
    line integrals (thick/dense paths are under-measured by a polychromatic
    beam; 0 = off)."""
    if isinstance(source, np.ndarray):
        raw = source
    else:
        raw = tifffile.imread(source)
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D projection, got {raw.ndim} dimensions.")

    binned = bin2d(raw.astype(np.float32, copy=False), binning)
    attenuation, _ = log_transform(binned, i0=i0, flat=flat, dark=dark)
    if beam_hardening:
        positive = np.maximum(attenuation, 0.0)
        attenuation = (attenuation + beam_hardening * positive * positive).astype(
            attenuation.dtype, copy=False
        )
    return attenuation
