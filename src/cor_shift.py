
import numpy as np


def estimate_horizontal_shift(
    image_a: np.ndarray,
    image_b: np.ndarray,
    row_range: tuple[int, int],
    col_range: tuple[int, int],
    max_shift: int = 50,
) -> dict:
    """
    Estimate the horizontal displacement between two
    approximately opposite CT projections.

    Projection B is mirrored horizontally before comparison.

    Positive shift means the mirrored B image must move
    right to align with image A.
    """

    image_a = np.asarray(image_a, dtype=np.float32)
    image_b = np.asarray(image_b, dtype=np.float32)

    if image_a.ndim != 2 or image_b.ndim != 2:
        raise ValueError("Both projections must be 2D images.")

    if image_a.shape != image_b.shape:
        raise ValueError("Projection images must have equal shapes.")

    if max_shift < 1:
        raise ValueError("max_shift must be at least 1.")

    row_start, row_end = row_range
    col_start, col_end = col_range

    height, width = image_a.shape

    if not (0 <= row_start < row_end <= height):
        raise ValueError("Invalid row range.")

    if not (0 <= col_start < col_end <= width):
        raise ValueError("Invalid column range.")

    if col_end - col_start <= 2 * max_shift:
        raise ValueError("ROI is too narrow for the shift range.")

    # Select the same region from both projections.
    roi_a = image_a[row_start:row_end, col_start:col_end]

    # Mirror the entire second projection first.
    mirrored_b = np.fliplr(image_b)

    # Select the same detector region from both images.
    roi_a = image_a[row_start:row_end, col_start:col_end]
    roi_b = mirrored_b[row_start:row_end, col_start:col_end]
    # Ignore invalid pixels.
    if not np.all(np.isfinite(roi_a)) or not np.all(np.isfinite(roi_b)):
        raise ValueError("Projection ROI contains invalid values.")

    correlations = []

    # Test possible horizontal displacements.
    for shift in range(-max_shift, max_shift + 1):

        if shift > 0:
            a = roi_a[:, shift:]
            b = roi_b[:, :-shift]

        elif shift < 0:
            a = roi_a[:, :shift]
            b = roi_b[:, -shift:]

        else:
            a = roi_a
            b = roi_b

        # Remove average brightness.
        a = a - np.mean(a)
        b = b - np.mean(b)

        denominator = np.sqrt(
            np.sum(a * a) * np.sum(b * b)
        )

        if denominator == 0:
            correlation = -1.0
        else:
            correlation = np.sum(a * b) / denominator

        correlations.append(float(correlation))

    
    correlations = np.asarray(correlations)

    # Find all local correlation peaks.
    peak_indices = []

    for i in range(len(correlations)):

        left_is_lower = (
            i == 0 or correlations[i] >= correlations[i - 1]
        )

        right_is_lower = (
            i == len(correlations) - 1
            or correlations[i] >= correlations[i + 1]
        )

        if left_is_lower and right_is_lower:
            peak_indices.append(i)

    # Sort peaks from highest correlation to lowest.
    peak_indices.sort(
        key=lambda i: correlations[i],
        reverse=True,
    )

    # Keep the five strongest peaks.

    correlation_peaks = [
        {
            "shift_pixels": int(i - max_shift),
            "correlation": float(correlations[i]),
        }
        for i in peak_indices[:5]
    ]

    # Find the displacement with the highest correlation.
    best_index = int(np.argmax(correlations))

    best_shift = best_index - max_shift

    # Refine the result to subpixel precision.
    subpixel_offset = 0.0

    if 0 < best_index < len(correlations) - 1:

        left = correlations[best_index - 1]
        centre = correlations[best_index]
        right = correlations[best_index + 1]

        denominator = left - 2 * centre + right

        if denominator != 0:
            subpixel_offset = (
                0.5 * (left - right) / denominator
            )

    final_shift = best_shift + subpixel_offset

    return {
    "shift_pixels": float(final_shift),
    "integer_shift_pixels": int(best_shift),
    "correlation": float(correlations[best_index]),
    "correlation_peaks": correlation_peaks,
}


def estimate_cor_from_pairs(
    pairs: list[dict],
    load_attenuation,
    detector_pixels_x: int,
    max_pairs: int = 12,
    max_shift: int | None = None,
    min_correlation: float = 0.5,
) -> dict:
    """Axis column from several opposite-angle projection pairs.

    For a pair 180 degrees apart, mirrored view B lines up with view A after a
    shift of twice the axis offset, so  offset = shift / 2  and
    cor_x = (detector_pixels_x - 1) / 2 + offset.

    One pair is not enough: in cone-beam geometry the two views have
    different magnification, which biases a single pair by up to about a
    pixel depending on its angle (the sign flips for pairs 90 degrees
    apart). So this uses up to `max_pairs` pairs spread evenly over the
    rotation, drops weak or outlying ones, and averages the rest.

    `pairs` comes from reconstruction.find_opposite_pairs;
    `load_attenuation(projection_number)` returns a 2D line-integral image.
    """
    if not pairs:
        raise ValueError("No opposite-angle projection pairs are available.")
    if max_pairs < 1:
        raise ValueError("max_pairs must be at least 1.")
    if detector_pixels_x < 16:
        raise ValueError("Detector is too narrow.")

    if max_shift is None:
        max_shift = max(2, detector_pixels_x // 8)

    # Spread the chosen pairs over all orientations (a pair covers theta and theta + 180).
    ordered = sorted(pairs, key=lambda pair: pair["angle_a"] % 180.0)
    if len(ordered) > max_pairs:
        picks = np.linspace(0, len(ordered) - 1, max_pairs).round().astype(int)
        ordered = [ordered[i] for i in sorted(set(picks))]

    centre = (detector_pixels_x - 1) / 2
    offsets, correlations, used = [], [], []

    for pair in ordered:
        image_a = np.asarray(load_attenuation(pair["projection_a"]), dtype=np.float32)
        image_b = np.asarray(load_attenuation(pair["projection_b"]), dtype=np.float32)
        height = image_a.shape[0]

        result = estimate_horizontal_shift(
            image_a,
            image_b,
            row_range=(height // 4, 3 * height // 4),
            col_range=(0, image_a.shape[1]),
            max_shift=max_shift,
        )
        offsets.append(result["shift_pixels"] / 2.0)
        correlations.append(result["correlation"])
        used.append((pair["projection_a"], pair["projection_b"]))

    offsets = np.asarray(offsets)
    correlations = np.asarray(correlations)

    keep = correlations >= min_correlation
    if not keep.any():
        raise ValueError(
            "No opposite pair correlated well enough "
            f"(best {correlations.max():.2f}, need {min_correlation:.2f})."
        )

    # Reject outliers relative to the median (robust spread).
    median = np.median(offsets[keep])
    mad = 1.4826 * np.median(np.abs(offsets[keep] - median))
    if mad > 0:
        keep &= np.abs(offsets - median) <= 3.0 * max(mad, 0.05)

    final = offsets[keep]
    offset = float(final.mean())

    return {
        "cor_x": float(centre + offset),
        "offset_px": offset,
        "n_pairs_used": int(keep.sum()),
        "n_pairs_tried": len(offsets),
        "spread_px": float(final.std()) if len(final) > 1 else 0.0,
        "per_pair_offsets_px": [float(v) for v in offsets],
        "pairs": used,
    }
