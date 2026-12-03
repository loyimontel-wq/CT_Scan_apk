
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


def test_estimate_horizontal_shift_reports_correlation_peaks():

    rng = np.random.default_rng(42)

    image_a = rng.normal(size=(80, 120)).astype(np.float32)

    mirrored_b = np.roll(image_a, 8, axis=1)
    image_b = np.fliplr(mirrored_b)

    result = estimate_horizontal_shift(
        image_a=image_a,
        image_b=image_b,
        row_range=(5, 75),
        col_range=(10, 110),
        max_shift=20,
    )

    peaks = result["correlation_peaks"]

    assert len(peaks) > 0
    assert len(peaks) <= 5

    # The strongest reported peak must match the selected integer shift.
    assert peaks[0]["shift_pixels"] == result["integer_shift_pixels"]

    # Peaks must be ordered from highest to lowest correlation.
    peak_correlations = [
        peak["correlation"] for peak in peaks
    ]

    assert peak_correlations == sorted(
        peak_correlations,
        reverse=True,
    )
