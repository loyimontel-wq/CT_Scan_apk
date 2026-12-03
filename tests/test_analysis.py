
import numpy as np
import pytest

from ctscan.analysis import estimate_horizontal_shift


def test_estimate_horizontal_shift():

    # Create a reproducible artificial image
    rng = np.random.default_rng(42)

    image_a = rng.normal(
        loc=1000,
        scale=100,
        size=(100, 120),
    ).astype(np.float32)

    # Introduce a known horizontal displacement
    known_shift = 8

    mirrored_b = np.roll(
        image_a,
        known_shift,
        axis=1,
    )

    # Reverse the mirroring so the function
    # receives an unmirrored second projection
    image_b = np.fliplr(mirrored_b)

    # Estimate the displacement
    result = estimate_horizontal_shift(
        image_a=image_a,
        image_b=image_b,
        row_range=(0, 100),
        col_range=(0, 120),
        max_shift=15,
    )

    # Check the estimated result
    assert result["integer_shift_pixels"] == -known_shift

    assert abs(
        result["shift_pixels"] + known_shift
    ) < 0.5

    assert result["correlation"] > 0.99


def test_estimate_horizontal_shift_rejects_different_shapes():

    image_a = np.zeros((100, 120))
    image_b = np.zeros((100, 100))

    with pytest.raises(ValueError):
        estimate_horizontal_shift(
            image_a=image_a,
            image_b=image_b,
            row_range=(0, 100),
            col_range=(0, 100),
        )


def test_estimate_horizontal_shift_with_off_centre_roi():

    rng = np.random.default_rng(123)

    image_a = rng.normal(
        loc=1000,
        scale=100,
        size=(100, 160),
    ).astype(np.float32)

    known_shift = 6

    mirrored_b = np.roll(
        image_a,
        known_shift,
        axis=1,
    )

    image_b = np.fliplr(mirrored_b)

    result = estimate_horizontal_shift(
        image_a=image_a,
        image_b=image_b,
        row_range=(10, 90),
        col_range=(40, 100),
        max_shift=15,
    )

    assert result["integer_shift_pixels"] == -known_shift

    assert abs(
        result["shift_pixels"] + known_shift
    ) < 0.5

    assert result["correlation"] > 0.99




def test_estimate_horizontal_shift_reports_correlation_peaks():

    rng = np.random.default_rng(42)

    image_a = rng.normal(
        size=(80, 120)
    ).astype(np.float32)

    mirrored_b = np.roll(
        image_a,
        8,
        axis=1,
    )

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

    assert (
        peaks[0]["shift_pixels"]
        == result["integer_shift_pixels"]
    )

    peak_correlations = [
        peak["correlation"] for peak in peaks
    ]

    assert peak_correlations == sorted(
        peak_correlations,
        reverse=True,
    )
