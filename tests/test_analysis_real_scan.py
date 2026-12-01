
import os
from pathlib import Path

import numpy as np
import pytest

from ctscan.analysis import estimate_horizontal_shift
from ctscan.io.angles import read_angles
from ctscan.io.projections import find_projection_files, match_projections, load_projection


def test_register_real_opposite_projections():

    scan_dir_value = os.environ.get("CTSCAN_TEST_SCAN_DIR")

    if not scan_dir_value:
        pytest.skip("CTSCAN_TEST_SCAN_DIR is not set.")

    scan_dir = Path(scan_dir_value)

    assert scan_dir.is_dir(), f"Scan folder not found: {scan_dir}"

    angle_files = list(scan_dir.glob("*_ctdata.txt"))

    assert len(angle_files) == 1, (
        f"Expected one _ctdata.txt file, found {len(angle_files)}."
    )

    angle_data = read_angles(angle_files[0])

    projection_set = match_projections(
        find_projection_files(scan_dir),
        angle_data,
    )

    numbers = projection_set.projection_numbers

    assert 794 in numbers, "Projection 794 was not matched."
    assert 2295 in numbers, "Projection 2295 was not matched."

    index_a = numbers.index(794)
    index_b = numbers.index(2295)

    image_a = load_projection(projection_set.files[index_a])
    image_b = load_projection(projection_set.files[index_b])

    assert image_a.shape == (2048, 2048)
    assert image_b.shape == (2048, 2048)

    result = estimate_horizontal_shift(
        image_a=image_a,
        image_b=image_b,
        row_range=(250, 1900),
        col_range=(850, 1250),
        max_shift=50,
    )

    print("\n========== REAL PROJECTION REGISTRATION ==========")
    print("Projection A: 794")
    print("Projection B: 2295")
    print(f"Horizontal shift: {result['shift_pixels']:.4f} px")
    print(f"Integer shift: {result['integer_shift_pixels']} px")
    print(f"Correlation: {result['correlation']:.5f}")

    assert np.isfinite(result["shift_pixels"])
    assert np.isfinite(result["correlation"])
    assert result["correlation"] > 0.5
