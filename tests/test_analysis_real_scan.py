
import os
from pathlib import Path

import numpy as np
import pytest

from ctscan.analysis import estimate_horizontal_shift
from ctscan.io.angles import read_angles
from ctscan.io.projections import (
    find_projection_files,
    match_projections,
    load_projection,
)


def test_register_real_opposite_projections():

    # Get the scan directory from the environment variable.
    scan_dir_value = os.environ.get("CTSCAN_TEST_SCAN_DIR")

    if not scan_dir_value:
        pytest.skip("CTSCAN_TEST_SCAN_DIR is not set.")

    scan_dir = Path(scan_dir_value)

    assert scan_dir.is_dir(), f"Scan folder not found: {scan_dir}"

    # Find the scan angle file.
    angle_files = list(scan_dir.glob("*_ctdata.txt"))

    assert len(angle_files) == 1, (
        f"Expected one _ctdata.txt file, found {len(angle_files)}."
    )

    angle_data = read_angles(angle_files[0])

    # Match projection TIFF files with their recorded angles.
    projection_set = match_projections(
        find_projection_files(scan_dir),
        angle_data,
    )

    numbers = projection_set.projection_numbers

    # Use the same exact opposite projection pair.
    number_a, number_b = 1, 1501

    assert number_a in numbers
    assert number_b in numbers

    index_a = int(np.where(numbers == number_a)[0][0])
    index_b = int(np.where(numbers == number_b)[0][0])

    image_a = load_projection(projection_set.files[index_a])
    image_b = load_projection(projection_set.files[index_b])

    # --------------------------------------------------
    # Diagnostic: inspect competing correlation peaks.
    # --------------------------------------------------

    
    diagnostic_regions = [
        ("Upper-left", (250, 415), (850, 1100)),
        ("Upper-right", (250, 415), (1000, 1250)),
        ("Middle-left", (580, 745), (850, 1100)),
        ("Middle-right", (580, 745), (1000, 1250)),
    ]

    print("\n========== SECOND PAIR CORRELATION DIAGNOSTIC ==========")

    for name, row_range, col_range in diagnostic_regions:

        result = estimate_horizontal_shift(
            image_a=image_a,
            image_b=image_b,
            row_range=row_range,
            col_range=col_range,
            max_shift=100,
        )

        print(f"\n{name}")
        print(f"Selected shift: {result['shift_pixels']:.4f} px")
        print(f"Best correlation: {result['correlation']:.5f}")

        print("Five strongest peaks:")

        for peak in result["correlation_peaks"]:
            print(
                f"  Shift: {peak['shift_pixels']:8d} px | "
                f"Correlation: {peak['correlation']:.5f}"
            )

        assert np.isfinite(result["shift_pixels"])
        assert np.isfinite(result["correlation"])

