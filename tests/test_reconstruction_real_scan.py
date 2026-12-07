import os
from pathlib import Path

import numpy as np
import pytest
import tifffile

from ctscan.io.angles import read_angles
from ctscan.io.projections import (
    find_projection_files,
    match_projections,
)
from ctscan.io.xtekct import parse_xtekct

from ctscan.reconstruction import (
    create_cone_beam_geometry,
    ReconstructionGrid,
    reconstruct_slice,
)


def test_reconstruct_real_scan():

    scan_dir_value = os.environ.get("CTSCAN_TEST_SCAN_DIR")

    if not scan_dir_value:
        pytest.skip("CTSCAN_TEST_SCAN_DIR is not set.")

    scan_dir = Path(scan_dir_value)

    xtekct_file = scan_dir / (
        "Lunga_OlivChloriFluoriApatite130kV _469.xtekct"
    )

    angle_files = list(scan_dir.glob("*_ctdata.txt"))

    assert xtekct_file.is_file()
    assert len(angle_files) == 1

    xtekct = parse_xtekct(xtekct_file)

    # Match projection images with their acquisition angles.
    angle_data = read_angles(angle_files[0])

    projection_set = match_projections(
        find_projection_files(scan_dir),
        angle_data,
    )

    assert len(projection_set.files) == len(projection_set.angles)
    assert len(projection_set.files) >= 2

    # Start with the detector's geometric centre as COR.
    geometry = create_cone_beam_geometry(
        xtekct,
        cor_x=1023.5,
    )

    # Initial reconstruction grid.
    grid = ReconstructionGrid(
        width=344,
        height=306,
        pixel_size_x=0.041000204,
        pixel_size_y=0.041000204,
    )

    print(f"\nMatched projections: {len(projection_set.files)}")
    print(f"COR: {geometry.cor_x} pixels")

    # Reconstruct one central slice.
    reconstruction = reconstruct_slice(
        projection_files=projection_set.files,
        angles=projection_set.angles,
        geometry=geometry,
        grid=grid,
        i0=60000.0,
    )

    assert reconstruction.shape == (306, 344)
    assert np.all(np.isfinite(reconstruction))

    output_file = Path.cwd() / "reconstruction_preview.tif"

    tifffile.imwrite(output_file, reconstruction)

    print(f"Reconstruction saved to: {output_file}")
    print(f"Minimum: {reconstruction.min()}")
    print(f"Maximum: {reconstruction.max()}")

def test_save_central_row_sinogram():
    scan_dir = Path(os.environ["CTSCAN_TEST_SCAN_DIR"])

    angle_files = list(scan_dir.glob("*_ctdata.txt"))
    assert len(angle_files) == 1

    angle_data = read_angles(angle_files[0])

    projection_files = find_projection_files(scan_dir)
    projection_set = match_projections(
        projection_files,
        angle_data,
    )

    # Select 360 projections across the full rotation.
    selected_indices = np.linspace(
        0,
        len(projection_set.files) - 1,
        360,
        dtype=int,
    )

    selected_files = [
        projection_set.files[i]
        for i in selected_indices
    ]

    # The detector centre lies halfway between rows 1023 and 1024.
    sinogram = np.empty((360, 2048), dtype=np.float32)

    for i, filename in enumerate(selected_files):
        projection = tifffile.imread(filename)

        sinogram[i] = (
            projection[1023, :].astype(np.float32)
            + projection[1024, :].astype(np.float32)
        ) / 2.0

    output_path = Path("central_row_sinogram.tif")
    tifffile.imwrite(output_path, sinogram)

    print(f"Sinogram saved to: {output_path.resolve()}")
    print(f"Sinogram shape: {sinogram.shape}")

    column_profile = np.median(sinogram, axis=0)
    profile_image = np.tile(
    column_profile[np.newaxis, :],
    (100, 1),
    )

    tifffile.imwrite(
        "detector_column_profile.tif",
        profile_image,
    )
    print("Column profile:")
    print(f"Minimum: {column_profile.min()}")
    print(f"Maximum: {column_profile.max()}")
    print(f"Standard deviation: {column_profile.std()}")