
import pytest
import numpy as np
from types import SimpleNamespace

from ctscan.reconstruction import find_opposite_pairs
from ctscan.reconstruction import calculate_cor_offset
from ctscan.reconstruction import calculate_initial_cor
from ctscan.reconstruction import ConeBeamGeometry
from ctscan.reconstruction import create_cone_beam_geometry
from ctscan.reconstruction import calculate_cone_beam_weights
from ctscan.reconstruction import ramp_filter_projection
from ctscan.reconstruction import (ReconstructionGrid,create_reconstruction_coordinates,)
from ctscan.reconstruction import calculate_detector_coordinates


def test_calculate_initial_cor():
    config = {
        "SrcToObject": 235.161392211914,
        "SrcToDetector": 1147.123,
        "DetectorPixelSizeX": 0.2,
        "DetectorPixelsX": 2048,
        "ObjectOffsetX": 0.505766076888359,
    }

    cor = calculate_initial_cor(config)

    assert cor == pytest.approx(1035.8357, abs=0.001)

def test_missing_geometry_parameter():
    config = {
        "SrcToObject": 235.161392211914,
        "SrcToDetector": 1147.123,
    }

    with pytest.raises(ValueError, match="Missing XTekCT parameters"):
        calculate_initial_cor(config)

def test_invalid_source_distance():
    config = {
        "SrcToObject": 0,
        "SrcToDetector": 1147.123,
        "DetectorPixelSizeX": 0.2,
        "DetectorPixelsX": 2048,
        "ObjectOffsetX": 0.505766076888359,
    }

    with pytest.raises(ValueError, match="must be positive"):
        calculate_initial_cor(config)

def test_find_opposite_pairs():
    angle_data = SimpleNamespace(
        projection_numbers=[1, 2, 3, 4],
        angles=[0.0, 90.0, 180.0, 270.0],
    )

    pairs = find_opposite_pairs(angle_data)

    assert len(pairs) == 2

    assert pairs[0]["projection_a"] == 1
    assert pairs[0]["projection_b"] == 3

    assert pairs[1]["projection_a"] == 2
    assert pairs[1]["projection_b"] == 4

def test_find_opposite_pairs_across_zero_degrees():
    angle_data = SimpleNamespace(
        projection_numbers=[1, 2],
        angles=[350.0, 170.0],
    )

    pairs = find_opposite_pairs(angle_data)

    assert len(pairs) == 1
    assert pairs[0]["angular_error"] == 0.0

def test_find_opposite_pairs_ignores_missing_opposite():
    angle_data = SimpleNamespace(
        projection_numbers=[1, 2, 3],
        angles=[0.0, 90.0, 180.0],
    )

    pairs = find_opposite_pairs(angle_data)

    assert len(pairs) == 1
    assert pairs[0]["projection_a"] == 1
    assert pairs[0]["projection_b"] == 3

def test_calculate_cor_offset():
    cor_offset = calculate_cor_offset(
        cor_pixels=1035.8357,
        detector_pixels=2048,
    )

    assert cor_offset == pytest.approx(12.3357, abs=0.001)

def test_cone_beam_geometry():
    geometry = ConeBeamGeometry(
        source_to_object=235.161392,
        source_to_detector=1147.123,
        detector_pixel_size_x=0.2,
        detector_pixel_size_y=0.2,
        detector_pixels_x=2048,
        detector_pixels_y=2048,
        cor_x=1035.8357,
        detector_center_y=1023.5,
        cor_top=0.0,
        cor_bottom=0.0,
    )

    assert geometry.source_to_object == pytest.approx(235.161392)
    assert geometry.source_to_detector == pytest.approx(1147.123)
    assert geometry.cor_x == pytest.approx(1035.8357)
    assert geometry.detector_center_y == pytest.approx(1023.5)
    assert geometry.cor_top == pytest.approx(0.0)
    assert geometry.cor_bottom == pytest.approx(0.0)

def test_calculate_cone_beam_weights():
    geometry = ConeBeamGeometry(
        source_to_object=235.161392,
        source_to_detector=1147.123,
        detector_pixel_size_x=0.2,
        detector_pixel_size_y=0.2,
        detector_pixels_x=2048,
        detector_pixels_y=2048,
        cor_x=1035.8357,
        detector_center_y=1023.5,
        cor_top=0.0,
        cor_bottom=0.0,
    )

    weights = calculate_cone_beam_weights(geometry)

    assert weights.shape == (2048, 2048)
    assert weights.dtype == np.float32

    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0)
    assert np.all(weights <= 1)

    assert weights[1023, 1023] == pytest.approx(1.0, abs=0.001)
    assert geometry.detector_center_y == pytest.approx(1023.5)
    assert geometry.cor_top == pytest.approx(0.0)
    assert geometry.cor_bottom == pytest.approx(0.0)

def test_ramp_filter_projection():
    projection = np.ones((8, 16), dtype=np.float32)

    filtered = ramp_filter_projection(
        projection,
        detector_pixel_size_x=0.2,
    )

    assert filtered.shape == projection.shape
    assert filtered.dtype == np.float32
    assert np.all(np.isfinite(filtered))
    assert np.any(np.abs(filtered) > 0)

def test_reconstruction_grid():
    grid = ReconstructionGrid(
        width=344,
        height=306,
        pixel_size_x=0.041000205,
        pixel_size_y=0.041000205,
    )

    assert grid.width == 344
    assert grid.height == 306
    assert grid.pixel_size_x == pytest.approx(0.041000205)
    assert grid.pixel_size_y == pytest.approx(0.041000205)

def test_create_reconstruction_coordinates():
    grid = ReconstructionGrid(
        width=344,
        height=306,
        pixel_size_x=0.041000205,
        pixel_size_y=0.041000205,
    )

    x, y = create_reconstruction_coordinates(grid)

    assert x.shape == (306, 344)
    assert y.shape == (306, 344)

    # Coordinates should be symmetric around the origin.
    assert x[0, 0] == pytest.approx(-x[0, -1])
    assert y[0, 0] == pytest.approx(-y[-1, 0])

    # Check physical distance between neighbouring pixels.
    assert x[0, 1] - x[0, 0] == pytest.approx(0.041000205)
    assert y[0, 0] - y[1, 0] == pytest.approx(0.041000205)

def test_calculate_detector_coordinates_at_zero_degrees():
    geometry = ConeBeamGeometry(
        source_to_object=235.161392,
        source_to_detector=1147.123,
        detector_pixel_size_x=0.2,
        detector_pixel_size_y=0.2,
        detector_pixels_x=2048,
        detector_pixels_y=2048,
        cor_x=1035.8357,
        detector_center_y=1023.5,
        cor_top=0.0,
        cor_bottom=0.0,
    )

    x = np.array([[0.0]], dtype=np.float32)
    y = np.array([[0.0]], dtype=np.float32)

    detector_u, detector_v = calculate_detector_coordinates(
        x, y, 0.0, geometry
    )

    assert detector_u[0, 0] == pytest.approx(1035.8357)
    assert detector_v[0, 0] == pytest.approx(1023.5)

def test_bilinear_interpolation():
    from ctscan.reconstruction import bilinear_interpolation

    projection = np.array(
        [
            [100, 200],
            [300, 400],
        ],
        dtype=np.float32,
    )

    detector_u = np.array([0.5])
    detector_v = np.array([0.5])

    result = bilinear_interpolation(
        projection,
        detector_u,
        detector_v,
    )

    assert result.shape == (1,)
    assert result.dtype == np.float32
    assert result[0] == pytest.approx(250.0)

def test_bilinear_interpolation_outside_detector():
    from ctscan.reconstruction import bilinear_interpolation

    projection = np.ones((2, 2), dtype=np.float32)

    detector_u = np.array([-1.0, 2.0])
    detector_v = np.array([0.5, 0.5])

    result = bilinear_interpolation(
        projection,
        detector_u,
        detector_v,
    )

    assert np.all(result == 0)

def test_backproject_projection():
    from ctscan.reconstruction import (
        ConeBeamGeometry,
        backproject_projection,
    )

    geometry = ConeBeamGeometry(
        source_to_object=10.0,
        source_to_detector=20.0,
        detector_pixel_size_x=1.0,
        detector_pixel_size_y=1.0,
        detector_pixels_x=4,
        detector_pixels_y=4,
        cor_x=1.5,
        detector_center_y=1.5,
        cor_top=0.0,
        cor_bottom=0.0,
    )

    projection = np.full(
        (4, 4),
        2.0,
        dtype=np.float32,
    )

    x = np.array([[0.0]])
    y = np.array([[0.0]])

    result = backproject_projection(
        projection,
        0.0,
        x,
        y,
        geometry,
    )

    assert result.shape == (1, 1)
    assert result.dtype == np.float32
    assert result[0, 0] == pytest.approx(2.0)

def test_prepare_projection():
    from ctscan.reconstruction import (
        ConeBeamGeometry,
        prepare_projection,
    )

    geometry = ConeBeamGeometry(
        source_to_object=10.0,
        source_to_detector=20.0,
        detector_pixel_size_x=1.0,
        detector_pixel_size_y=1.0,
        detector_pixels_x=4,
        detector_pixels_y=4,
        cor_x=1.5,
        detector_center_y=1.5,
        cor_top=0.0,
        cor_bottom=0.0,
    )

    projection = np.ones((4, 4), dtype=np.float32)

    result = prepare_projection(projection, geometry)

    assert result.shape == (4, 4)
    assert result.dtype == np.float32
    assert np.all(np.isfinite(result))

def test_calculate_angular_weights():
    from ctscan.reconstruction import calculate_angular_weights

    angles = np.array([0.0, 90.0, 180.0, 270.0])

    weights = calculate_angular_weights(angles)

    assert weights.shape == (4,)
    assert np.all(weights > 0)

    assert np.sum(weights) == pytest.approx(
        2.0 * np.pi
    )

def test_reconstruct_slice(tmp_path):
    import tifffile

    from ctscan.reconstruction import (
        ConeBeamGeometry,
        ReconstructionGrid,
        reconstruct_slice,
    )

    geometry = ConeBeamGeometry(
        source_to_object=10.0,
        source_to_detector=20.0,
        detector_pixel_size_x=1.0,
        detector_pixel_size_y=1.0,
        detector_pixels_x=4,
        detector_pixels_y=4,
        cor_x=1.5,
        detector_center_y=1.5,
        cor_top=0.0,
        cor_bottom=0.0,
    )

    projection_files = []

    for index in range(4):
        filename = tmp_path / f"projection_{index}.tif"

        tifffile.imwrite(
            filename,
            np.full((4, 4), 100, dtype=np.uint16),
        )

        projection_files.append(filename)

    angles = np.array([0.0, 90.0, 180.0, 270.0])

    grid = ReconstructionGrid(
        width=2,
        height=2,
        pixel_size_x=1.0,
        pixel_size_y=1.0,
    )

    result = reconstruct_slice(
        projection_files,
        angles,
        geometry,
        grid,
    )

    assert result.shape == (2, 2)
    assert result.dtype == np.float32
    assert np.all(np.isfinite(result))