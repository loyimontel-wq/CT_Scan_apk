import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctscan_fixed import reconstruction as rec  # noqa: E402
from ctscan_fixed.preprocessing import bin2d, log_transform  # noqa: E402
import ct_recon_reference as ref  # noqa: E402  (the validated single-file script)

SOD, SDD = 100.0, 300.0
DU = DV = 0.3
NU, NV = 160, 128
UC = (NU - 1) / 2 + 3.3            # axis column (offset from the detector centre)
VC = (NV - 1) / 2
I0 = 60000.0
MU1, MU2 = 0.05, 0.10
# (x, y, z, radius, mu) in mm
SPHERES = [(2.0, -1.5, 0.0, 3.5, MU1), (-3.0, 2.5, 3.0, 2.0, MU2)]
VOXEL = DU / (SDD / SOD)           # 0.1 mm


def simulate(angles_deg, spheres=SPHERES, uc=UC):
    """Exact line integrals of spheres for the module's geometry convention."""
    cols, rows = np.arange(NU), np.arange(NV)
    uu, vv = np.meshgrid((cols - uc) * DU, (VC - rows) * DV)
    images = []
    for angle in angles_deg:
        t = np.deg2rad(angle)
        to_source = np.array([-np.sin(t), np.cos(t), 0.0])
        e_u = np.array([np.cos(t), np.sin(t), 0.0])
        e_z = np.array([0.0, 0.0, 1.0])
        source = SOD * to_source
        pixel = (SOD - SDD) * to_source + uu[..., None] * e_u + vv[..., None] * e_z
        ray = pixel - source
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        p = np.zeros((NV, NU))
        for cx, cy, cz, radius, mu in spheres:
            w = np.array([cx, cy, cz]) - source
            along = ray @ w
            perp2 = w @ w - along ** 2
            p += np.where(perp2 < radius ** 2, 2 * mu * np.sqrt(np.maximum(radius ** 2 - perp2, 0)), 0)
        images.append(np.round(I0 * np.exp(-p)).astype(np.uint16))
    return images


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scan")
    angles = np.arange(0.0, 360.0, 1.0)
    images = simulate(angles)
    files = []
    for i, image in enumerate(images):
        path = folder / f"scan_{i + 1:04d}.tif"
        tifffile.imwrite(path, image)
        files.append(path)
    geometry = rec.create_cone_beam_geometry(
        {"SrcToObject": SOD, "SrcToDetector": SDD, "DetectorPixelSizeX": DU,
         "DetectorPixelSizeY": DV, "DetectorPixelsX": NU, "DetectorPixelsY": NV},
        cor_x=UC,
    )
    return {"files": files, "images": images, "angles": angles, "geometry": geometry}


def disc_mask(grid_size, cx_mm, cy_mm, radius_mm):
    xs = (np.arange(grid_size) - (grid_size - 1) / 2) * VOXEL
    x, y = np.meshgrid(xs, xs)
    return (x - cx_mm) ** 2 + (y - cy_mm) ** 2 < radius_mm ** 2


def row_for_z(z_mm):
    return int(round(VC - z_mm / VOXEL))


# ------------------------------------------------------------- quantitative
def test_values_are_in_inverse_mm_and_air_is_zero(scan):
    row = row_for_z(0.0)
    sl = rec.reconstruct_slice(scan["files"], scan["angles"], scan["geometry"], row=row,
                               window="ramlak", cutoff=1.0)
    inside = sl[disc_mask(NU, 2.0, -1.5, 2.5)].mean()
    assert inside == pytest.approx(MU1, rel=0.03)
    far = ~disc_mask(NU, 2.0, -1.5, 5.5) & disc_mask(NU, 0, 0, 6.5)
    assert abs(sl[far].mean()) < 0.003


def test_slices_off_the_midplane_use_the_true_cone_beam_row(scan):
    """Sphere 2 only exists at z = 1..5 mm. A fan-beam (single row) back-projection
    would put it in the mid-plane slice and miss it at z = 3 mm."""
    mid = rec.reconstruct_slice(scan["files"], scan["angles"], scan["geometry"], row=row_for_z(0.0),
                                window="ramlak", cutoff=1.0)
    high = rec.reconstruct_slice(scan["files"], scan["angles"], scan["geometry"], row=row_for_z(3.0),
                                 window="ramlak", cutoff=1.0)
    s2 = disc_mask(NU, -3.0, 2.5, 1.2)
    assert high[s2].mean() == pytest.approx(MU2, rel=0.05)
    assert abs(mid[s2].mean()) < 0.005
    # sphere 1 at z = 3 mm is a smaller disc, still the right value
    assert high[disc_mask(NU, 2.0, -1.5, 1.0)].mean() == pytest.approx(MU1, rel=0.05)


def test_orientation_matches_the_stated_convention(scan):
    sl = rec.reconstruct_slice(scan["files"], scan["angles"], scan["geometry"], row=row_for_z(0.0),
                               window="ramlak", cutoff=1.0)
    mask = disc_mask(NU, 2.0, -1.5, 3.0)
    weights = np.where(mask, np.clip(sl, 0, None), 0)
    rows, cols = np.indices(sl.shape)
    col_c = (weights * cols).sum() / weights.sum()
    row_c = (weights * rows).sum() / weights.sum()
    assert col_c == pytest.approx((NU - 1) / 2 + 2.0 / VOXEL, abs=0.7)
    assert row_c == pytest.approx((NU - 1) / 2 - 1.5 / VOXEL, abs=0.7)


def test_matches_the_validated_single_file_script(scan):
    row = row_for_z(0.0)
    proj = np.stack([-np.log(np.clip(im.astype(np.float32) / I0, 1e-4, None)) for im in scan["images"]])
    geo = ref.Geometry(SOD, SDD, DU, DV, NU, NV, cor_px=UC - (NU - 1) / 2)
    expected = ref.fdk(proj, scan["angles"], geo, z_range=(row, row + 1), window="hann",
                       cutoff=0.8, backend="numpy", verbose=False)[0]
    got = rec.reconstruct_slice(scan["files"], scan["angles"], scan["geometry"], row=row,
                                window="hann", cutoff=0.8)
    assert np.abs(got - expected).max() < 5e-4          # mu = 0.05, so < 1 %


# --------------------------------------------------------------- COR finding
def test_centroid_cor_estimate(scan):
    cor = rec.estimate_cor_x(scan["files"], scan["geometry"], step=2)
    assert cor == pytest.approx(UC, abs=0.3)


def test_cor_offset_helpers():
    assert rec.calculate_cor_offset(82.8, 160) == pytest.approx(3.3)
    geometry = rec.create_cone_beam_geometry(
        {"SrcToObject": SOD, "SrcToDetector": SDD, "DetectorPixelSizeX": DU,
         "DetectorPixelSizeY": DV, "DetectorPixelsX": NU, "DetectorPixelsY": NV})
    assert rec.with_cor(geometry, 81.0).cor_x == 81.0


# -------------------------------------------------------------------- binning
def test_binning_two(scan):
    xtekct = {"SrcToObject": SOD, "SrcToDetector": SDD, "DetectorPixelSizeX": DU,
              "DetectorPixelSizeY": DV, "DetectorPixelsX": NU, "DetectorPixelsY": NV}
    geometry = rec.create_cone_beam_geometry(xtekct, cor_x=(UC - 0.5) / 2, binning=2)
    assert (geometry.detector_pixels_x, geometry.detector_pixels_y) == (NU // 2, NV // 2)
    row = int(round(geometry.detector_center_y))
    sl = rec.reconstruct_slice(scan["files"][::2], scan["angles"][::2], geometry, row=row, binning=2,
                               window="ramlak", cutoff=1.0)
    voxel = geometry.virtual_pixel_size_x
    xs = (np.arange(NU // 2) - (NU // 2 - 1) / 2) * voxel
    x, y = np.meshgrid(xs, xs)
    mask = (x - 2.0) ** 2 + (y + 1.5) ** 2 < 2.0 ** 2
    assert sl[mask].mean() == pytest.approx(MU1, rel=0.06)


# ------------------------------------------------------------------- angles
def test_angular_weights_even_full_turn():
    w = rec.calculate_angular_weights(np.arange(0, 360, 1.0))
    assert w.sum() == pytest.approx(2 * np.pi)
    assert np.allclose(w, np.deg2rad(1.0))


def test_angular_weights_descending_wrapped_and_overshoot():
    base = np.arange(0, 360, 1.0)
    for angles in (base[::-1], (base + 200.0) % 360.0, np.append(base, 360.0)):
        w = rec.calculate_angular_weights(angles)
        assert w.sum() == pytest.approx(2 * np.pi, rel=1e-6)
        assert np.all(w >= 0)


def test_angular_weights_follow_real_spacing():
    angles = np.sort(np.random.default_rng(1).uniform(0, 360, 400))
    w = rec.calculate_angular_weights(angles)
    assert w.sum() == pytest.approx(2 * np.pi, rel=1e-6)
    assert w.std() > 0                                   # not just 2*pi/n


def test_partial_scan_is_refused_unless_allowed(scan):
    files, angles = scan["files"][:120], scan["angles"][:120]
    with pytest.raises(ValueError, match="cover only"):
        rec.reconstruct_slice(files, angles, scan["geometry"])
    rec.reconstruct_slice(files, angles, scan["geometry"], row=NV // 2, allow_partial=True)


def test_full_turn_gets_half_weight_scale(scan):
    """Using only every second projection must give the same values (weights follow spacing)."""
    row = row_for_z(0.0)
    a = rec.reconstruct_slice(scan["files"], scan["angles"], scan["geometry"], row=row,
                              window="ramlak", cutoff=1.0)
    b = rec.reconstruct_slice(scan["files"][::2], scan["angles"][::2], scan["geometry"], row=row,
                              window="ramlak", cutoff=1.0)
    m = disc_mask(NU, 2.0, -1.5, 2.5)
    assert b[m].mean() == pytest.approx(a[m].mean(), rel=0.03)


# ------------------------------------------------------------------- filter
def test_ramp_response_is_the_ramp():
    response, n_fft = rec.make_ramp_filter(160, 0.1, window="ramlak", cutoff=1.0)
    freq = np.fft.rfftfreq(n_fft, d=0.1)
    mid = (freq > 0.5) & (freq < 4.5)
    assert np.allclose(response[mid], freq[mid], rtol=0.02)
    assert abs(response[0]) < 0.01 * freq.max()


def test_filter_validation():
    with pytest.raises(ValueError):
        rec.make_ramp_filter(160, -1.0)
    with pytest.raises(ValueError):
        rec.make_ramp_filter(160, 0.1, window="nope")
    with pytest.raises(ValueError):
        rec.make_ramp_filter(160, 0.1, cutoff=0.0)


# ------------------------------------------------------------- interpolation
def test_bilinear_is_exact_on_a_plane_and_zero_outside():
    rows, cols = np.mgrid[0:6, 0:8]
    image = (2.0 * cols + 3.0 * rows).astype(np.float32)
    u = np.array([0.0, 2.5, 7.0, -0.1, 7.2])
    v = np.array([0.0, 1.25, 5.0, 2.0, 2.0])
    out = rec.bilinear_interpolation(image, u, v)
    assert out[:3] == pytest.approx(2 * u[:3] + 3 * v[:3])
    assert out[3] == 0 and out[4] == 0


# ------------------------------------------------------------ preprocessing
def test_log_transform_flat_dark_and_bad_pixels():
    raw = np.array([[60000, 30000], [0, np.nan]], dtype=np.float32)
    att, bad = log_transform(raw, i0=60000.0)
    assert att[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert att[0, 1] == pytest.approx(np.log(2), rel=1e-5)
    assert att[1, 0] == pytest.approx(-np.log(1e-4), rel=1e-5)   # opaque, not air
    assert att[1, 1] == 0.0                                       # unknown -> no signal
    assert bad.tolist() == [[False, False], [True, True]]

    flat = np.full((2, 2), 50000.0, np.float32)
    dark = np.full((2, 2), 1000.0, np.float32)
    raw2 = np.full((2, 2), 25500.0, np.float32)
    att2, _ = log_transform(raw2, flat=flat, dark=dark)
    assert att2 == pytest.approx(np.full((2, 2), np.log(2)), rel=1e-5)


def test_bin2d():
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert bin2d(a, 2).tolist() == [[2.5, 4.5], [10.5, 12.5]]
    assert bin2d(np.ones((5, 5), np.float32), 2).shape == (2, 2)
    with pytest.raises(ValueError):
        bin2d(a, 0)


def test_geometry_validation():
    good = {"SrcToObject": SOD, "SrcToDetector": SDD, "DetectorPixelSizeX": DU,
            "DetectorPixelSizeY": DV, "DetectorPixelsX": NU, "DetectorPixelsY": NV}
    with pytest.raises(ValueError):
        rec.create_cone_beam_geometry({**good, "SrcToDetector": 50.0})
    with pytest.raises(ValueError):
        rec.create_cone_beam_geometry({k: v for k, v in good.items() if k != "SrcToObject"})
