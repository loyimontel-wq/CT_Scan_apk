"""End-to-end tests of everything the GUI calls (no Qt needed): a fake Nikon
scan folder -> load_scan -> COR estimate -> reconstruction -> export."""
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctscan import jobs, reconstruction as rec  # noqa: E402
from ctscan.cor_shift import estimate_cor_from_pairs, estimate_horizontal_shift  # noqa: E402
from ctscan.export import save_volume, to_uint16  # noqa: E402
import test_reconstruction as T  # noqa: E402  (phantom simulator)


@pytest.fixture(scope="module")
def scan_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("Nikon scan [2026-01-01 10.00.00]")   # brackets like real folders
    angles = np.arange(0.0, 360.0, 1.0)
    for i, image in enumerate(T.simulate(angles)):
        tifffile.imwrite(folder / f"scan_{i + 1:04d}.tif", image)
    (folder / "scan.xtekct").write_text(
        "[XTekCT]\n"
        f"SrcToObject={T.SOD}\nSrcToDetector={T.SDD}\n"
        f"DetectorPixelsX={T.NU}\nDetectorPixelsY={T.NV}\n"
        f"DetectorPixelSizeX={T.DU}\nDetectorPixelSizeY={T.DV}\n"
        f"Projections={len(angles)}\nWhiteLevel={int(T.I0)}\n"
        "CentreOfRotationTop=0.1\nCentreOfRotationBottom=0.1\n"
    )
    rows = "\n".join(f"{i + 1}\t{a:.3f}\t4000" for i, a in enumerate(angles))
    (folder / "scan_ctdata.txt").write_text(f"Projection\tAngle (deg)\tTime\n{rows}\n")
    return folder


@pytest.fixture(scope="module")
def scan(scan_folder):
    return jobs.load_scan(scan_folder / "scan.xtekct")


def test_load_scan_gathers_tiffs_and_angles(scan):
    assert len(scan.projection_files) == 360
    assert scan.n_matched == 360
    assert scan.white_level == T.I0
    assert scan.warnings == []
    assert scan.projection_set.angles[10] == pytest.approx(10.0)


def test_load_scan_warns_when_folder_is_incomplete(scan_folder, tmp_path):
    part = tmp_path / "partial"
    part.mkdir()
    for f in sorted(scan_folder.glob("*.tif"))[:100]:
        (part / f.name).write_bytes(f.read_bytes())
    for name in ("scan.xtekct", "scan_ctdata.txt"):
        (part / name).write_bytes((scan_folder / name).read_bytes())
    s = jobs.load_scan(part / "scan.xtekct")
    text = " ".join(s.warnings)
    assert "100 of the 360" in text and "cover only" in text
    with pytest.raises(ValueError, match="cover only"):
        jobs.run_reconstruction(s.projection_set, s.xtekct, jobs.ReconstructionSettings(binning=2, step=1))


def test_air_level(scan):
    assert jobs.measure_air_level(scan.projection_files[0]) == pytest.approx(T.I0, rel=0.002)


def test_job_size_estimate(scan):
    size = jobs.estimate_job_size(scan.xtekct, jobs.ReconstructionSettings(binning=2, step=3), 360)
    assert size["shape_zyx"] == (T.NV // 2, T.NU // 2, T.NU // 2)
    assert size["projections_used"] == 120
    assert size["gigabytes"] == pytest.approx(64 * 80 * 80 * 4 / 1e9)


def test_cor_estimate_centroid_and_opposing_agree_with_truth(scan):
    settings = jobs.ReconstructionSettings(binning=1, step=1)
    got = jobs.estimate_cor(scan.projection_set, scan.xtekct, settings)
    true_offset = T.UC - (T.NU - 1) / 2
    assert got["centroid_offset_px"] == pytest.approx(true_offset, abs=0.3)
    assert got["opposing"] is not None
    assert got["opposing"]["offset_px"] == pytest.approx(true_offset, abs=0.3)
    assert got["opposing"]["n_pairs_used"] >= 6


def test_single_pair_is_not_enough_but_the_average_is(scan):
    """Why the GUI averages pairs: single 0/180 and 90/270 pairs are biased in opposite directions."""
    true_offset = T.UC - (T.NU - 1) / 2

    def att(index):
        return rec.load_attenuation(scan.projection_set.files[index], i0=T.I0)

    def one(i, j):
        r = estimate_horizontal_shift(att(i), att(j), (T.NV // 4, 3 * T.NV // 4), (0, T.NU), 20)
        return r["shift_pixels"] / 2

    single = [one(0, 180), one(90, 270)]
    assert max(abs(s - true_offset) for s in single) > 0.35           # a lone pair misses
    assert abs(np.mean(single) - true_offset) < 0.2                   # orthogonal pairs cancel


def test_pairs_estimator_rejects_empty_and_poor_input():
    with pytest.raises(ValueError):
        estimate_cor_from_pairs([], lambda n: None, 100)
    rng = np.random.default_rng(0)
    noise = {1: rng.normal(size=(40, 100)), 2: rng.normal(size=(40, 100))}
    pairs = [{"projection_a": 1, "projection_b": 2, "angle_a": 0.0, "angle_b": 180.0}]
    with pytest.raises(ValueError, match="correlated"):
        estimate_cor_from_pairs(pairs, lambda n: noise[n], 100, max_shift=5)


def test_shift_function_sign_and_value_for_the_original_test_data():
    """The in-module test never checked the shift. Mirrored B equals A moved right by 8,
    so B must move LEFT by 8 -> -8 (matches the docstring)."""
    rng = np.random.default_rng(42)
    a = rng.normal(size=(80, 120)).astype(np.float32)
    b = np.fliplr(np.roll(a, 8, axis=1))
    r = estimate_horizontal_shift(a, b, (5, 75), (10, 110), 20)
    assert r["integer_shift_pixels"] == -8
    assert r["shift_pixels"] == pytest.approx(-8, abs=0.05)
    peaks = r["correlation_peaks"]
    assert peaks[0]["shift_pixels"] == r["integer_shift_pixels"]
    assert [p["correlation"] for p in peaks] == sorted((p["correlation"] for p in peaks), reverse=True)


def test_full_reconstruction_job_auto_and_set_value(scan):
    progress = []
    s = jobs.ReconstructionSettings(binning=2, step=2, window="ramlak", cutoff=1.0, z_rows=(28, 36))
    result = jobs.run_reconstruction(scan.projection_set, scan.xtekct, s,
                                     progress=lambda stage, d, t: progress.append((stage, d, t)))
    assert result.volume.shape == (8, T.NU // 2, T.NU // 2)
    assert progress[-1] == ("Reconstructing", 180, 180)
    assert any(p[0] == "Finding centre of rotation" for p in progress)

    voxel = result.voxel_mm
    xs = (np.arange(T.NU // 2) - (T.NU // 2 - 1) / 2) * voxel
    x, y = np.meshgrid(xs, xs)
    inside = (x - 2.0) ** 2 + (y + 1.5) ** 2 < 2.0 ** 2
    assert result.volume[4][inside].mean() == pytest.approx(T.MU1, rel=0.07)

    # same job with the true COR typed in (unbinned px from centre) gives nearly the same image
    true_offset = T.UC - (T.NU - 1) / 2
    s2 = jobs.ReconstructionSettings(binning=2, step=2, window="ramlak", cutoff=1.0, z_rows=(28, 36),
                                     cor_mode="value", cor_offset_px=true_offset)
    r2 = jobs.run_reconstruction(scan.projection_set, scan.xtekct, s2)
    assert r2.cor_info["method"] == "set by user"
    assert r2.volume[4][inside].mean() == pytest.approx(T.MU1, rel=0.07)

    # a wrong COR is visibly worse (value drops / smears)
    s3 = jobs.ReconstructionSettings(binning=2, step=2, window="ramlak", cutoff=1.0, z_rows=(28, 36),
                                     cor_mode="value", cor_offset_px=true_offset + 6)
    r3 = jobs.run_reconstruction(scan.projection_set, scan.xtekct, s3)
    assert abs(r3.volume[4][inside].mean() - T.MU1) > abs(r2.volume[4][inside].mean() - T.MU1)


def test_job_can_be_cancelled(scan):
    counter = {"n": 0}

    def cancelled():
        counter["n"] += 1
        return counter["n"] > 30

    with pytest.raises(jobs.JobCancelled):
        jobs.run_reconstruction(scan.projection_set, scan.xtekct,
                                jobs.ReconstructionSettings(binning=2, step=1, z_rows=(30, 34)),
                                cancelled=cancelled)


def test_settings_and_slice_range_validation(scan):
    with pytest.raises(ValueError):
        jobs.ReconstructionSettings(binning=0).validate()
    with pytest.raises(ValueError):
        jobs.ReconstructionSettings(dark_path="d.tif").validate()
    with pytest.raises(ValueError, match="outside"):
        jobs.run_reconstruction(scan.projection_set, scan.xtekct,
                                jobs.ReconstructionSettings(binning=2, z_rows=(0, 9999)))


def test_export_all_formats_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    volume = rng.uniform(0, 0.05, size=(6, 10, 12)).astype(np.float32)
    out = save_volume(volume, 0.1, tmp_path / "out", "my scan #1", formats=("stack", "f32", "tiff", "vol"),
                      settings={"hello": "world"})
    names = sorted(p.name for p in out["files"])
    assert "my_scan_1_stack.tif" in names and "my_scan_1_stack_f32.tif" in names
    assert "my_scan_1.vol" in names and "my_scan_1.vgi" in names
    assert "my_scan_1_recon_settings.json" in names and "my_scan_1_tiff" in names

    back = tifffile.imread(tmp_path / "out" / "my_scan_1_stack_f32.tif")
    assert back.shape == volume.shape and np.allclose(back, volume)
    stack16 = tifffile.imread(tmp_path / "out" / "my_scan_1_stack.tif")
    v16, lo, hi = to_uint16(volume)
    assert np.array_equal(stack16, v16)
    raw = np.fromfile(tmp_path / "out" / "my_scan_1.vol", dtype="<u2").reshape(volume.shape)
    assert np.array_equal(raw, v16)
    assert len(list((tmp_path / "out" / "my_scan_1_tiff").glob("*.tif"))) == 6


def test_export_validation(tmp_path):
    v = np.zeros((2, 3, 3), np.float32)
    with pytest.raises(ValueError):
        save_volume(v, 0.1, tmp_path, "x", formats=("bogus",))
    with pytest.raises(ValueError):
        save_volume(v, 0.1, tmp_path, "x", formats=())
    with pytest.raises(ValueError):
        to_uint16(v, (1.0, 1.0))


def test_vectorised_pair_finder_matches_expectation():
    class A:  # looks like AngleData / ProjectionSet
        projection_numbers = np.arange(1, 9)
        angles = np.array([0, 45, 90, 135, 180.05, 225, 270, 315.0])
    pairs = rec.find_opposite_pairs(A, tolerance_deg=0.1)
    got = sorted((p["projection_a"], p["projection_b"]) for p in pairs)
    assert got == [(1, 5), (2, 6), (3, 7), (4, 8)]
