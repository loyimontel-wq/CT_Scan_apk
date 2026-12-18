"""Scan loading, COR estimation and reconstruction as plain functions.

Nothing here imports Qt, so the GUI only has to call these from a worker
thread and show what they return (and they can be tested without a display).
"""

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import tifffile

from . import parallel
from . import reconstruction as rec
from .cor_shift import estimate_cor_from_pairs
from .io.angles import read_angles
from .io.projections import find_projection_files, match_projections
from .io.xtekct import parse_xtekct
from .preprocessing import load_attenuation, load_reference_image
from .viewing import apply_circular_mask, slice_sharpness

# progress(stage_text, done, total)
Progress = Callable[[str, int, int], None]
Cancelled = Callable[[], bool]


class JobCancelled(Exception):
    """Raised inside a job when the user pressed Cancel."""


# --------------------------------------------------------------------------
# Loading a scan
# --------------------------------------------------------------------------
@dataclass
class Scan:
    xtekct_path: Path
    scan_directory: Path
    xtekct: dict
    projection_files: list
    angle_files: list
    angle_file: Path | None
    angle_data: object | None
    projection_set: object | None
    warnings: list = field(default_factory=list)

    @property
    def n_matched(self) -> int:
        return 0 if self.projection_set is None else len(self.projection_set.files)

    @property
    def white_level(self) -> float:
        value = self.xtekct.get("WhiteLevel", 60000.0)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 60000.0
        return value if np.isfinite(value) and value > 0 else 60000.0


def check_voxel_size(xtekct: dict, tolerance: float = 0.02) -> str | None:
    """Compare the voxel size implied by the geometry (detector pixel x SOD / SDD)
    with VoxelSizeX in the .xtekct. A mismatch means a wrong distance or pixel
    size, which would make every reconstructed object the wrong size."""
    try:
        sod = float(xtekct["SrcToObject"])
        sdd = float(xtekct["SrcToDetector"])
        pixel = float(xtekct["DetectorPixelSizeX"])
        stated = float(xtekct["VoxelSizeX"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and v > 0 for v in (sod, sdd, pixel, stated)):
        return None
    ours = pixel * sod / sdd
    if abs(ours / stated - 1) > tolerance:
        return (
            f"Voxel size from the geometry ({ours:.5f} mm) differs from VoxelSizeX in the "
            f".xtekct ({stated:.5f} mm) by {100 * (ours / stated - 1):+.1f} %. If you "
            f"reconstructed the original scan at a different zoom this is expected; otherwise "
            f"sizes in the result will be wrong."
        )
    return None


def load_scan(xtekct_path: str | Path) -> Scan:
    """Gather everything belonging to a scan: geometry file, projection TIFFs,
    angle file, and the TIFF <-> angle matching."""
    xtekct_path = Path(xtekct_path)
    scan_directory = xtekct_path.parent

    xtekct = parse_xtekct(xtekct_path)
    projection_files = find_projection_files(scan_directory)
    angle_files = sorted(scan_directory.glob("*_ctdata.txt"))
    angle_file = angle_files[0] if len(angle_files) == 1 else None

    scan = Scan(
        xtekct_path=xtekct_path,
        scan_directory=scan_directory,
        xtekct=xtekct,
        projection_files=projection_files,
        angle_files=angle_files,
        angle_file=angle_file,
        angle_data=None,
        projection_set=None,
    )

    voxel_warning = check_voxel_size(xtekct)
    if voxel_warning:
        scan.warnings.append(voxel_warning)

    if angle_file is None:
        scan.warnings.append(
            "No angle file (*_ctdata.txt) found." if not angle_files
            else "Several angle files found; cannot choose one."
        )
        return scan

    scan.angle_data = read_angles(angle_file)
    scan.projection_set = match_projections(projection_files, scan.angle_data)
    pset = scan.projection_set

    expected = xtekct.get("Projections")
    if isinstance(expected, (int, float)) and expected and pset.files and len(pset.files) < expected:
        scan.warnings.append(
            f"Only {len(pset.files)} of the {int(expected)} projections in the .xtekct were matched "
            f"(interrupted copy?)."
        )
    if pset.missing_tiff_numbers:
        scan.warnings.append(f"{len(pset.missing_tiff_numbers)} angle records have no TIFF.")
    if pset.duplicate_tiff_numbers or pset.duplicate_angle_numbers:
        scan.warnings.append("Duplicate projection numbers were excluded from matching.")
    if scan.angle_data.malformed_rows:
        scan.warnings.append(f"{len(scan.angle_data.malformed_rows)} malformed angle rows were skipped.")
    if len(pset.files) >= 3:
        coverage = rec.calculate_scan_coverage(pset.angles)
        if coverage < 355.0:
            scan.warnings.append(
                f"Matched projections cover only {coverage:.1f} deg; reconstruction needs a full 360."
            )

    return scan


def measure_air_level(projection_file: str | Path) -> float:
    """Median grey value of the four corners of a projection (should be air)."""
    raw = tifffile.imread(projection_file).astype(np.float64)
    pad = max(8, min(raw.shape) // 40)
    corners = np.concatenate([
        raw[:pad, :pad].ravel(), raw[:pad, -pad:].ravel(),
        raw[-pad:, :pad].ravel(), raw[-pad:, -pad:].ravel(),
    ])
    return float(np.median(corners))


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ReconstructionSettings:
    binning: int = 4
    step: int = 2
    i0: float = 60000.0
    window: str = "hann"
    cutoff: float = 0.8
    angle_sign: float = 1.0
    cor_mode: str = "auto"                  # "auto" (centroid) or "value"
    cor_offset_px: float = 0.0              # "value": axis offset from detector centre, UNBINNED pixels
    z_rows: tuple[int, int] | None = None   # detector rows after binning; None = all
    allow_partial: bool = False
    flat_path: str | None = None
    dark_path: str | None = None
    mask_radius_percent: float = 100.0
    beam_hardening: float = 0.0             # c in p + c*p^2 (0 = off)

    def validate(self) -> None:
        if not np.isfinite(self.mask_radius_percent) or not (0 < self.mask_radius_percent <= 100):
            raise ValueError("Mask radius must be between 0 and 100 %.")
        if not np.isfinite(self.beam_hardening) or not (0 <= self.beam_hardening <= 1):
            raise ValueError("Beam hardening strength must be between 0 and 1.")
        if self.binning < 1 or int(self.binning) != self.binning:
            raise ValueError("Binning must be a positive whole number.")
        if self.step < 1 or int(self.step) != self.step:
            raise ValueError("Projection step must be a positive whole number.")
        if not np.isfinite(self.i0) or self.i0 <= 0:
            raise ValueError("I0 (air level) must be positive.")
        if self.cor_mode not in ("auto", "value"):
            raise ValueError("COR mode must be 'auto' or 'value'.")
        if not np.isfinite(self.cor_offset_px):
            raise ValueError("COR offset must be finite.")
        if self.dark_path and not self.flat_path:
            raise ValueError("A dark-field image needs a flat-field image as well.")


def estimate_job_size(xtekct: dict, settings: ReconstructionSettings, n_projections: int) -> dict:
    """Size of the volume that would be produced (so the GUI can warn first)."""
    geometry = rec.create_cone_beam_geometry(xtekct, binning=settings.binning)
    z0, z1 = settings.z_rows if settings.z_rows else (0, geometry.detector_pixels_y)
    nz = max(0, z1 - z0)
    nx = ny = geometry.detector_pixels_x
    return {
        "shape_zyx": (nz, ny, nx),
        "gigabytes": nz * ny * nx * 4 / 1e9,
        "projections_used": len(range(0, n_projections, settings.step)),
        "voxel_mm": geometry.virtual_pixel_size_x,
        "detector_rows": geometry.detector_pixels_y,
    }


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def select_projections(projection_set, step: int):
    """Every `step`-th matched projection: (files, angles, numbers)."""
    if not projection_set.files:
        raise ValueError("No matched projections are available.")
    files = list(projection_set.files)[::step]
    angles = np.asarray(projection_set.angles, dtype=np.float64)[::step]
    numbers = np.asarray(projection_set.projection_numbers)[::step]
    return files, angles, numbers


def _references(settings: ReconstructionSettings):
    if not settings.flat_path:
        return None, None
    flat = load_reference_image(settings.flat_path, settings.binning)
    dark = load_reference_image(settings.dark_path, settings.binning) if settings.dark_path else None
    return flat, dark


def _check(cancelled: Cancelled | None) -> None:
    if cancelled is not None and cancelled():
        raise JobCancelled()


# --------------------------------------------------------------------------
# Centre of rotation
# --------------------------------------------------------------------------
def estimate_cor(
    projection_set,
    xtekct: dict,
    settings: ReconstructionSettings,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    max_views: int = 120,
) -> dict:
    """Centre of rotation two ways: the multi-pair opposite-view estimate and the
    centroid of the projections. Offsets are in BINNED pixels from the detector
    centre; `*_unbinned` fields are in raw detector pixels.

    The result's `recommended_*` fields are what 'Automatic' uses: the
    opposite-view estimate when it exists (it does not care about the
    background or about a dense holder in the picture), otherwise the
    centroid. The centroid only works when the sample sits fully inside the
    detector on a clean background; on a scan where it fails it can be tens of
    pixels wrong, and `agree` is then False."""
    settings.validate()
    geometry = rec.create_cone_beam_geometry(xtekct, binning=settings.binning)
    flat, dark = _references(settings)
    centre = (geometry.detector_pixels_x - 1) / 2

    numbers = np.asarray(projection_set.projection_numbers)
    files = list(projection_set.files)
    file_by_number = {int(n): f for n, f in zip(numbers, files, strict=True)}

    def attenuation(source):
        image = load_attenuation(source, i0=settings.i0, binning=settings.binning, flat=flat, dark=dark)
        if image.shape != (geometry.detector_pixels_y, geometry.detector_pixels_x):
            raise ValueError(
                f"Projection size {image.shape[::-1]} does not match the .xtekct detector after "
                f"binning {(geometry.detector_pixels_x, geometry.detector_pixels_y)}."
            )
        return image

    # 1. centroid estimate from an even spread of views
    stride = max(1, len(files) // max_views)
    chosen = files[::stride]

    def views():
        for index, source in enumerate(chosen):
            _check(cancelled)
            if progress:
                progress("Centre of rotation (centroid)", index, len(chosen))
            yield attenuation(source)

    result = {
        "centroid_x": None,
        "centroid_offset_px": None,
        "centroid_offset_px_unbinned": None,
        "centroid_error": None,
        "opposing": None,
        "opposing_error": None,
    }

    try:
        centroid_x = rec.estimate_cor_centroid(views())
        result["centroid_x"] = centroid_x
        result["centroid_offset_px"] = centroid_x - centre
        result["centroid_offset_px_unbinned"] = (centroid_x - centre) * settings.binning
    except JobCancelled:
        raise
    except ValueError as error:
        result["centroid_error"] = str(error)

    # 2. cross-check from opposite views
    try:
        pairs = rec.find_opposite_pairs(projection_set, tolerance_deg=0.1)
        if not pairs:
            result["opposing_error"] = "No projection pairs 180 degrees apart (within 0.1 deg)."
        else:
            _check(cancelled)
            n_loaded = [0]
            wanted = min(len(pairs), 12) * 2

            def load_by_number(number):
                _check(cancelled)
                n_loaded[0] += 1
                if progress:
                    progress("Centre of rotation (opposite views)", n_loaded[0], wanted)
                return attenuation(file_by_number[int(number)])

            estimate = estimate_cor_from_pairs(
                pairs, load_by_number, geometry.detector_pixels_x, max_pairs=12
            )
            estimate["offset_px_unbinned"] = estimate["offset_px"] * settings.binning
            result["opposing"] = estimate
    except JobCancelled:
        raise
    except ValueError as error:
        result["opposing_error"] = str(error)

    opposing = result["opposing"]

    if opposing is not None:
        result["recommended_offset_px"] = opposing["offset_px"]
        result["recommended_method"] = (
            f"opposite views ({opposing['n_pairs_used']} of {opposing['n_pairs_tried']} pairs)"
        )
    elif result["centroid_offset_px"] is not None:
        result["recommended_offset_px"] = result["centroid_offset_px"]
        result["recommended_method"] = "centroid of projections"
    else:
        raise ValueError(
            "Could not estimate the centre of rotation. Opposite views: "
            f"{result['opposing_error']} Centroid: {result['centroid_error']}"
        )

    result["recommended_offset_px_unbinned"] = result["recommended_offset_px"] * settings.binning

    result["agree"] = (
        opposing is not None
        and result["centroid_offset_px_unbinned"] is not None
        and abs(opposing["offset_px_unbinned"] - result["centroid_offset_px_unbinned"]) <= 3.0
    )

    return result


def cor_x_from_settings(geometry: rec.ConeBeamGeometry, settings: ReconstructionSettings) -> float:
    """Axis column (binned detector) for the 'value' mode."""
    centre = (geometry.detector_pixels_x - 1) / 2
    return centre + settings.cor_offset_px / settings.binning


# --------------------------------------------------------------------------
# Reconstruction
# --------------------------------------------------------------------------
def checkpoint_folder(
    checkpoint_root: str | Path,
    projection_set,
    xtekct: dict,
    settings: ReconstructionSettings,
    cor_x: float,
) -> tuple[Path, str]:
    """Folder (and key) that holds the checkpoints of exactly this
    reconstruction: a different setting, projection set or COR gives a
    different folder, so a checkpoint can never be resumed into the wrong run."""
    files, angles, numbers = select_projections(projection_set, settings.step)
    settings_dict = asdict(settings)
    settings_dict["cor_offset_px"] = round(float(settings.cor_offset_px), 4)
    description = {
        "settings": settings_dict,
        "first": str(files[0]),
        "last": str(files[-1]),
        "count": len(files),
        "angle_sum": round(float(np.sum(angles)), 6),
        "cor_x": round(float(cor_x), 6),
        "SOD": xtekct.get("SrcToObject"),
        "SDD": xtekct.get("SrcToDetector"),
    }
    key = hashlib.sha1(
        json.dumps(description, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    return Path(checkpoint_root) / f"ckpt_{key}", key


def find_checkpoint(
    checkpoint_root: str | Path,
    projection_set,
    xtekct: dict,
    settings: ReconstructionSettings,
) -> dict | None:
    """A stopped run of exactly these settings, if there is one:
    {"folder", "fraction"}. Only for the 'value' COR mode (the GUI's)."""
    if settings.cor_mode != "value":
        return None
    geometry = rec.create_cone_beam_geometry(xtekct, binning=settings.binning)
    cor_x = cor_x_from_settings(geometry, settings)
    folder, _ = checkpoint_folder(checkpoint_root, projection_set, xtekct, settings, cor_x)
    info = parallel.checkpoint_progress(folder)
    if info is None or info["fraction"] <= 0:
        return None
    return {"folder": folder, "fraction": info["fraction"]}


def list_stopped_runs(checkpoint_root: str | Path) -> list[dict]:
    """Every stopped run found in the checkpoint folder: {"folder", "fraction"}."""
    root = Path(checkpoint_root)
    runs = []
    if root.is_dir():
        for folder in sorted(root.glob("ckpt_*")):
            info = parallel.checkpoint_progress(folder)
            if info is not None and info["fraction"] > 0:
                runs.append({"folder": folder, "fraction": info["fraction"]})
    return runs


def verify_stopped_run(
    projection_set,
    xtekct: dict,
    settings: ReconstructionSettings,
    folder: str | Path,
    checkpoint_root: str | Path,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
) -> dict:
    """Check a stopped run against the CURRENT settings (see
    parallel.verify_checkpoint). If they match, the run is renamed so the
    normal Resume finds it. Returns the check result plus "adopted"."""
    settings.validate()
    if settings.cor_mode != "value":
        raise ValueError("Only a run with a set COR value can be checked.")

    files, angles, _ = select_projections(projection_set, settings.step)
    geometry = rec.create_cone_beam_geometry(xtekct, binning=settings.binning)
    cor_x = cor_x_from_settings(geometry, settings)
    geometry = rec.with_cor(geometry, cor_x)
    flat, dark = _references(settings)

    def on_progress(done: int, total: int) -> None:
        _check(cancelled)
        if progress:
            progress("Checking the stopped run", done, total)

    try:
        result = parallel.verify_checkpoint(
            files, angles, geometry, folder,
            z_rows=settings.z_rows, i0=settings.i0, flat=flat, dark=dark,
            binning=settings.binning, beam_hardening=settings.beam_hardening,
            window=settings.window, cutoff=settings.cutoff,
            angle_sign=settings.angle_sign,
            progress=on_progress, cancelled=cancelled,
        )
    except parallel.Cancelled:
        raise JobCancelled() from None

    result["adopted"] = False
    if result["match"]:
        target, key = checkpoint_folder(checkpoint_root, projection_set, xtekct, settings, cor_x)
        parallel.adopt_checkpoint(folder, target, key)
        result["adopted"] = True

    return result


@dataclass
class ReconstructionResult:
    volume: np.ndarray
    voxel_mm: float
    geometry: rec.ConeBeamGeometry
    cor_info: dict
    settings_log: dict
    seconds: float


def run_reconstruction(
    projection_set,
    xtekct: dict,
    settings: ReconstructionSettings,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    workers: int | None = None,
    checkpoint_root: str | Path | None = None,
) -> ReconstructionResult:
    """`workers` = number of CPU processes (None = all but one core).
    `checkpoint_root` = folder for resumable checkpoints (None = none)."""
    started = time.time()
    settings.validate()

    files, angles, numbers = select_projections(projection_set, settings.step)
    geometry = rec.create_cone_beam_geometry(xtekct, binning=settings.binning)
    flat, dark = _references(settings)

    z_rows = settings.z_rows
    if z_rows is not None:
        z0, z1 = z_rows
        if not (0 <= z0 < z1 <= geometry.detector_pixels_y):
            raise ValueError(
                f"Slice range {z0}-{z1} is outside the detector rows 0-{geometry.detector_pixels_y}."
            )

    # centre of rotation
    cor_info: dict = {}
    if settings.cor_mode == "auto":
        estimate = estimate_cor(
            projection_set, xtekct, settings, progress=progress, cancelled=cancelled, max_views=40
        )
        centre_binned = (geometry.detector_pixels_x - 1) / 2
        cor_x = centre_binned + estimate["recommended_offset_px"]
        cor_info["method"] = estimate["recommended_method"]
        cor_info["estimates_agree"] = bool(estimate["agree"])
    else:
        cor_x = cor_x_from_settings(geometry, settings)
        cor_info["method"] = "set by user"
    geometry = rec.with_cor(geometry, cor_x)
    cor_info["cor_x_binned_px"] = float(cor_x)
    cor_info["offset_from_centre_binned_px"] = float(cor_x - (geometry.detector_pixels_x - 1) / 2)

    def on_progress(done: int, total: int) -> None:
        if progress:
            progress("Reconstructing", done, total)

    folder = key = None
    if checkpoint_root is not None:
        folder, key = checkpoint_folder(
            checkpoint_root, projection_set, xtekct, settings, cor_x
        )

    worker_count = int(workers or parallel.default_workers())

    try:
        volume = parallel.reconstruct_parallel(
            files,
            angles,
            geometry,
            z_rows=z_rows,
            i0=settings.i0,
            flat=flat,
            dark=dark,
            binning=settings.binning,
            beam_hardening=settings.beam_hardening,
            window=settings.window,
            cutoff=settings.cutoff,
            angle_sign=settings.angle_sign,
            allow_partial=settings.allow_partial,
            workers=worker_count,
            checkpoint_dir=folder,
            key=key or "",
            progress=on_progress,
            cancelled=cancelled,
            notice=(lambda text: progress(text, 0, 1)) if progress else None,
        )
    except parallel.Cancelled:
        raise JobCancelled() from None

    volume = apply_circular_mask(volume, settings.mask_radius_percent)

    seconds = time.time() - started
    log = {
        "script": "ctscan.jobs.run_reconstruction (FDK)",
        "settings": asdict(settings),
        "n_projections_used": int(len(files)),
        "first_projection_number": int(numbers[0]),
        "last_projection_number": int(numbers[-1]),
        "angle_range_deg": [float(angles[0]), float(angles[-1])],
        "geometry": {
            "SrcToObject_mm": geometry.source_to_object,
            "SrcToDetector_mm": geometry.source_to_detector,
            "detector_px_after_binning": [geometry.detector_pixels_x, geometry.detector_pixels_y],
            "detector_pixel_mm_after_binning": [
                geometry.detector_pixel_size_x, geometry.detector_pixel_size_y,
            ],
        },
        "centre_of_rotation": cor_info,
        "processes": worker_count,
        "filter": {"window": settings.window, "cutoff": settings.cutoff, "kernel": "spatial Ram-Lak"},
        "seconds": round(seconds, 1),
    }
    return ReconstructionResult(
        volume=volume,
        voxel_mm=geometry.virtual_pixel_size_x,
        geometry=geometry,
        cor_info=cor_info,
        settings_log=log,
        seconds=seconds,
    )


# --------------------------------------------------------------------------
# Preview of one slice, and COR candidates
# --------------------------------------------------------------------------
def binned_row_index(row_unbinned: float, binning: int, rows_binned: int) -> int:
    """Binned detector row containing unbinned row `row_unbinned` (the unit the
    GUI uses, like 'slice at 820 pixels')."""
    centre_of_binned_row = (row_unbinned - (binning - 1) / 2) / binning
    return int(np.clip(round(centre_of_binned_row), 0, rows_binned - 1))


@dataclass
class _PreviewData:
    geometry: rec.ConeBeamGeometry
    row: int
    angles: np.ndarray
    stack: np.ndarray            # (n, r_hi - r_lo, nx) line integrals, only the rows needed
    row_range: tuple[int, int]
    centroid_x: float | None
    step: int

    def loader(self, index: int) -> np.ndarray:
        full = np.zeros(
            (self.geometry.detector_pixels_y, self.geometry.detector_pixels_x), np.float32
        )
        full[self.row_range[0]:self.row_range[1]] = self.stack[index]
        return full


@dataclass
class PreviewResult:
    image: np.ndarray
    voxel_mm: float
    geometry: rec.ConeBeamGeometry
    row_unbinned: int
    row_binned: int
    z_mm: float
    cor_offset_px_unbinned: float
    cor_method: str
    projections_used: int
    sharpness: float
    seconds: float

    @property
    def field_of_view_mm(self) -> float:
        return self.image.shape[-1] * self.voxel_mm


@dataclass
class CorCandidate:
    offset_px_unbinned: float
    image: np.ndarray
    sharpness: float


def _prepare_preview(
    projection_set,
    xtekct: dict,
    settings: ReconstructionSettings,
    row_unbinned: float,
    max_projections: int,
    progress: Progress | None,
    cancelled: Cancelled | None,
) -> _PreviewData:
    settings.validate()
    geometry = rec.create_cone_beam_geometry(xtekct, binning=settings.binning)
    row = binned_row_index(row_unbinned, settings.binning, geometry.detector_pixels_y)

    step = max(settings.step, int(math.ceil(len(projection_set.files) / max_projections)))
    files, angles, _ = select_projections(projection_set, step)
    flat, dark = _references(settings)

    grid = rec.default_reconstruction_grid(geometry)
    x, y = rec.create_reconstruction_coordinates(grid)
    z = rec.create_z_coordinates(geometry, (row, row + 1))
    r_lo, r_hi = rec.required_detector_rows(geometry, x, y, z)

    stack = np.empty((len(files), r_hi - r_lo, geometry.detector_pixels_x), np.float32)
    centroids = []
    expected = (geometry.detector_pixels_y, geometry.detector_pixels_x)

    for index, source in enumerate(files):
        _check(cancelled)
        if progress:
            progress("Loading projections for preview", index, len(files))
        image = load_attenuation(
            source, i0=settings.i0, binning=settings.binning, flat=flat, dark=dark,
            beam_hardening=settings.beam_hardening,
        )
        if image.shape != expected:
            raise ValueError(
                f"Projection size {image.shape[::-1]} does not match the .xtekct detector after "
                f"binning {expected[::-1]}."
            )
        stack[index] = image[r_lo:r_hi]
        centroid = rec.projection_centroid(image)
        if centroid is not None:
            centroids.append(centroid)

    return _PreviewData(
        geometry=geometry,
        row=row,
        angles=angles,
        stack=stack,
        row_range=(r_lo, r_hi),
        centroid_x=float(np.mean(centroids)) if centroids else None,
        step=step,
    )


def _reconstruct_preview(
    data: _PreviewData,
    cor_x: float,
    settings: ReconstructionSettings,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    label: str = "Reconstructing preview",
) -> np.ndarray:
    geometry = rec.with_cor(data.geometry, cor_x)

    def on_progress(done: int, total: int) -> None:
        _check(cancelled)
        if progress:
            progress(label, done, total)

    volume = rec.reconstruct_volume(
        list(range(len(data.angles))),
        data.angles,
        geometry,
        z_rows=(data.row, data.row + 1),
        window=settings.window,
        cutoff=settings.cutoff,
        angle_sign=settings.angle_sign,
        allow_partial=settings.allow_partial,
        progress=on_progress,
        loader=data.loader,
    )
    return apply_circular_mask(volume[0], settings.mask_radius_percent)


def preview_slice(
    projection_set,
    xtekct: dict,
    settings: ReconstructionSettings,
    row_unbinned: float,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    max_projections: int = 400,
) -> PreviewResult:
    """Reconstruct ONE axial slice (detector row `row_unbinned`, full-detector
    pixels) with the COR mode in `settings`, using at most `max_projections`
    projections so it takes seconds, not minutes."""
    started = time.time()
    data = _prepare_preview(
        projection_set, xtekct, settings, row_unbinned, max_projections, progress, cancelled
    )
    centre = (data.geometry.detector_pixels_x - 1) / 2

    if settings.cor_mode == "auto":
        estimate = estimate_cor(
            projection_set, xtekct, settings, progress=progress, cancelled=cancelled, max_views=40
        )
        cor_x = centre + estimate["recommended_offset_px"]
        method = estimate["recommended_method"]
    else:
        cor_x, method = cor_x_from_settings(data.geometry, settings), "set by user"

    image = _reconstruct_preview(data, cor_x, settings, progress, cancelled)

    return PreviewResult(
        image=image,
        voxel_mm=data.geometry.virtual_pixel_size_x,
        geometry=rec.with_cor(data.geometry, cor_x),
        row_unbinned=int(round(row_unbinned)),
        row_binned=data.row,
        z_mm=float(rec.create_z_coordinates(data.geometry, (data.row, data.row + 1))[0]),
        cor_offset_px_unbinned=float((cor_x - centre) * settings.binning),
        cor_method=method,
        projections_used=len(data.angles),
        sharpness=slice_sharpness(image),
        seconds=time.time() - started,
    )


def preview_cor_candidates(
    projection_set,
    xtekct: dict,
    settings: ReconstructionSettings,
    row_unbinned: float,
    centre_offset_px_unbinned: float,
    spacing_px_unbinned: float = 1.0,
    count: int = 10,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    max_projections: int = 300,
) -> list[CorCandidate]:
    """The same slice reconstructed at `count` COR offsets spaced
    `spacing_px_unbinned` apart around `centre_offset_px_unbinned`. The
    projections are read once. Pick the candidate with the sharpest edges and
    no doubled outlines."""
    if count < 2 or count > 25:
        raise ValueError("Candidate count must be between 2 and 25.")
    if not np.isfinite(spacing_px_unbinned) or spacing_px_unbinned <= 0:
        raise ValueError("Candidate spacing must be positive.")
    if not np.isfinite(centre_offset_px_unbinned):
        raise ValueError("Centre offset must be finite.")

    data = _prepare_preview(
        projection_set, xtekct, settings, row_unbinned, max_projections, progress, cancelled
    )
    centre = (data.geometry.detector_pixels_x - 1) / 2
    offsets = centre_offset_px_unbinned + spacing_px_unbinned * (np.arange(count) - (count - 1) / 2)

    candidates = []
    for index, offset in enumerate(offsets):
        _check(cancelled)
        cor_x = centre + offset / settings.binning
        image = _reconstruct_preview(
            data, cor_x, settings, None, cancelled
        )
        if progress:
            progress("Reconstructing COR candidates", index + 1, count)
        candidates.append(
            CorCandidate(float(offset), image, slice_sharpness(image))
        )
    return candidates
