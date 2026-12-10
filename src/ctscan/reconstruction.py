"""Cone-beam FDK reconstruction (modular).

Conventions (identical to the validated single-file ct_recon.py):
  * Rotation axis is vertical (z). Detector rows increase downwards, so
    detector row r corresponds to height z = (detector_center_y - r) * pixel.
  * For projection angle theta the source sits at  SOD * (-sin t, cos t)  in the
    (x, y) plane, and detector columns increase along (cos t, sin t).
  * Output images have x increasing with column and y increasing with row.
  * `cor_x` is the detector column (in the binned pixel grid used for
    reconstruction) where the rotation axis projects, i.e. the principal point.
  * Reconstructed values are linear attenuation coefficients in 1/mm.
"""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft

from .preprocessing import load_attenuation, log_transform  # noqa: F401


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ConeBeamGeometry:
    source_to_object: float
    source_to_detector: float

    detector_pixel_size_x: float
    detector_pixel_size_y: float

    detector_pixels_x: int
    detector_pixels_y: int

    cor_x: float
    detector_center_y: float

    # Read from the .xtekct for reference only; axis tilt is not modelled.
    cor_top: float = 0.0
    cor_bottom: float = 0.0

    @property
    def magnification(self) -> float:
        return self.source_to_detector / self.source_to_object

    @property
    def virtual_pixel_size_x(self) -> float:
        """Detector pixel size projected back to the rotation axis (mm)."""
        return self.detector_pixel_size_x / self.magnification

    @property
    def virtual_pixel_size_y(self) -> float:
        return self.detector_pixel_size_y / self.magnification


@dataclass(frozen=True)
class ReconstructionGrid:
    width: int
    height: int
    pixel_size_x: float
    pixel_size_y: float


def default_reconstruction_grid(geometry: ConeBeamGeometry) -> ReconstructionGrid:
    """One voxel per (virtual) detector column, square in-plane."""
    size = geometry.detector_pixels_x
    voxel = geometry.virtual_pixel_size_x
    return ReconstructionGrid(width=size, height=size, pixel_size_x=voxel, pixel_size_y=voxel)


# --------------------------------------------------------------------------
# Centre of rotation helpers
# --------------------------------------------------------------------------
def calculate_initial_cor(xtekct: dict) -> float:
    required = [
        "SrcToObject",
        "SrcToDetector",
        "DetectorPixelSizeX",
        "DetectorPixelsX",
        "ObjectOffsetX",
    ]

    missing = [key for key in required if key not in xtekct]
    if missing:
        raise ValueError(f"Missing XTekCT parameters: {', '.join(missing)}")
    sod = float(xtekct["SrcToObject"])
    sdd = float(xtekct["SrcToDetector"])
    pixel_size = float(xtekct["DetectorPixelSizeX"])
    detector_pixels = int(xtekct["DetectorPixelsX"])
    object_offset = float(xtekct["ObjectOffsetX"])

    values = [sod, sdd, pixel_size, object_offset]

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Geometry parameters must be finite.")
    if sod <= 0 or sdd <= 0 or pixel_size <= 0:
        raise ValueError("Distances and pixel size must be positive.")
    if detector_pixels <= 0:
        raise ValueError("Detector width must be positive.")

    magnification = sdd / sod
    offset_pixels = object_offset * magnification / pixel_size
    detector_centre = (detector_pixels - 1) / 2

    return detector_centre + offset_pixels


def find_opposite_pairs(
    angle_data,
    tolerance_deg: float = 0.1,
) -> list[dict]:

    if not math.isfinite(tolerance_deg) or tolerance_deg < 0:
        raise ValueError("Tolerance must be finite and non-negative.")

    projection_numbers = angle_data.projection_numbers
    angles = angle_data.angles

    if len(projection_numbers) != len(angles):
        raise ValueError("Projection numbers and angles must have equal lengths.")

    if len(set(projection_numbers)) != len(projection_numbers):
        raise ValueError("Duplicate projection numbers found.")

    if not all(math.isfinite(float(angle)) for angle in angles):
        raise ValueError("All projection angles must be finite.")

    candidates = []
    angle_array = np.asarray(angles, dtype=np.float64)

    # Find all possible opposite-angle pairs (one vectorised pass per projection).
    for i in range(len(angle_array)):
        differences = (angle_array[i + 1:] - angle_array[i]) % 360.0
        errors = np.abs(differences - 180.0)

        for offset in np.flatnonzero(errors <= tolerance_deg):
            j = i + 1 + int(offset)
            candidates.append(
                (
                    float(errors[offset]),
                    projection_numbers[i],
                    projection_numbers[j],
                    float(angle_array[i]),
                    float(angle_array[j]),
                )
            )

    # Sort candidates by angular accuracy.
    candidates.sort(key=lambda pair: pair[0])

    pairs = []
    used_projections = set()

    # Ensure each projection is used only once.
    for error, number_a, number_b, angle_a, angle_b in candidates:

        if number_a in used_projections or number_b in used_projections:
            continue

        pairs.append(
            {
                "projection_a": number_a,
                "projection_b": number_b,
                "angle_a": angle_a,
                "angle_b": angle_b,
                "angular_error": error,
            }
        )

        used_projections.add(number_a)
        used_projections.add(number_b)

    return pairs


def calculate_cor_offset(
    cor_pixels: float,
    detector_pixels: int,
) -> float:
    """Axis position relative to the detector centre (pixels)."""
    if not math.isfinite(cor_pixels):
        raise ValueError("COR must be finite.")

    if detector_pixels <= 0:
        raise ValueError("Detector width must be positive.")

    detector_centre = (detector_pixels - 1) / 2

    return cor_pixels - detector_centre


def projection_centroid(image: np.ndarray) -> float | None:
    """Column of the centre of mass of one line-integral projection (middle
    half of the rows, background removed). None if nothing attenuates."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("Projections must be 2D images.")
    n_rows, columns = image.shape

    profile = image[n_rows // 4:3 * n_rows // 4].mean(axis=0, dtype=np.float64)
    edge = max(2, columns // 30)
    baseline = 0.5 * (profile[:edge].mean() + profile[-edge:].mean())
    profile = np.clip(profile - baseline, 0.0, None)

    total = profile.sum()
    if total <= 0:
        return None
    return float((profile * np.arange(columns)).sum() / total)


def estimate_cor_centroid(attenuation_images: Iterable[np.ndarray]) -> float:
    """Detector column of the rotation axis from the centre of mass of every
    projection.

    The object's centre of mass projects to the centroid of its projection;
    over a full turn it circles the axis, so the mean centroid is the axis
    position. Needs the sample to lie (nearly) inside the detector, a roughly
    zero background, and projections spread evenly over 360 degrees.

    `attenuation_images` yields 2D line-integral images (may be a generator,
    so projections do not all have to be in memory). Returns an absolute
    column index (same convention as ConeBeamGeometry.cor_x).
    """
    centroids = []
    n_columns = None

    for image in attenuation_images:
        image = np.asarray(image)
        if image.ndim == 2:
            if n_columns is None:
                n_columns = image.shape[1]
            elif image.shape[1] != n_columns:
                raise ValueError("All projections must have the same width.")
        centroid = projection_centroid(image)
        if centroid is not None:
            centroids.append(centroid)

    if not centroids:
        raise ValueError("No projection contains any attenuating material.")

    return float(np.mean(centroids))


def estimate_cor_x(
    projection_files: Sequence,
    geometry: ConeBeamGeometry,
    i0: float = 60000.0,
    binning: int = 1,
    flat: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    step: int = 1,
) -> float:
    """Centroid COR estimate straight from projection files / arrays. Use
    `step` > 1 to read only every Nth projection (it only needs a spread of
    angles)."""
    if step < 1:
        raise ValueError("step must be at least 1.")

    def images():
        for source in projection_files[::step]:
            image = load_attenuation(source, i0=i0, binning=binning, flat=flat, dark=dark)
            if image.shape[1] != geometry.detector_pixels_x:
                raise ValueError(
                    f"Projection width {image.shape[1]} does not match the geometry "
                    f"({geometry.detector_pixels_x}). Check the binning."
                )
            yield image

    return estimate_cor_centroid(images())


# --------------------------------------------------------------------------
# Geometry construction
# --------------------------------------------------------------------------
def create_cone_beam_geometry(
    xtekct: dict,
    cor_x: float | None = None,
    binning: int = 1,
) -> ConeBeamGeometry:
    """Build the geometry for the (binned) detector that will be reconstructed.

    `cor_x` is the axis column on the *binned* detector (default: detector
    centre). Detector pixel counts and sizes are adjusted for `binning`.
    """
    required = [
        "SrcToObject",
        "SrcToDetector",
        "DetectorPixelSizeX",
        "DetectorPixelSizeY",
        "DetectorPixelsX",
        "DetectorPixelsY",
    ]

    missing = [key for key in required if key not in xtekct]
    if missing:
        raise ValueError(f"Missing XTekCT parameters: {', '.join(missing)}")

    if int(binning) != binning or binning < 1:
        raise ValueError("Binning must be a positive integer.")
    binning = int(binning)

    sod = float(xtekct["SrcToObject"])
    sdd = float(xtekct["SrcToDetector"])
    pixel_x = float(xtekct["DetectorPixelSizeX"]) * binning
    pixel_y = float(xtekct["DetectorPixelSizeY"]) * binning
    pixels_x = int(xtekct["DetectorPixelsX"]) // binning
    pixels_y = int(xtekct["DetectorPixelsY"]) // binning

    if not all(math.isfinite(v) for v in (sod, sdd, pixel_x, pixel_y)):
        raise ValueError("Geometry parameters must be finite.")
    if sod <= 0 or sdd <= 0 or pixel_x <= 0 or pixel_y <= 0:
        raise ValueError("Distances and pixel sizes must be positive.")
    if sdd <= sod:
        raise ValueError("Source-to-detector distance must exceed source-to-object distance.")
    if pixels_x <= 0 or pixels_y <= 0:
        raise ValueError("Detector size after binning must be positive.")

    if cor_x is None:
        cor_x = (pixels_x - 1) / 2
    if not math.isfinite(cor_x):
        raise ValueError("COR must be finite.")

    return ConeBeamGeometry(
        source_to_object=sod,
        source_to_detector=sdd,
        detector_pixel_size_x=pixel_x,
        detector_pixel_size_y=pixel_y,
        detector_pixels_x=pixels_x,
        detector_pixels_y=pixels_y,
        cor_x=float(cor_x),
        detector_center_y=(pixels_y - 1) / 2,
        cor_top=float(xtekct.get("CentreOfRotationTop", 0.0)),
        cor_bottom=float(xtekct.get("CentreOfRotationBottom", 0.0)),
    )


# --------------------------------------------------------------------------
# Pre-weighting and filtering
# --------------------------------------------------------------------------
def calculate_cone_beam_weights(geometry: ConeBeamGeometry) -> np.ndarray:
    """FDK cosine pre-weight  SDD / sqrt(SDD^2 + u^2 + v^2), where (u, v) is
    measured from the principal point (the axis column `cor_x` and the detector
    centre row)."""
    u = (np.arange(geometry.detector_pixels_x) - geometry.cor_x) * geometry.detector_pixel_size_x
    v = (geometry.detector_center_y - np.arange(geometry.detector_pixels_y)) * geometry.detector_pixel_size_y
    uu, vv = np.meshgrid(u, v)

    sdd = geometry.source_to_detector
    return (sdd / np.sqrt(sdd ** 2 + uu ** 2 + vv ** 2)).astype(np.float32)


def make_ramp_filter(
    n_columns: int,
    pixel_size: float,
    window: str = "hann",
    cutoff: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Frequency response of the Ram-Lak ramp filter built from its
    spatial-domain kernel (Kak & Slaney):

        h(0) = 1 / (4 d^2),  h(n) = 0 (n even),  h(n) = -1 / (pi^2 n^2 d^2) (n odd)

    optionally multiplied by a Hann / Hamming window. Returns (H, n_fft) where
    H is the rfft-domain response (already scaled by the pixel size) and
    n_fft is the padded length (power of two >= 2 * n_columns).

    `pixel_size` must be the detector pixel size projected to the rotation
    axis (ConeBeamGeometry.virtual_pixel_size_x).
    """
    if n_columns <= 0:
        raise ValueError("Number of columns must be positive.")
    if not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("Pixel size must be positive and finite.")
    if window not in ("ramlak", "hann", "hamming"):
        raise ValueError("window must be 'ramlak', 'hann' or 'hamming'.")
    if not np.isfinite(cutoff) or not (0 < cutoff <= 1):
        raise ValueError("cutoff must be in (0, 1].")

    n_fft = int(2 ** np.ceil(np.log2(2 * n_columns)))
    k = np.arange(n_fft)
    k = np.where(k <= n_fft // 2, k, k - n_fft).astype(np.float64)

    kernel = np.zeros(n_fft)
    kernel[0] = 1.0 / (4.0 * pixel_size ** 2)
    odd = (np.abs(k) % 2) == 1
    kernel[odd] = -1.0 / (np.pi ** 2 * k[odd] ** 2 * pixel_size ** 2)

    response = np.real(np.fft.rfft(kernel)) * pixel_size
    freq = np.fft.rfftfreq(n_fft, d=pixel_size)
    fmax = freq.max() * cutoff

    ratio = np.minimum(freq / fmax, 1.0)
    if window == "hann":
        response = response * 0.5 * (1 + np.cos(np.pi * ratio))
    elif window == "hamming":
        response = response * (0.54 + 0.46 * np.cos(np.pi * ratio))
    response[freq > fmax] = 0.0

    return response.astype(np.float32), n_fft


def ramp_filter_projection(
    projection: np.ndarray,
    detector_pixel_size_x: float,
    window: str = "hann",
    cutoff: float = 1.0,
    response: tuple[np.ndarray, int] | None = None,
) -> np.ndarray:
    """Ramp-filter every detector row. `detector_pixel_size_x` is the pixel
    size at the rotation axis (virtual pixel size). Pass a pre-computed
    `response` (from make_ramp_filter) to avoid rebuilding it per projection."""
    if projection.ndim != 2:
        raise ValueError("projection must be a 2D array.")
    if not np.all(np.isfinite(projection)):
        raise ValueError("projection must contain only finite values.")

    rows, columns = projection.shape
    if response is None:
        response = make_ramp_filter(columns, detector_pixel_size_x, window, cutoff)
    filter_response, n_fft = response
    if n_fft < 2 * columns:
        raise ValueError("Filter response is too short for this projection width.")

    padded = np.zeros((rows, n_fft), dtype=np.float32)
    padded[:, :columns] = projection
    filtered = irfft(rfft(padded, axis=1) * filter_response[np.newaxis, :], n=n_fft, axis=1)

    return filtered[:, :columns].astype(np.float32)


def prepare_projection(
    projection: np.ndarray,
    geometry: ConeBeamGeometry,
    weights: np.ndarray | None = None,
    response: tuple[np.ndarray, int] | None = None,
    window: str = "hann",
    cutoff: float = 1.0,
    row_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Cosine pre-weight and ramp filter one projection of line integrals.
    If `row_range` is given only those detector rows are filtered (the rest
    are zero), which saves time when only part of the volume is rebuilt."""
    if projection.ndim != 2:
        raise ValueError("Projection must be a 2D image.")

    expected_shape = (geometry.detector_pixels_y, geometry.detector_pixels_x)
    if projection.shape != expected_shape:
        raise ValueError(f"Projection shape must be {expected_shape}, got {projection.shape}.")
    if weights is None:
        weights = calculate_cone_beam_weights(geometry)
    if weights.shape != projection.shape:
        raise ValueError("Weight array must match projection dimensions.")

    weighted = projection.astype(np.float32, copy=False) * weights

    if response is None:
        response = make_ramp_filter(
            geometry.detector_pixels_x, geometry.virtual_pixel_size_x, window, cutoff
        )

    if row_range is None:
        return ramp_filter_projection(weighted, geometry.virtual_pixel_size_x, response=response)

    r_lo, r_hi = row_range
    filtered = np.zeros_like(weighted)
    filtered[r_lo:r_hi] = ramp_filter_projection(
        weighted[r_lo:r_hi], geometry.virtual_pixel_size_x, response=response
    )
    return filtered


# --------------------------------------------------------------------------
# Angles
# --------------------------------------------------------------------------
def _unwrapped_radians(angles_deg: np.ndarray) -> np.ndarray:
    angles_deg = np.asarray(angles_deg, dtype=np.float64)
    if angles_deg.ndim != 1 or angles_deg.size < 3:
        raise ValueError("At least three projection angles are required.")
    if not np.all(np.isfinite(angles_deg)):
        raise ValueError("Projection angles must be finite.")
    return np.unwrap(np.deg2rad(angles_deg))


def calculate_scan_coverage(angles_deg: np.ndarray) -> float:
    """Angular range covered, in degrees (span + one mean step)."""
    theta = _unwrapped_radians(angles_deg)
    mean_step = float(np.abs(np.diff(theta)).mean())
    return float(np.rad2deg(abs(theta[-1] - theta[0]) + mean_step))


def is_full_rotation(angles_deg: np.ndarray, minimum_degrees: float = 355.0) -> bool:
    return calculate_scan_coverage(angles_deg) >= minimum_degrees


def calculate_angular_weights(angles_deg: np.ndarray) -> np.ndarray:
    """Radians of rotation each projection stands for (half the gap to each
    neighbour in acquisition order), using the real angular spacing.

    Works for increasing or decreasing angles, angles that wrap through 0/360,
    and scans whose last angle is at or beyond a full turn. For a complete
    turn the neighbours wrap around, so the weights sum to 2*pi (a duplicated
    start/end angle is shared between the two projections).
    """
    theta = _unwrapped_radians(angles_deg)

    if is_full_rotation(angles_deg):
        def gap(a, b):
            return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)

        return 0.5 * (gap(np.roll(theta, -1), theta) + gap(theta, np.roll(theta, 1)))

    return np.abs(np.gradient(theta))


# --------------------------------------------------------------------------
# Back-projection
# --------------------------------------------------------------------------
def create_reconstruction_coordinates(grid: ReconstructionGrid) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) in mm for every pixel of a slice; x grows with column and y grows
    with row, centred on the rotation axis."""
    if grid.width <= 0 or grid.height <= 0:
        raise ValueError("Grid dimensions must be positive.")
    if (
        not np.isfinite(grid.pixel_size_x)
        or not np.isfinite(grid.pixel_size_y)
        or grid.pixel_size_x <= 0
        or grid.pixel_size_y <= 0
    ):
        raise ValueError("Pixel sizes must be positive and finite.")

    x_coordinates = (np.arange(grid.width) - (grid.width - 1) / 2) * grid.pixel_size_x
    y_coordinates = (np.arange(grid.height) - (grid.height - 1) / 2) * grid.pixel_size_y
    x, y = np.meshgrid(x_coordinates, y_coordinates)

    return x, y


def create_z_coordinates(geometry: ConeBeamGeometry, z_rows: tuple[int, int] | None = None) -> np.ndarray:
    """Heights (mm) of the reconstructed slices. Slice i corresponds to detector
    row z_rows[0] + i of the virtual detector at the axis."""
    z0, z1 = z_rows if z_rows is not None else (0, geometry.detector_pixels_y)
    if not (0 <= z0 < z1 <= geometry.detector_pixels_y):
        raise ValueError("Invalid z row range.")
    return (geometry.detector_center_y - np.arange(z0, z1)) * geometry.virtual_pixel_size_y


def calculate_detector_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    angle: float,
    geometry: ConeBeamGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Detector column (float) and projective magnification SDD / (SOD - s)
    for every (x, y) at the given projection angle (degrees). The detector row
    depends on z as well; see calculate_detector_rows."""
    angle_rad = np.deg2rad(angle)
    lateral = x * np.cos(angle_rad) + y * np.sin(angle_rad)
    depth = -x * np.sin(angle_rad) + y * np.cos(angle_rad)

    denominator = geometry.source_to_object - depth
    if np.any(denominator <= 0):
        raise ValueError("Reconstruction points must remain in front of the X-ray source.")

    magnification = geometry.source_to_detector / denominator
    detector_u = geometry.cor_x + magnification * lateral / geometry.detector_pixel_size_x

    return detector_u, magnification


def calculate_detector_rows(
    z: np.ndarray,
    magnification: np.ndarray,
    geometry: ConeBeamGeometry,
) -> np.ndarray:
    """Detector row (float) hit by points at height z (mm)."""
    return geometry.detector_center_y - z * magnification / geometry.detector_pixel_size_y


def bilinear_interpolation(
    projection: np.ndarray,
    detector_u: np.ndarray,
    detector_v: np.ndarray,
) -> np.ndarray:
    """Sample `projection` at fractional (column u, row v). The two coordinate
    arrays only need to be broadcastable against each other. Positions outside
    the detector give 0 (no data)."""
    if projection.ndim != 2:
        raise ValueError("Projection must be a 2D image.")
    if not np.all(np.isfinite(detector_u)) or not np.all(np.isfinite(detector_v)):
        raise ValueError("Detector coordinates must be finite.")
    try:
        np.broadcast_shapes(detector_u.shape, detector_v.shape)
    except ValueError as error:
        raise ValueError("Detector coordinate arrays must have compatible shapes.") from error

    image = projection.astype(np.float32, copy=False)
    height, width = image.shape

    valid = (
        (detector_u >= 0) & (detector_u <= width - 1)
        & (detector_v >= 0) & (detector_v <= height - 1)
    )

    u = np.clip(detector_u, 0, width - 1)
    v = np.clip(detector_v, 0, height - 1)

    u0 = np.floor(u).astype(np.intp)
    v0 = np.floor(v).astype(np.intp)
    u1 = np.minimum(u0 + 1, width - 1)
    v1 = np.minimum(v0 + 1, height - 1)

    du = (u - u0).astype(np.float32)
    dv = (v - v0).astype(np.float32)

    top = image[v0, u0] * (1 - du) + image[v0, u1] * du
    bottom = image[v1, u0] * (1 - du) + image[v1, u1] * du
    sampled = top * (1 - dv) + bottom * dv

    return np.where(valid, sampled, np.float32(0.0)).astype(np.float32)


def backproject_projection(
    filtered_projection: np.ndarray,
    angle: float,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    geometry: ConeBeamGeometry,
    weight: float = 1.0,
    out: np.ndarray | None = None,
    slab_voxels: int = 3_000_000,
) -> np.ndarray:
    """Add one filtered projection into a volume of shape (len(z), ny, nx).

    Each voxel gets  weight * (SOD / (SOD - s))^2 * q(u, v)  with (u, v) the
    true cone-beam detector position, so the row depends on the height z.
    `weight` is the angular weight (radians, including any redundancy factor).
    If `out` is given it is updated in place and returned.
    """
    if filtered_projection.ndim != 2:
        raise ValueError("Filtered projection must be a 2D image.")
    if x.shape != y.shape:
        raise ValueError("Reconstruction coordinate arrays must have the same shape.")
    if z.ndim != 1:
        raise ValueError("z must be a 1D array of heights.")
    if not np.isfinite(angle):
        raise ValueError("Projection angle must be finite.")
    if not np.all(np.isfinite(filtered_projection)):
        raise ValueError("Filtered projection contains non-finite values.")

    expected = (len(z),) + x.shape
    if out is None:
        out = np.zeros(expected, dtype=np.float32)
    elif out.shape != expected:
        raise ValueError(f"out must have shape {expected}, got {out.shape}.")

    detector_u, magnification = calculate_detector_coordinates(x, y, angle, geometry)

    distance_weight = (magnification * geometry.source_to_object / geometry.source_to_detector) ** 2
    factor = (distance_weight * weight).astype(np.float32)

    chunk = max(1, slab_voxels // x.size)
    for start in range(0, len(z), chunk):
        stop = min(len(z), start + chunk)
        rows = calculate_detector_rows(
            z[start:stop, None, None], magnification[None], geometry
        )
        sampled = bilinear_interpolation(filtered_projection, detector_u[None], rows)
        out[start:stop] += sampled * factor[None]

    return out


def required_detector_rows(
    geometry: ConeBeamGeometry,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> tuple[int, int]:
    """Detector rows that the requested slices can touch (to skip filtering the
    rest)."""
    radius = float(np.sqrt(x ** 2 + y ** 2).max())
    sod = geometry.source_to_object
    if radius >= sod:
        raise ValueError("Reconstruction grid reaches the X-ray source.")

    mags = [geometry.source_to_detector / (sod - radius), geometry.source_to_detector / (sod + radius)]
    rows = [
        geometry.detector_center_y - height * m / geometry.detector_pixel_size_y
        for height in (float(z.min()), float(z.max()))
        for m in mags
    ]
    r_lo = max(0, int(np.floor(min(rows))) - 1)
    r_hi = min(geometry.detector_pixels_y, int(np.ceil(max(rows))) + 3)
    return r_lo, r_hi


# --------------------------------------------------------------------------
# Reconstruction drivers
# --------------------------------------------------------------------------
def reconstruct_volume(
    projection_files: Sequence,
    angles: np.ndarray,
    geometry: ConeBeamGeometry,
    grid: ReconstructionGrid | None = None,
    z_rows: tuple[int, int] | None = None,
    i0: float = 60000.0,
    flat: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    binning: int = 1,
    beam_hardening: float = 0.0,
    window: str = "hann",
    cutoff: float = 0.8,
    angle_sign: float = 1.0,
    allow_partial: bool = False,
    slab_voxels: int = 3_000_000,
    progress: Callable[[int, int], None] | None = None,
    loader: Callable[[object], np.ndarray] | None = None,
) -> np.ndarray:
    """FDK reconstruction of detector rows `z_rows` (default: all) from raw
    projections (file paths or 2D arrays), streamed one at a time.

    Returns float32 (n_slices, grid.height, grid.width) in 1/mm.

    `geometry` must describe the detector *after* binning (use
    create_cone_beam_geometry(..., binning=binning)); `flat` / `dark` must be
    binned too (preprocessing.load_reference_image). `angle_sign=-1` mirrors the
    result if it comes out flipped. `loader(source)` may replace the default
    file reading and must return a full-size line-integral image.
    """
    angles = np.asarray(angles, dtype=np.float64)
    if len(projection_files) != len(angles):
        raise ValueError("Number of projection files must match number of angles.")
    if angle_sign not in (1, -1, 1.0, -1.0):
        raise ValueError("angle_sign must be +1 or -1.")

    coverage = calculate_scan_coverage(angles)
    full = coverage >= 355.0
    if not full and not allow_partial:
        raise ValueError(
            f"The projections cover only {coverage:.1f} degrees, not 360. No short-scan "
            f"(Parker) weighting is implemented, so the result would be wrong. "
            f"Pass allow_partial=True for a rough check only."
        )

    angular_weights = calculate_angular_weights(angles)
    if full:
        angular_weights = angular_weights * 0.5      # every ray is measured twice in a full turn

    if grid is None:
        grid = default_reconstruction_grid(geometry)
    x, y = create_reconstruction_coordinates(grid)
    z = create_z_coordinates(geometry, z_rows)
    row_range = required_detector_rows(geometry, x, y, z)

    cone_weights = calculate_cone_beam_weights(geometry)
    response = make_ramp_filter(
        geometry.detector_pixels_x, geometry.virtual_pixel_size_x, window, cutoff
    )

    volume = np.zeros((len(z), grid.height, grid.width), dtype=np.float32)
    total = len(angles)

    for index, (source, angle, angular_weight) in enumerate(
        zip(projection_files, angles, angular_weights, strict=True)
    ):
        if loader is not None:
            attenuation = loader(source)
        else:
            attenuation = load_attenuation(
                source, i0=i0, binning=binning, flat=flat, dark=dark,
                beam_hardening=beam_hardening,
            )
        filtered = prepare_projection(
            attenuation, geometry, cone_weights, response=response, row_range=row_range
        )
        backproject_projection(
            filtered,
            angle * angle_sign,
            x, y, z,
            geometry,
            weight=float(angular_weight),
            out=volume,
            slab_voxels=slab_voxels,
        )
        if progress is not None:
            progress(index + 1, total)

    return volume


def reconstruct_slice(
    projection_files: Sequence,
    angles: np.ndarray,
    geometry: ConeBeamGeometry,
    grid: ReconstructionGrid | None = None,
    i0: float = 60000.0,
    row: int | None = None,
    **kwargs,
) -> np.ndarray:
    """One axial slice (default: the middle detector row) as a 2D array in 1/mm.
    Extra keyword arguments go to reconstruct_volume."""
    if row is None:
        row = geometry.detector_pixels_y // 2
    volume = reconstruct_volume(
        projection_files, angles, geometry, grid, z_rows=(row, row + 1), i0=i0, **kwargs
    )
    return volume[0]


def with_cor(geometry: ConeBeamGeometry, cor_x: float) -> ConeBeamGeometry:
    """Copy of `geometry` with a different axis column."""
    if not math.isfinite(cor_x):
        raise ValueError("COR must be finite.")
    return replace(geometry, cor_x=float(cor_x))
