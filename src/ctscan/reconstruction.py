import math 
import tifffile
import numpy as np
from .preprocessing import log_transform
from scipy.fft import rfft, irfft, next_fast_len
from dataclasses import dataclass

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

    cor_top: float
    cor_bottom: float


@dataclass(frozen=True)
class ReconstructionGrid:
    width: int
    height: int
    pixel_size_x: float
    pixel_size_y: float


def calculate_initial_cor(xtekct: dict) -> float:
    required = ["SrcToObject",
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

    values = [sod, sdd,pixel_size, object_offset]

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Geometry parameters must be finite.")
    if sod <= 0 or sdd <= 0 or pixel_size <= 0:
        raise ValueError("Distances and pixel size must be positive.")
    if detector_pixels <= 0:
        raise ValueError("Detector width must be positive.")

    magnification = sdd /sod
    offset_pixels = (object_offset * magnification / pixel_size)
    detector_centre = (detector_pixels -1 )/2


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

    # Find all possible opposite-angle pairs.
    for i in range(len(angles)):
        for j in range(i + 1, len(angles)):

            angle_difference = (
                float(angles[j]) - float(angles[i])
            ) % 360.0

            error = abs(angle_difference - 180.0)

            if error <= tolerance_deg:
                candidates.append(
                    (
                        error,
                        projection_numbers[i],
                        projection_numbers[j],
                        float(angles[i]),
                        float(angles[j]),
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

    if not math.isfinite(cor_pixels):
        raise ValueError("COR must be finite.")

    if detector_pixels <= 0:
        raise ValueError("Detector width must be positive.")

    detector_centre = (detector_pixels - 1) / 2

    return cor_pixels - detector_centre

def create_cone_beam_geometry(
    xtekct: dict,
    cor_x: float | None = None,
) -> ConeBeamGeometry:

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
        raise ValueError(
            f"Missing XTekCT parameters: {', '.join(missing)}"
        )

    if cor_x is None:
        cor_x = (int(xtekct["DetectorPixelsX"]) - 1) / 2

    geometry = ConeBeamGeometry(
        source_to_object=float(xtekct["SrcToObject"]),
        source_to_detector=float(xtekct["SrcToDetector"]),
        detector_pixel_size_x=float(xtekct["DetectorPixelSizeX"]),
        detector_pixel_size_y=float(xtekct["DetectorPixelSizeY"]),
        detector_pixels_x=int(xtekct["DetectorPixelsX"]),
        detector_pixels_y=int(xtekct["DetectorPixelsY"]),
        cor_x=float(cor_x),
        detector_center_y=(
            float(xtekct["DetectorPixelsY"]) - 1
        ) / 2,
        cor_top=float(xtekct.get("CentreOfRotationTop", 0.0)),
        cor_bottom=float(xtekct.get("CentreOfRotationBottom", 0.0)),
    )

    return geometry

def calculate_cone_beam_weights(geometry: ConeBeamGeometry,) -> np.ndarray:
    x = (np.arange(geometry.detector_pixels_x)
         - (geometry.detector_pixels_x - 1)/2) * geometry.detector_pixel_size_x
    y = (np.arange(geometry.detector_pixels_y)
         -(geometry.detector_pixels_y-1)/2) * geometry.detector_pixel_size_y

    u, v = np.meshgrid(x, y)

    weights = geometry.source_to_detector / np.sqrt (geometry.source_to_detector**2 + u**2 + v**2)

    return weights.astype(np.float32)

def ramp_filter_projection(projection: np.ndarray, detector_pixel_size_x: float,) -> np.ndarray:

    if projection.ndim != 2:
        raise ValueError("projection must be a 2D array.")
    if not np.all(np.isfinite(projection)):
        raise ValueError("projection must contain only finite values.")
    if (not np.isfinite(detector_pixel_size_x) or detector_pixel_size_x <= 0 ):
        raise ValueError("Detector pixel size must be positive and finite.")

    projection = projection.astype(np.float32,copy=False)
    rows, columns= projection.shape
    padded_columns = next_fast_len(2*columns)
    padded = np.zeros( (rows, padded_columns), dtype=np.float32,)
    padded[:,:columns] = projection
    frequencies = np.fft.rfftfreq(padded_columns, d=detector_pixel_size_x,)
    ramp = np.abs(frequencies).astype(np.float32)
    projection_fft = rfft(padded, axis=1)
    filtered_fft = projection_fft * ramp[np.newaxis, :]
    filtered = irfft(filtered_fft, n=padded_columns,axis=1)

    return filtered[:, :columns].astype(np.float32)

def create_reconstruction_coordinates(grid: ReconstructionGrid,) -> tuple[np.ndarray, np.ndarray]:

    if grid.width <= 0 or grid.height <= 0:
        raise ValueError("Grid dimensions must be positive.")
    if (not np.isfinite(grid.pixel_size_x) or not np.isfinite(grid.pixel_size_y)or grid.pixel_size_x <= 0 or grid.pixel_size_y <= 0):
        raise ValueError("Pixel sizes must be positive and finite.")

    x_coordinates = (np.arange(grid.width)-(grid.width -1)/2) * grid.pixel_size_x
    y_coordinates = ((grid.height - 1) / 2 - np.arange(grid.height)) * grid.pixel_size_y
    x,y = np.meshgrid(x_coordinates, y_coordinates)

    return x, y

def calculate_detector_coordinates(x: np.ndarray, y: np.ndarray, angle: float, geometry: ConeBeamGeometry,) -> tuple[np.ndarray,np.ndarray]:

    angle_rad = np.deg2rad(angle)
    radial_position = ( x*np.cos(angle_rad) + y*np.sin(angle_rad))
    tangential_position = ( -x*np.sin(angle_rad) + y* np.cos(angle_rad))
    denominator = geometry.source_to_object - radial_position
    if np.any(denominator<=0):
        raise ValueError("Reconstruction points must remain in front of the X-ray source.")

    magnification =geometry.source_to_detector/denominator
    detector_u = ( geometry.cor_x + magnification * tangential_position/geometry.detector_pixel_size_x)
    detector_v = np.full_like(detector_u, geometry.detector_center_y,dtype=np.float32,)

    return detector_u, detector_v

def bilinear_interpolation(projection: np.ndarray,
                           detector_u: np.ndarray,
                           detector_v: np.ndarray,)-> np.ndarray:

    if projection.ndim != 2:
        raise ValueError("Prjection must be a 2D image.")
    if detector_u.shape != detector_v.shape:
        raise ValueError("Detector coordinate arrays must have the same shape.")
    if not np.all(np.isfinite(detector_u)) or not np.all(np.isfinite(detector_v)):
        raise ValueError("Detector coordinates must be finite.")
    image = projection.astype(np.float32, copy=False)
    height, width = image.shape
    sampled = np.zeros(detector_u.shape,dtype=np.float32)
    valid = ((detector_u>=0)&(detector_u<=width-1)&(detector_v>=0)&(detector_v<=height-1))

    u = detector_u[valid]
    v = detector_v[valid]

    u0 = np.floor(u).astype(np.intp)
    v0 = np.floor(v).astype(np.intp)

    u1 = np.minimum(u0+1, width-1)
    v1 = np.minimum(v0+1, height-1)

    du = u - u0
    dv = v - v0

    top_left = image[v0, u0]
    top_right = image[v0, u1]
    bottom_left = image[v1, u0]
    bottom_right = image[v1, u1]

    top = top_left * (1-du)+top_right * du
    bottom = bottom_left * (1-du)+bottom_right*du

    sampled[valid] = top * (1-dv) + bottom * dv

    return sampled

def backproject_projection(
    filtered_projection: np.ndarray,
    angle: float,
    x: np.ndarray,
    y: np.ndarray,
    geometry: ConeBeamGeometry,
) -> np.ndarray:

    if filtered_projection.ndim != 2:
        raise ValueError("Filtered projection must be a 2D image.")

    if x.shape != y.shape:
        raise ValueError(
            "Reconstruction coordinate arrays must have the same shape."
        )

    if not np.isfinite(angle):
        raise ValueError("Projection angle must be finite.")

    if not np.all(np.isfinite(filtered_projection)):
        raise ValueError("Filtered projection contains non-finite values.")

    detector_u, detector_v = calculate_detector_coordinates(
        x,
        y,
        angle,
        geometry,
    )

    sampled_values = bilinear_interpolation(
        filtered_projection,
        detector_u,
        detector_v,
    )

    angle_rad = np.deg2rad(angle)

    radial_position = (
        x * np.cos(angle_rad)
        + y * np.sin(angle_rad)
    )

    denominator = geometry.source_to_object - radial_position

    magnification = geometry.source_to_object / denominator

    backprojection_factor = magnification**2

    contribution = sampled_values * backprojection_factor

    return contribution.astype(np.float32)

def prepare_projection(
    projection: np.ndarray,
    geometry: ConeBeamGeometry,
    weights: np.ndarray | None = None
) -> np.ndarray:

    if projection.ndim != 2:
        raise ValueError("Projection must be a 2D image.")

    expected_shape = (
        geometry.detector_pixels_y,
        geometry.detector_pixels_x,
    )

    if projection.shape != expected_shape:
        raise ValueError(
            f"Projection shape must be {expected_shape}, "
            f"got {projection.shape}."
        )
    if weights is None:
        weights = calculate_cone_beam_weights(geometry)
    if weights.shape != projection.shape:
        raise ValueError("Weight array must match projection dimensions.")
    
    weighted_projection = projection.astype(
        np.float32,
        copy=False,
    ) * weights

    filtered_projection = ramp_filter_projection(
        weighted_projection,
        geometry.detector_pixel_size_x,
    )

    return filtered_projection

def calculate_angular_weights(
    angles: np.ndarray,
) -> np.ndarray:

    if angles.ndim != 1 or angles.size < 2:
        raise ValueError("At least two projection angles are required.")

    if not np.all(np.isfinite(angles)):
        raise ValueError("Projection angles must be finite.")

    angles_rad = np.unwrap(np.deg2rad(angles))

    angle_differences = np.diff(angles_rad)

    if np.any(angle_differences <= 0):
        raise ValueError(
            "Projection angles must be in increasing acquisition order."
        )

    full_rotation = 2.0 * np.pi

    closing_gap = full_rotation - (
        angles_rad[-1] - angles_rad[0]
    )

    if closing_gap <= 0:
        raise ValueError(
            "Projection angles must cover less than one full rotation."
        )

    weights = np.empty(angles.size, dtype=np.float64)

    weights[0] = (
        closing_gap + angle_differences[0]
    ) / 2.0

    weights[-1] = (
        angle_differences[-1] + closing_gap
    ) / 2.0

    weights[1:-1] = (
        angle_differences[:-1] + angle_differences[1:]
    ) / 2.0

    return weights

def reconstruct_slice(projection_files: list,
                      angles: np.ndarray,
                      geometry: ConeBeamGeometry,
                      grid: ReconstructionGrid,
                      i0: float = 60000.0,) -> np.ndarray:
    if len(projection_files) != len(angles):
        raise ValueError("Number of projection files must match number of angles.")
    angular_weights = calculate_angular_weights(angles)
    x, y = create_reconstruction_coordinates(grid)
    reconstruction = np.zeros((grid.height,grid.width),dtype=np.float32,)
    cone_weights = calculate_cone_beam_weights(geometry)

    for filename, angle, angular_weight in zip(projection_files,angles,angular_weights,strict=True,):
        projection = tifffile.imread(filename)
        attenuation, _ = log_transform(projection,i0=i0,)
        prepared_projection = prepare_projection(attenuation,geometry,cone_weights,)
        contribution = backproject_projection(prepared_projection,angle,x,y,geometry,)
        reconstruction += contribution * angular_weight
    return reconstruction

