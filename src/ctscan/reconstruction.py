import math 
import numpy as np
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

def create_cone_beam_geometry(xtekct: dict) -> ConeBeamGeometry:

    required = [
        "SrcToObject",
        "SrcToDetector",
        "DetectorPixelSizeX",
        "DetectorPixelSizeY",
        "DetectorPixelsX",
        "DetectorPixelsY",
        "ObjectOffsetX",
        "CentreOfRotationTop",
        "CentreOfRotationBottom",
    ]

    missing = [key for key in required if key not in xtekct]

    if missing:
        raise ValueError(
            f"Missing XTekCT parameters: {', '.join(missing)}"
        )

    geometry = ConeBeamGeometry(
        source_to_object=float(xtekct["SrcToObject"]),
        source_to_detector=float(xtekct["SrcToDetector"]),
        detector_pixel_size_x=float(xtekct["DetectorPixelSizeX"]),
        detector_pixel_size_y=float(xtekct["DetectorPixelSizeY"]),
        detector_pixels_x=int(xtekct["DetectorPixelsX"]),
        detector_pixels_y=int(xtekct["DetectorPixelsY"]),
        cor_x=calculate_initial_cor(xtekct),
        detector_center_y=(
            float(xtekct["DetectorPixelsY"]) - 1
        ) / 2,
        cor_top=float(xtekct["CentreOfRotationTop"]),
        cor_bottom=float(xtekct["CentreOfRotationBottom"]),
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