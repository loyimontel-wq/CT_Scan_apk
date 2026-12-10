"""Saving a reconstructed volume (no GUI dependencies)."""

import json
import re
from pathlib import Path

import numpy as np
import tifffile

FORMATS = ("stack", "f32", "tiff", "vol")


def default_grey_range(volume: np.ndarray) -> tuple[float, float]:
    """0 (air) up to 2 x the 99th percentile of the volume, so the main
    material sits near mid-grey and denser features are not clipped."""
    sample = volume[::2, ::2, ::2] if min(volume.shape) >= 2 else volume
    hi = 2.0 * float(np.percentile(sample, 99))
    if hi <= 0:
        hi = float(volume.max()) or 1.0
    return 0.0, hi


def to_uint16(volume: np.ndarray, grey_range: tuple[float, float] | None = None):
    """Map attenuation (1/mm) to 16-bit. Returns (uint16 volume, lo, hi) with
    lo/hi in 1/mm; the default window is default_grey_range()."""
    if grey_range is not None:
        lo, hi = float(grey_range[0]), float(grey_range[1])
        if hi <= lo:
            raise ValueError("Grey range must have HI greater than LO.")
    else:
        lo, hi = default_grey_range(volume)

    scaled = np.clip((volume - lo) / (hi - lo), 0, 1) * 65535
    return scaled.astype(np.uint16), float(lo), float(hi)


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return cleaned or "reconstruction"


def save_tiff_single(vol16: np.ndarray, voxel_mm: float, folder: Path, name: str) -> Path:
    """ONE multi-page 16-bit TIFF (one page per slice) that Fiji/ImageJ,
    napari and 3D Slicer open directly, with the voxel size stored in mm."""
    path = folder / f"{name}_stack.tif"
    res = 1.0 / voxel_mm
    tifffile.imwrite(
        path, vol16, photometric="minisblack", imagej=True, resolution=(res, res),
        metadata={"spacing": voxel_mm, "unit": "mm", "axes": "ZYX"},
    )
    return path


def save_tiff_float(volume: np.ndarray, voxel_mm: float, folder: Path, name: str) -> Path:
    """ONE multi-page float32 TIFF; every voxel is the attenuation coefficient in 1/mm."""
    path = folder / f"{name}_stack_f32.tif"
    res = 1.0 / voxel_mm
    tifffile.imwrite(
        path, volume.astype(np.float32), photometric="minisblack", imagej=True,
        resolution=(res, res), metadata={"spacing": voxel_mm, "unit": "mm", "axes": "ZYX"},
    )
    return path


def save_tiff_slices(vol16: np.ndarray, folder: Path, name: str) -> Path:
    slice_folder = folder / f"{name}_tiff"
    slice_folder.mkdir(parents=True, exist_ok=True)
    for index in range(vol16.shape[0]):
        tifffile.imwrite(slice_folder / f"{name}_{index:04d}.tif", vol16[index])
    return slice_folder


def save_vol_vgi(vol16: np.ndarray, voxel_mm: float, folder: Path, name: str) -> Path:
    """Raw little-endian uint16 .vol plus a .vgi descriptor for VGSTUDIO MAX."""
    nz, ny, nx = vol16.shape
    vol_path = folder / f"{name}.vol"
    vol16.astype("<u2").tofile(vol_path)       # x fastest, then y, then z
    vgi = f"""{{volume1}}
[representation]
size = {nx} {ny} {nz}
datatype = unsigned integer
datarange = 0 65535
bitsperelement = 16

[file1]
SkipHeader = 0
FileFormat = raw
Size = {nx} {ny} {nz}
Name = {name}.vol
Datatype = 16bit
datarange = 0 65535
BitsPerElement = 16

[geometry]
resolution = {voxel_mm:.8f} {voxel_mm:.8f} {voxel_mm:.8f}
unit = mm
"""
    (folder / f"{name}.vgi").write_text(vgi)
    return vol_path


def save_volume(
    volume: np.ndarray,
    voxel_mm: float,
    folder: str | Path,
    name: str,
    formats=("stack",),
    grey_range: tuple[float, float] | None = None,
    settings: dict | None = None,
) -> dict:
    """Write `volume` (nz, ny, nx in 1/mm) in the requested formats plus a JSON
    settings log. Returns {"files": [...], "grey_lo": .., "grey_hi": ..}."""
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        raise ValueError(f"Unknown output format(s): {', '.join(unknown)}")
    if not formats:
        raise ValueError("Choose at least one output format.")
    if volume.ndim != 3:
        raise ValueError("Volume must be 3D (slices, rows, columns).")
    if not np.isfinite(voxel_mm) or voxel_mm <= 0:
        raise ValueError("Voxel size must be positive and finite.")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = safe_name(name)

    vol16, lo, hi = to_uint16(volume, grey_range)
    files = []
    if "stack" in formats:
        files.append(save_tiff_single(vol16, voxel_mm, folder, name))
    if "f32" in formats:
        files.append(save_tiff_float(volume, voxel_mm, folder, name))
    if "tiff" in formats:
        files.append(save_tiff_slices(vol16, folder, name))
    if "vol" in formats:
        vol_path = save_vol_vgi(vol16, voxel_mm, folder, name)
        files.extend([vol_path, vol_path.with_suffix(".vgi")])

    log = dict(settings or {})
    log["grey_mapping"] = {
        "lo_1_per_mm": lo,
        "hi_1_per_mm": hi,
        "how_to_read": "mu (1/mm) = lo + grey/65535 * (hi - lo)",
    }
    log["volume_shape_zyx"] = list(volume.shape)
    log["voxel_size_mm"] = voxel_mm
    log["files"] = [str(path) for path in files]
    log_path = folder / f"{name}_recon_settings.json"
    log_path.write_text(json.dumps(log, indent=2, default=str))
    files.append(log_path)

    return {"files": files, "grey_lo": lo, "grey_hi": hi}


def find_saved_volume(folder: str | Path, name: str):
    """Return the best saved copy of a reconstruction in `folder`, or None.
    Prefers the 32-bit float stack (exact values), then the 16-bit stack, then
    the folder of TIFF slices."""
    folder = Path(folder)
    name = safe_name(name)
    for kind, path in (
        ("f32", folder / f"{name}_stack_f32.tif"),
        ("stack", folder / f"{name}_stack.tif"),
        ("tiff", folder / f"{name}_tiff"),
    ):
        if path.exists():
            return kind, path
    return None


def load_saved_volume(folder: str | Path, name: str):
    """Read a reconstruction written by save_volume. Returns
    (volume in 1/mm as float32 (nz, ny, nx), voxel_mm, settings dict)."""
    found = find_saved_volume(folder, name)
    if found is None:
        raise FileNotFoundError(f"No saved reconstruction for '{name}' in {folder}.")
    kind, path = found

    log_path = Path(folder) / f"{safe_name(name)}_recon_settings.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}

    if kind == "tiff":
        files = sorted(path.glob("*.tif"))
        data = np.stack([tifffile.imread(f) for f in files])
    else:
        data = tifffile.imread(path)
        if data.ndim == 2:
            data = data[np.newaxis]

    if kind == "f32":
        volume = data.astype(np.float32)
    else:
        mapping = log.get("grey_mapping")
        if not mapping:
            raise ValueError(
                "The 16-bit files have no grey mapping (settings JSON missing), "
                "so the real values cannot be recovered."
            )
        lo, hi = mapping["lo_1_per_mm"], mapping["hi_1_per_mm"]
        volume = (lo + data.astype(np.float32) / 65535.0 * (hi - lo)).astype(np.float32)

    voxel_mm = float(log.get("voxel_size_mm", 0.0))
    return volume, voxel_mm, log


def new_run_folder(root: str | Path, name: str, label: str = "") -> Path:
    """A fresh folder  <root>/<name>/run_YYYYMMDD_HHMMSS[_label]  for one
    reconstruction. A new run never overwrites an earlier one."""
    import datetime

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tail = f"_{safe_name(label)}" if label.strip() else ""
    base = Path(root) / safe_name(name)
    folder = base / f"run_{stamp}{tail}"
    counter = 2
    while folder.exists():
        folder = base / f"run_{stamp}{tail}_{counter}"
        counter += 1
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _describe_run(folder: Path, name: str, legacy: bool) -> dict | None:
    found = find_saved_volume(folder, name)
    if found is None:
        return None
    log_path = folder / f"{safe_name(name)}_recon_settings.json"
    log = {}
    if log_path.exists():
        try:
            log = json.loads(log_path.read_text())
        except (OSError, ValueError):
            log = {}
    settings = log.get("settings") or {}
    shape = log.get("volume_shape_zyx") or []
    parts = []
    when = log.get("saved_at")
    if when:
        parts.append(str(when).replace("T", " ")[:16])
    else:
        import datetime
        parts.append(datetime.datetime.fromtimestamp(found[1].stat().st_mtime).strftime("%Y-%m-%d %H:%M"))
    if legacy:
        parts.append("earlier save")
    if settings.get("binning"):
        parts.append(f"bin {settings['binning']}")
    cor = (log.get("centre_of_rotation") or {}).get("offset_from_centre_binned_px")
    if cor is not None and settings.get("binning"):
        parts.append(f"COR {cor * settings['binning']:+.2f} px")
    if settings.get("beam_hardening"):
        parts.append(f"BH {settings['beam_hardening']:g}")
    if shape:
        parts.append(f"{shape[0]} slices")
    if log.get("run_label"):
        parts.append(str(log["run_label"]))
    return {
        "folder": folder,
        "kind": found[0],
        "path": found[1],
        "title": "  |  ".join(parts),
        "sort": parts[0],
    }


def list_runs(root: str | Path, name: str) -> list[dict]:
    """Every saved reconstruction of this scan, newest first: one per
    run_* folder, plus a flat result from before runs were kept separately."""
    root = Path(root)
    runs = []
    base = root / safe_name(name)
    if base.is_dir():
        for folder in sorted(base.glob("run_*")):
            if folder.is_dir():
                info = _describe_run(folder, name, legacy=False)
                if info:
                    runs.append(info)
    legacy = _describe_run(root, name, legacy=True)
    if legacy:
        runs.append(legacy)
    runs.sort(key=lambda run: run["sort"], reverse=True)
    return runs
