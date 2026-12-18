"""FDK reconstruction split over several CPU cores, with checkpoints.

The volume is cut into slabs of slices. Every worker process reconstructs one
slab from ALL projections (reading, filtering and back-projecting only what its
slab needs) and every few minutes writes a checkpoint of its partly finished
slab. A stopped, cancelled or crashed run can therefore continue where it
stopped instead of starting again.

No Qt in here. The progress and cancel flags are shared memory, so the GUI
thread only has to poll them.
"""

import json
import multiprocessing as mp
import os
import re
import shutil
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from . import reconstruction as rec
from .preprocessing import load_attenuation

CHECKPOINT_SECONDS = 300          # how often a worker saves its slab
_SLAB_FILE = re.compile(r"slab(\d+)_done(\d+)\.npy$")


class Cancelled(Exception):
    """The run was cancelled (the checkpoints are kept)."""


# --------------------------------------------------------------------------
# Checkpoint files
# --------------------------------------------------------------------------
def _latest_checkpoint(folder: Path, slab: int):
    """(done_projections, path) of the newest checkpoint of a slab, or (0, None)."""
    best = (0, None)
    if not folder.is_dir():
        return best
    for path in folder.glob(f"slab{slab:03d}_done*.npy"):
        match = _SLAB_FILE.match(path.name)
        if match and int(match.group(1)) == slab:
            done = int(match.group(2))
            if done > best[0]:
                best = (done, path)
    return best


def _save_checkpoint(folder: Path, slab: int, done: int, volume: np.ndarray) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"slab{slab:03d}_done{done:06d}.npy"
    temporary = folder / f"slab{slab:03d}_tmp.npy"
    with open(temporary, "wb") as handle:
        np.save(handle, volume, allow_pickle=False)
    os.replace(temporary, final)
    for path in folder.glob(f"slab{slab:03d}_done*.npy"):
        if path != final:
            try:
                path.unlink()
            except OSError:
                pass


def checkpoint_progress(folder: str | Path) -> dict | None:
    """What a checkpoint folder holds: {"fraction", "n_slabs", "total"} or None."""
    folder = Path(folder)
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        n_slabs = int(meta["n_slabs"])
        total = int(meta["total_projections"])
    except (OSError, ValueError, KeyError):
        return None
    done = sum(_latest_checkpoint(folder, slab)[0] for slab in range(n_slabs))
    return {
        "fraction": done / max(1, n_slabs * total),
        "n_slabs": n_slabs,
        "total": total,
    }


def clear_checkpoint(folder: str | Path) -> None:
    shutil.rmtree(Path(folder), ignore_errors=True)


def _resplit(folder: Path, bounds: list, factor: int) -> list:
    """Cut every saved slab into `factor` smaller slabs so more processes can
    continue the run. A slab with `done` projections finished splits into
    sub-slabs that each have the same `done`, so the result is exact. The old
    files are kept in a backup folder and restored if anything goes wrong.
    Returns the new list of z boundaries."""
    backup = folder / "_backup_before_resplit"
    if backup.exists():
        shutil.rmtree(backup)
    backup.mkdir()

    n_old = len(bounds) - 1
    new_bounds = [bounds[0]]
    plan = []                       # (new slab index, done, backup file, a, b, old a)

    for old in range(n_old):
        a, b = bounds[old], bounds[old + 1]
        edges = np.linspace(a, b, factor + 1).astype(int).tolist()
        done, path = _latest_checkpoint(folder, old)
        moved = None
        if path is not None:
            moved = backup / path.name
            os.replace(path, moved)
        for j in range(factor):
            new_bounds.append(edges[j + 1])
            plan.append((old * factor + j, done, moved, edges[j], edges[j + 1], a))

    written = []
    try:
        for index, done, moved, lo, hi, old_a in plan:
            if moved is None or hi <= lo:
                continue
            source = np.load(moved, mmap_mode="r")
            part = np.array(source[lo - old_a:hi - old_a])
            _save_checkpoint(folder, index, done, part)
            written.append(index)
            del source, part
    except BaseException:
        for index in written:
            for path in folder.glob(f"slab{index:03d}_done*.npy"):
                path.unlink(missing_ok=True)
        for moved in backup.glob("slab*_done*.npy"):
            os.replace(moved, folder / moved.name)
        raise

    shutil.rmtree(backup, ignore_errors=True)
    return new_bounds


# --------------------------------------------------------------------------
# Worker process
# --------------------------------------------------------------------------
_shared: dict = {}


def _initialise(progress, cancel):
    _shared["progress"] = progress
    _shared["cancel"] = cancel


def _reconstruct_slab(task: dict):
    """Runs in a worker process. Returns (slab, volume) or (slab, None) if
    cancelled (after saving a checkpoint)."""
    slab = task["slab"]
    geometry = task["geometry"]
    grid = task["grid"]
    z = task["z"]
    files = task["files"]
    angles = task["angles"]
    weights = task["angular_weights"]
    folder = Path(task["checkpoint_dir"]) if task["checkpoint_dir"] else None
    progress = _shared["progress"]
    cancel = _shared["cancel"]

    x, y = rec.create_reconstruction_coordinates(grid)
    row_range = rec.required_detector_rows(geometry, x, y, z)
    cone_weights = rec.calculate_cone_beam_weights(geometry)
    response = rec.make_ramp_filter(
        geometry.detector_pixels_x,
        geometry.virtual_pixel_size_x,
        task["window"],
        task["cutoff"],
    )

    volume = np.zeros((len(z), grid.height, grid.width), dtype=np.float32)
    total = len(files)
    start = 0

    if folder is not None:
        done, path = _latest_checkpoint(folder, slab)
        if path is not None:
            saved = np.load(path, allow_pickle=False)
            if saved.shape == volume.shape:
                volume = saved
                start = min(done, total)

    progress[slab] = start
    last_save = time.time()

    for index in range(start, total):
        if cancel.value:
            if folder is not None and index > start:
                _save_checkpoint(folder, slab, index, volume)
            return slab, None

        attenuation = load_attenuation(
            files[index],
            i0=task["i0"],
            binning=task["binning"],
            flat=task["flat"],
            dark=task["dark"],
            beam_hardening=task["beam_hardening"],
        )
        filtered = rec.prepare_projection(
            attenuation, geometry, cone_weights, response=response, row_range=row_range
        )
        rec.backproject_projection(
            filtered,
            float(angles[index]) * task["angle_sign"],
            x, y, z,
            geometry,
            weight=float(weights[index]),
            out=volume,
            slab_voxels=task["slab_voxels"],
        )
        progress[slab] = index + 1

        interval = max(CHECKPOINT_SECONDS, volume.nbytes / 1e9 * 400)

        if folder is not None and time.time() - last_save >= interval:
            _save_checkpoint(folder, slab, index + 1, volume)
            last_save = time.time()

    if folder is not None:
        _save_checkpoint(folder, slab, total, volume)
        return slab, "saved"          # the parent reads it from the file

    return slab, volume


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def default_workers() -> int:
    """Half the logical cores (hyper-threads do not help much here), at most 6."""
    return max(1, min(6, (os.cpu_count() or 2) // 2))


def available_memory_bytes() -> int | None:
    """Memory the system says it can still hand out (Linux), or None."""
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


# What one worker needs besides its share of the volume: Python and NumPy,
# one full projection with its temporaries, the filtered rows, and the
# interpolation arrays of a block of voxels. Measured with margin.
WORKER_OVERHEAD_BYTES = 600 * 1024 * 1024


def safe_worker_count(requested: int, volume_bytes: int) -> tuple[int, str]:
    """Reduce `requested` so the processes fit in the free memory. Returns
    (workers, message); the message is empty when nothing was reduced."""
    requested = max(1, int(requested))
    available = available_memory_bytes()
    if available is None:
        return requested, ""

    # The slabs held by the workers add up to one volume. The parent's copy is
    # only filled at the very end, after the workers have released theirs.
    # Keep 20 % of the free memory for the system.
    budget = 0.80 * available - 1.0 * volume_bytes
    fit = int(budget // WORKER_OVERHEAD_BYTES)
    workers = max(1, min(requested, fit))

    if workers < requested:
        return workers, (
            f"Using {workers} of {requested} processes to stay within memory "
            f"({available / 1e9:.1f} GB free, volume {volume_bytes / 1e9:.1f} GB)"
        )
    return workers, ""


def reconstruct_parallel(
    projection_files: Sequence,
    angles: np.ndarray,
    geometry: rec.ConeBeamGeometry,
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
    slab_voxels: int = 1_000_000,
    workers: int | None = None,
    checkpoint_dir: str | Path | None = None,
    key: str = "",
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    notice: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Same result as reconstruction.reconstruct_volume, computed by several
    processes. `progress(done, total)` counts projections (averaged over the
    slabs). Raises Cancelled if `cancelled()` becomes true; the checkpoints stay
    in `checkpoint_dir` so the next call with the same folder and settings
    resumes."""
    angles = np.asarray(angles, dtype=np.float64)
    if len(projection_files) != len(angles):
        raise ValueError("Number of projection files must match number of angles.")
    if angle_sign not in (1, -1, 1.0, -1.0):
        raise ValueError("angle_sign must be +1 or -1.")

    coverage = rec.calculate_scan_coverage(angles)
    full = coverage >= 355.0
    if not full and not allow_partial:
        raise ValueError(
            f"The projections cover only {coverage:.1f} degrees, not 360. No short-scan "
            f"(Parker) weighting is implemented, so the result would be wrong."
        )

    weights = rec.calculate_angular_weights(angles)
    if full:
        weights = weights * 0.5

    grid = rec.default_reconstruction_grid(geometry)
    z_all = rec.create_z_coordinates(geometry, z_rows)
    total = len(angles)

    volume_bytes = len(z_all) * grid.height * grid.width * 4
    workers, message = safe_worker_count(workers or default_workers(), volume_bytes)
    if message and notice is not None:
        notice(message)
    folder = Path(checkpoint_dir) if checkpoint_dir else None

    # Slab layout. A resumed run keeps the layout it was started with, except
    # that its slabs are cut into smaller ones when more processes are
    # available now.
    n_slabs = min(workers, len(z_all))
    bounds = np.linspace(0, len(z_all), n_slabs + 1).astype(int).tolist()

    if folder is not None:
        meta_path = folder / "meta.json"
        existing = checkpoint_progress(folder)

        if existing is not None:
            try:
                meta = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                meta = {}

            if (
                meta.get("key") == key
                and meta.get("total_projections") == total
                and meta.get("z_count") == len(z_all)
            ):
                n_old = int(meta["n_slabs"])
                bounds = meta.get("bounds") or (
                    np.linspace(0, len(z_all), n_old + 1).astype(int).tolist()
                )

                factor = min(workers, len(z_all)) // n_old
                if factor >= 2 and existing["fraction"] > 0:
                    if notice is not None:
                        notice(
                            f"Resuming: splitting the saved progress into "
                            f"{n_old * factor} blocks for {workers} processes..."
                        )
                    bounds = _resplit(folder, bounds, factor)

                n_slabs = len(bounds) - 1
            else:
                clear_checkpoint(folder)

        folder.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({
            "key": key,
            "n_slabs": n_slabs,
            "bounds": bounds,
            "total_projections": total,
            "z_count": len(z_all),
        }))

    slabs = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_slabs)]

    if "forkserver" in mp.get_all_start_methods():
        context = mp.get_context("forkserver")
        # only the light module is loaded in the helper server, not the GUI
        context.set_forkserver_preload(["ctscan.parallel"])
    else:
        context = mp.get_context("spawn")
    shared_progress = context.Array("i", n_slabs, lock=False)
    shared_cancel = context.Value("b", 0, lock=False)

    volume = np.zeros((len(z_all), grid.height, grid.width), dtype=np.float32)

    # one thread per process: the parallelism is the processes
    saved_env = {}
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        saved_env[name] = os.environ.get(name)
        os.environ[name] = "1"

    executor = ProcessPoolExecutor(
        max_workers=min(workers, n_slabs),
        mp_context=context,
        initializer=_initialise,
        initargs=(shared_progress, shared_cancel),
    )

    try:
        futures = {}
        for slab, (a, b) in enumerate(slabs):
            task = {
                "slab": slab,
                "geometry": geometry,
                "grid": grid,
                "z": z_all[a:b],
                "files": [str(f) for f in projection_files],
                "angles": angles,
                "angular_weights": weights,
                "checkpoint_dir": str(folder) if folder else None,
                "window": window,
                "cutoff": cutoff,
                "i0": i0,
                "binning": binning,
                "flat": flat,
                "dark": dark,
                "beam_hardening": beam_hardening,
                "angle_sign": float(angle_sign),
                "slab_voxels": slab_voxels,
            }
            futures[executor.submit(_reconstruct_slab, task)] = (a, b)

        pending = set(futures)
        was_cancelled = False

        while pending:
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)

            for future in done:
                slab, result = future.result()     # raises a worker's error
                if result is not None:
                    a, b = futures[future]
                    if isinstance(result, str):
                        path = _latest_checkpoint(folder, slab)[1]
                        volume[a:b] = np.load(path, mmap_mode="r")
                    else:
                        volume[a:b] = result
                else:
                    was_cancelled = True

            if progress is not None:
                mean_done = int(sum(shared_progress[:]) / n_slabs)
                progress(min(mean_done, total), total)

            if cancelled is not None and not was_cancelled and cancelled():
                shared_cancel.value = 1
                was_cancelled = True

        if was_cancelled:
            raise Cancelled()

    except BaseException:
        shared_cancel.value = 1
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    if folder is not None:
        clear_checkpoint(folder)

    volume.flags.writeable = True
    return volume


# --------------------------------------------------------------------------
# Checking a stopped run against the current settings
# --------------------------------------------------------------------------
def verify_checkpoint(
    projection_files: Sequence,
    angles: np.ndarray,
    geometry: rec.ConeBeamGeometry,
    folder: str | Path,
    z_rows: tuple[int, int] | None = None,
    i0: float = 60000.0,
    flat: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    binning: int = 1,
    beam_hardening: float = 0.0,
    window: str = "hann",
    cutoff: float = 0.8,
    angle_sign: float = 1.0,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Do these settings reproduce what the stopped run in `folder` saved?

    One slice from the middle of the volume is reconstructed again from the
    first `done` projections with the given settings and compared with the same
    slice in the checkpoint. With identical settings the two agree to rounding
    error; a different COR, I0, filter, beam hardening or binning does not.
    Only one slice is rebuilt, so this takes minutes, not hours."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    angles = np.asarray(angles, dtype=np.float64)
    total = len(angles)

    if meta.get("total_projections") != total:
        return {"match": False, "error": None, "done": 0, "total": total,
                "reason": "The stopped run used a different number of projections."}

    weights = rec.calculate_angular_weights(angles)
    if rec.calculate_scan_coverage(angles) >= 355.0:
        weights = weights * 0.5

    grid = rec.default_reconstruction_grid(geometry)
    z_all = rec.create_z_coordinates(geometry, z_rows)

    if meta.get("z_count") != len(z_all):
        return {"match": False, "error": None, "done": 0, "total": total,
                "reason": "The stopped run covered a different number of slices."}

    n_slabs = int(meta["n_slabs"])
    bounds = meta.get("bounds") or np.linspace(0, len(z_all), n_slabs + 1).astype(int).tolist()

    target = len(z_all) // 2
    slab = max(i for i in range(n_slabs) if bounds[i] <= target)
    done, path = _latest_checkpoint(folder, slab)
    if path is None or done == 0:
        return {"match": False, "error": None, "done": 0, "total": total,
                "reason": "Nothing was saved yet in the stopped run."}

    saved_slab = np.load(path, mmap_mode="r")
    if saved_slab.shape[1:] != (grid.height, grid.width):
        return {"match": False, "error": None, "done": done, "total": total,
                "reason": "The stopped run has a different image size (binning?)."}
    saved = np.array(saved_slab[target - bounds[slab]], dtype=np.float64)

    x, y = rec.create_reconstruction_coordinates(grid)
    z = z_all[target:target + 1]
    row_range = rec.required_detector_rows(geometry, x, y, z)
    cone_weights = rec.calculate_cone_beam_weights(geometry)
    response = rec.make_ramp_filter(
        geometry.detector_pixels_x, geometry.virtual_pixel_size_x, window, cutoff
    )
    volume = np.zeros((1, grid.height, grid.width), dtype=np.float32)

    for index in range(done):
        if cancelled is not None and cancelled():
            raise Cancelled()
        attenuation = load_attenuation(
            projection_files[index], i0=i0, binning=binning, flat=flat, dark=dark,
            beam_hardening=beam_hardening,
        )
        filtered = rec.prepare_projection(
            attenuation, geometry, cone_weights, response=response, row_range=row_range
        )
        rec.backproject_projection(
            filtered, float(angles[index]) * float(angle_sign), x, y, z, geometry,
            weight=float(weights[index]), out=volume,
        )
        if progress is not None:
            progress(index + 1, done)

    scale = max(float(np.abs(saved).max()), 1e-12)
    error = float(np.abs(volume[0].astype(np.float64) - saved).max() / scale)

    return {
        "match": error < 1e-5,
        "error": error,
        "done": done,
        "total": total,
        "reason": "",
    }


def adopt_checkpoint(old_folder: str | Path, new_folder: str | Path, new_key: str) -> None:
    """Give a verified checkpoint the name and key of the current settings, so
    the normal resume finds it."""
    old_folder, new_folder = Path(old_folder), Path(new_folder)
    if old_folder == new_folder:
        return
    if new_folder.exists():
        if any(new_folder.glob("slab*_done*.npy")):
            raise ValueError("The target checkpoint folder already holds progress.")
        shutil.rmtree(new_folder)
    os.replace(old_folder, new_folder)
    meta_path = new_folder / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["key"] = new_key
    meta_path.write_text(json.dumps(meta))
