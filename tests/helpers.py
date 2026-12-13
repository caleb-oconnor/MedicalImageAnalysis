"""
Shared settings, tolerances, dataset loading and reference file I/O for the
regression tests. Imported by every test module and by make_reference.py.
"""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

REFERENCE_DIR = Path(__file__).parent / "reference"

# Fixed thread count and ANTs seed. Multithreaded sums depend on the thread count, so the reference machine and
# the test machine must use the same number, not "all cores". The ANTs preset path in the package does not pass
# a seed, so ANTS_RANDOM_SEED is set here instead. pin_threads() must run before SimpleITK / ANTs are imported.
ITK_THREADS = 4
ANTS_SEED = 42

# Reference image (CT 01 when sorted by SeriesInstanceUID). Everything registers to this.
REFERENCE_UID = "1.3.6.1.4.1.14519.5.2.1.139028541272282999207461674394024845879"

# Second image used by the per-image tests (CT 04: 2 mm slices instead of 3 mm)
SECOND_UID = "1.3.6.1.4.1.14519.5.2.1.27187208808936787011084899284670818078"

# Third image, used as a second moving image for registrations (CT 07)
THIRD_UID = "1.3.6.1.4.1.14519.5.2.1.86199879082610757175586968504763261296"

DOWNSAMPLE = 64                     # stored image slices are DOWNSAMPLE x DOWNSAMPLE

# ---------------------------------------------------------------- tolerances
# Grouped by how much each category is allowed to move between library versions.

# Geometry read from DICOM tags: should never change
SPACING_ATOL = 1e-6
ORIGIN_ATOL_MM = 1e-4
MATRIX_ATOL = 1e-6
CONTOUR_ATOL_MM = 1e-4

# Pure geometry math (plane axes, crosshair lines): should never change
GEOMETRY_ATOL = 1e-6
LINE_POS_ATOL_PX = 1e-3
LINE_ANGLE_ATOL_DEG = 1e-4

# Image slices (resliced through the numba kernel)
SLICE_STAT_ATOL_HU = 0.5            # mean / median / percentiles of a slice
SLICE_STD_RTOL = 1e-3
SLICE_BACKGROUND_ATOL = 1e-3        # fraction of slice outside the volume
SLICE_PIXEL_HU = 5.0                # a downsampled pixel "differs" if it moved more than this...
SLICE_PIXEL_FRACTION = 0.01         # ...and at most this fraction of pixels may differ


# ROI masks (rasterized contours)
MASK_VOXEL_RTOL = 0.005
MASK_SLICE_PROFILE_RTOL = 0.01      # sum |per-slice voxel difference| / total voxels
MASK_CENTROID_ATOL_PX = 0.25
MASK_BBOX_ATOL_PX = 1

# Surface meshes
MESH_POINTS_RTOL = 0.02
MESH_AREA_RTOL = 0.01
MESH_VOLUME_RTOL = 0.01
MESH_BOUNDS_ATOL_MM = 0.5
MESH_DIST_MEAN_MM = 0.1             # symmetric mean closest-point distance to the reference points
MESH_DIST_P95_MM = 0.5

# Mesh slices (contours cut from a mesh)
CUT_POINTS_RTOL = 0.05
CUT_LENGTH_RTOL = 0.02
CUT_DIST_MEAN_MM = 0.1
CUT_DIST_P95_MM = 0.5

# Rigid registration results
RIGID_TRANSLATION_ATOL_MM = 0.5
RIGID_ROTATION_ATOL_DEG = 0.25      # angle of R_new @ R_ref.T
RIGID_SURFACE_ATOL_MM = 0.5         # post-registration surface distance may get at most this much worse

# ROI contours drawn on another image's view (pixel loops)
VIEW_CUT_POINTS_RTOL = 0.05
VIEW_CUT_DIST_MEAN_PX = 0.1
VIEW_CUT_DIST_P95_PX = 0.5

# Deformable registration results (real registrations, loose: iterative optimizers)
FIELD_MAGNITUDE_ATOL_MM = 0.5       # mean / p95 / max |dvf| inside the driving ROI
JACOBIAN_ATOL = 0.05                # min / p1 / mean / p99 / max Jacobian determinant inside the driving ROI
FOLDING_ATOL = 1e-3                 # fraction of folded voxels
DEFORM_SURFACE_ATOL_MM = 0.5        # post-registration surface distance may get at most this much worse
DEFORM_MESH_AREA_RTOL = 0.02        # warped meshes from real registrations: consistent with the 0.5 mm field
DEFORM_MESH_VOLUME_RTOL = 0.02      # tolerance, not the 0.1 mm used for pure geometry
DEFORM_MESH_DIST_MEAN_MM = 0.5
DEFORM_MESH_DIST_P95_MM = 1.0

# Synthetic-field display (pure geometry, tight)
SOLVE_RESIDUAL_P99_MM = 0.1         # |r + dvf(r) - a| for warped mesh vertices (inverse solve)

# Surface refinement scores (utils/mesh/surface.py)
SCORE_RTOL = 0.01                   # complexity score, mean edge length
POINT_COUNT_RTOL = 0.02             # target point counts (compute_points, compute_volume_points)
SPHERE_COMPLEXITY_ATOL = 0.01       # a fine sphere should score ~0

# Tetrahedral volume meshes (utils/mesh/volume.py)
# PyTetWild is not repeatable, even with num_threads=1 (pytetwild 0.4.2: every run a different mesh). Point / cell /
# interface-face counts are placement noise (identical runs: ~2 % on a sphere, 11 % in liver | portal vein interface
# faces), so they are stored for information only. Graded instead: element size, quality, geometry.
TET_EDGE_LENGTH_RTOL = 0.10         # mean edge length, overall and per region (did the sizing parameters change?)
TET_REGION_VOLUME_RTOL = 0.01
TET_REGION_VOLUME_ATOL_FRACTION = 1e-3   # plus 0.1 % of the case's total volume, so near-empty regions
                                         # (a few sliver tets at a cavity wall) do not fail on noise
TET_QUALITY_ATOL = 0.05             # p5 / mean scaled Jacobian may drop at most this much (higher is better)
TET_MIN_ANGLE_ATOL_DEG = 3.0        # p5 minimum dihedral angle may drop at most this much
TET_RADIUS_RATIO_RTOL = 0.10        # mean / p95 radius ratio may rise at most this fraction (1 = ideal, higher is
                                    # worse). Relative: real-organ p95 is ~2 vs ~1.5 on spheres, and its tail is
                                    # noisy (CT01 spleen default: 1.993 -> 2.096 between identical runs)
TET_SLIVER_JACOBIAN = 0.1           # a tet with scaled Jacobian below this counts as a sliver...
TET_SLIVER_FRACTION_ATOL = 1e-3     # ...and the sliver fraction may rise at most this much
TET_FIDELITY_MEAN_ATOL_MM = 0.2     # tet boundary -> input surface distance may grow at most this much
TET_FIDELITY_P95_ATOL_MM = 0.5
TET_FIDELITY_P95_MAX_MM = 1.0       # correctness: boundary within ~1 mm of the input surfaces
TET_INTERFACE_RTOL = 0.10           # area shared between two regions
TET_VS_SURFACE_RTOL = 0.02          # tet volume vs the input surface's volume (correctness)
TET_VS_ANALYTIC_RTOL = 0.03         # synthetic spheres vs (4/3) pi r^3 (correctness)

# Correctness checks (no reference): |mesh volume - mask volume| / mesh area, i.e. average shell thickness
DISCRETE_SHELL_MM = 0.5             # voxel-stepped mesh: under ~half an in-plane voxel
SMOOTH_SHELL_MM = 1.0               # smoothed meshes shave corners off, a little more allowed


# ---------------------------------------------------------------- environment

def quiet_vtk():
    """Hide VTK's INFO log lines (e.g. 'Executing vtkPolyData plane cutter'); warnings and errors still show."""
    try:
        from vtkmodules.vtkCommonCore import vtkLogger
        vtkLogger.SetStderrVerbosity(vtkLogger.VERBOSITY_WARNING)
    except ImportError:
        pass


def pin_threads():
    """Fix ITK / ANTs thread count and the ANTs seed. Call before anything imports SimpleITK or ANTsPy."""
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(ITK_THREADS)
    os.environ["ANTS_RANDOM_SEED"] = str(ANTS_SEED)


def dataset_hash(folder):
    """sha256 over every file's relative path and contents, so a changed example dataset is caught."""
    digest = hashlib.sha256()
    folder = Path(folder)
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode())
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def build_environment():
    """What the references were (or are being) computed with: Python, platform, packages, BLAS, threads, dataset."""
    from importlib import metadata

    from medicalimageanalysis.datasets import fetch_example_dataset

    packages = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            packages[name.lower()] = dist.version

    try:
        blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
        blas = {key: str(value) for key, value in blas.items()}
    except TypeError:                                   # numpy < 1.25 has no mode="dicts"
        blas = {}

    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy_blas": blas,
        "threads": {key: os.environ.get(key) for key in ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "ANTS_RANDOM_SEED",
                                                         "OMP_NUM_THREADS", "NUMBA_NUM_THREADS")},
        "dataset_sha256": dataset_hash(fetch_example_dataset()),
        "packages": dict(sorted(packages.items())),
    }


# ---------------------------------------------------------------- dataset

def jacobian_stats(dvf, origin, spacing, mask=None):
    """Jacobian determinant of a (Z, Y, X, 3) displacement field: stats inside mask (zyx bool, same grid) or overall."""
    import SimpleITK as sitk

    field = sitk.GetImageFromArray(np.asarray(dvf, dtype=np.float64), isVector=True)
    field.SetSpacing([float(v) for v in spacing])
    field.SetOrigin([float(v) for v in origin])
    determinant = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
    values = determinant[mask] if mask is not None and mask.shape == determinant.shape else determinant.ravel()
    p1, p99 = np.percentile(values, [1, 99])
    return {"min": float(values.min()), "p1": float(p1), "mean": float(values.mean()), "p99": float(p99),
            "max": float(values.max())}


def load_dataset():
    """Download (if needed) and read every CT + RTSTRUCT into Data.

    Returns image names keyed by SeriesInstanceUID, sorted by UID. Image names ('CT 01', ...)
    depend on file read order, which differs between machines, so tests always go through the UID.
    """
    import medicalimageanalysis as mia
    from medicalimageanalysis import Data
    from medicalimageanalysis.datasets import fetch_example_dataset

    data_dir = fetch_example_dataset()
    mia.read_dicoms(folder_path=data_dir, clear=True)

    images = {str(Data.image[name].series_uid): name for name in Data.image_list()}
    return dict(sorted(images.items()))


def get_roi(image, roi_name):
    """ROI on this image, or None. The ROI table is global (present on every image, empty where absent)."""
    if roi_name not in image.roi:
        return None
    roi = image.roi[roi_name]
    if roi.contour_position is None:
        return None
    return roi


# ---------------------------------------------------------------- geometry helpers

def native_position(image, plane, index):
    """Top-left corner (world) of the native slice at pixel `index` along the plane's normal axis."""
    _, _, ni = image.display.AXES[plane]
    idx = np.zeros(3)
    idx[ni] = int(index)
    return np.asarray(image.compute_position(idx), dtype=float)


def downsample(array):
    """Nearest-neighbour DOWNSAMPLE x DOWNSAMPLE copy of a 2D slice, for storing in the reference."""
    h, w = array.shape[:2]
    rows = np.linspace(0, h - 1, DOWNSAMPLE).round().astype(int)
    cols = np.linspace(0, w - 1, DOWNSAMPLE).round().astype(int)
    return np.ascontiguousarray(array[np.ix_(rows, cols)], dtype=np.float32)


def pivot(point, rotation, center):
    """Rotate a world point about center, the same way Display.update_rotation pivots positions."""
    return rotation @ (np.asarray(point, dtype=float) - center) + center


def roi_slice_position(image, roi_xyz, plane, fraction):
    """Native slice position `fraction` of the way through an ROI (roi_xyz = its voxel indices, x-y-z)."""
    _, _, ni = image.display.AXES[plane]
    lo, hi = roi_xyz[:, ni].min(), roi_xyz[:, ni].max()
    return native_position(image, plane, round(lo + fraction * (hi - lo)))


def rotation_angle_deg(rotation):
    """Rotation angle of a 3x3 (or the 3x3 part of a 4x4) rotation matrix, in degrees."""
    r = np.asarray(rotation, dtype=float)[:3, :3]
    cos = (np.trace(r) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def rotation_matrix(angles):
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()


def slice_stats(array, background):
    """Summary numbers of a 2D image slice."""
    a = np.asarray(array, dtype=np.float64)
    p1, p50, p99 = np.percentile(a, [1, 50, 99])
    return {
        "shape": [int(v) for v in a.shape],
        "mean": float(a.mean()),
        "std": float(a.std()),
        "p1": float(p1),
        "p50": float(p50),
        "p99": float(p99),
        "background_fraction": float(np.mean(a <= background + 0.5)),
    }


def symmetric_distance(points_a, points_b, dim=3):
    """(mean, 95th percentile) of the symmetric closest-point distance between two point sets (dim 2 or 3)."""
    from scipy.spatial import cKDTree

    a = np.asarray(points_a, dtype=float).reshape(-1, dim)
    b = np.asarray(points_b, dtype=float).reshape(-1, dim)
    if len(a) == 0 and len(b) == 0:
        return 0.0, 0.0
    if len(a) == 0 or len(b) == 0:
        return float("inf"), float("inf")
    d_ab, _ = cKDTree(b).query(a)
    d_ba, _ = cKDTree(a).query(b)
    d = np.concatenate([d_ab, d_ba])
    return float(d.mean()), float(np.percentile(d, 95))


# Regression comparisons use point-to-SURFACE / point-to-SEGMENT distance, so a library that only places vertices
# differently on the same surface does not fail. symmetric_distance (point-to-point) stays for accuracy metrics.

def mesh_faces(mesh):
    """VTK flat face array ([n, i0, i1, ..., n, ...]) of a PolyData, for storing next to its points."""
    return np.asarray(mesh.faces, dtype=np.int64)


def line_segments(lines):
    """(M, 2) point-index pairs from a VTK flat line array ([n, i0, i1, ..., n, ...])."""
    lines = np.asarray(lines, dtype=np.int64)
    segments, ii = [], 0
    while ii < len(lines):
        n = int(lines[ii])
        ids = lines[ii + 1:ii + 1 + n]
        segments.append(np.column_stack((ids[:-1], ids[1:])))
        ii += n + 1
    return np.vstack(segments).astype(np.int32) if segments else np.zeros((0, 2), np.int32)


def loop_arrays(loops, dim=2):
    """(points (N, dim) float32, segments (M, 2) int32) of a list of closed loops. Each loop is closed last -> first
    (if a loop already repeats its first point, that extra segment has zero length and changes nothing)."""
    if not len(loops):
        return np.zeros((0, dim), np.float32), np.zeros((0, 2), np.int32)
    points, segments, start = [], [], 0
    for loop in loops:
        loop = np.asarray(loop, dtype=np.float32).reshape(-1, dim)
        n = len(loop)
        ids = np.arange(start, start + n)
        segments.append(np.column_stack((ids, np.roll(ids, -1))))
        points.append(loop)
        start += n
    return np.vstack(points), np.vstack(segments).astype(np.int32)


def _point_to_segments(points, starts, ends, chunk=256):
    """Distance from each point to the nearest segment (exact, chunked to bound memory)."""
    d = ends - starts
    length2 = (d * d).sum(axis=1)
    length2 = np.where(length2 > 0, length2, 1.0)          # zero-length segment: t = 0, distance to its point
    out = np.empty(len(points))
    for ii in range(0, len(points), chunk):
        p = points[ii:ii + chunk, None, :]
        t = np.clip(((p - starts) * d).sum(axis=-1) / length2, 0.0, 1.0)
        closest = starts + t[..., None] * d
        out[ii:ii + chunk] = np.linalg.norm(p - closest, axis=-1).min(axis=1)
    return out


def segment_distance(points_a, segments_a, points_b, segments_b, dim=2):
    """(mean, p95) of the symmetric point-to-polyline distance between two contour sets (dim 2 or 3)."""
    a = np.asarray(points_a, dtype=float).reshape(-1, dim)
    b = np.asarray(points_b, dtype=float).reshape(-1, dim)
    if len(a) == 0 and len(b) == 0:
        return 0.0, 0.0
    if len(a) == 0 or len(b) == 0:
        return float("inf"), float("inf")
    sa = np.asarray(segments_a, dtype=np.int64).reshape(-1, 2)
    sb = np.asarray(segments_b, dtype=np.int64).reshape(-1, 2)
    if len(sa) == 0:
        sa = np.column_stack((np.arange(len(a)), np.arange(len(a))))
    if len(sb) == 0:
        sb = np.column_stack((np.arange(len(b)), np.arange(len(b))))
    d_ab = _point_to_segments(a, b[sb[:, 0]], b[sb[:, 1]])
    d_ba = _point_to_segments(b, a[sa[:, 0]], a[sa[:, 1]])
    d = np.concatenate([d_ab, d_ba])
    return float(d.mean()), float(np.percentile(d, 95))


def _point_to_surface(points, surface_points, surface_faces):
    import pyvista as pv

    surface = pv.PolyData(np.asarray(surface_points, dtype=float), np.asarray(surface_faces, dtype=np.int64))
    _, closest = surface.find_closest_cell(points, return_closest_point=True)
    return np.linalg.norm(points - np.asarray(closest).reshape(-1, 3), axis=1)


def surface_distance(points_a, faces_a, points_b, faces_b):
    """(mean, p95) of the symmetric vertex-to-surface distance between two triangle meshes (points + VTK faces)."""
    a = np.asarray(points_a, dtype=float).reshape(-1, 3)
    b = np.asarray(points_b, dtype=float).reshape(-1, 3)
    if len(a) == 0 and len(b) == 0:
        return 0.0, 0.0
    if len(a) == 0 or len(b) == 0:
        return float("inf"), float("inf")
    d = np.concatenate([_point_to_surface(a, b, faces_b), _point_to_surface(b, a, faces_a)])
    return float(d.mean()), float(np.percentile(d, 95))


# ---------------------------------------------------------------- checks that report every failure

def check_close(failures, label, new, reference, rtol=0.0, atol=0.0):
    """Append a readable message to failures if new is not within atol + rtol * |reference| of reference.

    Lets a test collect every case that is off and fail once at the end, instead of stopping at the first.
    """
    n = np.asarray(new, dtype=float).ravel()
    r = np.asarray(reference, dtype=float).ravel()
    if n.shape != r.shape:
        failures.append(f"{label}: shape {n.shape} vs reference {r.shape}")
        return
    excess = np.abs(n - r) - (atol + rtol * np.abs(r))
    if np.any(excess > 0):
        i = int(np.argmax(excess))
        change = f" ({n[i] / r[i] - 1:+.2%})" if r[i] else ""
        failures.append(f"{label}: {n[i]:.6g} vs reference {r[i]:.6g}{change}")


def check_at_most(failures, label, value, limit, unit=""):
    if value > limit:
        failures.append(f"{label}: {value:.3f}{unit} > {limit}{unit}")


def non_triangle_cells(mesh):
    """Number of cells in a PolyData that are not triangles (lines, vertices, strips, quads, polygons)."""
    if mesh.n_cells == 0:
        return 0
    return int(np.count_nonzero(np.asarray(mesh.cast_to_unstructured_grid().celltypes) != 5))   # 5 = VTK_TRIANGLE


def extract_outer_surface(mesh):
    """mesh.extract_surface() with the same algorithm on old and new PyVista.

    Newer PyVista warns that the default algorithm will change from 'dataset_surface' (a different result); older
    PyVista has no algorithm option and always uses 'dataset_surface'.
    """
    import inspect

    if "algorithm" in inspect.signature(mesh.extract_surface).parameters:
        return mesh.extract_surface(algorithm="dataset_surface")
    return mesh.extract_surface()


def assert_no_failures(failures):
    assert not failures, f"\n{len(failures)} failure(s):\n" + "\n".join(failures)


# ---------------------------------------------------------------- reference I/O

def load_reference(name):
    path = REFERENCE_DIR / (name + ".json")
    if not path.exists():
        raise FileNotFoundError(f"No reference '{path.name}'. Run tests/make_reference.py first.")
    return json.loads(path.read_text())


def save_reference(name, data):
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    path = REFERENCE_DIR / (name + ".json")
    path.write_text(json.dumps(data, indent=2))
    return path


def load_arrays(name):
    path = REFERENCE_DIR / (name + ".npz")
    if not path.exists():
        raise FileNotFoundError(f"No reference '{path.name}'. Run tests/make_reference.py first.")
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def save_arrays(name, arrays):
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    path = REFERENCE_DIR / (name + ".npz")
    np.savez_compressed(path, **arrays)
    return path


# Run-to-run repeatability: differences below this are floating-point noise (e.g. multithreaded sums)
REPEAT_RTOL = 1e-9
REPEAT_ATOL = 1e-9


def find_differences(a, b, path=""):
    """Where two nested json-like structures differ beyond floating-point noise, with both values.

    Used to check run-to-run repeatability before a reference is written.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        diffs = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                diffs.append(path + "/" + str(key) + " (missing on one side)")
            else:
                diffs.extend(find_differences(a[key], b[key], path + "/" + str(key)))
        return diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [path + " (length differs)"]
        diffs = []
        for ii, (x, y) in enumerate(zip(a, b)):
            diffs.extend(find_differences(x, y, path + "[" + str(ii) + "]"))
        return diffs
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.shape != b.shape:
            return [f"{path} (shape {a.shape} vs {b.shape})"]
        if np.allclose(a, b, rtol=REPEAT_RTOL, atol=REPEAT_ATOL, equal_nan=True):
            return []
        return [f"{path} (max difference {np.nanmax(np.abs(a.astype(float) - b.astype(float))):.3g})"]
    if isinstance(a, float) and isinstance(b, float):
        if np.isclose(a, b, rtol=REPEAT_RTOL, atol=REPEAT_ATOL, equal_nan=True):
            return []
        return [f"{path} ({a!r} vs {b!r}, difference {abs(a - b):.3g})"]
    return [] if a == b else [f"{path} ({a!r} vs {b!r})"]