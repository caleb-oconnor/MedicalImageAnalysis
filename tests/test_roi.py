"""
ROI: compute_mask, every mesh method, and compute_mesh_slice on the create_mesh result.

Each mesh method starts from a freshly built mesh, because create_discrete_mesh and
create_display_mesh replace roi.mesh: results must never depend on test order.
"""
import numpy as np
import pytest

from helpers import (CUT_DIST_MEAN_MM, CUT_DIST_P95_MM, CUT_LENGTH_RTOL, CUT_POINTS_RTOL, DISCRETE_SHELL_MM,
                     MASK_BBOX_ATOL_PX, MASK_CENTROID_ATOL_PX, MASK_SLICE_PROFILE_RTOL, MASK_VOXEL_RTOL,
                     MESH_AREA_RTOL, MESH_BOUNDS_ATOL_MM, MESH_DIST_MEAN_MM, MESH_DIST_P95_MM, MESH_POINTS_RTOL,
                     MESH_VOLUME_RTOL, REFERENCE_UID, SECOND_UID, SMOOTH_SHELL_MM, assert_no_failures, check_at_most,
                     check_close, get_roi, non_triangle_cells, line_segments, load_arrays,
                     load_reference, mesh_faces, pivot, roi_slice_position, rotation_matrix, segment_distance,
                     surface_distance)

REFERENCE_NAME = "roi"

IMAGE_CASES = [("CT01", REFERENCE_UID), ("CT04", SECOND_UID)]
ROI_NAMES = ["liver", "spleen", "kidney_left", "aorta", "vertebrae_T12"]
INTERPOLATE_ROI = "liver"                     # also gets create_mesh(interpolate=True)

PLANES = ["Axial", "Sagittal", "Coronal"]
SLICE_FRACTIONS = [0.3, 0.5, 0.7]             # through each ROI's own extent along the plane normal
SLICE_ROTATIONS = [(0, 0, 0), (10, 25, -15)]  # degrees, pivoted about the ROI centroid


# ---------------------------------------------------------------- helpers

def _cut(roi, plane, position, rotation):
    """World contour points, their segments (index pairs) and total contour length of the mesh cut on one plane."""
    grid = roi.image.display.get_grid(plane, position, matrix_override=rotation)
    cut, _ = roi.compute_mesh_slice(grid=grid, use_cache=False)
    if cut is None or cut.n_points == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.int32), 0.0
    length = float(cut.compute_cell_sizes(length=True, area=False, volume=False)["Length"].sum())
    return np.asarray(cut.points, dtype=np.float32), line_segments(cut.lines), length


def _mask_summary(mask, image):
    idx = np.argwhere(mask)                   # (z, y, x)
    return {
        "voxels": int(mask.sum()),
        "volume_mm3": float(mask.sum() * np.prod(image.spacing)),
        "voxels_per_slice": [int(v) for v in mask.sum(axis=(1, 2))],
        "centroid_zyx": idx.mean(axis=0).tolist(),
        "bbox_min_zyx": idx.min(axis=0).tolist(),
        "bbox_max_zyx": idx.max(axis=0).tolist(),
    }


def _mesh_summary(mesh):
    return {
        "n_points": int(mesh.n_points),
        "n_cells": int(mesh.n_cells),
        "area": float(mesh.area),
        "volume": float(mesh.volume),
        "bounds": [float(v) for v in mesh.bounds],
        "open_edges": int(mesh.n_open_edges),
        "non_triangles": non_triangle_cells(mesh),
    }


def _mesh_variants(roi, interpolate):
    """Every mesh method, each from a fresh base. Leaves roi.mesh as the plain create_mesh() result."""
    meshes = {}

    roi.create_mesh()
    meshes["mesh_r0"] = roi.mesh.copy()
    meshes["cluster_3000"] = roi.create_cluster_mesh(points=3000)
    meshes["cluster_auto"] = roi.create_cluster_mesh()
    meshes["decimate_50"] = roi.create_decimate_mesh(percent=0.5)

    roi.create_mesh(reduction=0.5)
    meshes["mesh_r50"] = roi.mesh.copy()

    if interpolate:
        roi.create_mesh(interpolate=True)
        meshes["mesh_interp"] = roi.mesh.copy()

    roi.create_discrete_mesh()
    meshes["discrete"] = roi.mesh.copy()
    roi.create_display_mesh()                 # smooths the discrete mesh, as in the app
    meshes["display"] = roi.mesh.copy()

    roi.create_mesh()
    return meshes


def build_reference(images):
    """(summary keyed by '<image>_<roi>', points keyed by '<image>_<roi>_mesh_<variant>' / '..._cut_<case>')."""
    from medicalimageanalysis import Data

    summary, arrays = {}, {}
    for label, uid in IMAGE_CASES:
        image = Data.image[images[uid]]
        image.display.reset()

        for roi_name in ROI_NAMES:
            roi = get_roi(image, roi_name)
            key = label + "_" + roi_name
            mask = roi.compute_mask().astype(bool)
            entry = {"mask": _mask_summary(mask, image), "meshes": {}, "cuts": {}}

            for variant, mesh in _mesh_variants(roi, roi_name == INTERPOLATE_ROI).items():
                entry["meshes"][variant] = _mesh_summary(mesh)
                arrays[key + "_mesh_" + variant] = np.asarray(mesh.points, dtype=np.float32)
                arrays[key + "_mesh_" + variant + "_faces"] = mesh_faces(mesh)

            # roi.mesh is now the plain create_mesh() result
            roi_xyz = np.argwhere(mask)[:, ::-1]
            center = np.asarray(image.compute_position(roi_xyz.mean(axis=0)), dtype=float)
            for angles in SLICE_ROTATIONS:
                rotation = rotation_matrix(angles)
                for fraction in SLICE_FRACTIONS:
                    for plane in PLANES:
                        case = f"{plane}_{int(fraction * 100)}_rot{angles[0]}_{angles[1]}_{angles[2]}"
                        position = pivot(roi_slice_position(image, roi_xyz, plane, fraction), rotation, center)
                        points, segments, length = _cut(roi, plane, position, rotation)
                        entry["cuts"][case] = {"n_points": int(len(points)), "length": length}
                        arrays[key + "_cut_" + case] = points
                        arrays[key + "_cut_" + case + "_segments"] = segments

            summary[key] = entry

    return summary, arrays


# ---------------------------------------------------------------- tests

@pytest.fixture(scope="module")
def reference():
    return load_reference(REFERENCE_NAME), load_arrays(REFERENCE_NAME)


@pytest.fixture(scope="module")
def new(images):
    return build_reference(images)


def test_same_cases(reference, new):
    assert sorted(new[0]) == sorted(reference[0])
    assert sorted(new[1]) == sorted(reference[1])


def test_masks(reference, new):
    for key, ref in reference[0].items():
        r, n = ref["mask"], new[0][key]["mask"]
        np.testing.assert_allclose(n["voxels"], r["voxels"], rtol=MASK_VOXEL_RTOL, err_msg=key)
        assert len(n["voxels_per_slice"]) == len(r["voxels_per_slice"]), key
        profile_diff = np.abs(np.subtract(n["voxels_per_slice"], r["voxels_per_slice"])).sum()
        assert profile_diff <= MASK_SLICE_PROFILE_RTOL * r["voxels"], f"{key}: per-slice voxels moved {profile_diff}"
        np.testing.assert_allclose(n["centroid_zyx"], r["centroid_zyx"], atol=MASK_CENTROID_ATOL_PX, err_msg=key)
        np.testing.assert_allclose(n["bbox_min_zyx"], r["bbox_min_zyx"], atol=MASK_BBOX_ATOL_PX, err_msg=key)
        np.testing.assert_allclose(n["bbox_max_zyx"], r["bbox_max_zyx"], atol=MASK_BBOX_ATOL_PX, err_msg=key)


def test_meshes(reference, new):
    """Every mesh variant vs the reference. Reports every failing mesh at once."""
    failures = []
    for key, ref in reference[0].items():
        assert sorted(new[0][key]["meshes"]) == sorted(ref["meshes"]), key
        for variant, r in ref["meshes"].items():
            n = new[0][key]["meshes"][variant]
            label = key + " " + variant
            check_close(failures, label + " n_points", n["n_points"], r["n_points"], rtol=MESH_POINTS_RTOL)
            check_close(failures, label + " area", n["area"], r["area"], rtol=MESH_AREA_RTOL)
            check_close(failures, label + " volume", n["volume"], r["volume"], rtol=MESH_VOLUME_RTOL)
            check_close(failures, label + " bounds", n["bounds"], r["bounds"], atol=MESH_BOUNDS_ATOL_MM)

            array_key = key + "_mesh_" + variant
            mean, p95 = surface_distance(new[1][array_key], new[1][array_key + "_faces"],
                                         reference[1][array_key], reference[1][array_key + "_faces"])
            check_at_most(failures, label + " mean surface distance", mean, MESH_DIST_MEAN_MM, " mm")
            check_at_most(failures, label + " p95 surface distance", p95, MESH_DIST_P95_MM, " mm")
    assert_no_failures(failures)


def test_mesh_cuts(reference, new):
    """Every contour cut vs the reference. Reports every failing cut at once."""
    failures = []
    for key, ref in reference[0].items():
        for case, r in ref["cuts"].items():
            n = new[0][key]["cuts"][case]
            label = key + " " + case
            check_close(failures, label + " n_points", n["n_points"], r["n_points"], rtol=CUT_POINTS_RTOL)
            check_close(failures, label + " length", n["length"], r["length"], rtol=CUT_LENGTH_RTOL)

            array_key = key + "_cut_" + case
            mean, p95 = segment_distance(new[1][array_key], new[1][array_key + "_segments"],
                                         reference[1][array_key], reference[1][array_key + "_segments"], dim=3)
            check_at_most(failures, label + " mean contour distance", mean, CUT_DIST_MEAN_MM, " mm")
            check_at_most(failures, label + " p95 contour distance", p95, CUT_DIST_P95_MM, " mm")
    assert_no_failures(failures)


def test_meshes_all_triangles(new):
    """No reference needed: every mesh should hold triangles only (stray lines / vertices break area and volume)."""
    failures = [f"{key} {variant}: {m['non_triangles']} non-triangle cells of {m['n_cells']}"
                for key, entry in new[0].items() for variant, m in entry["meshes"].items() if m["non_triangles"]]
    assert_no_failures(failures)


def test_meshes_closed(new):
    """No reference needed: every mesh should be watertight. Reports every failing mesh at once."""
    failures = []
    for key, entry in new[0].items():
        for variant, m in entry["meshes"].items():
            if m["open_edges"] != 0:
                failures.append(f"{key} {variant}: {m['open_edges']} open edges")
    assert not failures, "\n" + "\n".join(failures)


def test_mesh_volume_matches_mask(new):
    """No reference needed: mesh volume vs rasterized mask volume, measured as an average shell thickness.

    |mesh volume - mask volume| / mesh area = how thick a layer the difference would be spread over the
    surface. This scales fairly across big and thin ROIs, unlike a % of volume. Reports every case at once.
    """
    failures, report = [], []
    for key, entry in new[0].items():
        mask_volume = entry["mask"]["volume_mm3"]
        for variant, limit in (("discrete", DISCRETE_SHELL_MM), ("mesh_r0", SMOOTH_SHELL_MM),
                               ("mesh_interp", SMOOTH_SHELL_MM)):
            if variant not in entry["meshes"]:
                continue
            m = entry["meshes"][variant]
            shell = abs(m["volume"] - mask_volume) / m["area"]
            line = f"{key} {variant}: shell {shell:.3f} mm ({(m['volume'] - mask_volume) / mask_volume:+.2%})"
            report.append(line)
            if shell > limit:
                failures.append(line + f" > {limit} mm")
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)