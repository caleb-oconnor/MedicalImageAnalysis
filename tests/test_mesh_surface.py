"""
Surface refinement (utils/mesh/surface.py, Refinement): the scores and every output mesh.

Scores on each ROI's create_mesh() surface: complexity_score, compute_points,
compute_point_percentage, compute_volume_points (plain and complexity-weighted),
mean_edge_length, surface_defects. Output meshes (each from a fresh Refinement):
cluster (3 targets), decimate, smooth, prune_fins, compared by shape, not just numbers.
"""
import numpy as np
import pytest

from helpers import (MESH_AREA_RTOL, MESH_BOUNDS_ATOL_MM, MESH_DIST_MEAN_MM, MESH_DIST_P95_MM, MESH_POINTS_RTOL,
                     MESH_VOLUME_RTOL, POINT_COUNT_RTOL, REFERENCE_UID, SCORE_RTOL, SECOND_UID,
                     SPHERE_COMPLEXITY_ATOL, assert_no_failures, check_at_most, check_close, get_roi,
                     non_triangle_cells, load_arrays, load_reference, mesh_faces, surface_distance)

REFERENCE_NAME = "mesh_surface"

IMAGE_CASES = [("CT01", REFERENCE_UID), ("CT04", SECOND_UID)]
ROI_NAMES = ["liver", "spleen", "kidney_left", "aorta", "vertebrae_T12"]

POINTS_PER_ML = 8.0
COMPLEXITY_WEIGHT = 0.5
DECIMATE_PERCENT = 0.5


# ---------------------------------------------------------------- helpers

def _refinement(mesh):
    from medicalimageanalysis.utils.mesh.surface import Refinement
    return Refinement(mesh)


def _mesh_summary(mesh, defects):
    return {"n_points": int(mesh.n_points), "n_cells": int(mesh.n_cells), "area": float(mesh.area),
            "volume": float(mesh.volume), "bounds": [float(v) for v in mesh.bounds], "defects": int(defects),
            "non_triangles": non_triangle_cells(mesh)}


def _scores(base):
    r = _refinement(base)
    return {
        "complexity": r.complexity_score(),
        "points": r.compute_points(),
        "point_percentage": r.compute_point_percentage(),
        "volume_points": r.compute_volume_points(),
        "volume_points_weighted": r.compute_volume_points(points_per_ml=POINTS_PER_ML,
                                                          complexity_weight=COMPLEXITY_WEIGHT),
        "mean_edge_length": r.mean_edge_length(),
        "defects": r.surface_defects(),
    }


def _outputs(base):
    """{variant: (mesh, defects, cluster path or None)}, each from a fresh Refinement of base."""
    out = {}

    r = _refinement(base)
    r.cluster()
    out["cluster_default"] = (r.mesh, r.surface_defects(), r.method)

    r = _refinement(base)
    r.cluster(points_per_ml=POINTS_PER_ML)
    out["cluster_per_ml"] = (r.mesh, r.surface_defects(), r.method)

    r = _refinement(base)
    r.cluster(points_per_ml=POINTS_PER_ML, complexity_weight=COMPLEXITY_WEIGHT)
    out["cluster_per_ml_weighted"] = (r.mesh, r.surface_defects(), r.method)

    r = _refinement(base)
    r.decimate(DECIMATE_PERCENT)
    out["decimate_50"] = (r.mesh, r.surface_defects(), None)

    r = _refinement(base)
    r.smooth()
    out["smooth"] = (r.mesh, r.surface_defects(), None)

    r = _refinement(base)
    r.prune_fins()
    out["prune_fins"] = (r.mesh, r.surface_defects(), None)

    return out


def build_reference(images):
    from medicalimageanalysis import Data

    summary, arrays = {}, {}
    for label, uid in IMAGE_CASES:
        image = Data.image[images[uid]]
        for roi_name in ROI_NAMES:
            roi = get_roi(image, roi_name)
            roi.create_mesh()
            base = roi.mesh.copy()
            key = label + "_" + roi_name

            entry = {"base": _mesh_summary(base, _refinement(base).surface_defects()), "scores": _scores(base),
                     "outputs": {}}
            for variant, (mesh, defects, path) in _outputs(base).items():
                entry["outputs"][variant] = _mesh_summary(mesh, defects)
                entry["outputs"][variant]["cluster_path"] = path
                arrays[key + "_" + variant] = np.asarray(mesh.points, dtype=np.float32)
                arrays[key + "_" + variant + "_faces"] = mesh_faces(mesh)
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


def test_scores(reference, new):
    """Reports every failing score at once."""
    failures = []
    for key, ref in reference[0].items():
        r, n = ref["scores"], new[0][key]["scores"]
        for name in ("complexity", "mean_edge_length", "point_percentage"):
            check_close(failures, key + " " + name, n[name], r[name], rtol=SCORE_RTOL)
        for name in ("points", "volume_points", "volume_points_weighted"):
            check_close(failures, key + " " + name, n[name], r[name], rtol=POINT_COUNT_RTOL)
        if n["defects"] != r["defects"]:
            failures.append(f"{key} defects: {n['defects']} vs reference {r['defects']}")
    assert_no_failures(failures)


def test_output_meshes(reference, new):
    """Every output mesh vs the reference. Reports every failing mesh at once."""
    failures = []
    for key, ref in reference[0].items():
        for variant, r in ref["outputs"].items():
            n = new[0][key]["outputs"][variant]
            label = key + " " + variant
            check_close(failures, label + " n_points", n["n_points"], r["n_points"], rtol=MESH_POINTS_RTOL)
            check_close(failures, label + " area", n["area"], r["area"], rtol=MESH_AREA_RTOL)
            check_close(failures, label + " volume", n["volume"], r["volume"], rtol=MESH_VOLUME_RTOL)
            check_close(failures, label + " bounds", n["bounds"], r["bounds"], atol=MESH_BOUNDS_ATOL_MM)

            array_key = key + "_" + variant
            mean, p95 = surface_distance(new[1][array_key], new[1][array_key + "_faces"],
                                         reference[1][array_key], reference[1][array_key + "_faces"])
            check_at_most(failures, label + " mean surface distance", mean, MESH_DIST_MEAN_MM, " mm")
            check_at_most(failures, label + " p95 surface distance", p95, MESH_DIST_P95_MM, " mm")
    assert_no_failures(failures)


def test_outputs_all_triangles(new):
    """No reference needed: base and output meshes should hold triangles only."""
    failures = []
    for key, entry in new[0].items():
        meshes = {"base": entry["base"], **entry["outputs"]}
        failures += [f"{key} {variant}: {m['non_triangles']} non-triangle cells of {m['n_cells']}"
                     for variant, m in meshes.items() if m["non_triangles"]]
    assert_no_failures(failures)


def test_cluster_outputs_clean(new):
    """No reference needed: cluster promises a closed, edge-manifold surface. Reports every failure at once."""
    failures = []
    for key, entry in new[0].items():
        for variant, n in entry["outputs"].items():
            if variant.startswith("cluster") and n["defects"] != 0:
                failures.append(f"{key} {variant}: {n['defects']} defects (path {n['cluster_path']})")
    assert not failures, "\n" + "\n".join(failures)


PRUNE_AREA_RTOL = 1e-6          # prune_fins on a closed surface may only drop zero-area (collapsed) triangles


def test_smooth_and_prune_keep_topology(new):
    """No reference needed: smooth keeps the point count. prune_fins on a closed surface removes no real faces: it may
    drop triangles that collapsed when duplicate points were merged (zero area), but never more cells than it had or
    any surface area."""
    failures, report = [], []
    for key, entry in new[0].items():
        base, pruned = entry["base"], entry["outputs"]["prune_fins"]
        if entry["outputs"]["smooth"]["n_points"] != base["n_points"]:
            failures.append(f"{key} smooth: {base['n_points']} -> {entry['outputs']['smooth']['n_points']} points")
        if base["defects"] != 0:
            continue
        removed = base["n_cells"] - pruned["n_cells"]
        area_change = abs(pruned["area"] / base["area"] - 1)
        if removed:
            report.append(f"{key} prune_fins: removed {removed} collapsed triangles (area change {area_change:.1e})")
        if removed < 0 or area_change > PRUNE_AREA_RTOL:
            failures.append(f"{key} prune_fins: {base['n_cells']} -> {pruned['n_cells']} cells, "
                            f"area changed {area_change:.2e}")
    if report:
        print("\n".join(report))
    assert_no_failures(failures)


def test_complexity_score_shapes():
    """No reference needed: a sphere scores ~0, and more elongated shapes score higher."""
    import pyvista as pv

    sphere = _refinement(pv.Sphere(radius=20, theta_resolution=120, phi_resolution=120)).complexity_score()
    assert sphere <= SPHERE_COMPLEXITY_ATOL, f"sphere complexity {sphere:.4f}"

    scores = [_refinement(pv.ParametricEllipsoid(20 * s, 20 / np.sqrt(s), 20 / np.sqrt(s))).complexity_score()
              for s in (1.5, 3.0, 6.0)]
    assert scores[0] < scores[1] < scores[2], f"complexity should grow with elongation: {scores}"