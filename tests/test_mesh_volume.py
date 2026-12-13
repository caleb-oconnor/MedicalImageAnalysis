"""
Tetrahedral volume meshing (utils/mesh/volume.py, Volume + PyTetWild).

Real ROI cases: default settings on several ROIs and both images, adjusted sizing on other
ROIs, an ROI nested in another (liver + portal vein, per-region edge lengths) and the
same pair as a cavity. Synthetic sphere cases have known volumes, so they also check
correctness: single, nested, cavity, separate.

PyTetWild is not repeatable (a different mesh every run, even with num_threads=1), so nothing
that depends on where it places vertices is graded. Counts are stored for information only.
Graded:
  - element size: mean edge length, overall and per region (cavity regions excluded: they should be empty)
  - quality (fails only if worse): scaled Jacobian p5 / mean, minimum dihedral angle p5,
    radius ratio mean, sliver fraction (radius ratio p95 is stored, not graded: too noisy)
  - geometry: per-region volumes, interface area, boundary distance to the input surfaces
  - correctness (no reference): no inverted tets, volumes vs input surface / analytic spheres

The whole module is marked slow.
"""
import numpy as np
import pytest

from helpers import (REFERENCE_UID, SECOND_UID, TET_EDGE_LENGTH_RTOL, TET_FIDELITY_MEAN_ATOL_MM,
                     TET_FIDELITY_P95_ATOL_MM, TET_FIDELITY_P95_MAX_MM, TET_INTERFACE_RTOL, TET_MIN_ANGLE_ATOL_DEG,
                     TET_QUALITY_ATOL, TET_RADIUS_RATIO_RTOL, TET_REGION_VOLUME_ATOL_FRACTION, TET_REGION_VOLUME_RTOL,
                     TET_SLIVER_FRACTION_ATOL, TET_SLIVER_JACOBIAN, TET_VS_ANALYTIC_RTOL, TET_VS_SURFACE_RTOL,
                     extract_outer_surface, get_roi,
                     load_reference)

pytestmark = pytest.mark.slow

REFERENCE_NAME = "mesh_volume"

# PyTetWild is not bit-repeatable, even with num_threads=1 (checked, pytetwild 0.4.2): make_reference.py accepts
# the reference when two identical runs pass this module's comparison tests against each other.
REPEAT_WITHIN_TOLERANCE = True

SURFACE_POINTS = 3000          # ROI surfaces are clustered to this many points before tetrahedralization
NUM_THREADS = 0                # all cores: num_threads=1 is not repeatable either, only slower
DEFAULT_EDGE_FAC = 0.05        # Volume.create default

# (case, image uid, roi names, cavity indices, edge_length_fac, edge_length_abs, region_edge_lengths)
REAL_CASES = [
    ("CT01_liver_default", REFERENCE_UID, ["liver"], None, DEFAULT_EDGE_FAC, None, None),
    ("CT04_liver_default", SECOND_UID, ["liver"], None, DEFAULT_EDGE_FAC, None, None),
    ("CT01_spleen_default", REFERENCE_UID, ["spleen"], None, DEFAULT_EDGE_FAC, None, None),
    ("CT04_kidney_left_default", SECOND_UID, ["kidney_left"], None, DEFAULT_EDGE_FAC, None, None),
    ("CT04_spleen_abs3", SECOND_UID, ["spleen"], None, DEFAULT_EDGE_FAC, 3.0, None),
    ("CT01_kidney_left_fac003", REFERENCE_UID, ["kidney_left"], None, 0.03, None, None),
    ("CT01_liver_portal_nested", REFERENCE_UID, ["liver", "portal_vein_and_splenic_vein"], None, DEFAULT_EDGE_FAC,
     8.0, [8.0, 3.0]),
    ("CT01_liver_portal_cavity", REFERENCE_UID, ["liver", "portal_vein_and_splenic_vein"], [1], DEFAULT_EDGE_FAC,
     8.0, None),
]

# (case, [(radius, center), ...], cavity indices, expected volume per region)
_V = lambda r: 4.0 / 3.0 * np.pi * r ** 3
SYNTHETIC_EDGE_MM = 3.0
SYNTHETIC_CASES = [
    ("sphere", [(30.0, (0, 0, 0))], None, [_V(30)]),
    ("nested", [(30.0, (0, 0, 0)), (12.0, (0, 0, 0))], None, [_V(30) - _V(12), _V(12)]),
    ("cavity", [(30.0, (0, 0, 0)), (12.0, (0, 0, 0))], [1], [_V(30) - _V(12), 0.0]),
    ("separate", [(20.0, (0, 0, 0)), (12.0, (70, 0, 0))], None, [_V(20), _V(12)]),
]


# (case, region name) pairs that are cavities: meant to be empty, so only a few sliver tets at the wall end up there.
# Their sizing / quality numbers are noise and are not graded (their volume still is, with an absolute tolerance).
CAVITY_REGIONS = ({(case, roi_names[i]) for case, _, roi_names, cavities, *_ in REAL_CASES for i in (cavities or [])} |
                  {(case, "Region_" + str(i)) for case, _, cavities, _ in SYNTHETIC_CASES for i in (cavities or [])})


# ---------------------------------------------------------------- helpers

def _create(surfaces, names, cavities, edge_length_fac, edge_length_abs, region_edge_lengths):
    from medicalimageanalysis.utils.mesh.volume import Volume

    volume = Volume(surfaces, names=names, cavities=cavities)
    volume.create(edge_length_fac=edge_length_fac, edge_length_abs=edge_length_abs,
                  region_edge_lengths=region_edge_lengths, num_threads=NUM_THREADS, quiet=True)
    return volume


def _fidelity(volume):
    """Distance (mm) from the tet mesh's outer boundary vertices to the input surfaces: mean, p95, max."""
    import pyvista as pv

    outer = extract_outer_surface(volume.mesh)
    inputs = pv.merge(volume.surface_meshes)
    distance = np.abs(np.asarray(outer.compute_implicit_distance(inputs).point_data["implicit_distance"]))
    return {"mean": float(distance.mean()), "p95": float(np.percentile(distance, 95)), "max": float(distance.max())}


def _mean_edge_length(grid):
    if grid.n_cells == 0:
        return 0.0
    edges = grid.extract_all_edges()
    return float(np.mean(edges.compute_cell_sizes(length=True, area=False, volume=False)["Length"]))


def _quality(volume):
    """Quality summary. The single worst element is too noisy to compare (identical runs: min scaled Jacobian
    0.29-0.34 on a sphere), so the minimum is only used for the no-inverted-elements check."""
    jacobian = volume.compute_quality("scaled_jacobian")
    angle = volume.compute_quality("min_angle")
    radius = volume.compute_quality("radius_ratio")
    volume.compute_quality("scaled_jacobian")          # leave the stored 'Quality' as the scaled Jacobian
    return {
        "scaled_jacobian": {"min": float(jacobian.min()), "p5": float(np.percentile(jacobian, 5)),
                            "mean": float(jacobian.mean())},
        "min_angle": {"min": float(angle.min()), "p5": float(np.percentile(angle, 5)), "mean": float(angle.mean())},
        "radius_ratio": {"mean": float(radius.mean()), "p95": float(np.percentile(radius, 95)),
                         "max": float(radius.max())},
        "sliver_fraction": float(np.mean(jacobian < TET_SLIVER_JACOBIAN)),
    }


def _summarize(volume):
    import pyvista as pv

    mesh = volume.mesh
    regions = {}
    for index, name in enumerate(volume.names):
        cells = volume.extract_region(index)
        regions[name] = {"n_cells": int(cells.n_cells),
                         "volume": float(cells.volume) if cells.n_cells else 0.0,
                         "n_nodes": int(len(volume.region_node_ids(index))) if cells.n_cells else 0,
                         "mean_edge_length": _mean_edge_length(cells)}

    interfaces = {}
    for index in range(1, len(volume.names)):
        if index in volume.cavities:
            continue
        shared = volume.extract_boundary(0, neighbor=index)
        interfaces[volume.names[0] + "|" + volume.names[index]] = {"n_faces": int(shared.n_cells),
                                                                   "area": float(shared.area)}

    tets = mesh.cells_dict[pv.CellType.TETRA]
    return {
        "n_points": int(mesh.n_points),                # information only (placement noise)
        "n_cells": int(len(tets)),                     # information only
        "mean_edge_length": _mean_edge_length(mesh),
        "regions": regions,
        "interfaces": interfaces,
        "quality": _quality(volume),
        "fidelity": _fidelity(volume),
    }


def build_reference(images):
    import pyvista as pv
    from medicalimageanalysis import Data
    from medicalimageanalysis.utils.mesh.surface import Refinement

    summary = {"real": {}, "synthetic": {}}

    for case, uid, roi_names, cavities, fac, edge_abs, region_lengths in REAL_CASES:
        image = Data.image[images[uid]]
        surfaces = []
        for roi_name in roi_names:
            roi = get_roi(image, roi_name)
            roi.create_mesh()
            surfaces.append(Refinement(roi.mesh).cluster(points=SURFACE_POINTS))
        volume = _create(surfaces, roi_names, cavities, fac, edge_abs, region_lengths)
        entry = _summarize(volume)
        entry["surface_volumes"] = [float(abs(s.volume)) for s in surfaces]
        summary["real"][case] = entry

    for case, spheres, cavities, _ in SYNTHETIC_CASES:
        surfaces = [pv.Sphere(radius=r, center=c, theta_resolution=80, phi_resolution=80) for r, c in spheres]
        names = ["Region_" + str(i) for i in range(len(surfaces))]
        volume = _create(surfaces, names, cavities, DEFAULT_EDGE_FAC, SYNTHETIC_EDGE_MM, None)
        summary["synthetic"][case] = _summarize(volume)

    return summary


# ---------------------------------------------------------------- tests

@pytest.fixture(scope="module")
def reference():
    return load_reference(REFERENCE_NAME)


@pytest.fixture(scope="module")
def new(images):
    return build_reference(images)


def _all_cases(summary):
    return {**summary["real"], **summary["synthetic"]}


def test_same_cases(reference, new):
    assert sorted(_all_cases(new)) == sorted(_all_cases(reference))


def _relative(new_value, reference_value):
    return new_value / reference_value - 1 if reference_value else float(new_value != reference_value)


def test_element_size(reference, new):
    """Mean edge length, overall and per region: catches changed sizing (edge_length_fac / region_edge_lengths).
    Counts are printed for information only."""
    new_cases = _all_cases(new)
    failures, report = [], []
    for case, r in _all_cases(reference).items():
        n = new_cases[case]
        report.append(f"{case}: {r['n_cells']} -> {n['n_cells']} tets, edge {r['mean_edge_length']:.3f} -> "
                      f"{n['mean_edge_length']:.3f} mm")
        items = [(case, n["mean_edge_length"], r["mean_edge_length"])]
        items += [(case + " " + name, n["regions"][name]["mean_edge_length"], rr["mean_edge_length"])
                  for name, rr in r["regions"].items() if rr["n_cells"] and (case, name) not in CAVITY_REGIONS]
        for label, value, ref in items:
            change = _relative(value, ref)
            if abs(change) > TET_EDGE_LENGTH_RTOL:
                failures.append(f"{label}: mean edge {value:.3f} vs reference {ref:.3f} mm ({change:+.1%})")
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_region_volumes(reference, new):
    new_cases = _all_cases(new)
    failures = []
    for case, r in _all_cases(reference).items():
        n = new_cases[case]
        assert sorted(n["regions"]) == sorted(r["regions"]), case
        volume_atol = TET_REGION_VOLUME_ATOL_FRACTION * sum(rr["volume"] for rr in r["regions"].values())
        for name, rr in r["regions"].items():
            value = n["regions"][name]["volume"]
            if abs(value - rr["volume"]) > volume_atol + TET_REGION_VOLUME_RTOL * abs(rr["volume"]):
                failures.append(f"{case} {name}: {value:.0f} vs reference {rr['volume']:.0f} mm3 "
                                f"({_relative(value, rr['volume']):+.2%})")
    assert not failures, "\n" + "\n".join(failures)


def test_interfaces(reference, new):
    """Interface area only; the face count is placement noise (identical runs differed 11 %)."""
    new_cases = _all_cases(new)
    failures = []
    for case, r in _all_cases(reference).items():
        assert sorted(new_cases[case]["interfaces"]) == sorted(r["interfaces"]), case
        for pair, rr in r["interfaces"].items():
            area = new_cases[case]["interfaces"][pair]["area"]
            change = _relative(area, rr["area"])
            if abs(change) > TET_INTERFACE_RTOL:
                failures.append(f"{case} {pair}: area {area:.0f} vs reference {rr['area']:.0f} mm2 ({change:+.1%})")
    assert not failures, "\n" + "\n".join(failures)


def test_quality(reference, new):
    """Fails only if quality got worse; better is fine. Reports every failure at once."""
    new_cases = _all_cases(new)
    failures = []
    for case, r in _all_cases(reference).items():
        rq, nq = r["quality"], new_cases[case]["quality"]
        # (label, new, reference, allowed worsening, +1 if higher is better / -1 if lower is better)
        checks = [("scaled Jacobian p5", nq["scaled_jacobian"]["p5"], rq["scaled_jacobian"]["p5"], TET_QUALITY_ATOL, 1),
                  ("scaled Jacobian mean", nq["scaled_jacobian"]["mean"], rq["scaled_jacobian"]["mean"],
                   TET_QUALITY_ATOL, 1),
                  ("min dihedral angle p5", nq["min_angle"]["p5"], rq["min_angle"]["p5"], TET_MIN_ANGLE_ATOL_DEG, 1),
                  ("radius ratio mean", nq["radius_ratio"]["mean"], rq["radius_ratio"]["mean"],
                   TET_RADIUS_RATIO_RTOL * rq["radius_ratio"]["mean"], -1),
                  # radius ratio p95 is stored but not graded: on the coarse CT01 spleen it moved +5 % between
                  # identical runs and +12 % with a new pyacvd input surface, while the bad-element checks
                  # (scaled Jacobian p5, dihedral angle p5, sliver fraction) stayed steady
                  ("sliver fraction", nq["sliver_fraction"], rq["sliver_fraction"], TET_SLIVER_FRACTION_ATOL, -1)]
        for label, value, ref, allowed, better in checks:
            if (ref - value) * better > allowed:
                failures.append(f"{case} {label}: {value:.4g} vs reference {ref:.4g} (allowed worse by {allowed:.3g})")
    assert not failures, "\n" + "\n".join(failures)


def test_boundary_fidelity(reference, new):
    """The tet boundary must follow its input surfaces at least as closely as in the reference."""
    new_cases = _all_cases(new)
    failures = []
    for case, r in _all_cases(reference).items():
        n = new_cases[case]["fidelity"]
        if n["mean"] > r["fidelity"]["mean"] + TET_FIDELITY_MEAN_ATOL_MM:
            failures.append(f"{case}: mean {n['mean']:.3f} mm (reference {r['fidelity']['mean']:.3f})")
        if n["p95"] > r["fidelity"]["p95"] + TET_FIDELITY_P95_ATOL_MM:
            failures.append(f"{case}: p95 {n['p95']:.3f} mm (reference {r['fidelity']['p95']:.3f})")
    assert not failures, "\n" + "\n".join(failures)


def test_boundary_close_to_input(new):
    """No reference needed: the tet boundary should stay within ~1 mm of the input surfaces."""
    failures, report = [], []
    for case, n in _all_cases(new).items():
        f = n["fidelity"]
        line = f"{case}: mean {f['mean']:.3f}, p95 {f['p95']:.3f}, max {f['max']:.3f} mm"
        report.append(line)
        if f["p95"] > TET_FIDELITY_P95_MAX_MM:
            failures.append(line)
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_no_inverted_elements(new):
    """No reference needed: FEBio rejects inverted tetrahedra (scaled Jacobian <= 0)."""
    failures = [f"{case}: min scaled Jacobian {n['quality']['scaled_jacobian']['min']:.4f}"
                for case, n in _all_cases(new).items() if n["quality"]["scaled_jacobian"]["min"] <= 0]
    assert not failures, "\n" + "\n".join(failures)


def test_single_surface_volume_matches_input(new):
    """No reference needed: a single-ROI tet mesh should hold the same volume as its input surface."""
    failures, report = [], []
    for case, n in new["real"].items():
        if len(n["regions"]) != 1:
            continue
        tet_volume = next(iter(n["regions"].values()))["volume"]
        surface_volume = n["surface_volumes"][0]
        line = f"{case}: tet {tet_volume:.0f} vs surface {surface_volume:.0f} mm3 ({tet_volume / surface_volume - 1:+.2%})"
        report.append(line)
        if abs(tet_volume / surface_volume - 1) > TET_VS_SURFACE_RTOL:
            failures.append(line)
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_synthetic_volumes_match_analytic(new):
    """No reference needed: sphere regions vs (4/3) pi r^3, including nested shells and an empty cavity."""
    failures, report = [], []
    for case, _, _, expected in SYNTHETIC_CASES:
        regions = new["synthetic"][case]["regions"]
        for (name, region), volume in zip(regions.items(), expected):
            if volume == 0.0:
                ok = region["n_cells"] == 0
                line = f"{case} {name}: {region['n_cells']} cells (cavity, expected 0)"
            else:
                ok = abs(region["volume"] / volume - 1) <= TET_VS_ANALYTIC_RTOL
                line = f"{case} {name}: {region['volume']:.0f} vs {volume:.0f} mm3 ({region['volume'] / volume - 1:+.2%})"
            report.append(line)
            if not ok:
                failures.append(line)
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_nested_interface_area(new):
    """No reference needed: the nested spheres' interface should have the inner sphere's area (4 pi r^2)."""
    interface = new["synthetic"]["nested"]["interfaces"]["Region_0|Region_1"]
    expected = 4 * np.pi * 12.0 ** 2
    assert abs(interface["area"] / expected - 1) <= TET_VS_ANALYTIC_RTOL, \
        f"interface area {interface['area']:.0f} vs {expected:.0f} mm2"