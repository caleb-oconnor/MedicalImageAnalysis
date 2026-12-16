"""
Tetrahedral volume meshing (utils/mesh/volume.py, Volume + PyTetWild).

Real ROI cases: default settings on several ROIs and both images, adjusted sizing on other
ROIs, an ROI nested in another (liver + portal vein, per-region edge lengths) and the
same pair as a cavity. Synthetic sphere cases have known volumes, so they also check
correctness: single, nested, cavity, separate.

PyTetWild is not repeatable (a different mesh every run, even with num_threads=1), so the reference
is built from REFERENCE_RUNS independent runs and stores every run. make_reference.py checks it by testing
each run against the range of the others (leave_one_out_failures) instead of building twice. Each graded value is checked
against the range it covered over those runs, widened by a margin (RANGE_SPREAD_MARGIN x the
measured spread, never less than a small floor). Noisy cases get wide ranges, steady cases stay tight.
Counts are stored for information only. Graded:
  - element size: mean edge length, overall and per region (cavity regions excluded: they should be empty)
  - quality (fails only if worse): scaled Jacobian p5 / mean, minimum dihedral angle p5,
    radius ratio mean, sliver fraction (radius ratio p95 is stored, not graded: too noisy)
  - geometry: per-region volumes, interface area, boundary distance to the input surfaces
  - correctness (no reference): no inverted tets, volumes vs input surface / analytic spheres

The whole module is marked slow.
"""
import numpy as np
import pytest

from helpers import (REFERENCE_UID, SECOND_UID, TET_FIDELITY_P95_MAX_MM, TET_SLIVER_JACOBIAN, TET_VS_ANALYTIC_RTOL,
                     TET_VS_SURFACE_RTOL, extract_outer_surface, get_roi, load_reference)

pytestmark = pytest.mark.slow

REFERENCE_NAME = "mesh_volume"

SURFACE_POINTS = 3000          # ROI surfaces are clustered to this many points before tetrahedralization
NUM_THREADS = 0                # all cores: num_threads=1 is not repeatable either, only slower
DEFAULT_EDGE_FAC = 0.05        # Volume.create default

# ---------------------------------------------------------------- measured-range tolerances
# 6 runs were not enough: CT04 liver mean edge spread 0.08 mm over one set of 6 runs and 0.29 mm over the next.
REFERENCE_RUNS = 12            # independent runs stored in the reference

# A new run can fall just outside the measured [min, max] by chance (2 times in 13 per value with 12 runs), and the
# measured spread itself can be low, so the range is widened on each side by this multiple of its own spread.
RANGE_SPREAD_MARGIN = 2.0

# Floors for the margin, for values that barely moved over the reference runs (a zero spread would otherwise allow
# no change at all). Relative floors are taken from the centre of the measured range.
EDGE_LENGTH_FLOOR_RTOL = 0.01
VOLUME_FLOOR_RTOL = 0.005
VOLUME_FLOOR_ATOL_FRACTION = 0.0005    # of the case's total volume: lets near-empty cavity regions move a little
INTERFACE_FLOOR_RTOL = 0.01
JACOBIAN_FLOOR_ATOL = 0.005
ANGLE_FLOOR_ATOL_DEG = 0.25
RADIUS_RATIO_FLOOR_RTOL = 0.01
SLIVER_FRACTION_FLOOR_ATOL = 0.0005
FIDELITY_FLOOR_ATOL_MM = 0.02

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
# Their sizing / quality numbers are noise and are not graded (their volume still is, against its measured range).
CAVITY_REGIONS = ({(case, roi_names[i]) for case, _, roi_names, cavities, *_ in REAL_CASES for i in (cavities or [])} |
                  {(case, "Region_" + str(i)) for case, _, cavities, _ in SYNTHETIC_CASES for i in (cavities or [])})


# ---------------------------------------------------------------- helpers
def _create(surfaces, names, cavities, edge_length_fac, edge_length_abs, region_edge_lengths):
    import json
    from pathlib import Path

    from medicalimageanalysis.utils.mesh.volume import Volume

    # Save the input before calling PyTetWild. If its C++ code crashes, the whole process dies and these files stay
    # on disk (tests/crash_inputs/), ready for a bug report. On success they are deleted again.
    crash_dir = Path(__file__).parent / "crash_inputs"
    crash_dir.mkdir(exist_ok=True)
    paths = [crash_dir / f"surface_{i}.vtp" for i in range(len(surfaces))]
    for surface, path in zip(surfaces, paths):
        surface.save(path)
    settings_path = crash_dir / "settings.json"
    settings_path.write_text(json.dumps({"names": names, "cavities": cavities, "edge_length_fac": edge_length_fac,
                                         "edge_length_abs": edge_length_abs,
                                         "region_edge_lengths": region_edge_lengths, "num_threads": NUM_THREADS},
                                        indent=2))

    volume = Volume(surfaces, names=names, cavities=cavities)
    volume.create(edge_length_fac=edge_length_fac, edge_length_abs=edge_length_abs,
                  region_edge_lengths=region_edge_lengths, num_threads=NUM_THREADS, quiet=True)

    for path in paths + [settings_path]:
        path.unlink()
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


def _build_run(images):
    """One run of every case (real and synthetic)."""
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


def _checkpoint_folder():
    from helpers import REFERENCE_DIR

    return REFERENCE_DIR.parent / (REFERENCE_NAME + "_checkpoints")


def build_reference(images):
    """REFERENCE_RUNS independent runs, all stored: the tests derive each graded value's allowed range from them.

    Each finished run is saved to a checkpoint file, so a crash (e.g. a native access violation, 0xC0000005) loses
    only the run in progress: rerun make_reference.py and it resumes. make_reference.py calls clear_checkpoints()
    once the reference is written; if the check fails, the checkpoints are kept, so a tolerance change can be
    rechecked without recomputing."""
    import gc
    import json
    import time

    folder = _checkpoint_folder()
    folder.mkdir(parents=True, exist_ok=True)

    runs = []
    for index in range(REFERENCE_RUNS):
        label = f"{REFERENCE_NAME} run {index + 1}/{REFERENCE_RUNS}"
        path = folder / f"run_{index + 1}.json"
        if path.exists():
            runs.append(json.loads(path.read_text()))
            print(f"{label}: loaded from checkpoint")
            continue
        start = time.perf_counter()
        run = _build_run(images)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(run))
        temporary.replace(path)                        # a crash mid-write never leaves a half-written checkpoint
        runs.append(run)
        gc.collect()                                   # release VTK / PyTetWild objects before the next run
        print(f"{label}: {time.perf_counter() - start:.0f} s")
    return {"runs": runs}


def clear_checkpoints():
    """Delete the run checkpoints (make_reference.py calls this after the reference is written)."""
    import shutil

    shutil.rmtree(_checkpoint_folder(), ignore_errors=True)


def leave_one_out_failures(summary):
    """For make_reference.py, in place of building twice: test each run against the range of all the other runs with
    this module's comparison tests. Stricter than the real tests, which use every run as the reference."""
    import contextlib
    import io

    tests = [test_same_cases, test_element_size, test_region_volumes, test_interfaces, test_quality,
             test_boundary_fidelity]
    runs = _runs(summary)
    failures = []
    for index, run in enumerate(runs):
        others = {"runs": runs[:index] + runs[index + 1:]}
        for test in tests:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    test(others, run)
            except AssertionError as error:
                failures.append(f"run {index + 1} vs the other {len(runs) - 1}, {test.__name__}: {str(error).strip()}")
    return failures


def _runs(summary):
    """The single-run summaries in a reference or a new build (an older single-run reference counts as one run)."""
    return summary["runs"] if "runs" in summary else [summary]


def _all_cases(run):
    return {**run["real"], **run["synthetic"]}


def _reference_cases(reference):
    return [_all_cases(run) for run in _runs(reference)]


def _new_runs(new):
    """(label suffix, run) for each new run: normally one."""
    runs = _runs(new)
    return [("" if len(runs) == 1 else f" [run {index + 1}]", run) for index, run in enumerate(runs)]


def _allowed_range(reference_values, floor_rtol, floor_atol):
    """Measured [min, max] over the reference runs, widened on each side by the margin."""
    low, high = float(min(reference_values)), float(max(reference_values))
    margin = max(RANGE_SPREAD_MARGIN * (high - low), floor_rtol * abs(low + high) / 2, floor_atol)
    return low - margin, high + margin


def _check_range(failures, label, value, reference_values, floor_rtol=0.0, floor_atol=0.0, side=0, unit=""):
    """Append a failure if value is outside the allowed range.
    side: 0 two-sided, +1 fails only when too high (lower is better), -1 fails only when too low (higher is better)."""
    lower, upper = _allowed_range(reference_values, floor_rtol, floor_atol)
    if (value < lower and side <= 0) or (value > upper and side >= 0):
        failures.append(f"{label}: {value:.4g}{unit}, allowed [{lower:.4g}, {upper:.4g}]{unit} "
                        f"(measured {min(reference_values):.4g} to {max(reference_values):.4g} "
                        f"over {len(reference_values)} runs)")


# ---------------------------------------------------------------- tests

@pytest.fixture(scope="module")
def reference():
    return load_reference(REFERENCE_NAME)


@pytest.fixture(scope="module")
def new(images):
    return _build_run(images)


def test_same_cases(reference, new):
    expected = sorted(_reference_cases(reference)[0])
    for cases in _reference_cases(reference):
        assert sorted(cases) == expected, "reference runs hold different cases"
    for suffix, run in _new_runs(new):
        assert sorted(_all_cases(run)) == expected, suffix


def test_element_size(reference, new):
    """Mean edge length, overall and per region: catches changed sizing (edge_length_fac / region_edge_lengths).
    Counts are printed for information only."""
    references = _reference_cases(reference)
    failures, report = [], []
    for suffix, run in _new_runs(new):
        cases = _all_cases(run)
        for case in references[0]:
            n, refs = cases[case], [r[case] for r in references]
            cells = [r["n_cells"] for r in refs]
            edges = [r["mean_edge_length"] for r in refs]
            report.append(f"{case}{suffix}: {n['n_cells']} tets (reference {min(cells)}-{max(cells)}), "
                          f"edge {n['mean_edge_length']:.3f} mm (reference {min(edges):.3f}-{max(edges):.3f})")
            _check_range(failures, f"{case}{suffix} mean edge", n["mean_edge_length"], edges,
                         floor_rtol=EDGE_LENGTH_FLOOR_RTOL, unit=" mm")
            for name in refs[0]["regions"]:
                if (case, name) in CAVITY_REGIONS or not all(r["regions"][name]["n_cells"] for r in refs):
                    continue
                _check_range(failures, f"{case}{suffix} {name} mean edge", n["regions"][name]["mean_edge_length"],
                             [r["regions"][name]["mean_edge_length"] for r in refs],
                             floor_rtol=EDGE_LENGTH_FLOOR_RTOL, unit=" mm")
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_region_volumes(reference, new):
    references = _reference_cases(reference)
    failures = []
    for suffix, run in _new_runs(new):
        cases = _all_cases(run)
        for case in references[0]:
            n, refs = cases[case], [r[case] for r in references]
            assert sorted(n["regions"]) == sorted(refs[0]["regions"]), case + suffix
            total = np.mean([sum(region["volume"] for region in r["regions"].values()) for r in refs])
            for name in refs[0]["regions"]:
                _check_range(failures, f"{case}{suffix} {name} volume", n["regions"][name]["volume"],
                             [r["regions"][name]["volume"] for r in refs], floor_rtol=VOLUME_FLOOR_RTOL,
                             floor_atol=VOLUME_FLOOR_ATOL_FRACTION * total, unit=" mm3")
    assert not failures, "\n" + "\n".join(failures)


def test_interfaces(reference, new):
    """Interface area only; the face count is placement noise (identical runs differed 11 %)."""
    references = _reference_cases(reference)
    failures = []
    for suffix, run in _new_runs(new):
        cases = _all_cases(run)
        for case in references[0]:
            n, refs = cases[case], [r[case] for r in references]
            assert sorted(n["interfaces"]) == sorted(refs[0]["interfaces"]), case + suffix
            for pair in refs[0]["interfaces"]:
                _check_range(failures, f"{case}{suffix} {pair} area", n["interfaces"][pair]["area"],
                             [r["interfaces"][pair]["area"] for r in refs], floor_rtol=INTERFACE_FLOOR_RTOL,
                             unit=" mm2")
    assert not failures, "\n" + "\n".join(failures)


def test_quality(reference, new):
    """Fails only if quality is worse than the measured range (plus margin); better is fine.
    Radius ratio p95 is stored but not graded: on the coarse CT01 spleen it moved +5 % between identical runs and
    +12 % with a new pyacvd input surface, while the bad-element checks (scaled Jacobian p5, dihedral angle p5,
    sliver fraction) stayed steady."""
    # (label, value getter, floor rtol, floor atol, side: -1 higher is better / +1 lower is better)
    checks = [("scaled Jacobian p5", lambda q: q["scaled_jacobian"]["p5"], 0.0, JACOBIAN_FLOOR_ATOL, -1),
              ("scaled Jacobian mean", lambda q: q["scaled_jacobian"]["mean"], 0.0, JACOBIAN_FLOOR_ATOL, -1),
              ("min dihedral angle p5", lambda q: q["min_angle"]["p5"], 0.0, ANGLE_FLOOR_ATOL_DEG, -1),
              ("radius ratio mean", lambda q: q["radius_ratio"]["mean"], RADIUS_RATIO_FLOOR_RTOL, 0.0, 1),
              ("sliver fraction", lambda q: q["sliver_fraction"], 0.0, SLIVER_FRACTION_FLOOR_ATOL, 1)]
    references = _reference_cases(reference)
    failures = []
    for suffix, run in _new_runs(new):
        cases = _all_cases(run)
        for case in references[0]:
            nq, rqs = cases[case]["quality"], [r[case]["quality"] for r in references]
            for label, get, floor_rtol, floor_atol, side in checks:
                _check_range(failures, f"{case}{suffix} {label}", get(nq), [get(rq) for rq in rqs],
                             floor_rtol=floor_rtol, floor_atol=floor_atol, side=side)
    assert not failures, "\n" + "\n".join(failures)


def test_boundary_fidelity(reference, new):
    """The tet boundary must follow its input surfaces at least as closely as over the reference runs."""
    references = _reference_cases(reference)
    failures = []
    for suffix, run in _new_runs(new):
        cases = _all_cases(run)
        for case in references[0]:
            n, rfs = cases[case]["fidelity"], [r[case]["fidelity"] for r in references]
            for key in ("mean", "p95"):
                _check_range(failures, f"{case}{suffix} boundary distance {key}", n[key], [rf[key] for rf in rfs],
                             floor_atol=FIDELITY_FLOOR_ATOL_MM, side=1, unit=" mm")
    assert not failures, "\n" + "\n".join(failures)


def test_boundary_close_to_input(new):
    """No reference needed: the tet boundary should stay within ~1 mm of the input surfaces."""
    failures, report = [], []
    for suffix, run in _new_runs(new):
        for case, n in _all_cases(run).items():
            f = n["fidelity"]
            line = f"{case}{suffix}: mean {f['mean']:.3f}, p95 {f['p95']:.3f}, max {f['max']:.3f} mm"
            report.append(line)
            if f["p95"] > TET_FIDELITY_P95_MAX_MM:
                failures.append(line)
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_no_inverted_elements(new):
    """No reference needed: FEBio rejects inverted tetrahedra (scaled Jacobian <= 0)."""
    failures = [f"{case}{suffix}: min scaled Jacobian {n['quality']['scaled_jacobian']['min']:.4f}"
                for suffix, run in _new_runs(new) for case, n in _all_cases(run).items()
                if n["quality"]["scaled_jacobian"]["min"] <= 0]
    assert not failures, "\n" + "\n".join(failures)


def test_single_surface_volume_matches_input(new):
    """No reference needed: a single-ROI tet mesh should hold the same volume as its input surface."""
    failures, report = [], []
    for suffix, run in _new_runs(new):
        for case, n in run["real"].items():
            if len(n["regions"]) != 1:
                continue
            tet_volume = next(iter(n["regions"].values()))["volume"]
            surface_volume = n["surface_volumes"][0]
            line = (f"{case}{suffix}: tet {tet_volume:.0f} vs surface {surface_volume:.0f} mm3 "
                    f"({tet_volume / surface_volume - 1:+.2%})")
            report.append(line)
            if abs(tet_volume / surface_volume - 1) > TET_VS_SURFACE_RTOL:
                failures.append(line)
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_synthetic_volumes_match_analytic(new):
    """No reference needed: sphere regions vs (4/3) pi r^3, including nested shells and an empty cavity."""
    failures, report = [], []
    for suffix, run in _new_runs(new):
        for case, _, _, expected in SYNTHETIC_CASES:
            regions = run["synthetic"][case]["regions"]
            for (name, region), volume in zip(regions.items(), expected):
                if volume == 0.0:
                    ok = region["n_cells"] == 0
                    line = f"{case}{suffix} {name}: {region['n_cells']} cells (cavity, expected 0)"
                else:
                    ok = abs(region["volume"] / volume - 1) <= TET_VS_ANALYTIC_RTOL
                    line = (f"{case}{suffix} {name}: {region['volume']:.0f} vs {volume:.0f} mm3 "
                            f"({region['volume'] / volume - 1:+.2%})")
                report.append(line)
                if not ok:
                    failures.append(line)
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_nested_interface_area(new):
    """No reference needed: the nested spheres' interface should have the inner sphere's area (4 pi r^2)."""
    expected = 4 * np.pi * 12.0 ** 2
    failures = []
    for suffix, run in _new_runs(new):
        area = run["synthetic"]["nested"]["interfaces"]["Region_0|Region_1"]["area"]
        if abs(area / expected - 1) > TET_VS_ANALYTIC_RTOL:
            failures.append(f"nested{suffix}: interface area {area:.0f} vs {expected:.0f} mm2")
    assert not failures, "\n" + "\n".join(failures)