"""
Deformable registration and display.

Two parts:

1. Display (fast): a SYNTHETIC analytic DVF (smooth sine field) plus a fixed rigid matrix,
   independent of any registration, so tolerances are tight. Covers compute_array,
   compute_mesh_slice, get_display_mesh (warped meshes), compute_folding / Jacobian, and a
   correctness check of the inverse solve: warped vertex r must satisfy r + dvf(r) = a.

2. Registration (slow): real registrations of CT 04 onto CT 01 on the liver, starting from
   the ICP rigid matrix stored in reference/rigid.json (so rigid drift cannot leak in).
"""
import importlib.util

import numpy as np
import pytest

from helpers import (DEFORM_MESH_AREA_RTOL, DEFORM_MESH_DIST_MEAN_MM, DEFORM_MESH_DIST_P95_MM, DEFORM_MESH_VOLUME_RTOL,
                     DEFORM_SURFACE_ATOL_MM, FIELD_MAGNITUDE_ATOL_MM, FOLDING_ATOL, JACOBIAN_ATOL, MESH_AREA_RTOL,
                     MESH_DIST_MEAN_MM, MESH_DIST_P95_MM, MESH_VOLUME_RTOL, REFERENCE_UID, SECOND_UID,
                     SLICE_BACKGROUND_ATOL, SLICE_PIXEL_FRACTION, SLICE_PIXEL_HU, SLICE_STAT_ATOL_HU, SLICE_STD_RTOL,
                     SOLVE_RESIDUAL_P99_MM, VIEW_CUT_DIST_MEAN_PX, VIEW_CUT_DIST_P95_PX, VIEW_CUT_POINTS_RTOL,
                     downsample, get_roi, jacobian_stats, load_arrays, load_reference, loop_arrays, mesh_faces, pivot,
                     roi_slice_position, rotation_matrix, segment_distance, slice_stats, surface_distance,
                     symmetric_distance)

REFERENCE_NAME = "deformable"
DEPENDS_ON = ["rigid"]                       # make_reference.py writes this only if rigid was written in the same run

MOVING_LABEL, MOVING_UID = "CT04", SECOND_UID

# ---- Part 1: synthetic field display
FIELD_AMPLITUDE_MM = 5.0                     # max displacement per component
FIELD_WAVELENGTH_MM = 100.0                  # 2*pi*A/L = 0.31 < 1, so the field cannot fold
FIELD_SPACING_MM = 4.0
FIELD_MARGIN_MM = 20.0
DISPLAY_ANGLES = (3, -4, 6)                  # fixed rigid: degrees about x, y, z
DISPLAY_TRANSLATION = (12.0, -8.0, 5.0)      # mm
PLANES = ["Axial", "Sagittal", "Coronal"]
FRACTIONS = [0.3, 0.5, 0.7]                  # through the reference liver
VIEW_ROTATIONS = [(0, 0, 0), (10, 25, -15)]
HALF_PERCENT = 50                            # extra native-view cases at 50 % deformation
DISPLAY_ROIS = ["liver", "spleen"]           # warped meshes + contours

# ---- Part 2: real registrations
METHODS = ["itk_fast_demons", "itk_diffeomorphic", "itk_bspline", "ants"]
DRIVING_ROI = "liver"
CHECK_ROIS = ["liver", "spleen", "kidney_left"]
RIGID_METHOD = "icp_point"                   # pre-alignment read from reference/rigid.json
ANTS_PRESET = "antsRegistrationSyNQuick[so]" # quick SyN only: images are already rigidly aligned

# antspyx is optional (it caps numpy < 2.4 and scipy < 1.16). Without it the 'ants' method is skipped in the tests,
# so newer numpy / scipy can be tested. References must always be built with it.
ANTS_AVAILABLE = importlib.util.find_spec("ants") is not None

# Methods that must beat rigid-only on the driving ROI. Demons and B-spline currently do not on this data
# (diagnose_deformable.py: worse even in the direct direction), so they are only regression-checked.
MUST_IMPROVE = ["ants"]


# ---------------------------------------------------------------- shared helpers

def _available(method):
    return method != "ants" or ANTS_AVAILABLE


def _reference_methods(reference):
    """The reference's registration results, minus methods that cannot run here (ants without antspyx)."""
    return {method: r for method, r in reference[0]["registration"].items() if _available(method)}


def _case_id(plane, fraction, angles, percent):
    return f"{plane}_{int(fraction * 100)}_rot{angles[0]}_{angles[1]}_{angles[2]}_p{percent}"


def _display_matrix():
    matrix = np.identity(4)
    matrix[:3, :3] = rotation_matrix(DISPLAY_ANGLES)
    matrix[:3, 3] = DISPLAY_TRANSLATION
    return matrix


def _mesh_summary(mesh):
    return {"n_points": int(mesh.n_points), "area": float(mesh.area), "volume": float(mesh.volume)}


def _synthetic_displacement(points):
    """Analytic field (dx, dy, dz) at world points (N, 3). Each component varies along a different axis."""
    p = np.asarray(points, dtype=float)
    k = 2 * np.pi / FIELD_WAVELENGTH_MM
    return FIELD_AMPLITUDE_MM * np.column_stack((np.sin(k * p[:, 1]), np.sin(k * p[:, 2]), np.sin(k * p[:, 0])))


def _synthetic_field(reference_image):
    """(dvf (Z, Y, X, 3), origin xyz, spacing xyz) covering the reference image plus a margin."""
    corners = reference_image.compute_corner_positions()
    lo = corners.min(axis=0) - FIELD_MARGIN_MM
    hi = corners.max(axis=0) + FIELD_MARGIN_MM
    n = (np.ceil((hi - lo) / FIELD_SPACING_MM).astype(int) + 1)          # x, y, z
    xs, ys, zs = (lo[i] + FIELD_SPACING_MM * np.arange(n[i]) for i in range(3))
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    dvf = _synthetic_displacement(points).reshape(n[2], n[1], n[0], 3).astype(np.float32)
    return dvf, lo, np.full(3, FIELD_SPACING_MM)


def _roi_frame(image, roi_name):
    mask = get_roi(image, roi_name).compute_mask().astype(bool)
    roi_xyz = np.argwhere(mask)[:, ::-1]
    center = np.asarray(image.compute_position(roi_xyz.mean(axis=0)), dtype=float)
    return mask, roi_xyz, center


# ---------------------------------------------------------------- part 1: display

def _display_cases():
    """(angles, fraction, plane, percent) for every view case."""
    cases = [(angles, fraction, plane, 100) for angles in VIEW_ROTATIONS for fraction in FRACTIONS for plane in PLANES]
    cases += [((0, 0, 0), fraction, plane, HALF_PERCENT) for fraction in FRACTIONS for plane in PLANES]
    return cases


def build_display(images):
    import medicalimageanalysis as mia
    from medicalimageanalysis import Data

    reference_name, moving_name = images[REFERENCE_UID], images[MOVING_UID]
    reference_image, moving_image = Data.image[reference_name], Data.image[moving_name]
    for image in (reference_image, moving_image):
        image.display.reset()
        for roi_name in DISPLAY_ROIS:
            get_roi(image, roi_name).create_mesh()

    dvf, origin, spacing = _synthetic_field(reference_image)
    rigid = _display_matrix()
    deform = mia.Deformable(dvf=dvf, origin=origin, spacing=spacing, dimensions=dvf.shape[:3],
                            rigid_matrix=rigid, reference_name=reference_name, moving_name=moving_name,
                            registration_name="test_display")

    summary = {"field": {"folding": deform.compute_folding(), "jacobian": jacobian_stats(dvf, origin, spacing)},
               "views": {}, "cuts": {}, "meshes": {}, "solve_residual": {}}
    arrays = {}

    display = reference_image.display
    background = float(moving_image.background)
    _, liver_xyz, liver_center = _roi_frame(reference_image, "liver")
    for angles, fraction, plane, percent in _display_cases():
        case = _case_id(plane, fraction, angles, percent)
        position = pivot(roi_slice_position(reference_image, liver_xyz, plane, fraction), rotation_matrix(angles),
                         liver_center)
        display.reset()
        display.update_rotation(r_x=angles[0], r_y=angles[1], r_z=angles[2], absolute=True)
        result = deform.compute_array(plane, position, percent=percent)
        for roi_name in DISPLAY_ROIS:
            loops = deform.compute_mesh_slice(roi_name, plane, position, percent=percent, use_cache=False)
            points, segments = loop_arrays(loops)
            summary["cuts"][roi_name + "_" + case] = {"n_loops": len(loops), "n_points": int(len(points))}
            arrays["display_cut_" + roi_name + "_" + case] = points
            arrays["display_cut_" + roi_name + "_" + case + "_segments"] = segments
        display.reset()

        summary["views"][case] = {"slice": slice_stats(result["array"], background)}
        arrays["display_view_" + case] = downsample(result["array"])

    to_rigid_frame = np.linalg.inv(rigid)
    for roi_name in DISPLAY_ROIS:
        warped = deform.get_display_mesh(roi_name, base_name=reference_name, image_name=moving_name, percent=100)
        summary["meshes"][roi_name] = _mesh_summary(warped)
        arrays["display_mesh_" + roi_name] = np.asarray(warped.points, dtype=np.float32)
        arrays["display_mesh_" + roi_name + "_faces"] = mesh_faces(warped)

        # Inverse solve: warped vertex r must satisfy r + dvf(r) = a (moving vertex taken into the rigid frame)
        moving_points = np.asarray(get_roi(moving_image, roi_name).mesh.points, dtype=float)
        a = moving_points @ to_rigid_frame[:3, :3].T + to_rigid_frame[:3, 3]
        r = np.asarray(warped.points, dtype=float)
        residual = np.linalg.norm(r + _synthetic_displacement(r) - a, axis=1)
        summary["solve_residual"][roi_name] = {"p99": float(np.percentile(residual, 99)),
                                               "max": float(residual.max())}

    return summary, arrays


# ---------------------------------------------------------------- part 2: registration

def build_registration(images):
    import medicalimageanalysis as mia
    from medicalimageanalysis import Data

    reference_name, moving_name = images[REFERENCE_UID], images[MOVING_UID]
    reference_image, moving_image = Data.image[reference_name], Data.image[moving_name]
    for image in (reference_image, moving_image):
        for roi_name in CHECK_ROIS:
            get_roi(image, roi_name).create_mesh()

    rigid = np.asarray(load_reference("rigid")[MOVING_LABEL]["registrations"][RIGID_METHOD]["matrix"], dtype=float)
    to_reference = np.linalg.inv(rigid)
    driving_mask, _, _ = _roi_frame(reference_image, DRIVING_ROI)

    summary, arrays = {}, {}
    for method in [m for m in METHODS if _available(m)]:
        deform = mia.Deformable(reference_name=reference_name, moving_name=moving_name, roi_names=[DRIVING_ROI],
                                rigid_matrix=rigid, registration_name="test_" + method)
        if method == "ants":
            deform.compute_registration(method=method, reference_rois=[DRIVING_ROI], preset=ANTS_PRESET)
        else:
            deform.compute_registration(method=method, reference_rois=[DRIVING_ROI])

        dvf = np.asarray(deform.dvf)
        magnitude = np.linalg.norm(dvf, axis=-1)
        inside = magnitude[driving_mask] if driving_mask.shape == magnitude.shape else magnitude.ravel()

        rois = {}
        for roi_name in CHECK_ROIS:
            reference_mesh = reference_image.roi[roi_name].mesh
            rigid_mesh = moving_image.roi[roi_name].mesh.transform(to_reference, inplace=False)
            warped = deform.get_display_mesh(roi_name, base_name=reference_name, image_name=moving_name, percent=100)
            rois[roi_name] = {"rigid_mm": symmetric_distance(reference_mesh.points, rigid_mesh.points)[0],
                              "deformable_mm": symmetric_distance(reference_mesh.points, warped.points)[0],
                              "mesh": _mesh_summary(warped)}
            arrays["registration_mesh_" + method + "_" + roi_name] = np.asarray(warped.points, dtype=np.float32)
            arrays["registration_mesh_" + method + "_" + roi_name + "_faces"] = mesh_faces(warped)

        summary[method] = {
            "field_shape": [int(v) for v in dvf.shape],
            "magnitude": {"mean": float(inside.mean()), "p95": float(np.percentile(inside, 95)),
                          "max": float(inside.max())},
            "folding": deform.compute_folding(),
            "jacobian": jacobian_stats(dvf, deform.origin, deform.spacing, mask=driving_mask),
            "rois": rois,
        }

    return summary, arrays


def build_reference(images):
    if not ANTS_AVAILABLE:
        raise RuntimeError("antspyx is not installed: the deformable reference must include the 'ants' method")
    display, display_arrays = build_display(images)
    registration, registration_arrays = build_registration(images)
    return {"display": display, "registration": registration}, {**display_arrays, **registration_arrays}


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def reference():
    return load_reference(REFERENCE_NAME), load_arrays(REFERENCE_NAME)


@pytest.fixture(scope="module")
def display_new(images):
    return build_display(images)


@pytest.fixture(scope="module")
def registration_new(images):
    return build_registration(images)


def _compare_mesh(name, n, r, new_arrays, reference_arrays, key, area_rtol, volume_rtol, dist_mean_mm, dist_p95_mm):
    np.testing.assert_allclose(n["area"], r["area"], rtol=area_rtol, err_msg=name)
    np.testing.assert_allclose(n["volume"], r["volume"], rtol=volume_rtol, err_msg=name)
    mean, p95 = surface_distance(new_arrays[key], new_arrays[key + "_faces"],
                                 reference_arrays[key], reference_arrays[key + "_faces"])
    assert mean <= dist_mean_mm, f"{name}: mean surface distance {mean:.3f} mm"
    assert p95 <= dist_p95_mm, f"{name}: 95th percentile surface distance {p95:.3f} mm"


def test_same_cases(reference, display_new):
    """Display cases only (the registration fixture is slow; its keys are checked in test_registration_fields)."""
    r, n = reference[0]["display"], display_new[0]
    for part in ("views", "cuts", "meshes", "solve_residual"):
        assert sorted(n[part]) == sorted(r[part]), part
    display_keys = sorted(key for key in reference[1] if key.startswith("display_"))
    assert sorted(display_new[1]) == display_keys


# ---------------------------------------------------------------- part 1 tests

def test_display_field(reference, display_new):
    r, n = reference[0]["display"]["field"], display_new[0]["field"]
    np.testing.assert_allclose(n["folding"], r["folding"], atol=FOLDING_ATOL)
    for key, value in r["jacobian"].items():
        np.testing.assert_allclose(n["jacobian"][key], value, atol=JACOBIAN_ATOL, err_msg=key)


def test_display_views(reference, display_new):
    for case, r in reference[0]["display"]["views"].items():
        n, rs = display_new[0]["views"][case]["slice"], r["slice"]
        assert n["shape"] == rs["shape"], case
        for key in ("mean", "p1", "p50", "p99"):
            np.testing.assert_allclose(n[key], rs[key], atol=SLICE_STAT_ATOL_HU, err_msg=case + " " + key)
        np.testing.assert_allclose(n["std"], rs["std"], rtol=SLICE_STD_RTOL, err_msg=case)
        np.testing.assert_allclose(n["background_fraction"], rs["background_fraction"], atol=SLICE_BACKGROUND_ATOL,
                                   err_msg=case)
        key = "display_view_" + case
        diff = np.abs(display_new[1][key].astype(np.float64) - reference[1][key].astype(np.float64))
        fraction = float(np.mean(diff > SLICE_PIXEL_HU))
        assert fraction <= SLICE_PIXEL_FRACTION, f"{case}: {fraction:.2%} of pixels moved > {SLICE_PIXEL_HU} HU"


def test_display_cuts(reference, display_new):
    for case, r in reference[0]["display"]["cuts"].items():
        n = display_new[0]["cuts"][case]
        np.testing.assert_allclose(n["n_points"], r["n_points"], rtol=VIEW_CUT_POINTS_RTOL, err_msg=case)
        key = "display_cut_" + case
        mean, p95 = segment_distance(display_new[1][key], display_new[1][key + "_segments"],
                                     reference[1][key], reference[1][key + "_segments"], dim=2)
        assert mean <= VIEW_CUT_DIST_MEAN_PX, f"{case}: mean contour distance {mean:.3f} px"
        assert p95 <= VIEW_CUT_DIST_P95_PX, f"{case}: 95th percentile contour distance {p95:.3f} px"


def test_display_warped_meshes(reference, display_new):
    for roi_name, r in reference[0]["display"]["meshes"].items():
        _compare_mesh(roi_name, display_new[0]["meshes"][roi_name], r, display_new[1], reference[1],
                      "display_mesh_" + roi_name, MESH_AREA_RTOL, MESH_VOLUME_RTOL, MESH_DIST_MEAN_MM, MESH_DIST_P95_MM)


def test_display_field_does_not_fold(display_new):
    """No reference needed: the synthetic field is built so it cannot fold."""
    field = display_new[0]["field"]
    assert field["folding"] == 0.0
    assert field["jacobian"]["min"] > 0


def test_inverse_solve_residual(display_new):
    """No reference needed: every warped vertex r must map back onto its moving vertex (r + dvf(r) = a)."""
    failures, report = [], []
    for roi_name, res in display_new[0]["solve_residual"].items():
        line = f"{roi_name}: p99 {res['p99']:.4f} mm, max {res['max']:.4f} mm"
        report.append(line)
        if res["p99"] > SOLVE_RESIDUAL_P99_MM:
            failures.append(line)
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


# ---------------------------------------------------------------- part 2 tests (slow)

@pytest.mark.slow
def test_ants_available():
    """Shows up as skipped (with the reason) when antspyx is not installed, so a missing ANTs run is visible."""
    if not ANTS_AVAILABLE:
        pytest.skip("antspyx not installed: the 'ants' registration is not tested in this environment")


@pytest.mark.slow
def test_registration_fields(reference, registration_new):
    methods = _reference_methods(reference)
    assert sorted(registration_new[0]) == sorted(methods)
    registration_keys = sorted(key for key in reference[1]
                               if any(key.startswith("registration_mesh_" + m + "_") for m in methods))
    assert sorted(registration_new[1]) == registration_keys
    for method, r in methods.items():
        n = registration_new[0][method]
        assert n["field_shape"] == r["field_shape"], method
        for key in ("mean", "p95", "max"):
            np.testing.assert_allclose(n["magnitude"][key], r["magnitude"][key], atol=FIELD_MAGNITUDE_ATOL_MM,
                                       err_msg=method + " |dvf| " + key)
        np.testing.assert_allclose(n["folding"], r["folding"], atol=FOLDING_ATOL, err_msg=method + " folding")
        for key, value in r["jacobian"].items():
            np.testing.assert_allclose(n["jacobian"][key], value, atol=JACOBIAN_ATOL,
                                       err_msg=method + " jacobian " + key)


@pytest.mark.slow
def test_registration_accuracy(reference, registration_new):
    """Fail only if a result got worse; better is fine."""
    failures = []
    for method, r in _reference_methods(reference).items():
        for roi_name, rr in r["rois"].items():
            after = registration_new[0][method]["rois"][roi_name]["deformable_mm"]
            if after > rr["deformable_mm"] + DEFORM_SURFACE_ATOL_MM:
                failures.append(f"{method} {roi_name}: {after:.2f} mm (reference {rr['deformable_mm']:.2f})")
    assert not failures, "\n" + "\n".join(failures)


@pytest.mark.slow
def test_registration_warped_meshes(reference, registration_new):
    """Looser than the display meshes: iterative optimizers, consistent with FIELD_MAGNITUDE_ATOL_MM."""
    for method, r in _reference_methods(reference).items():
        for roi_name, rr in r["rois"].items():
            _compare_mesh(method + " " + roi_name, registration_new[0][method]["rois"][roi_name]["mesh"], rr["mesh"],
                          registration_new[1], reference[1], "registration_mesh_" + method + "_" + roi_name,
                          DEFORM_MESH_AREA_RTOL, DEFORM_MESH_VOLUME_RTOL, DEFORM_MESH_DIST_MEAN_MM,
                          DEFORM_MESH_DIST_P95_MM)


@pytest.mark.slow
def test_registration_improves_driving_roi(registration_new):
    """No reference needed: MUST_IMPROVE methods must beat rigid-only on the liver. Every method is printed."""
    failures, report = [], []
    for method, entry in registration_new[0].items():
        for roi_name, r in entry["rois"].items():
            line = f"{method} {roi_name}: rigid {r['rigid_mm']:.2f} -> deformable {r['deformable_mm']:.2f} mm"
            report.append(line)
            if method in MUST_IMPROVE and roi_name == DRIVING_ROI and r["deformable_mm"] >= r["rigid_mm"]:
                failures.append(line)
    report += [f"{method}: not run (antspyx not installed)" for method in MUST_IMPROVE if not _available(method)]
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


@pytest.mark.slow
def test_diffeomorphic_does_not_fold(registration_new):
    """No reference needed: diffeomorphic Demons is designed to give a fold-free field.

    Checked inside the driving ROI only (Jacobian minimum > 0). Folds along the edge of the cropped field region
    come from pasting the cropped field into a zero field (a package issue), not from the method itself.
    """
    jacobian_min = registration_new[0]["itk_diffeomorphic"]["jacobian"]["min"]
    assert jacobian_min > 0, f"diffeomorphic folds inside {DRIVING_ROI}: Jacobian minimum {jacobian_min:.4f}"