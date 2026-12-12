"""
Rigid: registration (Open3D ICP and SimpleITK intensity), plus display through a rigid
(compute_array and compute_mesh_slice on the reference image's view).

The display tests use a FIXED hand-made matrix, not a registration result, so a small
registration drift between library versions cannot show up as a display failure.
"""
import numpy as np
import pytest

from helpers import (REFERENCE_UID, RIGID_ROTATION_ATOL_DEG, RIGID_SURFACE_ATOL_MM, RIGID_TRANSLATION_ATOL_MM,
                     SECOND_UID, SLICE_BACKGROUND_ATOL, SLICE_PIXEL_FRACTION, SLICE_PIXEL_HU, SLICE_STAT_ATOL_HU,
                     SLICE_STD_RTOL, THIRD_UID, VIEW_CUT_DIST_MEAN_PX, VIEW_CUT_DIST_P95_PX, VIEW_CUT_POINTS_RTOL,
                     downsample, get_roi, load_arrays, load_reference, loop_arrays, native_position, pivot,
                     roi_slice_position, rotation_angle_deg, rotation_matrix, segment_distance, slice_stats,
                     symmetric_distance)

REFERENCE_NAME = "rigid"

# Every moving image is registered to the reference image (CT 01)
MOVING_CASES = [("CT04", SECOND_UID), ("CT07", THIRD_UID)]

# Registration
METHODS = ["icp_point", "itk"]                     # Open3D point-to-point ICP, SimpleITK intensity
RIGID_ROIS = ["vertebrae_T10", "vertebrae_T11", "vertebrae_T12", "vertebrae_L1"]   # drive ICP
CHECK_ROIS = RIGID_ROIS + ["liver"]                # surface distance measured on these

# Display through a fixed rigid matrix (reference -> moving world)
DISPLAY_ANGLES = (3, -4, 6)                        # degrees about x, y, z
DISPLAY_TRANSLATION = (12.0, -8.0, 5.0)            # mm
PLANES = ["Axial", "Sagittal", "Coronal"]
FRACTIONS = [0.25, 0.5, 0.75]                      # through the reference volume
VIEW_ROTATIONS = [(0, 0, 0), (10, 25, -15)]        # rotation of the reference image's view
CUT_ROIS = ["liver", "vertebrae_T12"]
CUT_FRACTIONS = [0.3, 0.5, 0.7]                    # through the reference image's copy of the ROI


# ---------------------------------------------------------------- helpers

def _case_id(plane, fraction, angles):
    return f"{plane}_{int(fraction * 100)}_rot{angles[0]}_{angles[1]}_{angles[2]}"


def _display_matrix():
    matrix = np.identity(4)
    matrix[:3, :3] = rotation_matrix(DISPLAY_ANGLES)
    matrix[:3, 3] = DISPLAY_TRANSLATION
    return matrix


def _mesh_distance(reference_mesh, moving_mesh, to_reference):
    """Mean symmetric surface distance after moving `moving_mesh` into the reference world."""
    moved = moving_mesh.transform(to_reference, inplace=False)
    mean, _ = symmetric_distance(reference_mesh.points, moved.points)
    return mean


def _registrations(reference_name, moving_name, label):
    """Run every method; matrices + before/after surface distances on CHECK_ROIS."""
    import medicalimageanalysis as mia
    from medicalimageanalysis import Data

    reference_image, moving_image = Data.image[reference_name], Data.image[moving_name]
    out = {}
    for method in METHODS:
        rigid = mia.Rigid(reference_name, moving_name, rigid_name=f"test_{label}_{method}")
        if method.startswith("icp"):
            rigid.compute_registration(method=method, reference_rois=RIGID_ROIS)
        else:
            rigid.compute_registration(method=method)

        matrix = rigid.get_combined_matrix()
        to_reference = np.linalg.inv(matrix)          # matrix maps reference world -> moving world
        rois = {}
        for roi_name in CHECK_ROIS:
            reference_mesh = reference_image.roi[roi_name].mesh
            moving_mesh = moving_image.roi[roi_name].mesh
            rois[roi_name] = {
                "before_mm": _mesh_distance(reference_mesh, moving_mesh, np.identity(4)),
                "after_mm": _mesh_distance(reference_mesh, moving_mesh, to_reference),
            }
        out[method] = {"matrix": np.asarray(matrix).tolist(), "rois": rois}
    return out


def _view_slices(rigid, reference_image, moving_image, label, arrays):
    """compute_array of the moving image on the reference view, native and rotated views."""
    display = reference_image.display
    center = np.asarray(reference_image.get_center(), dtype=float)
    background = float(moving_image.background)
    out = {}
    for angles in VIEW_ROTATIONS:
        rotation = rotation_matrix(angles)
        for fraction in FRACTIONS:
            for plane in PLANES:
                case = _case_id(plane, fraction, angles)
                _, _, ni = display.AXES[plane]
                n = reference_image.array.shape[2 - ni]
                position = pivot(native_position(reference_image, plane, round(fraction * (n - 1))), rotation, center)

                display.reset()
                display.update_rotation(r_x=angles[0], r_y=angles[1], r_z=angles[2], absolute=True)
                result = rigid.compute_array(plane, position, extend=False)
                display.reset()

                out[case] = {"slice": slice_stats(result["array"], background)}
                arrays[label + "_view_" + case] = downsample(result["array"])
    return out


def _view_cuts(rigid, reference_image, label, arrays):
    """Moving image's ROI contours drawn on the reference view (pixel loops)."""
    display = reference_image.display
    out = {}
    for roi_name in CUT_ROIS:
        mask = get_roi(reference_image, roi_name).compute_mask().astype(bool)
        roi_xyz = np.argwhere(mask)[:, ::-1]
        center = np.asarray(reference_image.compute_position(roi_xyz.mean(axis=0)), dtype=float)
        for angles in VIEW_ROTATIONS:
            rotation = rotation_matrix(angles)
            for fraction in CUT_FRACTIONS:
                for plane in PLANES:
                    case = roi_name + "_" + _case_id(plane, fraction, angles)
                    position = pivot(roi_slice_position(reference_image, roi_xyz, plane, fraction), rotation, center)

                    display.reset()
                    display.update_rotation(r_x=angles[0], r_y=angles[1], r_z=angles[2], absolute=True)
                    loops, _ = rigid.compute_mesh_slice(roi_name, plane, position, use_cache=False)
                    display.reset()

                    points, segments = loop_arrays(loops)
                    out[case] = {"n_loops": len(loops), "n_points": int(len(points))}
                    arrays[label + "_cut_" + case] = points
                    arrays[label + "_cut_" + case + "_segments"] = segments
    return out


def build_reference(images):
    import medicalimageanalysis as mia
    from medicalimageanalysis import Data

    reference_name = images[REFERENCE_UID]
    reference_image = Data.image[reference_name]

    summary, arrays = {}, {}
    for label, uid in MOVING_CASES:
        moving_name = images[uid]
        moving_image = Data.image[moving_name]
        for image in (reference_image, moving_image):
            image.display.reset()
            for roi_name in CHECK_ROIS:
                get_roi(image, roi_name).create_mesh()

        display_rigid = mia.Rigid(reference_name, moving_name, rigid_name=f"test_{label}_display",
                                  matrix=_display_matrix())
        summary[label] = {
            "registrations": _registrations(reference_name, moving_name, label),
            "views": _view_slices(display_rigid, reference_image, moving_image, label, arrays),
            "cuts": _view_cuts(display_rigid, reference_image, label, arrays),
        }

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


def test_registration_matrices(reference, new):
    for label, ref in reference[0].items():
        for method, r in ref["registrations"].items():
            n = new[0][label]["registrations"][method]
            case = label + " " + method
            m_new, m_ref = np.asarray(n["matrix"]), np.asarray(r["matrix"])
            np.testing.assert_allclose(m_new[:3, 3], m_ref[:3, 3], atol=RIGID_TRANSLATION_ATOL_MM, err_msg=case)
            angle = rotation_angle_deg(m_new[:3, :3] @ m_ref[:3, :3].T)
            assert angle <= RIGID_ROTATION_ATOL_DEG, f"{case}: rotation differs by {angle:.3f} deg"


def test_registration_accuracy(reference, new):
    """Fail only if the result got worse; better is fine."""
    failures = []
    for label, ref in reference[0].items():
        for method, r in ref["registrations"].items():
            for roi_name, rr in r["rois"].items():
                after = new[0][label]["registrations"][method]["rois"][roi_name]["after_mm"]
                if after > rr["after_mm"] + RIGID_SURFACE_ATOL_MM:
                    failures.append(f"{label} {method} {roi_name}: {after:.2f} mm (reference {rr['after_mm']:.2f})")
    assert not failures, "\n" + "\n".join(failures)


def test_registration_improves(new):
    """No reference needed: every method should bring the vertebrae closer than no registration at all."""
    failures, report = [], []
    for label, entry in new[0].items():
        for method, r in entry["registrations"].items():
            for roi_name in RIGID_ROIS:
                before, after = r["rois"][roi_name]["before_mm"], r["rois"][roi_name]["after_mm"]
                line = f"{label} {method} {roi_name}: {before:.2f} -> {after:.2f} mm"
                report.append(line)
                if after >= before:
                    failures.append(line)
    print("\n".join(report))
    assert not failures, "\n" + "\n".join(failures)


def test_view_slices(reference, new):
    for label, ref in reference[0].items():
        for case, r in ref["views"].items():
            n = new[0][label]["views"][case]["slice"]
            rs = r["slice"]
            name = label + " " + case
            assert n["shape"] == rs["shape"], name
            for key in ("mean", "p1", "p50", "p99"):
                np.testing.assert_allclose(n[key], rs[key], atol=SLICE_STAT_ATOL_HU, err_msg=name + " " + key)
            np.testing.assert_allclose(n["std"], rs["std"], rtol=SLICE_STD_RTOL, err_msg=name)
            np.testing.assert_allclose(n["background_fraction"], rs["background_fraction"],
                                       atol=SLICE_BACKGROUND_ATOL, err_msg=name)

            key = label + "_view_" + case
            diff = np.abs(new[1][key].astype(np.float64) - reference[1][key].astype(np.float64))
            fraction = float(np.mean(diff > SLICE_PIXEL_HU))
            assert fraction <= SLICE_PIXEL_FRACTION, f"{name}: {fraction:.2%} of pixels moved > {SLICE_PIXEL_HU} HU"


def test_view_cuts(reference, new):
    for label, ref in reference[0].items():
        for case, r in ref["cuts"].items():
            n = new[0][label]["cuts"][case]
            name = label + " " + case
            np.testing.assert_allclose(n["n_points"], r["n_points"], rtol=VIEW_CUT_POINTS_RTOL, err_msg=name)

            key = label + "_cut_" + case
            mean, p95 = segment_distance(new[1][key], new[1][key + "_segments"],
                                         reference[1][key], reference[1][key + "_segments"], dim=2)
            assert mean <= VIEW_CUT_DIST_MEAN_PX, f"{name}: mean contour distance {mean:.3f} px"
            assert p95 <= VIEW_CUT_DIST_P95_PX, f"{name}: 95th percentile contour distance {p95:.3f} px"