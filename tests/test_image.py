"""
Image display: compute_array (native + off-axis reslicing), compute_plane_geometry
and crosshair lines (compute_slice_lines -> _intersection_line).

Off-axis cases mimic Display.update_rotation from the native orientation: the view
rotation R is passed as matrix_override and every position is pivoted about the
image center by R.
"""
import numpy as np
import pytest

from helpers import (GEOMETRY_ATOL, LINE_ANGLE_ATOL_DEG, LINE_POS_ATOL_PX, REFERENCE_UID, SECOND_UID,
                     SLICE_BACKGROUND_ATOL, SLICE_PIXEL_FRACTION, SLICE_PIXEL_HU, SLICE_STAT_ATOL_HU, SLICE_STD_RTOL,
                     downsample, load_arrays, load_reference, native_position, pivot, rotation_matrix, slice_stats)

REFERENCE_NAME = "image"

# (label used in case names, SeriesInstanceUID)
IMAGE_CASES = [
    ("CT01", REFERENCE_UID),                                                          # 3 mm slices
    ("CT04", SECOND_UID),                                                             # 2 mm slices
]
PLANES = ["Axial", "Sagittal", "Coronal"]
FRACTIONS = [0.25, 0.5, 0.75]                       # how far through the volume along the plane normal
ROTATIONS = [(0, 0, 0), (0, 0, 15), (20, 0, 0), (10, 25, -15)]   # degrees about x, y, z ('xyz' Euler)


# ---------------------------------------------------------------- helpers

def _case_id(label, plane, fraction, angles):
    return f"{label}_{plane}_{int(fraction * 100)}_rot{angles[0]}_{angles[1]}_{angles[2]}"


def _fraction_point(image, fraction):
    """World point at the same fraction along x, y and z (used as the crosshair)."""
    nz, ny, nx = image.array.shape[:3]
    idx = np.array([fraction * (nx - 1), fraction * (ny - 1), fraction * (nz - 1)])
    return np.asarray(image.compute_position(idx), dtype=float)


def _native_position(image, plane, fraction):
    """Top-left corner of the native slice `fraction` of the way through the volume."""
    _, _, ni = image.display.AXES[plane]
    n = image.array.shape[2 - ni]
    return native_position(image, plane, round(fraction * (n - 1)))


def _slice_lines(image, plane, position, angles, crosshair):
    """Crosshair lines through the real code path; display state is reset before and after."""
    display = image.display
    display.reset()
    display.update_rotation(r_x=angles[0], r_y=angles[1], r_z=angles[2], absolute=True)
    display.crosshair = np.asarray(crosshair, dtype=float)
    lines = display.compute_slice_lines(plane, position)
    display.reset()
    return {other: {"pos": [float(v) for v in line["pos"]], "angle": float(line["angle"])}
            for other, line in lines.items()}


def build_reference(images):
    """(summary keyed by case id, downsampled slices keyed by case id)."""
    from medicalimageanalysis import Data

    summary, arrays = {}, {}
    for label, uid in IMAGE_CASES:
        image = Data.image[images[uid]]
        display = image.display
        display.reset()
        center = np.asarray(image.get_center(), dtype=float)
        background = float(image.background)

        for angles in ROTATIONS:
            rotation = rotation_matrix(angles)
            for fraction in FRACTIONS:
                crosshair = pivot(_fraction_point(image, fraction), rotation, center)
                for plane in PLANES:
                    case = _case_id(label, plane, fraction, angles)
                    position = pivot(_native_position(image, plane, fraction), rotation, center)

                    result = display.compute_array(plane, position, matrix_override=rotation, copy_array=True)
                    geometry = display.compute_plane_geometry(plane, position, matrix_override=rotation)

                    summary[case] = {
                        "slice": slice_stats(result["array"], background),
                        "pixel_spacing": [float(v) for v in result["pixel_spacing"]],
                        "geometry": {key: np.asarray(geometry[key], dtype=float).tolist()
                                     for key in ("origin", "x_axis", "y_axis", "normal")},
                        "lines": _slice_lines(image, plane, position, angles, crosshair),
                    }
                    arrays[case] = downsample(result["array"])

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


def test_slice_stats(reference, new):
    for case, ref in reference[0].items():
        r, n = ref["slice"], new[0][case]["slice"]
        assert n["shape"] == r["shape"], case
        np.testing.assert_allclose(new[0][case]["pixel_spacing"], ref["pixel_spacing"], atol=GEOMETRY_ATOL,
                                   err_msg=case)
        for key in ("mean", "p1", "p50", "p99"):
            np.testing.assert_allclose(n[key], r[key], atol=SLICE_STAT_ATOL_HU, err_msg=case + " " + key)
        np.testing.assert_allclose(n["std"], r["std"], rtol=SLICE_STD_RTOL, err_msg=case)
        np.testing.assert_allclose(n["background_fraction"], r["background_fraction"],
                                   atol=SLICE_BACKGROUND_ATOL, err_msg=case)


def test_slice_pixels(reference, new):
    """Downsampled slice: a few pixels may jump at tissue/background edges, but not many."""
    for case, ref in reference[1].items():
        diff = np.abs(new[1][case].astype(np.float64) - ref.astype(np.float64))
        fraction = float(np.mean(diff > SLICE_PIXEL_HU))
        assert fraction <= SLICE_PIXEL_FRACTION, f"{case}: {fraction:.2%} of pixels moved > {SLICE_PIXEL_HU} HU"


def test_plane_geometry(reference, new):
    for case, ref in reference[0].items():
        for key in ("origin", "x_axis", "y_axis", "normal"):
            np.testing.assert_allclose(new[0][case]["geometry"][key], ref["geometry"][key], atol=GEOMETRY_ATOL,
                                       err_msg=case + " " + key)


def test_slice_lines(reference, new):
    for case, ref in reference[0].items():
        n_lines = new[0][case]["lines"]
        assert sorted(n_lines) == sorted(ref["lines"]), case
        for other, r in ref["lines"].items():
            n = n_lines[other]
            label = case + " vs " + other
            np.testing.assert_allclose(n["pos"], r["pos"], atol=LINE_POS_ATOL_PX, err_msg=label)
            angle_diff = (n["angle"] - r["angle"] + 180) % 360 - 180
            assert abs(angle_diff) <= LINE_ANGLE_ATOL_DEG, label


def test_reslice_matches_native(images):
    """No reference needed: forcing the reslice kernel on a native slice must give the native slice back."""
    from medicalimageanalysis import Data

    for label, uid in IMAGE_CASES:
        image = Data.image[images[uid]]
        display = image.display
        display.reset()
        for plane in PLANES:
            for fraction in FRACTIONS:
                case = _case_id(label, plane, fraction, (0, 0, 0))
                position = _native_position(image, plane, fraction)
                native = display.compute_array(plane, position, matrix_override=np.eye(3), copy_array=True)["array"]
                resliced = display.compute_array(plane, position, matrix_override=np.eye(3), copy_array=True,
                                                 force_reslice=True)["array"]
                assert native.shape == resliced.shape, case
                diff = np.abs(native.astype(np.float64) - resliced.astype(np.float64))
                fraction_off = float(np.mean(diff > 1.0))
                assert fraction_off <= 0.001, f"{case}: {fraction_off:.2%} of pixels differ by > 1 HU"