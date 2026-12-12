"""
DICOM reading: pixel decoding, geometry tags and RTSTRUCT contours.

Decoding is lossless, so CT arrays must be bit-identical across pydicom / gdcm /
pylibjpeg versions. If this module fails, every other module's failures are
probably caused by it, so fix this first.
"""
import hashlib

import numpy as np
import pytest

from helpers import (CONTOUR_ATOL_MM, MATRIX_ATOL, ORIGIN_ATOL_MM, SPACING_ATOL, get_roi, load_reference)

REFERENCE_NAME = "read"


def compute_image_summary(image):
    array = np.ascontiguousarray(image.array)
    return {
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "dtype": str(array.dtype),
        "shape": [int(v) for v in array.shape],
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "spacing": [float(v) for v in image.spacing],
        "origin": [float(v) for v in image.origin],
        "matrix": np.asarray(image.matrix, dtype=float).tolist(),
        "dimensions": [int(v) for v in image.dimensions],
        "plane": str(image.plane),
        "frame_ref": str(image.frame_ref),
    }


def compute_roi_summary(roi):
    points = np.vstack(roi.contour_position)
    return {
        "n_contours": len(roi.contour_position),
        "n_points": int(points.shape[0]),
        "mean_point": points.mean(axis=0).tolist(),
        "bounds_min": points.min(axis=0).tolist(),
        "bounds_max": points.max(axis=0).tolist(),
    }


def build_reference(images):
    """Everything this module checks, keyed by SeriesInstanceUID. Used by the tests and make_reference.py."""
    from medicalimageanalysis import Data

    summary = {}
    for uid, image_name in images.items():
        image = Data.image[image_name]
        rois = {}
        for roi_name in Data.roi_list():
            roi = get_roi(image, roi_name)
            if roi is not None:
                rois[roi_name] = compute_roi_summary(roi)
        summary[uid] = {"image": compute_image_summary(image), "rois": rois}
    return summary


# ---------------------------------------------------------------- tests

@pytest.fixture(scope="module")
def reference():
    return load_reference(REFERENCE_NAME)


@pytest.fixture(scope="module")
def new(images):
    return build_reference(images)


def test_same_images(reference, new):
    assert sorted(new) == sorted(reference)


def test_pixels_bit_identical(reference, new):
    for uid, ref in reference.items():
        img = new[uid]["image"]
        assert img["dtype"] == ref["image"]["dtype"], uid
        assert img["shape"] == ref["image"]["shape"], uid
        assert img["sha256"] == ref["image"]["sha256"], (
            f"{uid}: decoded pixels changed (min {img['min']} vs {ref['image']['min']}, "
            f"max {img['max']} vs {ref['image']['max']}, mean {img['mean']} vs {ref['image']['mean']})")


def test_image_geometry(reference, new):
    for uid, ref in reference.items():
        img, r = new[uid]["image"], ref["image"]
        np.testing.assert_allclose(img["spacing"], r["spacing"], atol=SPACING_ATOL, err_msg=uid)
        np.testing.assert_allclose(img["origin"], r["origin"], atol=ORIGIN_ATOL_MM, err_msg=uid)
        np.testing.assert_allclose(img["matrix"], r["matrix"], atol=MATRIX_ATOL, err_msg=uid)
        assert img["dimensions"] == r["dimensions"], uid
        assert img["plane"] == r["plane"], uid
        assert img["frame_ref"] == r["frame_ref"], uid


def test_same_rois(reference, new):
    for uid, ref in reference.items():
        assert sorted(new[uid]["rois"]) == sorted(ref["rois"]), uid


def test_roi_contours(reference, new):
    for uid, ref in reference.items():
        for roi_name, r in ref["rois"].items():
            n = new[uid]["rois"][roi_name]
            label = uid + " " + roi_name
            assert n["n_contours"] == r["n_contours"], label
            assert n["n_points"] == r["n_points"], label
            for key in ("mean_point", "bounds_min", "bounds_max"):
                np.testing.assert_allclose(n[key], r[key], atol=CONTOUR_ATOL_MM, err_msg=label + " " + key)