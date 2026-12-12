"""
One-off diagnostic for the deformable failures (not a test: pytest does not collect it).

For each method, prints:
  - run time
  - folding: overall, inside the liver, and near the edge of the cropped field region
  - liver surface distance in BOTH directions:
      solve  : moving liver -> reference world (per-vertex inverse solve, what the test measures)
      direct : reference liver -> moving world (no solve needed)
    each next to the rigid-only distance for the same direction.
"""
import time

import numpy as np
import SimpleITK as sitk

from helpers import REFERENCE_UID, SECOND_UID, get_roi, load_dataset, load_reference, symmetric_distance


def folding_split(deform, mask, edge_voxels):
    """Folded fraction overall, inside mask, and share of folded voxels near the cropped-field boundary."""
    dvf = np.asarray(deform.dvf, dtype=np.float64)
    field = sitk.GetImageFromArray(dvf, isVector=True)
    field.SetSpacing([float(v) for v in deform.spacing])
    field.SetOrigin([float(v) for v in deform.origin])
    folded = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field)) <= 0

    overall = float(folded.mean())
    inside = float(folded[mask].mean()) if mask.shape == folded.shape else float("nan")

    nonzero = np.argwhere(np.linalg.norm(dvf, axis=-1) > 0)
    folded_idx = np.argwhere(folded)
    if len(nonzero) == 0 or len(folded_idx) == 0:
        return overall, inside, 0.0
    lo, hi = nonzero.min(axis=0), nonzero.max(axis=0)
    near_edge = np.any((np.abs(folded_idx - lo) <= edge_voxels) | (np.abs(folded_idx - hi) <= edge_voxels), axis=1)
    return overall, inside, float(near_edge.mean())


if __name__ == "__main__":
    import medicalimageanalysis as mia
    from medicalimageanalysis import Data

    methods = ["itk_fast_demons", "itk_diffeomorphic", "itk_bspline", "ants"]
    roi_name = "liver"
    moving_label = "CT04"
    edge_voxels = 3

    images = load_dataset()
    reference_name, moving_name = images[REFERENCE_UID], images[SECOND_UID]
    reference_image, moving_image = Data.image[reference_name], Data.image[moving_name]
    for image in (reference_image, moving_image):
        get_roi(image, roi_name).create_mesh()
    reference_mesh = reference_image.roi[roi_name].mesh
    moving_mesh = moving_image.roi[roi_name].mesh
    mask = get_roi(reference_image, roi_name).compute_mask().astype(bool)

    rigid = np.asarray(load_reference("rigid")[moving_label]["registrations"]["icp_point"]["matrix"], dtype=float)
    rigid_solve = symmetric_distance(reference_mesh.points,
                                     moving_mesh.transform(np.linalg.inv(rigid), inplace=False).points)[0]
    rigid_direct = symmetric_distance(moving_mesh.points, reference_mesh.transform(rigid, inplace=False).points)[0]
    print(f"rigid only: solve-direction {rigid_solve:.2f} mm, direct-direction {rigid_direct:.2f} mm\n")

    for method in methods:
        start = time.perf_counter()
        deform = mia.Deformable(reference_name=reference_name, moving_name=moving_name, roi_names=[roi_name],
                                rigid_matrix=rigid, registration_name="diagnose_" + method)
        deform.compute_registration(method=method, reference_rois=[roi_name])
        seconds = time.perf_counter() - start

        overall, inside, near_edge = folding_split(deform, mask, edge_voxels)

        solved = deform.get_display_mesh(roi_name, base_name=reference_name, image_name=moving_name, percent=100)
        direct = deform.get_display_mesh(roi_name, base_name=moving_name, image_name=reference_name, percent=100)
        solve_mm = symmetric_distance(reference_mesh.points, solved.points)[0]
        direct_mm = symmetric_distance(moving_mesh.points, direct.points)[0]

        print(f"{method}")
        print(f"  time       : {seconds:.0f} s")
        print(f"  folding    : {overall:.4%} overall, {inside:.4%} inside {roi_name}, "
              f"{near_edge:.0%} of folded voxels within {edge_voxels} voxels of the crop edge")
        print(f"  solve      : {rigid_solve:.2f} -> {solve_mm:.2f} mm")
        print(f"  direct     : {rigid_direct:.2f} -> {direct_mm:.2f} mm\n")