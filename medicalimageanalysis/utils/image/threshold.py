"""Morfeus lab
The University of Texas
MD Anderson Cancer Center
Author - Caleb O'Connor
Email - csoconnor@mdanderson.org

Description:
    Intensity thresholding on (z, y, x) image arrays.

    * `threshold`: general threshold with optional lower/upper bounds,
      restricted to one or more regions (ROI masks or voxel boxes), with
      excluded regions, connected-component filtering and hole filling.
    * `external`: older body-outline helper kept for `Image.create_external`.

Examples
--------
>>> import numpy as np
>>> from medicalimageanalysis.utils.image.threshold import threshold
>>> array = np.zeros((8, 32, 32), dtype=np.int16)
>>> array[2:6, 8:24, 8:24] = 500
>>> mask = threshold(array, lower=300)
"""

import numpy as np

from scipy import ndimage
from scipy.ndimage import binary_fill_holes
from skimage.measure import label, regionprops


def external(array, value=-250, min_volume=100, only_mask=True, less_than=False):
    """Identifies the largest connected component in a 3D array (e.g., CT/MRI volume) above or below a threshold (value),
    optionally returning its mask, centroid positions per slice, number of external components per slice, and bounding
    box. Useful for isolating external anatomy or dominant structures.

    Examples
    --------
    >>> import numpy as np
    >>> from medicalimageanalysis.utils.image.threshold import external
    >>> mask = external(np.zeros((8, 32, 32), dtype=np.int16), value=-250, only_mask=True)
    """
    if less_than:
        binary = array < value
    else:
        binary = array > value
    label_image = label(binary)
    label_regions = regionprops(label_image)
    region_areas = [region.area for region in label_regions]
    max_idx = np.argmax(region_areas)
    bounds = label_regions[max_idx].bbox
    box_image = label_regions[max_idx].image

    mask = np.zeros(array.shape)
    centroid_external = np.zeros((box_image.shape[0], 2))
    external_components = np.zeros((box_image.shape[0], 1))
    for ii in range(box_image.shape[0]):
        filled_image = binary_fill_holes(box_image[ii, :, :])
        fill_image = label(filled_image)
        fill_regions = regionprops(fill_image)
        external_components[ii] = len([region.area for region in fill_regions if region.area > min_volume])

        centroid_external[ii, :] = np.round(np.mean(np.argwhere(filled_image), axis=0))
        mask[ii + bounds[0], bounds[1]:bounds[4], bounds[2]:bounds[5]] = 1 * filled_image

    if only_mask:
        return mask
    else:
        return mask, centroid_external, external_components, bounds


def threshold(array, lower=None, upper=None, regions=None, exclude=None, per_region=False, keep=None, min_volume=0,
              spacing=None, connectivity=1, fill_holes=None):
    """
    Threshold a 3D array between `lower` and `upper`, optionally only inside one or more regions.

    Steps, in order:

    1. Voxels with lower <= value <= upper (either bound may be None).
    2. Keep only voxels inside `regions` and outside `exclude`.
    3. Drop connected components smaller than `min_volume`, then keep the
       `keep` largest.
    4. Fill holes (per axial slice or in 3D).
    5. Clip to the regions and remove `exclude` again, so filled holes
       never leave a region or cover an excluded voxel.

    With ``per_region=True`` steps 3-5 run separately inside each region
    (e.g. "largest component in each of these two boxes"); otherwise the
    regions are merged and processed once. Work is done on the bounding box
    of each region, so small regions on a large CT are fast.

    Parameters
    ----------
    array : np.ndarray
        Image in (z, y, x) order, e.g. ``image.array``.

    lower : float | None
        Lowest value kept (inclusive). None means no lower bound.

    upper : float | None
        Highest value kept (inclusive). None means no upper bound.

    regions : np.ndarray | tuple | list | None
        Where thresholding is allowed. One region or a list of regions; each
        region is either

        * a mask with the same shape as `array`: bool, binary 0/1, or uint8
          0..255 with >= 128 inside (e.g. ``roi.compute_mask()``), or
        * a voxel box ``((z0, z1), (y0, y1), (x0, x1))``, stop exclusive,
          None for an open end.

        None means the whole array.

    exclude : np.ndarray | tuple | list | None
        Regions (same forms as `regions`) that are never part of the result,
        e.g. the couch or a metal implant.

    per_region : bool
        If True, component filtering and hole filling run separately inside
        each region and the results are merged. If False, the regions are
        merged first.

    keep : int | None
        Number of largest connected components to keep. None keeps all.

    min_volume : float
        Components smaller than this are removed. In mm^3 when `spacing` is
        given, otherwise in voxels.

    spacing : tuple[float, float, float] | None
        Voxel spacing (sx, sy, sz) in mm, e.g. ``image.spacing``. Only used
        for `min_volume`.

    connectivity : int
        Neighbours that join a component: 1 = faces (6), 2 = faces + edges
        (18), 3 = faces + edges + corners (26).

    fill_holes : str | None
        None, '2d' (fill holes in each axial slice, good for body outlines)
        or '3d' (fill fully enclosed cavities only).

    Returns
    -------
    np.ndarray
        uint8 mask (z, y, x), 255 inside and 0 outside. Works directly with
        ``Roi.convert_mask``, ``mask_to_contours`` and the ROI operations.

    Raises
    ------
    ValueError
        If no bound is given, lower > upper, an option is invalid, or a
        region mask does not match the array shape.

    Examples
    --------
    Bone (>= 300 HU), whole CT:

    >>> import medicalimageanalysis as mia
    >>> from medicalimageanalysis.utils.image.threshold import threshold
    >>> image = mia.Data.image['CT 01']
    >>> image.create_roi('Bone')
    >>> image.roi['Bone'].convert_mask(threshold(image.array, lower=300, min_volume=500, spacing=image.spacing))

    Air in the lungs: below -400 HU, only inside the body outline:

    >>> body = image.roi['External'].compute_mask()
    >>> air = threshold(image.array, upper=-400, regions=body, fill_holes=None)

    Contrast-filled vessels (150-400 HU) inside the liver, without the
    tumor, keeping the largest vessel tree:

    >>> vessels = threshold(image.array, lower=150, upper=400, regions=image.roi['Liver'].compute_mask(),
    ...                     exclude=image.roi['GTV'].compute_mask(), keep=1, connectivity=3)

    Two voxel boxes, largest component in each:

    >>> boxes = [((40, 80), (100, 300), (50, 250)), ((40, 80), (100, 300), (260, 460))]
    >>> femurs = threshold(image.array, lower=200, regions=boxes, per_region=True, keep=1, fill_holes='2d')

    Body outline:

    >>> body = threshold(image.array, lower=-250, keep=1, fill_holes='2d')
    """
    array = np.asarray(array)
    if array.ndim != 3:
        raise ValueError(f"array must be 3D (z, y, x), got shape {array.shape}")
    if lower is None and upper is None:
        raise ValueError("give lower, upper or both")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError(f"lower ({lower}) is greater than upper ({upper})")
    if fill_holes not in (None, '2d', '3d'):
        raise ValueError(f"fill_holes must be None, '2d' or '3d', not {fill_holes!r}")
    if keep is not None and int(keep) < 1:
        raise ValueError(f"keep must be None or >= 1, got {keep}")
    if connectivity not in (1, 2, 3):
        raise ValueError(f"connectivity must be 1, 2 or 3, got {connectivity}")

    shape = array.shape
    voxel_volume = float(np.prod(spacing)) if spacing is not None else 1.0
    min_voxels = int(np.ceil(min_volume / voxel_volume)) if min_volume > 0 else 0
    structure = ndimage.generate_binary_structure(3, connectivity)

    region_list = _region_list(regions, shape)
    exclude_list = _region_list(exclude, shape)
    excluded = None
    if exclude_list:
        excluded = np.zeros(shape, bool)
        for crop, inside in exclude_list:
            excluded[crop] |= inside

    if region_list is None:
        groups = [(tuple(slice(0, n) for n in shape), None)]
    elif per_region:
        groups = region_list
    else:
        groups = [_merge_regions(region_list)]

    out = np.zeros(shape, np.uint8)
    for crop, inside in groups:
        if inside is not None and not inside.any():
            continue

        sub = array[crop]
        binary = np.ones(sub.shape, bool)
        if lower is not None:
            binary &= sub >= lower
        if upper is not None:
            binary &= sub <= upper

        allowed = inside
        if excluded is not None:
            allowed = ~excluded[crop] if allowed is None else allowed & ~excluded[crop]
        if allowed is not None:
            binary &= allowed

        binary = _filter_components(binary, structure, keep, min_voxels)
        if fill_holes is not None and binary.any():
            binary = _fill(binary, fill_holes)
            if allowed is not None:
                binary &= allowed

        out[crop][binary] = 255

    return out


def _box_to_crop(box, shape):
    """
    Convert a voxel box ((z0, z1), (y0, y1), (x0, x1)) to a tuple of slices clipped to `shape`.

    Parameters
    ----------
    box : tuple
        Start/stop pairs in z, y, x (stop exclusive, None for open ends).

    shape : tuple[int, int, int]
        Array shape.

    Returns
    -------
    tuple[slice, slice, slice]
        Clipped slices with explicit start and stop.
    """
    crop = []
    for (start, stop), n in zip(box, shape):
        start, stop, _ = slice(start, stop).indices(n)
        crop.append(slice(start, max(start, stop)))

    return tuple(crop)


def _fill(binary, mode):
    """
    Fill holes per axial slice ('2d') or in 3D ('3d').

    Parameters
    ----------
    binary : np.ndarray
        bool mask (z, y, x).

    mode : str
        '2d' or '3d'.

    Returns
    -------
    np.ndarray
        Filled bool mask.
    """
    if mode == '3d':
        return binary_fill_holes(binary)

    filled = binary.copy()
    for z in np.flatnonzero(binary.any(axis=(1, 2))):
        filled[z] = binary_fill_holes(binary[z])

    return filled


def _filter_components(binary, structure, keep, min_voxels):
    """
    Remove components smaller than `min_voxels`, then keep the `keep` largest.

    Parameters
    ----------
    binary : np.ndarray
        bool mask.

    structure : np.ndarray
        Connectivity structure for `scipy.ndimage.label`.

    keep : int | None
        Number of largest components to keep, None for all.

    min_voxels : int
        Smallest component size kept.

    Returns
    -------
    np.ndarray
        Filtered bool mask.
    """
    if keep is None and min_voxels <= 1:
        return binary

    labels, n = ndimage.label(binary, structure=structure)
    if n == 0:
        return binary

    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    good = sizes >= min_voxels
    if keep is not None:
        order = np.argsort(sizes)[::-1]
        order = order[good[order]][:int(keep)]
        good = np.zeros(n, bool)
        good[order] = True

    lookup = np.zeros(n + 1, bool)
    lookup[1:] = good

    return lookup[labels]


def _is_box(x):
    """
    True if `x` looks like a voxel box ((z0, z1), (y0, y1), (x0, x1)).

    Parameters
    ----------
    x : object
        Candidate region.

    Returns
    -------
    bool
        True for three start/stop pairs of ints or None.
    """
    if isinstance(x, np.ndarray) or not isinstance(x, (tuple, list)) or len(x) != 3:
        return False

    for pair in x:
        if isinstance(pair, np.ndarray) or not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return False
        for v in pair:
            if v is not None and not isinstance(v, (int, np.integer)):
                return False

    return True


def _mask_inside(mask, shape):
    """
    Convert a region mask (bool, 0/1, or uint8 0..255 with >= 128 inside) to bool.

    Parameters
    ----------
    mask : np.ndarray
        Region mask.

    shape : tuple[int, int, int]
        Expected shape.

    Returns
    -------
    np.ndarray
        bool mask.

    Raises
    ------
    ValueError
        If the shape does not match.
    """
    mask = np.asarray(mask)
    if mask.shape != tuple(shape):
        raise ValueError(f"region mask shape {mask.shape} does not match array shape {tuple(shape)}")
    if mask.dtype == bool:
        return mask
    if mask.max() > 1:
        return mask >= 128

    return mask > 0.5


def _merge_regions(region_list):
    """
    Merge (crop, inside) regions into one on their combined bounding box.

    Parameters
    ----------
    region_list : list[tuple]
        (crop, inside) pairs from `_region_list`.

    Returns
    -------
    tuple
        (crop, inside) of the merged region.
    """
    region_list = [(crop, inside) for crop, inside in region_list if inside.size]
    if not region_list:
        return tuple(slice(0, 0) for _ in range(3)), np.zeros((0, 0, 0), bool)

    starts = np.min([[s.start for s in crop] for crop, _ in region_list], axis=0)
    stops = np.max([[s.stop for s in crop] for crop, _ in region_list], axis=0)
    merged_crop = tuple(slice(int(a), int(b)) for a, b in zip(starts, stops))
    merged = np.zeros(tuple(int(b - a) for a, b in zip(starts, stops)), bool)
    for crop, inside in region_list:
        local = tuple(slice(s.start - a, s.stop - a) for s, a in zip(crop, starts))
        merged[local] |= inside

    return merged_crop, merged


def _region_list(regions, shape):
    """
    Normalize `regions` to a list of (crop, inside) pairs.

    Each mask is cropped to its bounding box so later work only touches
    the voxels near it.

    Parameters
    ----------
    regions : np.ndarray | tuple | list | None
        One region or a list of regions (masks or voxel boxes).

    shape : tuple[int, int, int]
        Array shape.

    Returns
    -------
    list[tuple] | None
        (crop slices, bool mask on the crop) per region, or None for no regions.
        An empty mask gives a zero-size crop.
    """
    if regions is None:
        return None
    if isinstance(regions, np.ndarray) or _is_box(regions):
        regions = [regions]

    out = []
    for region in regions:
        if _is_box(region):
            crop = _box_to_crop(region, shape)
            out.append((crop, np.ones(tuple(s.stop - s.start for s in crop), bool)))
            continue

        inside = _mask_inside(region, shape)
        found = ndimage.find_objects(inside.astype(np.uint8))
        if not found or found[0] is None:
            crop = tuple(slice(0, 0) for _ in shape)
        else:
            crop = found[0]
        out.append((crop, inside[crop]))

    return out