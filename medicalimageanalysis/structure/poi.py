"""Point-of-interest data model.

This module defines a lightweight container for named landmark points that are
associated with an :class:`medicalimageanalysis.structure.image.Image`.

Examples
--------
>>> import medicalimageanalysis as mia
>>> mia.read_mhd(file='C:/Data/scan.mhd', modality='CT')
>>> image = mia.Data.image[mia.Data.image_list()[0]]
"""

import copy
import numpy as np


class Poi(object):
    """Represent a named point of interest attached to an image.

    Attributes
    ----------
    id : int | None
        Permanent POI id, written by the image's POI registry. The same POI has the same id on every image.

    group_id : int | None
        POI group the POI is in (``image.poi_group``), the same on every image. None = ungrouped. Set it with
        ``Data.set_group('poi', ...)``.

    Examples
    --------
    >>> import medicalimageanalysis as mia
    >>> image = mia.Data.image[mia.Data.image_list()[0]]
    >>> poi = image.poi['Isocenter']
    """

    NORMAL_INDEX = {'Axial': 2, 'Sagittal': 0, 'Coronal': 1}

    def __init__(self, image, position=None, name=None, color=None, visible=None, filepaths=None):
        """Create a POI using world coordinates and optional display metadata.

        Examples
        --------
        >>> obj = Poi(...)
        >>> obj.__init__(...)
        """
        self.image = image

        self.id = None
        self.name = name
        self.visible = visible
        self.color = color
        self.filepaths = filepaths

        self.group_id = None

        self.point_position = position
        self.point_pixel = None

    def _tolerance(self, normal):
        """Half the voxel thickness along a unit view normal, in mm.

        With this tolerance a POI shows on its nearest slice in any orientation, even when it does not
        lie on a voxel centre.
        """
        spacing = np.asarray(self.image.spacing, dtype=float)
        axes = np.asarray(self.image.matrix, dtype=float)[:3, :3]
        return 0.5 * float(np.sum(spacing * np.abs(axes @ normal)))

    def compute_display(self, grid, tolerance=None):
        """Return the POI projected onto a view grid, or None when it is off the slice.

        Parameters
        ----------
        grid : dict
            View grid from ``image.display.get_grid(...)`` with keys ``origin``, ``x_axis``,
            ``y_axis``, ``normal``, ``sx`` and ``sy``.
        tolerance : float, optional
            Largest distance from the slice plane in mm. None uses half the voxel thickness along
            the view normal.

        Returns
        -------
        dict or None
            ``{'pixel': ndarray (col, row), 'distance': float}``. ``distance`` is signed: positive
            means the POI is on the ``normal`` side of the slice.

        Examples
        --------
        >>> poi = Data.image['CT 01'].poi['Apex']
        >>> grid = {'origin': [0.0, 0.0, 30.0], 'x_axis': [1.0, 0.0, 0.0], 'y_axis': [0.0, 1.0, 0.0],
        ...         'normal': [0.0, 0.0, 1.0], 'sx': 0.5, 'sy': 0.5}
        >>> poi.update_position([10.0, 20.0, 31.0])
        >>> poi.compute_display(grid, tolerance=1.5)
        {'pixel': array([20., 40.]), 'distance': 1.0}
        >>> poi.compute_display(grid, tolerance=0.5) is None
        True
        """
        if self.point_position is None:
            return None

        normal = np.asarray(grid['normal'], dtype=float)
        normal_norm = np.linalg.norm(normal)
        if normal_norm < 1e-12:
            return None
        normal = normal / normal_norm

        tol = self._tolerance(normal) if tolerance is None else float(tolerance)
        distance = float(np.dot(self.point_position - np.asarray(grid['origin'], dtype=float), normal))
        if abs(distance) > tol:
            return None

        return {'pixel': self.project_to_grid(grid), 'distance': distance}

    def project_to_grid(self, grid):
        """Return the POI projected onto a grid as a float (col, row), or None if it has no position.

        The result is in grid units measured from ``grid['origin']``, so ``(0, 0)`` is the origin
        itself. ``x_axis`` and ``y_axis`` are assumed to be unit vectors.

        Examples
        --------
        >>> grid = {'origin': [0.0, 0.0, 30.0], 'x_axis': [1.0, 0.0, 0.0], 'y_axis': [0.0, 1.0, 0.0],
        ...         'normal': [0.0, 0.0, 1.0], 'sx': 0.5, 'sy': 0.5}
        >>> poi.update_position([10.0, 20.0, 30.0])
        >>> poi.project_to_grid(grid)
        array([20., 40.])
        """
        if self.point_position is None:
            return None

        delta = self.point_position - np.asarray(grid['origin'], dtype=float)
        return np.asarray([delta.dot(np.asarray(grid['x_axis'], dtype=float)) / float(grid['sx']),
                           delta.dot(np.asarray(grid['y_axis'], dtype=float)) / float(grid['sy'])],
                          dtype=float)

    def update_position(self, position):
        """Replace the POI world position and refresh its cached image pixel coordinate.

        Parameters
        ----------
        position : array_like, shape (3,) or None
            New world position in mm. None clears the POI.

        Raises
        ------
        ValueError
            If ``position`` contains NaN or inf.

        Examples
        --------
        >>> poi.update_position([10.0, 20.0, 31.0])
        >>> poi.point_position
        array([10., 20., 31.])
        >>> poi.update_position(None)
        >>> poi.point_position is None
        True
        """
        if position is None:
            self.point_position = None
            self.point_pixel = None
            return

        point = np.asarray(position, dtype=float).reshape(3)
        if not np.all(np.isfinite(point)):
            raise ValueError("POI position must be finite.")

        self.point_position = point