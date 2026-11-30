"""Top-level package exports for :mod:`medicalimageanalysis`.

This package exposes the primary file-reading entry points, reader classes,
registration structures, and utility helpers used throughout the project.

Notes
-----
Importing this package builds the global registry once (``Data.clear()`` runs when
:mod:`medicalimageanalysis.data` is first imported), so ``Data.image`` and the other
registries are available immediately. ``Data`` is never instantiated: all its state and
methods are class-level.

Examples
--------
>>> import medicalimageanalysis as mia
>>> files = mia.file_parser(folder_path='C:/Data/Patient01')
>>> mia.read_dicoms(file_list=files['Dicom'])
"""

from .reader import file_parser, read_3mf, read_dicoms, read_mhd

from .read import DicomReader, MhdReader, StlReader, ThreeMfReader, VtkReader
from .structure import Rigid, Deformable
from .utils import *

from .data import Data
