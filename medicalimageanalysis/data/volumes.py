"""The University of Texas
MD Anderson Cancer Center
Author - Caleb O'Connor
Email - csoconnor@mdanderson.org

Description:
    Images and doses: the methods of `Data` that work on ``Data.image`` and ``Data.dose``.

    * Image and dose ids share one counter (`new_volume_id`), so a volume id is unique across both and `volume` /
      `volume_id` are never ambiguous.
    * `volume` returns an image or dose for display code (Rigid, Deformable); registration, masks and ROI/POI matching
      use ``Data.image`` directly, so a dose is never registered, contoured on or given ROIs.
    * `rename_image` / `rename_dose` change the user name only; the id never changes. `change_volume_id` moves a volume
      to the database's id and updates every Rigid, Deformable and group match record that stores the old one.
    * Frames of reference (`frame_of`) are in registrations.py, next to the code that uses them.

Structure:
    - VolumeData: methods only, inherited by `Data`.
"""

from ..registry import Registry


class VolumeData(object):
    """Image and dose methods of :class:`Data`.

    Holds no state and is not used on its own: every attribute it reads is on ``Data``, and its methods
    are called through ``Data``.
    """

    # ---- Registry ----

    @classmethod
    def change_volume_id(cls, key, new_id) -> None:
        """
        Give an image or dose a new permanent id everywhere it is stored. The name is unchanged.

        Updates `Data.image` / `Data.dose` and every Rigid / Deformable side registered with it, including the
        'volume:<id>' stand-in frame of a volume with no Frame of Reference UID. Use it to adopt the database's id for
        an image read before the database knew it.

        Parameters
        ----------
        key : str | int
            Image / dose name or current id.

        new_id : int
            New id, not used by another image or dose.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If `key` is unknown or `new_id` is already used by an image or dose. Nothing is changed in that case.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.change_volume_id('CT 01', 88123)
        >>> Data.image[88123].image_name
        'CT 01'
        """
        old_id = cls.volume(key).id
        new_id = Registry._check_id(new_id)
        if new_id == old_id:
            return

        if new_id in cls.image or new_id in cls.dose:
            raise KeyError(f"Id {new_id} is already used by '{cls.volume_label(new_id)}'.")

        registry = cls.image if old_id in cls.image else cls.dose
        registry.change_id(old_id, new_id)

        old_frame, new_frame = f'volume:{old_id}', f'volume:{new_id}'
        for registration in cls.rigid.values() + cls.deformable.values():
            for side in (registration.reference, registration.moving):
                if side.image_id == old_id:
                    side.image_id = new_id
                if side.frame == old_frame:
                    side.frame = new_frame

        for deform in cls.deformable.values():
            deform.invalidate_display()

        for image in cls.image.values():
            for kind in cls.GROUP_KINDS:
                for group in getattr(image, kind + '_group').values():
                    if group.match is not None and group.match.get('against') == old_id:
                        group.match['against'] = new_id

    @classmethod
    def delete_image(cls, image_name) -> None:
        """
        Remove a specific image from the registry. Same as ``delete(image_name, registry='image')``.

        Parameters
        ----------
        image_name : str | int
            Name or permanent id of the image to delete.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If `image_name` does not exist in the registry.

        Examples
        --------
        Remove a single image while keeping the rest of the session:

        >>> import medicalimageanalysis as mia
        >>> from medicalimageanalysis import Data
        >>> mia.read_dicoms(folder_path='C:/Data/Patient01')
        >>> Data.image_list()
        ['CT 01', 'MR 01']
        >>> Data.delete_image('MR 01')
        >>> Data.image_list()
        ['CT 01']

        Guard against a missing name:

        >>> if 'PT 01' in Data.image:
        ...     Data.delete_image('PT 01')
        """
        cls.delete(image_name, registry='image')

    @classmethod
    def dose_list(cls) -> list[str]:
        """
        Return the names of all stored dose objects.

        Returns
        -------
        list[str]
            Dose names, in insertion order.

        Examples
        --------
        Nothing loaded:

        >>> from medicalimageanalysis import Data
        >>> Data.clear()
        >>> Data.dose_list()
        []

        After loading a plan with an RTDOSE file:

        >>> import medicalimageanalysis as mia
        >>> mia.read_dicoms(
        ...     folder_path='C:/Data/Patient01',
        ...     only_modality=['CT', 'RTDOSE'],
        ... )
        >>> Data.dose_list()
        ['Dose_0']
        """
        return cls.dose.keys()

    @classmethod
    def image_list(cls) -> list[str]:
        """
        Return the names of all currently loaded images.

        Returns
        -------
        list[str]
            Image names, in insertion order.

        Examples
        --------
        Nothing loaded:

        >>> from medicalimageanalysis import Data
        >>> Data.clear()
        >>> Data.image_list()
        []

        After loading a patient folder:

        >>> import medicalimageanalysis as mia
        >>> mia.read_dicoms(folder_path='C:/Data/Patient01')
        >>> Data.image_list()
        ['CT 01', 'MR 01']

        Loop over every loaded image:

        >>> for image_name in Data.image_list():
        ...     print(image_name, Data.image[image_name].array.shape)
        CT 01 (142, 512, 512)
        MR 01 (88, 256, 256)
        """
        return cls.image.keys()

    @classmethod
    def new_volume_id(cls, name=None, item=None) -> int:
        """
        Id for a new image or dose, used as the `id_source` of `image` and `dose`.

        Asks `volume_id_provider` first (e.g. look the series up in the database). Without one, or when it returns
        None, the next free id shared by `image` and `dose`.

        Parameters
        ----------
        name : str | None
            Name the volume is being added under.

        item : Image | Dose | None
            The volume being added (``series_uid``, ``mrn``, ``frame_ref``, ... are set).

        Returns
        -------
        int

        Raises
        ------
        KeyError
            If the provider returns an id already used by another image or dose.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.image.ids(), Data.dose.ids()
        ([1, 2], [3])
        >>> Data.new_volume_id()
        4
        """
        volume_id = cls._provided_id(cls.volume_id_provider, name, item)
        if volume_id is None:
            return max(cls.image.next_id, cls.dose.next_id)

        volume_id = Registry._check_id(volume_id)
        if volume_id in cls.image or volume_id in cls.dose:
            raise KeyError(f"volume_id_provider gave id {volume_id} for {name!r}, but it is already used by "
                           f"'{cls.volume_label(volume_id)}'.")

        return volume_id

    @classmethod
    def rename_dose(cls, key, new_name) -> None:
        """
        Change a dose's user name (``image_name`` and ``dose_name``); its id is unchanged.

        Parameters
        ----------
        key : str | int
            Current name or permanent id.

        new_name : str
            New name, unique among doses.

        Returns
        -------
        None

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_dose('Dose_0', 'Plan Sum')
        >>> Data.dose['Plan Sum'].dose_name
        'Plan Sum'
        """
        dose_id = cls.dose.get_id(key)
        cls.dose.rename(dose_id, new_name)
        cls.dose[dose_id].dose_name = new_name

    @classmethod
    def rename_image(cls, key, new_name) -> None:
        """
        Change an image's user name; its id is unchanged.

        Rigid and Deformable store image ids, so every registration keeps
        working. Only their default names (e.g. 'CT 01_MR 01'), which are
        plain labels, keep the old image name.

        Parameters
        ----------
        key : str | int
            Current name or permanent id.

        new_name : str
            New name, unique among images.

        Returns
        -------
        None

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_image('CT 01', 'Planning CT')
        >>> Data.image['Planning CT'].image_name
        'Planning CT'
        """
        cls.image.rename(key, new_name)

    @classmethod
    def volume(cls, name):
        """
        Return an image or dose by name, for anything that is only displayed or resliced.

        Looks in `image` first, then `dose`. Rigid and Deformable use this for their display paths so a dose can be
        shown through a registration. Registration, masks and ROI/POI matching keep using `image` directly, so a dose
        is never registered, contoured on or given synced ROIs.

        Image and dose ids are counted separately, so look up by name here; an id is checked against `image` first.

        Parameters
        ----------
        name : str | int
            Name (or id) in `image` or `dose`.

        Returns
        -------
        Image or Dose

        Raises
        ------
        KeyError
            If `name` is in neither registry.

        Examples
        --------
        >>> import medicalimageanalysis as mia
        >>> from medicalimageanalysis import Data
        >>> mia.read_dicoms(folder_path='C:/Data/Patient01', only_modality=['CT', 'RTDOSE'])
        >>> Data.volume('CT 01') is Data.image['CT 01']
        True
        >>> Data.volume('Dose_0') is Data.dose['Dose_0']
        True
        """
        if name in cls.image:
            return cls.image[name]
        if name in cls.dose:
            return cls.dose[name]

        raise KeyError(f"'{name}' is not in Data.image or Data.dose.")

    @classmethod
    def volume_id(cls, key):
        """
        Permanent id of an image or dose from whatever the user passed.

        This is the one place user input becomes an id: Rigid, Deformable and Dose call it at their entry points and
        work with ids from then on. A name must be loaded; an id is passed through even when its volume is not loaded
        (e.g. a registration restored before its images).

        Parameters
        ----------
        key : str | int | None
            Volume name or permanent id. None stays None.

        Returns
        -------
        int | None

        Raises
        ------
        KeyError
            If `key` is a name that is in neither `image` nor `dose`.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.volume_id('CT 01')
        1
        >>> Data.volume_id(1)
        1
        """
        if key is None:
            return None

        if isinstance(key, str):
            return cls.volume(key).id

        return Registry._check_id(key)

    @classmethod
    def volume_label(cls, key) -> str:
        """
        Current user name of an image or dose for messages and default names, or 'id <n>' when it is not loaded.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.volume_label(1)
        'CT 01'
        >>> Data.volume_label(99)
        'id 99'
        """
        try:
            return cls.volume(key).image_name
        except (KeyError, TypeError):
            return str(key) if isinstance(key, str) else f'id {key}'
