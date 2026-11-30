"""The University of Texas
MD Anderson Cancer Center
Author - Caleb O'Connor
Email - csoconnor@mdanderson.org

Description:
    Markups, planes and models: the methods of `Data` for items that belong to one image.

    * Markups of interest (``image.moi``: lines, arrows, angles, ...), planes of interest (``image.planeoi``: cut and
      reference planes) and models (``image.model``: clustered / tetrahedral meshes derived from ROIs) are never synced
      or matched to other images.
    * Their ids are unique across every image (`new_moi_id`, `new_planeoi_id`, `new_model_id`); their names only on
      their image, so a name needs the image (``image_name=``). An id alone is searched on every image.
    * `find_*`, `rename_*`, `change_*_id` and `delete_*` for each kind; `change_model_id` also updates every
      Deformable that uses the model.
    * Every public method has a private ``_*_markup`` worker that takes kind='moi', 'planeoi' or 'model'.

Structure:
    - MarkupData: methods only, inherited by `Data`.
"""

from ..registry import Registry


class MarkupData(object):
    """Markup, plane and model methods of :class:`Data`.

    Holds no state and is not used on its own: every attribute it reads is on ``Data``, and its methods
    are called through ``Data``.
    """

    # ---- Registry ----

    @classmethod
    def _change_markup_id(cls, kind, key, new_id, image_name=None):
        """Re-key a markup (kind='moi') or plane (kind='planeoi') on its image. Returns the old id, or None when new_id
        is already its id.

        Examples
        --------
        CT 01 has markups Line 1 (5521) and Line 2 (5522), MR 01 has Line 1 (5523):

        >>> from medicalimageanalysis import Data
        >>> Data._change_markup_id('moi', 5521, 6000)
        5521
        >>> Data.image['CT 01'].moi['Line 1'].id
        6000
        >>> Data._change_markup_id('moi', 6000, 6000) is None                  # already its id
        True
        >>> Data._change_markup_id('moi', 'Line 2', 5523, image_name='CT 01')  # MR 01's markup has it
        Traceback (most recent call last):
        KeyError: 'MOI id 5523 is already in use.'

        `change_model_id` also updates every Deformable that uses the model, so use the public methods.
        """
        item = cls._find_markup(kind, key, image_name)
        new_id = Registry._check_id(new_id)
        if new_id == item.id:
            return None

        if new_id in cls._markup_ids(kind):
            raise KeyError(f"{kind.upper()} id {new_id} is already in use.")

        old_id = getattr(item.image, kind).change_id(item.id, new_id)

        counter = kind + '_next_id'
        setattr(cls, counter, max(getattr(cls, counter), new_id + 1))

        return old_id

    @classmethod
    def _delete_markup(cls, kind, key, image_name=None):
        """Remove a markup / plane from its image and return it. Its id is retired: the counter never hands it out
        again.

        Examples
        --------
        CT 01 has markups Line 1 (5521) and Line 2 (5522), MR 01 has Line 1 (5523):

        >>> from medicalimageanalysis import Data
        >>> removed = Data._delete_markup('moi', 'Line 1', image_name='MR 01')
        >>> removed.id, 'Line 1' in Data.image['MR 01'].moi
        (5523, False)
        >>> Data.new_moi_id()                                                  # 5523 is retired, never reused
        5524
        """
        item = cls._find_markup(kind, key, image_name)

        return getattr(item.image, kind).remove(item.id)

    @classmethod
    def _find_markup(cls, kind, key, image_name=None):
        """The markup / plane with this id on any loaded image, or with this name (or id) on image_name.

        Names are unique per image only, so a name needs image_name.

        Examples
        --------
        CT 01 has markups Line 1 (5521) and Line 2 (5522), MR 01 has Line 1 (5523):

        >>> from medicalimageanalysis import Data
        >>> Data._find_markup('moi', 5523).image.image_name                    # an id: searched on every image
        'MR 01'
        >>> Data._find_markup('moi', 'Line 1', image_name='MR 01').id
        5523
        >>> Data._find_markup('moi', 'Line 1')                                 # two images have a 'Line 1'
        Traceback (most recent call last):
        ValueError: MOI names are only unique on one image; pass image_name= to find 'Line 1', or use its id.
        >>> Data._find_markup('moi', 9999)
        Traceback (most recent call last):
        KeyError: 'No MOI with id 9999 on any loaded image.'
        """
        if image_name is not None:
            return getattr(cls.image[image_name], kind)[key]

        if isinstance(key, str):
            raise ValueError(f"{kind.upper()} names are only unique on one image; pass image_name= to find "
                             f"{key!r}, or use its id.")

        for image in cls.image.values():
            registry = getattr(image, kind)
            if key in registry:
                return registry[key]

        raise KeyError(f"No {kind.upper()} with id {key!r} on any loaded image.")

    @classmethod
    def _markup_ids(cls, kind):
        """Ids of every markup / plane on the loaded images, image by image.

        Examples
        --------
        CT 01 has markups Line 1 (5521) and Line 2 (5522), MR 01 has Line 1 (5523):

        >>> from medicalimageanalysis import Data
        >>> Data._markup_ids('moi')
        [5521, 5522, 5523]
        >>> Data._markup_ids('planeoi')
        []
        """
        return [item_id for image in cls.image.values() for item_id in getattr(image, kind).ids()]

    @classmethod
    def _new_markup_id(cls, kind, name, item):
        """Id for a markup / plane being added to an image: the provider's (``moi_id_provider`` /
        ``planeoi_id_provider``), else the counter past every id in use. No name matching: two markups with the
        same name on different images get different ids.

        Examples
        --------
        CT 01 has markups Line 1 (5521) and Line 2 (5522), MR 01 has Line 1 (5523):

        >>> from medicalimageanalysis import Data
        >>> Data._new_markup_id('moi', 'Line 1', None)                         # no name matching: a new id
        5524

        With a provider, the database's id:

        >>> Data.moi_id_provider = lambda name, item: 7000
        >>> Data._new_markup_id('moi', 'Line 3', None)
        7000
        >>> Data.moi_id_provider = lambda name, item: 5521
        >>> Data._new_markup_id('moi', 'Line 3', None)
        Traceback (most recent call last):
        KeyError: "moi_id_provider gave id 5521 for 'Line 3', but it is already in use."
        """
        used = set(cls._markup_ids(kind))
        counter = kind + '_next_id'

        item_id = cls._provided_id(getattr(cls, kind + '_id_provider'), name, item)
        if item_id is None:
            item_id = max([getattr(cls, counter)] + [i + 1 for i in used])
        else:
            item_id = Registry._check_id(item_id)
            if item_id in used:
                raise KeyError(f"{kind}_id_provider gave id {item_id} for {name!r}, but it is already in use.")

        setattr(cls, counter, max(getattr(cls, counter), item_id + 1))

        return item_id

    @classmethod
    def _rename_markup(cls, kind, key, new_name, image_name=None):
        """Rename a markup / plane on its image (names only need to be unique there).

        Examples
        --------
        CT 01 has markups Line 1 (5521) and Line 2 (5522), MR 01 has Line 1 (5523):

        >>> from medicalimageanalysis import Data
        >>> Data._rename_markup('moi', 'Line 1', 'Tumor length', image_name='CT 01')
        >>> Data.image['CT 01'].moi['Tumor length'].id, 'Line 1' in Data.image['MR 01'].moi   # MR 01 keeps its own
        (5521, True)
        """
        item = cls._find_markup(kind, key, image_name)
        getattr(item.image, kind).rename(item.id, new_name)

    @classmethod
    def change_model_id(cls, key, new_id, image_name=None) -> None:
        """
        Give a model a new permanent id (e.g. the database's). The name is unchanged. Every Deformable that refers to
        the model is updated too.

        Parameters
        ----------
        key : int | str
            Current id, or name with `image_name`.

        new_id : int
            New id, not used by another model on any image.

        image_name : str | int, optional
            Image holding the model; needed when `key` is a name.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.change_model_id('Liver FE', 3301, image_name='CT 01')
        """
        old_id = cls._change_markup_id('model', key, new_id, image_name)
        if old_id is None:
            return
        new_id = Registry._check_id(new_id)

        for deform in cls.deformable.values():
            for side in (deform.reference, deform.moving):
                if side.model_id == old_id:
                    side.model_id = new_id

    @classmethod
    def change_moi_id(cls, key, new_id, image_name=None) -> None:
        """
        Give a markup of interest a new permanent id (e.g. the database's). The name is unchanged.

        Parameters
        ----------
        key : int | str
            Current id, or name with `image_name`.

        new_id : int
            New id, not used by another markup on any image.

        image_name : str | int, optional
            Image holding the markup; needed when `key` is a name.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.change_moi_id('Line 1', 5521, image_name='CT 01')
        >>> Data.image['CT 01'].moi['Line 1'].id
        5521
        """
        cls._change_markup_id('moi', key, new_id, image_name)

    @classmethod
    def change_planeoi_id(cls, key, new_id, image_name=None) -> None:
        """
        Give a plane of interest a new permanent id (e.g. the database's). The name is unchanged.

        Parameters
        ----------
        key : int | str
            Current id, or name with `image_name`.

        new_id : int
            New id, not used by another plane on any image.

        image_name : str | int, optional
            Image holding the plane; needed when `key` is a name.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.change_planeoi_id('Superior cut', 812, image_name='CT 01')
        """
        cls._change_markup_id('planeoi', key, new_id, image_name)

    @classmethod
    def delete_model(cls, key, image_name=None) -> None:
        """
        Remove a model from its image and retire its id. A Deformable that used it keeps its frozen copy
        (``side.model_mesh``), so the registration still works and can still be viewed.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.delete_model('Liver FE fine', image_name='CT 01')
        """
        cls._delete_markup('model', key, image_name)

    @classmethod
    def delete_moi(cls, key, image_name=None) -> None:
        """
        Remove a markup of interest from its image and retire its id.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.delete_moi(5521)
        >>> Data.delete_moi('Line 2', image_name='CT 01')
        """
        cls._delete_markup('moi', key, image_name)

    @classmethod
    def delete_planeoi(cls, key, image_name=None) -> None:
        """
        Remove a plane of interest from its image and retire its id.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.delete_planeoi('Superior cut', image_name='CT 01')
        """
        cls._delete_markup('planeoi', key, image_name)

    @classmethod
    def find_model(cls, key, image_name=None):
        """
        A model by id (searched on every loaded image), or by name / id on `image_name`. Its image is ``model.image``.

        Raises
        ------
        KeyError
            If it is not found.
        ValueError
            If `key` is a name and `image_name` is None (names are unique per image only).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> model = Data.find_model(3301)
        >>> model = Data.find_model('Liver FE', image_name='CT 01')
        """
        return cls._find_markup('model', key, image_name)

    @classmethod
    def find_moi(cls, key, image_name=None):
        """
        A markup of interest by id (searched on every loaded image), or by name / id on `image_name`.

        Its image is ``moi.image``.

        Raises
        ------
        KeyError
            If it is not found.
        ValueError
            If `key` is a name and `image_name` is None (names are unique per image only).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> moi = Data.find_moi(5521)
        >>> moi.image.image_name, moi.name
        ('CT 01', 'Line 1')
        """
        return cls._find_markup('moi', key, image_name)

    @classmethod
    def find_planeoi(cls, key, image_name=None):
        """
        A plane of interest by id (searched on every loaded image), or by name / id on `image_name`.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> plane = Data.find_planeoi(812)
        >>> plane = Data.find_planeoi('Superior cut', image_name='CT 01')
        """
        return cls._find_markup('planeoi', key, image_name)

    @classmethod
    def model_ids(cls) -> list[int]:
        """
        Permanent ids of every model on the loaded images.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.model_ids()
        [3301, 3302]
        """
        return cls._markup_ids('model')

    @classmethod
    def moi_ids(cls) -> list[int]:
        """
        Permanent ids of every markup of interest on the loaded images.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.moi_ids()
        [5521, 5522]
        """
        return cls._markup_ids('moi')

    @classmethod
    def new_model_id(cls, name=None, item=None) -> int:
        """
        Id for a new model; every image's ``model`` registry uses it as its id_source.

        ``model_id_provider(name, item)``, or the next ``model_next_id`` when there is no provider or it returns None.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.new_model_id()
        3303
        """
        return cls._new_markup_id('model', name, item)

    @classmethod
    def new_moi_id(cls, name=None, item=None) -> int:
        """
        Id for a new markup of interest; every image's ``moi`` registry uses it as its id_source.

        ``moi_id_provider(name, item)`` (e.g. the database's id), or the next ``moi_next_id`` when there is no
        provider or it returns None. Names are not matched across images.

        Raises
        ------
        KeyError
            If the provider returns an id already used by another markup.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.new_moi_id()
        5523
        """
        return cls._new_markup_id('moi', name, item)

    @classmethod
    def new_planeoi_id(cls, name=None, item=None) -> int:
        """
        Id for a new plane of interest; every image's ``planeoi`` registry uses it as its id_source.

        ``planeoi_id_provider(name, item)``, or the next ``planeoi_next_id`` when there is no provider or it
        returns None. Names are not matched across images.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.new_planeoi_id()
        813
        """
        return cls._new_markup_id('planeoi', name, item)

    @classmethod
    def planeoi_ids(cls) -> list[int]:
        """
        Permanent ids of every plane of interest on the loaded images.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.planeoi_ids()
        [812]
        """
        return cls._markup_ids('planeoi')

    @classmethod
    def rename_model(cls, key, new_name, image_name=None) -> None:
        """
        Change a model's name on its image; its id is unchanged.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_model('Model 1', 'Liver FE', image_name='CT 01')
        """
        cls._rename_markup('model', key, new_name, image_name)

    @classmethod
    def rename_moi(cls, key, new_name, image_name=None) -> None:
        """
        Change a markup's name on its image; its id is unchanged. Only that image is affected.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_moi('Line 1', 'Tumor length', image_name='CT 01')
        >>> Data.rename_moi(5521, 'Tumor length')
        """
        cls._rename_markup('moi', key, new_name, image_name)

    @classmethod
    def rename_planeoi(cls, key, new_name, image_name=None) -> None:
        """
        Change a plane's name on its image; its id is unchanged. Only that image is affected.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_planeoi('Plane 1', 'Superior cut', image_name='CT 01')
        """
        cls._rename_markup('planeoi', key, new_name, image_name)
