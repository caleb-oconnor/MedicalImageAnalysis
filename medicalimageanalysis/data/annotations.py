"""The University of Texas
MD Anderson Cancer Center
Author - Caleb O'Connor
Email - csoconnor@mdanderson.org

Description:
    ROIs and POIs: the methods of `Data` that keep one id per name on every image.

    * ROIs and POIs only exist on images, so the images are the only record of them; nothing is kept for a name no
      image has. A name already on any image keeps that id ('Liver' is the same id on the CT and the MR): `new_roi_id`,
      `get_roi_id`, `get_roi_name`, `roi_ids`, `roi_list` (and the same for POIs).
    * `match_rois` / `match_pois` give every image an entry for every ROI/POI. Color and visibility stay per image; a
      newly added empty one copies them, and its group, from another image.
    * `rename_roi` / `rename_poi` rename on every image at once (and, for the main ROI of a composite, the composite
      and its parts named after it). `change_roi_id` / `change_poi_id` re-key every place the id is stored.
      `delete_roi` / `delete_poi` remove it from every image and retire the id.
    * Every public method has a private ``_*_annotation`` worker that takes kind='roi' or 'poi'.

Structure:
    - AnnotationData: methods only, inherited by `Data`.
"""

from ..registry import Registry


class AnnotationData(object):
    """ROI and POI methods of :class:`Data`.

    Holds no state and is not used on its own: every attribute it reads is on ``Data``, and its methods
    are called through ``Data``.
    """

    # ---- Registry ----

    @classmethod
    def _annotation_name(cls, kind, key):
        """Current name of an ROI/POI (name or id) on the loaded images; KeyError when no image has it.

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> Data._annotation_name('roi', 1)
        'Liver'
        >>> Data._annotation_name('roi', 'Liver')                 # a name gives itself back
        'Liver'
        >>> Data._annotation_name('poi', 99)
        Traceback (most recent call last):
        KeyError: 'No POI 99 on any loaded image.'
        """
        for image in cls.image.values():
            registry = getattr(image, kind)
            if key in registry:
                return registry.get_name(key)

        raise KeyError(f"No {kind.upper()} {key!r} on any loaded image.")

    @classmethod
    def _annotation_pairs(cls, kind):
        """(id, name) of every ROI (kind='roi') or POI (kind='poi') on the loaded images, in first-seen order, each id
        once. The images are the only record: nothing is kept for a name no image has.

        Images are read in load order; an ROI already found on an earlier image (same id) is skipped, so each appears
        once however many images have it. Used by `roi_list` / `roi_ids` (names / ids only) and by
        `_new_annotation_id` (ids in use).

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3), CT 02 has GTV (2):

        >>> from medicalimageanalysis import Data
        >>> Data._annotation_pairs('roi')
        [(1, 'Liver'), (2, 'GTV'), (3, 'Spleen')]

        After deleting MR 01, the only image with Spleen, Spleen is gone too (nothing else stored it):

        >>> Data.delete_image('MR 01')
        >>> Data._annotation_pairs('roi')
        [(1, 'Liver'), (2, 'GTV')]
        """
        pairs = []
        seen = set()
        for image in cls.image.values():
            registry = getattr(image, kind)
            for annotation_id, name in zip(registry.ids(), registry.keys()):
                if annotation_id not in seen:
                    seen.add(annotation_id)
                    pairs.append((annotation_id, name))

        return pairs

    @classmethod
    def _change_annotation_id(cls, kind, key, new_id):
        """Re-key an ROI/POI on every image. Returns the old id, or None when new_id is already its id.

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> Data._change_annotation_id('roi', 'Liver', 1042)      # on CT 01 and MR 01
        1
        >>> Data.image['MR 01'].roi['Liver'].id
        1042
        >>> Data._change_annotation_id('roi', 'Liver', 1042)      # already its id: returns None
        >>> Data._change_annotation_id('roi', 'Liver', 2)
        Traceback (most recent call last):
        KeyError: "ROI id 2 is already used by 'GTV'."

        Only the image registries change; `change_roi_id` also updates every Rigid, Deformable, Model and group
        record that stores the old id, so use that one.
        """
        old_id = cls._resolve_annotation(kind, key)
        new_id = Registry._check_id(new_id)
        if new_id == old_id:
            return None

        if cls._has_annotation(kind, new_id):
            raise KeyError(f"{kind.upper()} id {new_id} is already used by "
                           f"{cls._annotation_name(kind, new_id)!r}.")

        for image in cls.image.values():
            registry = getattr(image, kind)
            if old_id in registry:
                registry.change_id(old_id, new_id)

        counter = kind + '_next_id'
        setattr(cls, counter, max(getattr(cls, counter), new_id + 1))

        return old_id

    @classmethod
    def _check_annotations(cls, kind):
        """Raise ValueError if one ROI/POI name has two ids across the images, or one id two names.

        Can only happen when ids were set by hand past `Data` (e.g. ``image.roi.add(..., item_id=...)``) or saved
        images disagree; the loaders and every `Data` method keep one id per name.

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> Data._check_annotations('roi')                        # one id per name: nothing happens

        An id set by hand past `Data` gives 'Liver' a second id on CT 02:

        >>> from medicalimageanalysis.structure.roi import Roi
        >>> Data.image['CT 02'].roi.add(Roi(Data.image['CT 02'], name='Liver'), 'Liver', item_id=7)
        >>> Data._check_annotations('roi')
        Traceback (most recent call last):
        ValueError: ROI ids disagree between images: 'Liver' has ids [1, 7]. Fix with Data.change_roi_id or ...
        """
        ids_of_name = {}
        names_of_id = {}
        for image in cls.image.values():
            registry = getattr(image, kind)
            for annotation_id, name in zip(registry.ids(), registry.keys()):
                ids_of_name.setdefault(name, set()).add(annotation_id)
                names_of_id.setdefault(annotation_id, set()).add(name)

        problems = [f"{name!r} has ids {sorted(ids)}" for name, ids in ids_of_name.items() if len(ids) > 1]
        problems += [f"id {annotation_id} is named {sorted(names)}" for annotation_id, names in names_of_id.items()
                     if len(names) > 1]
        if problems:
            raise ValueError(f"{kind.upper()} ids disagree between images: " + "; ".join(problems) +
                             f". Fix with Data.change_{kind}_id or Data.rename_{kind} on the image that is wrong.")

    @classmethod
    def _delete_annotation(cls, kind, key):
        """Remove an ROI/POI from every image. Its id is retired: the counter never hands it out again.

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> Data._delete_annotation('roi', 'Liver')               # from CT 01 and MR 01
        1
        >>> Data.has_roi('Liver')
        False
        >>> Data.new_roi_id('Liver')                              # id 1 is retired: a new Liver gets a new id
        4

        `delete_roi` also turns a composite whose main ROI this was back into a folder, so use that one.
        """
        annotation_id = cls._resolve_annotation(kind, key)
        for image in cls.image.values():
            registry = getattr(image, kind)
            if annotation_id in registry:
                registry.remove(annotation_id)

        return annotation_id

    @classmethod
    def _has_annotation(cls, kind, key):
        """True when some loaded image has the ROI/POI (name or id).

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> Data._has_annotation('roi', 'Spleen'), Data._has_annotation('roi', 3)    # only MR 01 has it
        (True, True)
        >>> Data._has_annotation('poi', 'Spleen')
        False
        """
        return any(key in getattr(image, kind) for image in cls.image.values())

    @classmethod
    def _match_annotations(cls, kind):
        """Give every image an entry for every ROI/POI on any image, under the same id (see match_rois).

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> list(Data.image['CT 01'].roi.keys()), list(Data.image['MR 01'].roi.keys())
        (['Liver', 'GTV'], ['Liver', 'Spleen'])
        >>> Data._match_annotations('roi')
        >>> list(Data.image['CT 01'].roi.keys()), list(Data.image['MR 01'].roi.keys())
        (['Liver', 'GTV', 'Spleen'], ['Liver', 'Spleen', 'GTV'])
        >>> spleen = Data.image['CT 01'].roi['Spleen']             # an empty entry: same id, MR 01's color
        >>> spleen.id, spleen.color == Data.image['MR 01'].roi['Spleen'].color
        (3, True)
        """
        cls._check_annotations(kind)
        images = cls.image.values()

        cls.match_groups()

        for annotation_id, name in cls._annotation_pairs(kind):
            color, visible, group_id = None, False, None
            for image in images:
                annotation = getattr(image, kind).get(annotation_id)
                if annotation is None:
                    continue
                if color is None and annotation.color is not None:
                    color, visible = annotation.color, annotation.visible
                if group_id is None:
                    group_id = getattr(annotation, 'group_id', None)

            if color is None:
                color = [128, 128, 128]

            for image in images:
                if annotation_id not in getattr(image, kind):
                    if kind == 'roi':
                        image.add_roi(roi_name=name, color=color, visible=visible, match=False)
                    else:
                        image.add_poi(poi_name=name, color=color, visible=visible, match=False)
                    getattr(image, kind)[annotation_id].group_id = group_id

    @classmethod
    def _new_annotation_id(cls, kind, name):
        """Id for an ROI/POI name being added to an image.

        A name already on a loaded image keeps that id. A new name asks the provider (``roi_id_provider`` /
        ``poi_id_provider``); if there is none or it returns None, the counter (``roi_next_id`` / ``poi_next_id``)
        gives a number past every id in use. The counter never goes down, so a number is not handed out twice in a
        session.

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> Data._new_annotation_id('roi', 'Liver')               # already on an image: its id
        1
        >>> Data._new_annotation_id('roi', 'Kidney')              # new name, no provider: past every id in use
        4

        With a provider, a new name gets the database's id:

        >>> Data.roi_id_provider = lambda name, item: 1501 if name == 'Kidney' else None
        >>> Data._new_annotation_id('roi', 'Kidney')
        1501

        Nothing is added: an image's ``roi`` registry calls this (through `new_roi_id`) when an ROI is added.
        """
        for image in cls.image.values():
            registry = getattr(image, kind)
            if name in registry:
                return registry.get_id(name)

        used = {annotation_id for annotation_id, _ in cls._annotation_pairs(kind)}
        counter = kind + '_next_id'

        annotation_id = cls._provided_id(getattr(cls, kind + '_id_provider'), name, None)
        if annotation_id is None:
            annotation_id = max([getattr(cls, counter)] + [i + 1 for i in used])
        else:
            annotation_id = Registry._check_id(annotation_id)
            if annotation_id in used:
                raise KeyError(f"{kind}_id_provider gave id {annotation_id} for {name!r}, but it is already used by "
                               f"{cls._annotation_name(kind, annotation_id)!r}.")

        setattr(cls, counter, max(getattr(cls, counter), annotation_id + 1))

        return annotation_id

    @classmethod
    def _rename_annotation(cls, kind, key, new_name):
        """Rename an ROI/POI on every image that has it; checked before anything changes.

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> Data._rename_annotation('roi', 'Spleen', 'Spleen_Whole')     # on MR 01, the only image with it
        >>> Data.image['MR 01'].roi['Spleen_Whole'].id
        3
        >>> Data._rename_annotation('roi', 'GTV', 'Liver')
        Traceback (most recent call last):
        KeyError: "ROI name 'Liver' is already in use."

        `rename_roi` also renames a composite and its parts named after the ROI, so use that one.
        """
        annotation_id = cls._resolve_annotation(kind, key)
        new_name = Registry._check_name(new_name)

        if cls._has_annotation(kind, new_name) and cls._resolve_annotation(kind, new_name) != annotation_id:
            raise KeyError(f"{kind.upper()} name {new_name!r} is already in use.")

        for image in cls.image.values():
            registry = getattr(image, kind)
            if annotation_id in registry:
                registry.rename(annotation_id, new_name)

    @classmethod
    def _resolve_annotation(cls, kind, key):
        """Id of an ROI/POI (name or id) on the loaded images; KeyError when no image has it.

        Examples
        --------
        CT 01 has Liver (1) and GTV (2), MR 01 has Liver (1) and Spleen (3):

        >>> from medicalimageanalysis import Data
        >>> Data._resolve_annotation('roi', 'GTV')
        2
        >>> Data._resolve_annotation('roi', 2)                    # an id gives itself back when an image has it
        2
        >>> Data._resolve_annotation('roi', 'Kidney')
        Traceback (most recent call last):
        KeyError: "No ROI 'Kidney' on any loaded image."
        """
        for image in cls.image.values():
            registry = getattr(image, kind)
            if key in registry:
                return registry.get_id(key)

        raise KeyError(f"No {kind.upper()} {key!r} on any loaded image.")

    @classmethod
    def change_poi_id(cls, key, new_id) -> None:
        """
        Give a POI a new permanent id everywhere it is stored. The name is unchanged.

        Updates every image's POI. Use it to adopt the database's id for a POI made before the database knew it.

        Parameters
        ----------
        key : str | int
            POI name or current id.

        new_id : int
            New id, not used by another POI.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If no image has `key`, or `new_id` is used by another POI. Nothing is changed in that case.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.change_poi_id('Iso', 230)
        >>> Data.image['CT 01'].poi['Iso'].id
        230
        """
        old_id = cls._change_annotation_id('poi', key, new_id)
        if old_id is None:
            return
        new_id = Registry._check_id(new_id)

        for image in cls.image.values():
            for group in image.poi_group.values():
                if group.match is not None:
                    group.match['members'] = [[new_id if m == old_id else m, k] for m, k in group.match['members']]

    @classmethod
    def change_roi_id(cls, key, new_id) -> None:
        """
        Give an ROI a new permanent id everywhere it is stored. The name is unchanged.

        Updates every image's ROI, every Rigid's ROI pairs, every Deformable's guiding ROIs and warped meshes, every
        Model's source ROIs and every composite group it is the main ROI of. Use it to adopt the database's id for an ROI made before the database knew it.

        Parameters
        ----------
        key : str | int
            ROI name or current id.

        new_id : int
            New id, not used by another ROI.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If no image has `key`, or `new_id` is used by another ROI. Nothing is changed in that case.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.change_roi_id('Liver', 1042)
        >>> Data.image['CT 01'].roi['Liver'].id
        1042
        """
        old_id = cls._change_annotation_id('roi', key, new_id)
        if old_id is None:
            return
        new_id = Registry._check_id(new_id)

        for rigid in cls.rigid.values():
            for side in (rigid.reference, rigid.moving):
                side.rois = [new_id if roi_id == old_id else roi_id for roi_id in side.rois]

        for deform in cls.deformable.values():
            if deform.roi_ids is not None:
                deform.roi_ids = [new_id if roi_id == old_id else roi_id for roi_id in deform.roi_ids]
            if old_id in deform.roi:
                deform.roi = {(new_id if k == old_id else k): v for k, v in deform.roi.items()}
            deform.invalidate_display()

        for image in cls.image.values():
            for model in image.model.values():
                model.roi_ids = [new_id if roi_id == old_id else roi_id for roi_id in model.roi_ids]
                model.cavity_ids = [new_id if roi_id == old_id else roi_id for roi_id in model.cavity_ids]
            for group in image.roi_group.values():
                if group.main_id == old_id:
                    group.main_id = new_id
                if group.match is not None:
                    group.match['members'] = [[new_id if m == old_id else m, k] for m, k in group.match['members']]
                    if group.match.get('main') is not None and group.match['main'][0] == old_id:
                        group.match['main'][0] = new_id

    @classmethod
    def delete_poi(cls, key) -> None:
        """
        Remove a POI from every image and retire its id.

        Parameters
        ----------
        key : str | int
            POI name or permanent id.

        Returns
        -------
        None

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.delete_poi('Iso')
        >>> Data.has_poi('Iso')
        False
        """
        cls._delete_annotation('poi', key)

    @classmethod
    def delete_roi(cls, key) -> None:
        """
        Remove an ROI from every image and retire its id.

        Parameters
        ----------
        key : str | int
            ROI name or permanent id.

        Returns
        -------
        None

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.delete_roi('Liver')
        >>> Data.has_roi('Liver')
        False
        """
        roi_id = cls._delete_annotation('roi', key)

        for image in cls.image.values():                    # a composite whose main ROI is gone is a folder
            for group in image.roi_group.values():
                if group.main_id == roi_id:
                    group.main_id = None

    @classmethod
    def get_poi_id(cls, key) -> int:
        """
        Permanent id of a POI (name or id) on the loaded images.

        Raises
        ------
        KeyError
            If no loaded image has it.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.get_poi_id('Iso')
        230
        """
        return cls._resolve_annotation('poi', key)

    @classmethod
    def get_poi_name(cls, key) -> str:
        """
        Current name of a POI (id or name) on the loaded images.

        Raises
        ------
        KeyError
            If no loaded image has it.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.get_poi_name(230)
        'Iso'
        """
        return cls._annotation_name('poi', key)

    @classmethod
    def get_roi_id(cls, key) -> int:
        """
        Permanent id of an ROI (name or id) on the loaded images.

        Raises
        ------
        KeyError
            If no loaded image has it.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.get_roi_id('Liver')
        1042
        """
        return cls._resolve_annotation('roi', key)

    @classmethod
    def get_roi_name(cls, key) -> str:
        """
        Current name of an ROI (id or name) on the loaded images.

        Raises
        ------
        KeyError
            If no loaded image has it.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.get_roi_name(1042)
        'Liver'
        """
        return cls._annotation_name('roi', key)

    @classmethod
    def has_poi(cls, key) -> bool:
        """
        True when some loaded image has the POI (name or id).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.has_poi('Iso'), Data.has_poi(230)
        (True, True)
        """
        return cls._has_annotation('poi', key)

    @classmethod
    def has_roi(cls, key) -> bool:
        """
        True when some loaded image has the ROI (name or id).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.has_roi('Liver'), Data.has_roi(1042)
        (True, True)
        """
        return cls._has_annotation('roi', key)

    @classmethod
    def match_pois(cls) -> None:
        """
        Synchronize POI definitions across all loaded images.

        Gives every image an entry for every POI found on any image, under the same permanent id. Existing POIs
        keep their own color and visibility; a copy added to an image takes the color/visibility of the first image
        where the POI has a color, else grey [128, 128, 128] and hidden, and the POI's group. Groups are matched
        first (`match_groups`).

        Raises
        ------
        ValueError
            If one POI name has different ids on different images (or one id different names). Fix with
            `change_poi_id` or `rename_poi` first.

        Returns
        -------
        None

        Examples
        --------
        >>> import medicalimageanalysis as mia
        >>> from medicalimageanalysis import Data
        >>> mia.read_dicoms(folder_path='C:/Data/Patient01')
        >>> list(Data.image['MR 01'].poi.keys())
        []
        >>> Data.match_pois()
        >>> Data.image['MR 01'].poi['Iso'].id == Data.image['CT 01'].poi['Iso'].id
        True
        """
        cls._match_annotations('poi')

    @classmethod
    def match_rois(cls) -> None:
        """
        Synchronize ROI definitions across all loaded images.

        Gives every image an entry for every ROI found on any image, under the same permanent id. Existing ROIs
        keep their own color and visibility; a copy added to an image takes the color/visibility of the first image
        where the ROI has a color, else grey [128, 128, 128] and hidden, and the ROI's group. Groups are matched
        first (`match_groups`).

        Raises
        ------
        ValueError
            If one ROI name has different ids on different images (or one id different names). Fix with
            `change_roi_id` or `rename_roi` first.

        Returns
        -------
        None

        Examples
        --------
        >>> import medicalimageanalysis as mia
        >>> from medicalimageanalysis import Data
        >>> mia.read_dicoms(folder_path='C:/Data/Patient01')
        >>> list(Data.image['MR 01'].roi.keys())
        []
        >>> Data.match_rois()
        >>> Data.image['MR 01'].roi['Liver'].id == Data.image['CT 01'].roi['Liver'].id
        True
        """
        cls._match_annotations('roi')

    @classmethod
    def new_poi_id(cls, name) -> int:
        """
        Id for a POI name being added to an image; every image's ``poi`` registry uses it as its id_source.

        A name already on a loaded image keeps that id, so a name has one id on every image. A new name gets
        ``poi_id_provider(name, None)`` (e.g. the database's id), or the next ``poi_next_id`` when there is no
        provider or it returns None.

        Parameters
        ----------
        name : str
            POI name.

        Returns
        -------
        int

        Raises
        ------
        KeyError
            If the provider returns an id already used by another POI.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.new_poi_id('Iso')        # already on an image
        230
        """
        return cls._new_annotation_id('poi', name)

    @classmethod
    def new_roi_id(cls, name) -> int:
        """
        Id for an ROI name being added to an image; every image's ``roi`` registry uses it as its id_source.

        A name already on a loaded image keeps that id, so a name has one id on every image. A new name gets
        ``roi_id_provider(name, None)`` (e.g. the database's id), or the next ``roi_next_id`` when there is no
        provider or it returns None.

        Parameters
        ----------
        name : str
            ROI name.

        Returns
        -------
        int

        Raises
        ------
        KeyError
            If the provider returns an id already used by another ROI.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.new_roi_id('Liver')        # already on an image
        1042
        """
        return cls._new_annotation_id('roi', name)

    @classmethod
    def poi_ids(cls) -> list[int]:
        """
        Permanent ids of every POI on the loaded images, in the same order as `poi_list`.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> list(zip(Data.poi_ids(), Data.poi_list()))
        [(230, 'Iso')]
        """
        return [annotation_id for annotation_id, _ in cls._annotation_pairs('poi')]

    @classmethod
    def poi_list(cls) -> list[str]:
        """
        Unique POI names across all loaded images, in the order they are first found.

        Returns
        -------
        list[str]

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.clear()
        >>> Data.poi_list()
        []
        """
        return [name for _, name in cls._annotation_pairs('poi')]

    @classmethod
    def rename_poi(cls, key, new_name) -> None:
        """
        Change a POI's user name on every image; its id is unchanged.

        Always rename here rather than through one image's ``poi`` registry, or the images would disagree.

        Parameters
        ----------
        key : str | int
            Current name or permanent id.

        new_name : str
            New name, not used by another POI.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If no image has `key`, or `new_name` belongs to another POI. Nothing is renamed in that case.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_poi('Iso', 'Isocenter')
        >>> Data.image['CT 01'].poi['Isocenter'].id
        230
        """
        cls._rename_annotation('poi', key, new_name)

    @classmethod
    def rename_roi(cls, key, new_name) -> None:
        """
        Change an ROI's user name on every image; its id is unchanged.

        Always rename here rather than through one image's ``roi`` registry, or the images would disagree.

        Parameters
        ----------
        key : str | int
            Current name or permanent id.

        new_name : str
            New name, not used by another ROI.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If no image has `key`, or `new_name` belongs to another ROI. Nothing is renamed in that case.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_roi('Liver', 'Liver_Whole')
        >>> Data.image['CT 01'].roi['Liver_Whole'].id
        1042

        Renaming the main ROI of a composite renames what was named after it, and nothing the user named: the
        composite when it still has the ROI's old name, and the parts still named '<old name>_<n>':

        >>> Data.rename_roi('GTV', 'Tumor')            # 'Liver/GTV' -> 'Liver/Tumor', GTV_1 -> Tumor_1, ...
        """
        roi_id = cls._resolve_annotation('roi', key)
        old_name = cls.get_roi_name(roi_id)
        new_name = Registry._check_name(new_name)
        if new_name == old_name:
            return
        if cls.has_roi(new_name) and cls.get_roi_id(new_name) != roi_id:
            raise KeyError(f"ROI name {new_name!r} is already in use.")

        # everything named after the ROI, checked before anything is renamed
        groups, parts = {}, []
        for group in cls._group_templates('roi').values():
            if group.main_id != roi_id:
                continue
            if group.name == old_name:
                groups[group.id] = new_name
            for member_id in cls.group_members('roi', group.id, include_children=False):
                suffix = cls.get_roi_name(member_id)[len(old_name) + 1:]
                if cls.get_roi_name(member_id).startswith(old_name + '_') and suffix.isdigit():
                    parts.append((member_id, f'{new_name}_{suffix}'))

        targets = [name for _, name in parts]
        for member_id, name in parts:
            if targets.count(name) > 1 or (cls.has_roi(name) and cls.get_roi_id(name) != member_id):
                raise KeyError(f"Renaming part {cls.get_roi_name(member_id)!r} to {name!r} would clash with an "
                               f"existing ROI; rename it first.")

        if groups:
            cls._apply_group_paths('roi', names=groups)          # raises on a sibling clash before any change
        cls._rename_annotation('roi', roi_id, new_name)
        for member_id, name in parts:
            cls._rename_annotation('roi', member_id, name)

    @classmethod
    def roi_ids(cls) -> list[int]:
        """
        Permanent ids of every ROI on the loaded images, in the same order as `roi_list`.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> list(zip(Data.roi_ids(), Data.roi_list()))
        [(1042, 'Liver')]
        """
        return [annotation_id for annotation_id, _ in cls._annotation_pairs('roi')]

    @classmethod
    def roi_list(cls) -> list[str]:
        """
        Unique ROI names across all loaded images, in the order they are first found.

        Returns
        -------
        list[str]

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.clear()
        >>> Data.roi_list()
        []
        """
        return [name for _, name in cls._annotation_pairs('roi')]
