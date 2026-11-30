"""The University of Texas
MD Anderson Cancer Center
Author - Caleb O'Connor
Email - csoconnor@mdanderson.org

Description:
    Groups: the methods of `Data` for the group tree and its members.

    * Named, nested sets of one kind of item ('Liver' > 'Vessels', 'Liver' > 'GTV' > GTV_1 ... GTV_n). Each image has
      one container per kind (``image.roi_group``, ``poi_group``, ``moi_group``, ``planeoi_group``, ``model_group``)
      and, like ROIs, every group exists on every image (`match_groups`), under the same id and path.
    * A group is an overlay: members stay normal items and only carry ``item.group_id``, so code that ignores groups is
      unaffected. Groups are looked up by path ('Liver/GTV') or id.
    * A folder group organizes; a composite (ROIs only, `set_group_main`) names the main ROI its members are parts of.
    * Tree: `add_group`, `rename_group`, `set_group_parent`, `delete_group`, `change_group_id`, `group_list`,
      `group_descendants`. Membership: `set_group`, `group_members`, `ungrouped_members`. Method: `set_group_method`.
    * Every change to names or parents goes through `_apply_group_paths`, which checks every resulting path before
      anything changes.
    * Match records and status are in group_status.py.

Structure:
    - GroupData: methods only, inherited by `Data`.
"""

from ..registry import Registry


class GroupData(object):
    """Group tree and membership methods of :class:`Data`.

    Holds no state and is not used on its own: every attribute it reads is on ``Data``, and its methods
    are called through ``Data``.
    """

    # ---- Group ----

    @classmethod
    def _apply_group_paths(cls, kind, names=None, parents=None, remove=None):
        """Change group names (id -> name) and parents (id -> parent id) on every image and re-key every path that
        changes; groups in remove are dropped. Every resulting path is checked (unique, no cycle, parent exists)
        before anything changes.

        Examples
        --------
        ROI groups 'Liver' (1), 'Liver/Vessels' (2) and 'Liver/GTV' (3, composite of GTV) on CT 01 and MR 01;
        GTV_1 and GTV_2 are in 'Liver/GTV', Portal vein in 'Liver/Vessels', Spleen in no group:

        >>> from medicalimageanalysis import Data
        >>> Data._apply_group_paths('roi', names={2: 'Vasculature'})            # rename
        >>> Data.group_list('roi')
        ['Liver', 'Liver/Vasculature', 'Liver/GTV']
        >>> Data._apply_group_paths('roi', parents={3: None})                  # move 'Liver/GTV' to the top
        >>> Data.group_list('roi')
        ['Liver', 'GTV', 'Liver/Vasculature']
        >>> Data._apply_group_paths('roi', names={2: 'GTV'}, parents={2: None})  # checked before anything changes
        Traceback (most recent call last):
        ValueError: Two ROI groups would be named 'GTV': names must differ among siblings.

        `rename_group`, `set_group_parent` and `delete_group` call this; use those.
        """
        names = {} if names is None else names
        parents = {} if parents is None else parents
        remove = set() if remove is None else set(remove)

        templates = cls._group_templates(kind)
        name_of = {gid: names.get(gid, group.name) for gid, group in templates.items() if gid not in remove}
        parent_of = {gid: parents.get(gid, group.parent_id) for gid, group in templates.items() if gid not in remove}
        for gid, name in name_of.items():
            cls._check_group_name(name)
            if parent_of[gid] is not None and parent_of[gid] not in name_of:
                raise ValueError(f"Group {templates[gid].path!r} would be nested in a group that does not exist.")

        paths = {}
        for gid in name_of:
            chain, current = [], gid
            while current is not None:
                if current in chain:
                    raise ValueError(f"Group {templates[gid].path!r} would be nested in itself.")
                chain.append(current)
                current = parent_of[current]
            paths[gid] = '/'.join(name_of[g] for g in reversed(chain))

        seen = {}
        for gid, path in paths.items():
            if path in seen:
                raise ValueError(f"Two {kind.upper()} groups would be named {path!r}: names must differ among "
                                 f"siblings.")
            seen[path] = gid

        for image in cls.image.values():
            registry = getattr(image, kind + '_group')
            for gid in [g for g in registry.ids() if g in remove]:
                registry.remove(gid)

            changed = [gid for gid in registry.ids() if registry[gid].path != paths[gid]]
            for gid in changed:                                         # two steps, so swapped paths never clash
                registry.rename(gid, f'__renaming__{gid}')
            for gid in changed:
                registry.rename(gid, paths[gid])

            for gid in registry.ids():
                registry[gid].name = name_of[gid]
                registry[gid].parent_id = parent_of[gid]

    @classmethod
    def _check_group_kind(cls, kind):
        """Raise ValueError unless kind is one of GROUP_KINDS.

        Examples
        --------
        ROI groups 'Liver' (1), 'Liver/Vessels' (2) and 'Liver/GTV' (3, composite of GTV) on CT 01 and MR 01;
        GTV_1 and GTV_2 are in 'Liver/GTV', Portal vein in 'Liver/Vessels', Spleen in no group:

        >>> from medicalimageanalysis import Data
        >>> Data._check_group_kind('planeoi')                                  # fine: nothing happens
        >>> Data._check_group_kind('rigid')
        Traceback (most recent call last):
        ValueError: kind must be one of ['roi', 'poi', 'moi', 'planeoi', 'model']; got 'rigid'
        """
        if kind not in cls.GROUP_KINDS:
            raise ValueError(f"kind must be one of {list(cls.GROUP_KINDS)}; got {kind!r}")

    @classmethod
    def _check_group_name(cls, name):
        """Raise ValueError for a group name that is empty, holds the path separator '/' or starts / ends with a
        space (nothing is stripped silently, so 'Liver' and 'Liver ' can never both exist).

        Examples
        --------
        ROI groups 'Liver' (1), 'Liver/Vessels' (2) and 'Liver/GTV' (3, composite of GTV) on CT 01 and MR 01;
        GTV_1 and GTV_2 are in 'Liver/GTV', Portal vein in 'Liver/Vessels', Spleen in no group:

        >>> from medicalimageanalysis import Data
        >>> Data._check_group_name('Vessels')                                  # fine: nothing happens
        >>> Data._check_group_name('Liver/GTV')                                # a path, not a name
        Traceback (most recent call last):
        ValueError: A group name must be non-empty text without '/' or surrounding spaces; got 'Liver/GTV'.
        >>> Data._check_group_name('Liver ')
        Traceback (most recent call last):
        ValueError: A group name must be non-empty text without '/' or surrounding spaces; got 'Liver '.
        """
        if not isinstance(name, str) or not name.strip() or '/' in name or name != name.strip():
            raise ValueError(f"A group name must be non-empty text without '/' or surrounding spaces; got {name!r}.")

    @classmethod
    def _group_of_roi(cls, roi_id):
        """Group id of an ROI (the same on every image), or None.

        Examples
        --------
        ROI groups 'Liver' (1), 'Liver/Vessels' (2) and 'Liver/GTV' (3, composite of GTV) on CT 01 and MR 01;
        GTV_1 and GTV_2 are in 'Liver/GTV', Portal vein in 'Liver/Vessels', Spleen in no group:

        >>> from medicalimageanalysis import Data
        >>> Data._group_of_roi(Data.get_roi_id('GTV_1'))
        3
        >>> Data._group_of_roi(Data.get_roi_id('Spleen')) is None
        True
        """
        for image in cls.image.values():
            if roi_id in image.roi:
                return getattr(image.roi[roi_id], 'group_id', None)

        return None

    @classmethod
    def _group_template(cls, kind, key):
        """A group (path or id) as held by the first loaded image that has it; its identity fields are the same on
        every image. KeyError when no image has it.

        Examples
        --------
        ROI groups 'Liver' (1), 'Liver/Vessels' (2) and 'Liver/GTV' (3, composite of GTV) on CT 01 and MR 01;
        GTV_1 and GTV_2 are in 'Liver/GTV', Portal vein in 'Liver/Vessels', Spleen in no group:

        >>> from medicalimageanalysis import Data
        >>> template = Data._group_template('roi', 'Liver/GTV')
        >>> template.id, template.main_id == Data.get_roi_id('GTV')
        (3, True)
        >>> template is Data.image['CT 01'].roi_group['Liver/GTV']             # the first image's copy
        True
        >>> Data._group_template('roi', 'Lungs')
        Traceback (most recent call last):
        KeyError: "No ROI group 'Lungs' on any loaded image."
        """
        cls._check_group_kind(kind)
        for image in cls.image.values():
            registry = getattr(image, kind + '_group')
            if key in registry:
                return registry[key]

        raise KeyError(f"No {kind.upper()} group {key!r} on any loaded image.")

    @classmethod
    def _group_templates(cls, kind):
        """Group id -> group, each group once (first image that has it), parents before children.

        Examples
        --------
        ROI groups 'Liver' (1), 'Liver/Vessels' (2) and 'Liver/GTV' (3, composite of GTV) on CT 01 and MR 01;
        GTV_1 and GTV_2 are in 'Liver/GTV', Portal vein in 'Liver/Vessels', Spleen in no group:

        >>> from medicalimageanalysis import Data
        >>> {group_id: group.path for group_id, group in Data._group_templates('roi').items()}
        {1: 'Liver', 2: 'Liver/Vessels', 3: 'Liver/GTV'}
        >>> Data._group_templates('poi')
        {}
        """
        templates = {}
        for image in cls.image.values():
            registry = getattr(image, kind + '_group')
            for gid in registry.ids():
                if gid not in templates:
                    templates[gid] = registry[gid]

        return dict(sorted(templates.items(), key=lambda item: item[1].path.count('/')))

    @classmethod
    def add_group(cls, kind, path, color=None, main=None) -> int:
        """
        Create a group on every loaded image and return its id; the groups along the path are created too, like
        ``mkdir -p``. A path that already exists is returned as it is.

        Parameters
        ----------
        kind : {'roi', 'poi', 'moi', 'planeoi', 'model'}

        path : str
            Names from the top down, joined by '/': 'Liver/Vessels'.

        color : list of int, optional
            RGB, 0-255, for the groups created. Random if None.

        main : str | int, optional
            ROI groups only: make the new group a composite of this ROI (see `set_group_main`).

        Returns
        -------
        int

        Raises
        ------
        ValueError
            If no image is loaded (groups live on images), a name is empty, holds '/' or has surrounding spaces, or a
            group would be created inside a composite.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.add_group('roi', 'Liver/Vessels')
        2
        >>> Data.add_group('roi', 'Liver/GTV', main='GTV')        # composite of GTV
        >>> Data.add_group('poi', 'Liver/Vessels/Bifurcations')   # a POI group may share an ROI group's path
        """
        cls._check_group_kind(kind)
        names = str(path).split('/')
        for name in names:
            cls._check_group_name(name)
        if len(cls.image) == 0:
            raise ValueError("Groups live on images: load an image before adding a group.")

        from ..structure.group import Group
        from ..structure.roi import random_color

        parent_id, current = None, ''
        for name in names:
            current = name if not current else current + '/' + name
            if cls.has_group(kind, current):
                parent_id = cls.get_group_id(kind, current)
                continue

            if parent_id is not None and cls._group_template(kind, parent_id).main_id is not None:
                raise ValueError(f"{cls._group_template(kind, parent_id).path!r} is a composite: it holds ROIs, not "
                                 f"groups.")

            group_color = list(random_color()) if color is None else list(color)
            group_id = None
            for image in cls.image.values():
                group = Group(kind, name, color=group_color, parent_id=parent_id)
                group_id = getattr(image, kind + '_group').add(group, current, item_id=group_id)
            parent_id = group_id

        if main is not None:
            cls.set_group_main(parent_id, main)

        return parent_id

    @classmethod
    def change_group_id(cls, kind, key, new_id) -> None:
        """
        Give a group a new permanent id (e.g. the database's) on every image. The path is unchanged; members and
        nested groups are updated.

        Parameters
        ----------
        kind : {'roi', 'poi', 'moi', 'planeoi', 'model'}

        key : str | int
            Group path or current id.

        new_id : int
            New id, not used by another group of any kind.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.change_group_id('roi', 'Liver/GTV', 4100)
        """
        old_id = cls.get_group_id(kind, key)
        new_id = Registry._check_id(new_id)
        if new_id == old_id:
            return

        for other_kind in cls.GROUP_KINDS:
            if new_id in cls._group_templates(other_kind):
                raise KeyError(f"Group id {new_id} is already used by "
                               f"{cls._group_template(other_kind, new_id).path!r} ({other_kind}).")

        for image in cls.image.values():
            registry = getattr(image, kind + '_group')
            if old_id in registry:
                registry.change_id(old_id, new_id)
            for group in registry.values():
                if group.parent_id == old_id:
                    group.parent_id = new_id
            for item in getattr(image, kind).values():
                if getattr(item, 'group_id', None) == old_id:
                    item.group_id = new_id

        cls.group_next_id = max(cls.group_next_id, new_id + 1)

    @classmethod
    def delete_group(cls, kind, key) -> None:
        """
        Remove a group from every image. Its members and nested groups move up to its parent (ungrouped / top level
        when it has none); no item is deleted.

        Raises
        ------
        ValueError
            If moving the nested groups up would give two siblings the same name. Nothing changes in that case.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.delete_group('roi', 'Liver/Vessels')        # the vessel ROIs are now in 'Liver'
        """
        group = cls._group_template(kind, key)
        group_id, parent_id = group.id, group.parent_id

        children = {gid: parent_id for gid, other in cls._group_templates(kind).items() if other.parent_id == group_id}
        cls._apply_group_paths(kind, parents=children, remove=[group_id])

        for image in cls.image.values():
            for item in getattr(image, kind).values():
                if getattr(item, 'group_id', None) == group_id:
                    item.group_id = parent_id

    @classmethod
    def get_group_id(cls, kind, key) -> int:
        """
        Permanent id of a group (path or id) on the loaded images.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.get_group_id('roi', 'Liver/GTV')
        5
        """
        return cls._group_template(kind, key).id

    @classmethod
    def group_descendants(cls, kind, key) -> list[int]:
        """
        Id of a group followed by the ids of every group nested under it (any depth).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.group_descendants('roi', 'Liver')
        [1, 2, 5]
        """
        templates = cls._group_templates(kind)
        found = [cls.get_group_id(kind, key)]
        index = 0
        while index < len(found):
            found += [gid for gid, group in templates.items() if group.parent_id == found[index] and gid not in found]
            index += 1

        return found

    @classmethod
    def group_list(cls, kind) -> list[str]:
        """
        Paths of every group of one kind, parents before children.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.group_list('roi')
        ['Liver', 'Lungs', 'Liver/Vessels', 'Liver/GTV', 'Lungs/Vessels']
        """
        return [group.path for group in cls._group_templates(kind).values()]

    @classmethod
    def group_members(cls, kind, key, include_children=True, image_name=None) -> list[int]:
        """
        Ids of the items in a group, each id once.

        Parameters
        ----------
        kind : {'roi', 'poi', 'moi', 'planeoi', 'model'}

        key : str | int
            Group path or id.

        include_children : bool, default True
            Also the members of the groups nested in it.

        image_name : str | int, optional
            Only this image. None = every loaded image (ROI/POI ids are the same on every image).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> [Data.get_roi_name(i) for i in Data.group_members('roi', 'Liver/GTV')]
        ['GTV_1', 'GTV_2', 'GTV_3']
        >>> Data.group_members('planeoi', 'Resection 1', image_name='CT 01')
        """
        group_ids = set(cls.group_descendants(kind, key)) if include_children else {cls.get_group_id(kind, key)}
        images = cls.image.values() if image_name is None else [cls.image[image_name]]

        found = []
        for image in images:
            registry = getattr(image, kind)
            for item_id in registry.ids():
                if getattr(registry[item_id], 'group_id', None) in group_ids and item_id not in found:
                    found.append(item_id)

        return found

    @classmethod
    def has_group(cls, kind, key) -> bool:
        """
        True when some loaded image has the group (path or id).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.has_group('roi', 'Liver/GTV')
        True
        """
        try:
            cls._group_template(kind, key)
        except KeyError:
            return False

        return True

    @classmethod
    def match_groups(cls) -> None:
        """
        Give every loaded image every group, of every kind, under the same id and path.

        A copy added to an image takes the group's identity (name, parent, main, method) and the color/visibility of
        the first image that has it; it has no match record (see `group_status`). Called by
        `match_rois` / `match_pois` and by `add_group`; call it after adding an image by other means.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.match_groups()
        >>> Data.image['CT 04'].roi_group['Liver/GTV'].match is None
        True
        """
        from ..structure.group import Group

        for kind in cls.GROUP_KINDS:
            for group_id, template in cls._group_templates(kind).items():
                for image in cls.image.values():
                    registry = getattr(image, kind + '_group')
                    if group_id not in registry:
                        group = Group(kind, template.name, color=template.color, visible=template.visible)
                        group.copy_identity(template)
                        registry.add(group, template.path, item_id=group_id)

    @classmethod
    def new_group_id(cls, name=None, item=None) -> int:
        """
        Id for a group being added to an image; every image's group containers use it as their id_source.

        A path already on a loaded image (same kind) keeps that id, so a group has one id on every image. A new path
        gets ``group_id_provider(path, group)``, or the next ``group_next_id`` (past every group id of every kind).

        Parameters
        ----------
        name : str
            The group's path.

        item : Group
            The group being added (its kind is set).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.new_group_id('Liver/GTV', group)
        """
        kind = getattr(item, 'kind', None)
        if kind is not None and cls.has_group(kind, name):
            return cls.get_group_id(kind, name)

        used = set()
        for other_kind in cls.GROUP_KINDS:
            used |= set(cls._group_templates(other_kind))

        group_id = cls._provided_id(cls.group_id_provider, name, item)
        if group_id is None:
            group_id = max([cls.group_next_id] + [i + 1 for i in used])
        else:
            group_id = Registry._check_id(group_id)
            if group_id in used:
                raise KeyError(f"group_id_provider gave id {group_id} for {name!r}, but it is already in use.")

        cls.group_next_id = max(cls.group_next_id, group_id + 1)

        return group_id

    @classmethod
    def rename_group(cls, kind, key, new_name) -> None:
        """
        Change a group's own name on every image; the paths of the groups nested in it follow. Its id is unchanged.

        Raises
        ------
        ValueError
            If a sibling already has that name, or the name holds '/'.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_group('roi', 'Liver/GTV', 'Lesions')
        >>> Data.has_group('roi', 'Liver/Lesions')
        True
        """
        group_id = cls.get_group_id(kind, key)
        cls._apply_group_paths(kind, names={group_id: new_name})

    @classmethod
    def resolve_group(cls, kind, group):
        """
        Group id from whatever was passed: None stays None, a path gives that group's id (created when missing, see
        `add_group`), an id must exist.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.resolve_group('poi', 'Airways')          # created on first use
        7
        >>> Data.resolve_group('poi', 7), Data.resolve_group('poi', None)
        (7, None)
        """
        if group is None:
            return None
        if isinstance(group, str):
            return cls.add_group(kind, group)

        return cls.get_group_id(kind, group)

    @classmethod
    def set_group(cls, kind, key, group, image_name=None) -> None:
        """
        Put one or more items in a group, or take them out (group=None).

        An ROI or POI is set on every image (its group is part of its identity, like its name). A markup, plane or
        model is set on its one item.

        Parameters
        ----------
        kind : {'roi', 'poi', 'moi', 'planeoi', 'model'}

        key : str | int | list of them
            Item name(s) or id(s). Markup / plane / model names need `image_name`.

        group : str | int | None
            Group path (created when missing) or id, of the same kind. None = ungrouped.

        image_name : str | int, optional
            Image holding the markups / planes / models; needed when `key` is a name.

        Raises
        ------
        ValueError
            If an ROI would join a composite while it is the main ROI of a composite (its own or another).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.set_group('roi', ['Portal vein', 'Hepatic artery'], 'Liver/Vessels')
        >>> Data.set_group('poi', [f'Bif {n}' for n in range(1, 21)], 'Liver/Vessels/Bifurcations')
        >>> Data.set_group('planeoi', ['Superior cut', 'Inferior cut'], 'Resection 1', image_name='CT 01')
        """
        cls._check_group_kind(kind)
        group_id = cls.resolve_group(kind, group)
        keys = list(key) if isinstance(key, (list, tuple, set)) else [key]

        if kind in ('roi', 'poi'):
            item_ids = [cls._resolve_annotation(kind, k) for k in keys]        # all checked before anything changes
            if kind == 'roi' and group_id is not None and cls._group_template('roi', group_id).main_id is not None:
                mains = {g.main_id: g.path for g in cls._group_templates('roi').values() if g.main_id is not None}
                for item_id in item_ids:
                    if item_id in mains:
                        raise ValueError(f"ROI {cls.get_roi_name(item_id)!r} is the main ROI of {mains[item_id]!r}; "
                                         f"a main ROI cannot be a part of a composite.")
            for image in cls.image.values():
                registry = getattr(image, kind)
                for item_id in item_ids:
                    if item_id in registry:
                        registry[item_id].group_id = group_id
        else:
            items = [cls._find_markup(kind, k, image_name) for k in keys]
            for item in items:
                item.group_id = group_id

    @classmethod
    def set_group_main(cls, key, main) -> None:
        """
        Make an ROI group a composite of a main ROI (its members are parts of that ROI), or a folder again (None).

        Raises
        ------
        ValueError
            If the group holds subgroups, the ROI is already the main ROI of another composite (one composite per
            main ROI), or the ROI is a part of any composite (a main ROI is never a part).

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.set_group_main('Liver/GTV', 'GTV')
        >>> Data.set_group_main('Liver/GTV', None)           # folder
        """
        group = cls._group_template('roi', key)
        main_id = None if main is None else cls._resolve_annotation('roi', main)

        if main_id is not None:
            templates = cls._group_templates('roi')
            if any(other.parent_id == group.id for other in templates.values()):
                raise ValueError(f"{group.path!r} holds groups; a composite holds only ROIs.")
            for other in templates.values():
                if other.main_id == main_id and other.id != group.id:
                    raise ValueError(f"ROI {cls.get_roi_name(main_id)!r} is already the main ROI of {other.path!r}; "
                                     f"an ROI has one composite.")
            own_group = cls._group_template('roi', cls._group_of_roi(main_id)) if cls._group_of_roi(main_id) else None
            if own_group is not None and own_group.main_id is not None:
                raise ValueError(f"ROI {cls.get_roi_name(main_id)!r} is a part of {own_group.path!r}; a part cannot "
                                 f"be a main ROI. Move it out first.")

        for image in cls.image.values():
            if group.id in image.roi_group:
                image.roi_group[group.id].main_id = main_id

    @classmethod
    def set_group_method(cls, kind, key, method, version=None, **settings) -> None:
        """
        Name the algorithm that makes or updates a group, on every image. The package only stores it; the application
        looks the name up and calls it as ``method(image, group, **settings)``.

        Images matched with another method or version report 'stale' ('method changed').

        Parameters
        ----------
        kind : {'roi', 'poi', 'moi', 'planeoi', 'model'}

        key : str | int
            Group path or id.

        method : str | None
            Algorithm name. None = manual.

        version : str, optional
            Algorithm version.

        **settings
            Keyword settings passed to the method.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.set_group_method('roi', 'Liver/GTV', 'components', version='1.0', min_volume=50.0, match='overlap')
        >>> Data.set_group_method('roi', 'Liver/Segments', 'nnunet_liver_segments', version='2026.11')
        """
        group_id = cls.get_group_id(kind, key)
        for image in cls.image.values():
            registry = getattr(image, kind + '_group')
            if group_id in registry:
                registry[group_id].method = method
                registry[group_id].method_version = version
                registry[group_id].settings = dict(settings)

    @classmethod
    def set_group_parent(cls, kind, key, parent) -> None:
        """
        Nest a group in another one (parent=None = top level), on every image. Its path, and the paths under it,
        follow.

        Raises
        ------
        ValueError
            If parent is the group itself or nested in it, is a composite, or already holds a group with this name.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.set_group_parent('roi', 'Vessels', 'Liver')         # 'Vessels' -> 'Liver/Vessels'
        """
        group_id = cls.get_group_id(kind, key)
        parent_id = cls.resolve_group(kind, parent)
        if parent_id is not None and cls._group_template(kind, parent_id).main_id is not None:
            raise ValueError(f"{cls._group_template(kind, parent_id).path!r} is a composite: it holds ROIs, not "
                             f"groups.")

        cls._apply_group_paths(kind, parents={group_id: parent_id})

    @classmethod
    def ungrouped_members(cls, kind, image_name=None) -> list[int]:
        """
        Ids of the items of one kind in no group (or in a group that no longer exists), each id once.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> [Data.get_roi_name(i) for i in Data.ungrouped_members('roi')]
        ['External', 'Iso ring']
        """
        cls._check_group_kind(kind)
        group_ids = set(cls._group_templates(kind))
        images = cls.image.values() if image_name is None else [cls.image[image_name]]

        found = []
        for image in images:
            registry = getattr(image, kind)
            for item_id in registry.ids():
                group_id = getattr(registry[item_id], 'group_id', None)
                if (group_id is None or group_id not in group_ids) and item_id not in found:
                    found.append(item_id)

        return found
