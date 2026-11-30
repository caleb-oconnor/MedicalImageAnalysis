"""The University of Texas
MD Anderson Cancer Center
Author - Caleb O'Connor
Email - csoconnor@mdanderson.org

Description:
    Group status: whether a group on one image is still what was confirmed or made there.

    * `record_group_match` stores on one image what a run or a person's confirmation used: the image it was matched
      against, the registrations on the way, the method, a key of every member's geometry and, for a composite, of the
      main ROI's.
    * `group_status` / `group_statuses` compare that record with the current data: 'manual', 'not run', 'unverified'
      (ROI/POI members with contours but no record, e.g. imported), 'current' or 'stale' (with the reasons).
    * Keys are short hashes of contours, meshes, points and registrations (`_geometry_key`, `_registration_key`),
      cached in ``Data._key_cache`` until the object they were taken from is replaced.

Structure:
    - GroupStatusData: methods only, inherited by `Data`.
"""

import hashlib

import numpy as np


class GroupStatusData(object):
    """Group match record and status methods of :class:`Data`.

    Holds no state and is not used on its own: every attribute it reads is on ``Data``, and its methods
    are called through ``Data``.
    """

    # ---- Group ----

    @staticmethod
    def _geometry_key(kind, item):
        """Short hash of an item's geometry, to tell whether it changed since a group was matched.

        Examples
        --------
        CT 01 has GTV_1 with contours; MR 01 has GTV_1 with none yet. CT 01 and CT 02 are linked by whole pelvis and
        right hip (rigid) and DIR fx2 (deformable):

        >>> from medicalimageanalysis import Data
        >>> gtv_1 = Data.image['CT 01'].roi['GTV_1']
        >>> key = Data._geometry_key('roi', gtv_1)
        >>> len(key)                                                            # 12-byte hash, as hex
        24
        >>> mr_gtv_1 = Data.image['MR 01'].roi['GTV_1']
        >>> mr_gtv_1.contour_position = [contour.copy() for contour in gtv_1.contour_position]
        >>> Data._geometry_key('roi', mr_gtv_1) == key                         # same contours, same key
        True
        """
        digest = hashlib.blake2b(digest_size=12)

        def add(values):
            if values is not None:
                digest.update(np.ascontiguousarray(np.asarray(values, dtype=np.float64)).tobytes())
            digest.update(b'|')

        if kind == 'roi':
            if item.contour_position is not None and len(item.contour_position) > 0:
                for contour in item.contour_position:              # contours are saved exactly; the mesh is rebuilt
                    add(contour)
            else:
                add(None if item.mesh is None else item.mesh.points)  # mesh-only ROI
        elif kind == 'poi':
            add(item.point_position)
        elif kind == 'moi':
            add(item.points)
        elif kind == 'planeoi':
            add(np.concatenate((item.origin, item.normal, item.x_axis)))
            add(item.extent)
        else:
            add([item.build_count])
            add(None if item.mesh is None else item.mesh.points)

        return digest.hexdigest()

    @staticmethod
    def _has_geometry(kind, item):
        """True when an ROI has contours (or, mesh-only, a mesh) or a POI has a point on its image.

        Examples
        --------
        CT 01 has GTV_1 with contours; MR 01 has GTV_1 with none yet. CT 01 and CT 02 are linked by whole pelvis and
        right hip (rigid) and DIR fx2 (deformable):

        >>> from medicalimageanalysis import Data
        >>> Data._has_geometry('roi', Data.image['CT 01'].roi['GTV_1'])
        True
        >>> Data._has_geometry('roi', Data.image['MR 01'].roi['GTV_1'])        # an empty entry
        False
        """
        if kind == 'roi':
            return (item.contour_position is not None and len(item.contour_position) > 0) or item.mesh is not None

        return item.point_position is not None

    @staticmethod
    def _registration_key(registration):
        """Short hash of what a Rigid / Deformable maps with, to tell whether it changed since a group was matched.
        A DVF is sampled every 4th voxel, so the key stays cheap for a viewer to ask often.

        Examples
        --------
        CT 01 has GTV_1 with contours; MR 01 has GTV_1 with none yet. CT 01 and CT 02 are linked by whole pelvis and
        right hip (rigid) and DIR fx2 (deformable):

        >>> from medicalimageanalysis import Data
        >>> key = Data._registration_key(Data.rigid['whole pelvis'])
        >>> len(key)
        24
        >>> Data._registration_key(Data.rigid['right hip']) == key             # a different matrix
        False
        """
        digest = hashlib.blake2b(digest_size=12)
        if hasattr(registration, 'get_combined_matrix'):
            digest.update(np.round(registration.get_combined_matrix(), 9).tobytes())
        else:
            digest.update(np.round(np.asarray(registration.rigid_matrix, dtype=float), 9).tobytes())
            for values in (registration.origin, registration.spacing):
                digest.update(b'|' if values is None else np.asarray(values, dtype=np.float64).tobytes())
            if registration.dvf is not None:
                digest.update(str(registration.dvf.shape).encode())
                digest.update(np.ascontiguousarray(registration.dvf[::4, ::4, ::4]).tobytes())

        return digest.hexdigest()

    @classmethod
    def _cached_geometry_key(cls, kind, item):
        """_geometry_key, reused while the item still holds the same contour / mesh / point objects. Edits through
        the item's own methods (update_position, convert_mask, update_points, ...) replace those objects, so they are
        always seen; an array edited in place is not (like Roi's slice cache).

        Examples
        --------
        CT 01 has GTV_1 with contours; MR 01 has GTV_1 with none yet. CT 01 and CT 02 are linked by whole pelvis and
        right hip (rigid) and DIR fx2 (deformable):

        >>> from medicalimageanalysis import Data
        >>> gtv_1 = Data.image['CT 01'].roi['GTV_1']
        >>> key = Data._cached_geometry_key('roi', gtv_1)
        >>> gtv_1.contour_position[0][0, 0] += 5.0                             # edited in place: not seen
        >>> Data._cached_geometry_key('roi', gtv_1) == key
        True
        >>> gtv_1.contour_position = list(gtv_1.contour_position)              # a new list, as update_position makes
        >>> Data._cached_geometry_key('roi', gtv_1) == key
        False
        """
        if kind == 'roi':
            signature = (item.contour_position, item.mesh)
        elif kind == 'poi':
            signature = (item.point_position,)
        elif kind == 'moi':
            signature = (item.points,)
        elif kind == 'planeoi':
            signature = (item.origin, item.normal, item.x_axis, item.extent)
        else:
            signature = (item.mesh, item.build_count)

        cached = cls._key_cache.get(item)
        if cached is not None and len(cached[0]) == len(signature) and all(
                a is b for a, b in zip(cached[0], signature)):
            return cached[1]

        key = cls._geometry_key(kind, item)
        cls._key_cache[item] = (signature, key)

        return key

    @classmethod
    def _cached_registration_key(cls, registration):
        """_registration_key, reused for a Deformable while it holds the same DVF, rigid matrix and grid (sampling
        the DVF is the costly part). A Rigid is recomputed every time: its key is one 4x4 matrix.

        Examples
        --------
        CT 01 has GTV_1 with contours; MR 01 has GTV_1 with none yet. CT 01 and CT 02 are linked by whole pelvis and
        right hip (rigid) and DIR fx2 (deformable):

        >>> from medicalimageanalysis import Data
        >>> dir_fx2 = Data.deformable['DIR fx2']
        >>> key = Data._cached_registration_key(dir_fx2)
        >>> Data._cached_registration_key(dir_fx2) == key                      # same DVF object: from the cache
        True
        >>> dir_fx2.dvf = dir_fx2.dvf + 1.0                                     # a new DVF array
        >>> Data._cached_registration_key(dir_fx2) == key
        False
        """
        if hasattr(registration, 'get_combined_matrix'):
            return cls._registration_key(registration)

        signature = (registration.dvf, registration.rigid_matrix, registration.origin, registration.spacing)
        cached = cls._key_cache.get(registration)
        if cached is not None and all(a is b for a, b in zip(cached[0], signature)):
            return cached[1]

        key = cls._registration_key(registration)
        cls._key_cache[registration] = (signature, key)

        return key

    @classmethod
    def group_status(cls, kind, key, image_name):
        """
        Whether a group on one image is still what its last run made (see `record_group_match`).

        Returns
        -------
        (str, list of str)
            Status and the reasons for it:

            * 'manual'     : no method and never recorded; nothing to run.
            * 'not run'    : the group has a method but was never made or matched on this image (e.g. a new CT).
            * 'unverified' : ROI / POI groups only. Never recorded, but this image has contours (points) on members,
              e.g. from an RTSTRUCT, a mask, AI output or drawing. Reasons: 'member <id> not confirmed'. It becomes
              'current' once a person confirms it (`record_group_match`), also on the image the parts were drawn on.
            * 'current'    : nothing it used has changed.
            * 'stale'      : something changed: 'method changed', 'registration <kind> <id> changed' / 'deleted',
              'member <id> added' / 'removed' / 'edited', 'main ROI changed', 'main <id> edited' / 'removed'.

            An ROI's geometry is fingerprinted by its contours (its mesh only when it has none), so reloading, which
            rebuilds the mesh, never makes a group stale. Fingerprints are cached until the item's contours / mesh /
            points object (or a Deformable's DVF) is replaced; an array edited in place is not seen. A record saved
            before the main ROI was fingerprinted has no 'main' entry; the main ROI is then not checked.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.group_status('roi', 'Liver/GTV', 'CT 04')
        ('not run', [])
        >>> Data.group_status('roi', 'Liver/GTV', 'CT 05')          # parts came in with an RTSTRUCT
        ('unverified', ['member 12 not confirmed', 'member 13 not confirmed'])
        >>> Data.group_status('roi', 'Liver/GTV', 'CT 02')
        ('stale', ['registration rigid 2 changed', 'main 9 edited'])
        """
        image = cls.image[image_name]
        group = getattr(image, kind + '_group')[key]
        record = group.match
        items = getattr(image, kind)
        current = cls.group_members(kind, group.id, include_children=False, image_name=image.id)

        if record is None:
            if kind in ('roi', 'poi'):
                drawn = [member_id for member_id in current if cls._has_geometry(kind, items[member_id])]
                if drawn:
                    return 'unverified', [f'member {member_id} not confirmed' for member_id in drawn]

            return ('manual' if group.method is None else 'not run'), []

        reasons = []
        if record.get('method') != group.method or record.get('method_version') != group.method_version:
            reasons.append('method changed')

        for reg_kind, reg_id, reg_key in record.get('registrations', []):
            registry = cls.rigid if reg_kind == 'rigid' else cls.deformable
            if reg_id not in registry:
                reasons.append(f'registration {reg_kind} {reg_id} deleted')
            elif cls._cached_registration_key(registry[reg_id]) != reg_key:
                reasons.append(f'registration {reg_kind} {reg_id} changed')

        if 'main' in record:
            saved_main = record['main']
            saved_main_id = None if saved_main is None else int(saved_main[0])
            if saved_main_id != group.main_id:
                reasons.append('main ROI changed')
            elif saved_main_id is not None:
                main_roi = image.roi.get(saved_main_id)
                if main_roi is None:
                    reasons.append(f'main {saved_main_id} removed')
                elif cls._cached_geometry_key('roi', main_roi) != saved_main[1]:
                    reasons.append(f'main {saved_main_id} edited')

        saved = {int(member_id): member_key for member_id, member_key in record.get('members', [])}
        for member_id in current:
            if member_id not in saved:
                reasons.append(f'member {member_id} added')
            elif cls._cached_geometry_key(kind, items[member_id]) != saved[member_id]:
                reasons.append(f'member {member_id} edited')
        for member_id in saved:
            if member_id not in current:
                reasons.append(f'member {member_id} removed')

        return ('stale' if reasons else 'current'), reasons

    @classmethod
    def group_statuses(cls, kind, image_name) -> dict:
        """
        `group_status` of every group of one kind on one image: {path: (status, reasons)}, parents before children.

        Fingerprints are cached per item and per registration (see `group_status`), so calling this after every edit
        or load is cheap; still, call it when something changes, not on every repaint.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.group_statuses('roi', 'CT 04')
        {'Liver': ('manual', []), 'Liver/GTV': ('not run', []), 'Liver/Segments': ('current', [])}
        """
        registry = getattr(cls.image[image_name], kind + '_group')
        groups = sorted(registry.values(), key=lambda group: group.path.count('/'))

        return {group.path: cls.group_status(kind, group.id, image_name) for group in groups}

    @classmethod
    def record_group_match(cls, kind, key, image_name, against=None, path=None) -> None:
        """
        Record on one image that its group was just made or matched, so `group_status` can tell later when that
        result goes stale. A group method calls it at the end of a run; so can the viewer after a manual assignment.

        Stores the group's method and version, the image it was matched against, every registration on the way (by
        id, with a key of what it maps with), a key of every direct member's geometry on this image and, for a
        composite, its main ROI's id with a key of its geometry on this image (so replacing the main ROI makes the
        composite stale).

        Only a person's confirmation (or a group method's run) should call this: an imported group is 'unverified'
        until then.

        Parameters
        ----------
        kind : {'roi', 'poi', 'moi', 'planeoi', 'model'}

        key : str | int
            Group path or id.

        image_name : str | int
            Image the group was made or matched on.

        against : str | int, optional
            Image it was matched against (e.g. the CT the members were defined on). None = made on this image alone.

        path : list of (str, int), optional
            Registrations used, from `find_registration_path`. None with `against` = the shortest chain.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.record_group_match('roi', 'Liver/GTV', 'CT 01')                       # defined on CT 01
        >>> Data.record_group_match('roi', 'Liver/GTV', 'CT 04', against='CT 03')      # matched through CT 03
        """
        image = cls.image[image_name]
        group = getattr(image, kind + '_group')[key]

        against_id = None if against is None else cls.volume_id(against)
        if path is None and against_id is not None:
            path = cls.find_registration_path(image.id, against_id) or []

        registrations = []
        for reg_kind, reg_key in (path or []):
            registry = cls.rigid if reg_kind == 'rigid' else cls.deformable
            registrations.append([reg_kind, registry.get_id(reg_key), cls._cached_registration_key(registry[reg_key])])

        items = getattr(image, kind)
        members = [[member_id, cls._cached_geometry_key(kind, items[member_id])]
                   for member_id in cls.group_members(kind, group.id, include_children=False, image_name=image.id)]

        main = None
        if group.main_id is not None:
            main_roi = image.roi.get(group.main_id)
            main = [group.main_id, None if main_roi is None else cls._cached_geometry_key('roi', main_roi)]

        group.match = {'against': against_id, 'registrations': registrations, 'method': group.method,
                       'method_version': group.method_version, 'members': members, 'main': main}
